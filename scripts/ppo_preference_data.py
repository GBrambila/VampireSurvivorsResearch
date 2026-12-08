"""Suporte e pares congelados da supervisão contrafactual V4."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from vs_sim.research.checkpoint import _file_digest
from vs_sim.rl import Action

from .ppo_probe_panel import split_indices


HISTORY = Path("reports/ppo-policy-diagnostics")
PANEL = HISTORY / "decoding-v4-20261204-panel"
REPORT = HISTORY / "counterfactual-preference-v4"
ACTION_NAMES = tuple(action.name for action in Action)
OFFENSE = ("xp_collected", "hits", "kills")
WALLS = ("full_wall_ticks", "partial_wall_ticks")
MINIMUM = {"train": (32, 8), "test": (16, 4)}


def preferences(outcomes):
    """Usa somente as nove consequências medidas e exige alternativa livre de bloqueio."""
    if sorted(x["action"] for x in outcomes) != list(range(len(Action))):
        raise ValueError("Rótulos incompletos ou duplicados")
    for row in outcomes:
        for key in ("hp_lost", *OFFENSE, *WALLS):
            v = row.get(key)
            if type(v) not in (float, int) or not np.isfinite(v) or v < 0:
                raise ValueError(f"Rótulo ausente ou inválido: {key}")
        if row["ticks"] not in (1, 2, 3, 4) or sum(row[k] for k in WALLS) > row["ticks"]:
            raise ValueError("Janela física ou contagem de bloqueios inválida")
    ordered = sorted(outcomes, key=lambda row: row["action"])
    safe = [row["action"] for row in ordered if row["hp_lost"] == 0]
    clear = [row for row in ordered if row["hp_lost"] == 0 and not any(row[key] for key in WALLS)]
    pairs = {str(row["action"]): [b["action"] for b in clear if all(b[k] >= row[k] for k in OFFENSE)]
             for row in ordered if row["hp_lost"] > 0}
    return safe, {key: values for key, values in pairs.items() if values}


def support_statistics(rows, qualified):
    seeds = Counter(r["seed"] for r in qualified)
    counts, favored, dominated = Counter(), Counter(), Counter()
    waves, samples, checkpoints = Counter(), Counter(), Counter()
    for item in qualified:
        row = rows[item["index"]]
        waves[row["wave"]] += 1
        samples[row["sample"]] += 1
        checkpoints[row["checkpoint"]] += 1
        outcomes = {x["action"]: x for x in row["outcomes"]}
        hp, near = row["hp_fraction"], row["nearest_enemy_u"]
        counts["hp_at_most_30pct"] += hp <= .3
        counts["hp_at_least_70pct"] += hp >= .7
        counts["enemy_within_025u"] += near is not None and near <= .25
        counts["enemy_within_050u"] += near is not None and near <= .50
        counts["enemy_distance_missing"] += near is None
        counts["any_offense_any_action"] += any(o[k] > 0 for o in outcomes.values() for k in OFFENSE)
        any_offense, any_zero = False, False
        for a, alternatives in item["preferred_by_dominated"].items():
            dominated[ACTION_NAMES[int(a)]] += len(alternatives)
            for b in alternatives:
                favored[ACTION_NAMES[b]] += 1
                left, right = outcomes[int(a)], outcomes[b]
                nonzero = any(v[k] > 0 for v in (left, right) for k in OFFENSE)
                any_offense |= nonzero
                any_zero |= not nonzero
                counts["pairs_with_offense"] += nonzero
                counts["pairs_both_offense_zero"] += not nonzero
                counts["pairs_unequal_ticks"] += left["ticks"] != right["ticks"]
                counts["pairs_dominated_death"] += left["termination"] == "death"
        counts["states_with_offensive_pair"] += any_offense
        counts["states_with_both_zero_pair"] += any_zero
    return {"states": len(qualified), "pairs": sum(favored.values()), "trajectories": len(seeds),
            "states_by_seed": dict(seeds), "wave": dict(waves), "sample": dict(samples),
            "source_checkpoint": dict(checkpoints), "favored": dict(favored), "dominated": dict(dominated),
            "max_trajectory_share": max(seeds.values(), default=0) / max(1, len(qualified)), **counts}


def ambiguity(rows, vectors, labels):
    """Confere duplicatas exatas e mede desacordo no vizinho mais próximo de outra trajetória da mesma onda."""
    by_hash = defaultdict(list)
    for i, row in enumerate(rows):
        by_hash[row["observation"]["sha256"]].append(i)
    duplicates = [group for group in by_hash.values() if len(group) > 1]
    all_labels = [sorted(row["outcomes"], key=lambda r: r["action"]) for row in rows]
    def outcome_key(i):
        return tuple(tuple(x[k] for k in ("hp_lost", *OFFENSE, *WALLS)) for x in all_labels[i])

    matrix = vectors.astype(np.float64)
    n = np.einsum("ij,ij->i", matrix, matrix)
    distance = np.sqrt(np.maximum(n[:, None] + n[None, :] - 2 * (matrix @ matrix.T), 0) / matrix.shape[1])
    seed, wave = (np.asarray([r[k] for r in rows]) for k in ("seed", "wave"))
    distance[(seed[:, None] == seed) | (wave[:, None] != wave)] = np.inf
    neighbors = []
    for i, j in enumerate(distance.argmin(axis=1).tolist()):
        if np.isfinite(distance[i, j]):
            neighbors.append((float(distance[i, j]), labels[i] != labels[j], outcome_key(i) != outcome_key(j)))
    distances = [item[0] for item in neighbors]
    return {"exact_duplicate_groups": duplicates,
            "exact_label_conflicts": [group for group in duplicates if len({outcome_key(i) for i in group}) > 1],
            "exact_cross_split_groups": [group for group in duplicates if len({rows[i]["split"] for i in group}) > 1],
            "different_trajectory_same_wave_neighbors": len(neighbors),
            "neighbor_rms_minimum": min(distances) if distances else None,
            "neighbor_rms_median": float(np.median(distances)) if distances else None,
            "neighbors_at_rms_001_or_less": sum(d <= .01 for d, _, _ in neighbors),
            "near_neighbors_disagree_safe_set": sum(d <= .01 and safe for d, safe, _ in neighbors),
            "near_neighbors_disagree_outcomes": sum(d <= .01 and outcomes for d, _, outcomes in neighbors)}


def build_manifest(panel=PANEL):
    path, array_path, proof_path = (panel / name for name in ("panel.json", "panel.npz", "results.json"))
    proof = json.loads(proof_path.read_bytes())
    hashes = {str(p): _file_digest(p) for p in (path, array_path, proof_path)}
    if (proof["status"] != "panel_ready" or not proof["sources_unchanged"] or not proof["complete_replay_verified"]
            or proof["reserved_final_seeds_used"] or tuple(proof["action_order"]) != ACTION_NAMES
            or proof["artifacts"] != {p.name: hashes[str(p)] for p in (path, array_path)}):
        raise ValueError("Os rótulos divergem da publicação verificada do painel")
    data = json.loads(path.read_bytes())
    rows = data["rows"]
    partitions = split_indices(rows)
    with np.load(array_path, allow_pickle=False) as archive:
        vectors = archive["vectors"]
    if (vectors.shape != (512, 6232) or vectors.dtype != np.float32 or len(rows) != len(vectors)
            or not np.isfinite(vectors).all()):
        raise ValueError("O painel exige os 512 tensores V4 finitos arquivados")
    trajectories = [row["seed"] for row in data["trajectories"]]
    if (len(trajectories) != 32 or set(trajectories) != set(range(43101, 43133))
            or set(trajectories) != {row["seed"] for row in rows}):
        raise ValueError("Trajetórias arquivadas incompatíveis")
    output, stats = {}, {}
    all_safe = []
    for row, vector in zip(rows, vectors, strict=True):
        if sha256(vector.tobytes()).hexdigest() != row["observation"]["sha256"]:
            raise ValueError("A observação mudou em relação ao rótulo arquivado")
        all_safe.append(preferences(row["outcomes"]))
    for split, indices in partitions.items():
        output[split] = []
        for index in indices.tolist():
            safe, pairs = all_safe[index]
            if pairs:
                row = rows[index]
                output[split].append({"index": index, "seed": row["seed"], "decision": row["decision"],
                                      "observation_sha256": row["observation"]["sha256"], "safe": safe,
                                      "preferred_by_dominated": pairs})
        stats[split] = {"original_states": len(indices), **support_statistics(rows, output[split])}
    ambiguous = ambiguity(rows, vectors, [safe for safe, _ in all_safe])
    passes = not ambiguous["exact_cross_split_groups"] and all(
        stats[name]["states"] >= states and stats[name]["trajectories"] >= seeds
        for name, (states, seeds) in MINIMUM.items())
    manifest = {"format_version": 1, "encoder": 4, "horizon_ticks": 4, "block_rule": "preferred_wall_ticks_zero",
                "actions": ACTION_NAMES, "sources_sha256": hashes,
                "scenario_sha256": proof["panel_plan"]["scenario_sha256"],
                "splits": output}
    return manifest, {"status": "passed" if passes else "insufficient", "coverage": stats, "minimum": MINIMUM,
                      "ambiguity": ambiguous, "sources_sha256": manifest["sources_sha256"]}, vectors
