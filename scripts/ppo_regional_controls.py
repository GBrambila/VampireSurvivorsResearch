"""Controles físicos e reconstrução das fronteiras arquivadas do V4."""

from collections import Counter
from itertools import zip_longest
from math import hypot, sqrt

import numpy as np

from .diagnose_ppo import Fields
from .ppo_behavior_replay import clone_episode
from .ppo_regional_probes import best_actions
from .ppo_representation_spatial import label_boundary, nine_actions, physically_valid, project_boundary


NEW_PER_TRAJECTORY = 8
MIXED_GAP_U = .15
PHYSICAL_LIMITS = {"hp_lost": 6, "hits": 4, "xp_collected": 4}
MAX_TRIALS_PER_OBJECTIVE = 20


def additional_defense(rows, vectors, encoder, archived):
    """Prioriza dano observado e folga pequena, sem consultar as novas políticas."""
    spec = encoder.specification()["groups"]
    clearances = []
    for group in ("common", "priority"):
        slots = encoder.view(vectors, group)
        field = Fields(spec[group], ("clearance_u",))
        clearances.append(np.where(field.valid(slots)[..., 0] & (slots[..., -1] > 0),
                                   field.raw(slots)[..., 0], np.inf).min(1))
    gap = np.minimum(*clearances)
    skip = {case["index"] for case in archived}
    cases = []
    for replay in dict.fromkeys(row["trajectory"] for row in rows):
        candidates = [i for i, row in enumerate(rows) if row["trajectory"] == replay and i not in skip
                      and (row["hp_lost"] > 0 or gap[i] <= MIXED_GAP_U)]
        local = []
        for _ in range(min(NEW_PER_TRAJECTORY, len(candidates))):
            def rank(i):
                row = rows[i]
                separated = all(abs(row["time_s"] - rows[j]["time_s"]) >= .6 for j in local)
                return (row["hp_lost"] <= 0, not separated, abs(gap[i]), i)

            selected = min(candidates, key=rank)
            row = rows[selected]
            cases.append({"index": selected, "row": row, "target": "observed_damage" if row["hp_lost"] > 0 else "small_gap",
                          "clearance_u": float(gap[selected]) if np.isfinite(gap[selected]) else None})
            candidates.remove(selected)
            local.append(selected)
    return cases


def boundaries(archived, captures, encoder, poll):
    """Recupera os vetores sem repetir as ações e acrescenta até um setor tardio por replay."""
    if Counter(row["kind"] for row in archived) != {"quota": 8, "detail": 8, "sector": 8, "ring": 8}:
        raise ValueError("A bancada exige os 32 cruzamentos arquivados")
    rows, vectors = [], []
    for old in archived:
        poll()
        projection = project_boundary(captures[old["panel_index"]], old["kind"], encoder)
        identity = {key: value for key, value in old.items() if key not in ("index", "outcomes")}
        if projection is None or projection[0] != identity:
            raise ValueError(f"Projeção divergente na fronteira arquivada {old['index']}")
        rows.append({**old, "sample": "archived"})
        vectors.append(projection[1])
    for replay in dict.fromkeys(c.selection["row"]["trajectory"] for c in captures.values()):
        local = [c for c in captures.values() if c.selection["row"]["trajectory"] == replay
                 and c.selection["row"]["wave"] >= 2]
        for capture in sorted(local, key=lambda c: (-c.selection["row"]["wave"], c.selection["index"])):
            poll()
            projection = project_boundary(capture, "sector", encoder)
            if projection is None:
                continue
            row, packed, sides = projection
            rows.append({"index": len(rows), **row, "sample": "later_waves", "outcomes": label_boundary(sides, poll)})
            vectors.append(packed)
            break
    return rows, np.asarray(vectors, dtype=np.float32)


def rotated_object(episode, objective, outcomes, sign):
    """Rotaciona uma entidade real em 45° ao redor do jogador, sem mudar sua distância."""
    sim = episode.sim
    player_x, player_y = sim.player.body_center
    if objective == "xp_collected":
        gems = sim.progression.gems
        player_x, player_y = sim.player.x, sim.player.y
        candidates = [gem for gem in gems.entities.values() if not gem.attracted]
    elif objective == "hp_lost":
        attackers = {enemy for action in outcomes for enemy in action["attackers"]}
        candidates = [enemy for enemy in sim.enemies if enemy.id in attackers]
    else:
        candidates = sim.enemies
    if not candidates:
        return None

    def center(entity):
        return (entity.x, entity.y) if objective == "xp_collected" else entity.body_center

    def distance(entity):
        x, y = center(entity)
        return hypot(x - player_x, y - player_y), entity.id

    entity = min(candidates, key=distance)
    x, y = center(entity)
    dx, dy = x - player_x, y - player_y
    shifted_x, shifted_y = player_x + (dx - sign * dy) / sqrt(2), player_y + (dy + sign * dx) / sqrt(2)
    x, y = entity.x + shifted_x - x, entity.y + shifted_y - y
    if hypot(x - entity.x, y - entity.y) < .02:
        return None
    if objective == "xp_collected":
        if sim.obstacles and sim.obstacles.clip(entity.x, entity.y, x, y, entity.radius, (0., 0.)) is not None:
            return None
        gems._unindex(entity)
        gems._grid.setdefault(gems._cell(x, y), set()).add(entity.id)
    elif not physically_valid(episode, entity, x, y):
        return None
    move = {"entity_id": entity.id, "entity_kind": "gem" if objective == "xp_collected" else entity.kind,
            "rotation_sim_degrees": sign * 45, "before_world_u": [entity.x, entity.y], "after_world_u": [x, y],
            "displacement_u": hypot(x - entity.x, y - entity.y)}
    entity.x, entity.y = x, y
    return move


def physical_controls(captures, cases, vectors, encoder, poll):
    """Aceita pares por rótulos das nove ações, antes de reexecutar as redes."""
    rows, positions, coverage = [], [], {}
    for objective, quota in PHYSICAL_LIMITS.items():
        coverage[objective] = counts = Counter()
        by_replay = {}
        for case in sorted(cases, key=lambda row: row["index"]):
            preferred = best_actions(case["outcomes"], objective)
            if preferred is not None:
                by_replay.setdefault(case["row"]["trajectory"], []).append((case, preferred))
        counts["sources_eligible"] = sum(map(len, by_replay.values()))
        ordered = (item for batch in zip_longest(*by_replay.values()) for item in batch if item is not None)
        for case, preferred in ordered:
            if counts["accepted"] >= quota or counts["physics_trials"] >= MAX_TRIALS_PER_OBJECTIVE:
                break
            index, outcomes = case["index"], case["outcomes"]
            for sign in (1, -1) if index % 2 == 0 else (-1, 1):
                poll()
                episode = clone_episode(captures[index].episode)
                move = rotated_object(episode, objective, outcomes, sign)
                if move is None:
                    counts["invalid_placements"] += 1
                    continue
                counts["physics_trials"] += 1
                altered = nine_actions(episode, poll)
                next_preferred = best_actions(altered, objective)
                if (next_preferred is not None and (next_preferred & ~preferred).any()
                        and (preferred & ~next_preferred).any()):
                    rows.append({"panel_index": index, "objective": objective, "wave": case["row"]["wave"], **move,
                                 "preferred_before": preferred.tolist(), "preferred_after": next_preferred.tolist(),
                                 "outcomes": {"before": outcomes, "after": altered}})
                    positions.append((vectors[index], encoder.encode(episode.observe())))
                    counts["accepted"] += 1
                    break
                if counts["physics_trials"] >= MAX_TRIALS_PER_OBJECTIVE:
                    break
    return rows, np.asarray(positions, dtype=np.float32).reshape(-1, 2, *encoder.shape), {
        name: dict(counts) for name, counts in coverage.items()
    }
