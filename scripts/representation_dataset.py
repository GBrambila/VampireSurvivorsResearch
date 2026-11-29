"""Colete estados e rótulos geométricos sem ajustar nenhum modelo PPO."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import json
from math import hypot
import multiprocessing as mp
from pathlib import Path
from random import Random
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads, peak_rss_bytes

if __name__ in ("__main__", "__mp_main__"):
    limit_numeric_threads()

import numpy as np
import torch

from . import diagnose_survival as survival
from . import diagnose_survival_v2 as history
from . import representation_geometry as geom
from . import survival_counterfactuals as cf
from .diagnose_ppo import file_sha256
from .summarize_survival import _rows
from vs_sim.research.checkpoint import runtime_versions
from vs_sim.research.episode import Episode
from vs_sim.research.spatial_observation import BOSS_BY_TYPE
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args
from vs_sim.rl import Action
from vs_sim.validation import DT


OUTPUT = Path("reports/rl-representation-diagnostics")
HISTORICAL = Path("reports/rl-survival-diagnostics-v2-7m")
PILOT_COUNTS = {"train": 16, "validation": 6, "test": 6, "external": 4}
SEED_COUNTS = {"train": 88, "validation": 24, "test": 24, "external": 20}
PILOT_QUOTAS = {"train": 512, "validation": 176, "test": 176, "external": 160}
QUOTAS = {"train": 2400, "validation": 512, "test": 672, "external": 512}
DENSITY_U = 1.0
MAX_TIME_S = 120.0
GAP_LIMITS = (-0.001, 0.035, 0.11, 0.25)
BAND_CAPS = (5, 13, 10, 4, 2)
UNIFORM_CAP = 10
_stop = None


def _worker_init(stop):
    global _stop
    _stop = stop
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _check_stop():
    if _stop is not None and _stop.is_set():
        raise InterruptedError("Coleta diagnóstica interrompida")


def run_jobs(function, tasks, jobs, poll):
    context = mp.get_context("spawn")
    stop = context.Event()
    results = {}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context, initializer=_worker_init,
                             initargs=(stop,)) as executor:
        pending = {executor.submit(function, *args): key for key, args in tasks.items()}
        try:
            while pending:
                poll()
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for job in done:
                    key = pending.pop(job)
                    results[key] = job.result()
                    print(f"Concluído {key}", flush=True)
        except BaseException:
            stop.set()
            for job in pending:
                job.cancel()
            raise
    return {key: results[key] for key in tasks}


def preflight():
    previous, selection = history._selections()
    paths = {"v1-best": Path(survival.CHECKPOINTS["deepsets-xp10-best"]),
             **{k: previous[k] for k in ("v1-near", "v2-best", "v2-latest")}}
    meta, hashes = survival._preflight(paths)
    first = None
    for label, path in paths.items():
        loaded = history._initialize_policy(path)
        env = loaded.experiment.environment
        settings = env, loaded.experiment.seeds
        first = settings if first is None else first
        expected_arch = "deep_sets_contextual" if label.startswith("v2") else "deep_sets"
        if settings != first or env.action_ticks != cf.IMMEDIATE or loaded.experiment.ppo.architecture != expected_arch:
            raise ValueError(f"Condições incompatíveis em {label}")
        episode = Episode(loaded.config, env, seed=loaded.experiment.seeds.train_start)
        _, p = survival._infer(loaded.model.policy, loaded.checkpoint.encoder.encode(episode.observe()), None)
        if not np.isfinite(p).all() or len(p) != len(Action):
            raise ValueError(f"Inferência inválida em {label}")
        meta["checkpoints"][label]["in_memory"] = history._inference_hashes(loaded)
    archives = {}
    for label in ("v1-near", "v2-best", "v2-latest"):
        path = HISTORICAL / label / "generalization.jsonl.gz"
        if path.is_file():
            hashes[path] = file_sha256(path)
            archives[label] = str(path)
    for report in (HISTORICAL / "REPORT.md", Path("reports/rl-survival-diagnostics/REPORT.md")):
        if report.is_file():
            hashes[report] = file_sha256(report)
    meta.update(selection=selection, archives=archives, versions=runtime_versions(),
                historical_hashes={p.as_posix(): value for p, value in hashes.items()})
    return paths, meta


def episodes_by_checkpoint(meta):
    plan = next(iter(meta["checkpoints"].values()))["experiment"]["seeds"]
    seeds = list(range(plan["train_start"], plan["train_start"] + plan["train_count"]))
    Random(831029).shuffle(seeds)
    result = defaultdict(list)
    cursor = 0
    labels = tuple(meta["checkpoints"])
    for split, count in SEED_COUNTS.items():
        selected = list(survival.INDEPENDENT) if split == "external" else seeds[cursor:cursor + count]
        for i, seed in enumerate(selected):
            label, mode = labels[i % len(labels)], survival.MODES[(i // len(labels)) % len(survival.MODES)]
            result[label].append({"split": split, "seed": seed, "mode": mode, "pilot": i < PILOT_COUNTS[split]})
        cursor += count
    return dict(result)


class Reservoir:
    def __init__(self, cap):
        self.cap, self.n, self.indices = cap, 0, []

    def offer(self, index, rng):
        self.n += 1
        if len(self.indices) < self.cap:
            self.indices.append(index)
            return True
        choice = rng.randrange(self.n)
        if choice < self.cap:
            self.indices[choice] = index
            return True
        return False


def _archived_rows(path):
    if path is None:
        return {}
    return {(row["seed"], row["mode"], row["i"]): row for row in _rows(Path(path))
            if row["seed"] in survival.INDEPENDENT and row.get("variants", {}).get("base", {}).get("excluded") is None
            and "base" in row.get("variants", {})}


def _context(ep):
    sim, player = ep.sim, ep.sim.player
    distances = [(hypot(e.x - player.x, e.y - player.y), e) for e in sim.enemies]
    distance, nearest = min(distances, key=lambda pair: pair[0] - pair[1].radius, default=(None, None))
    gap = None if nearest is None else distance - player.radius - nearest.radius
    density = sum(dist <= DENSITY_U for dist, _ in distances)
    return {"gap_proxy_u": gap, "density_1u": density, "enemies": len(distances), "player_hp": player.hp,
            "player_level": player.level, "elite": any(e.kind == history.ELITE for _, e in distances),
            "global_invulnerable": sim.player_hit_cooldown > 0,
            "nearest_cooldown_s": None if nearest is None else nearest.touch_cd,
            "nearest_kind": None if nearest is None else nearest.kind,
            "nearest_in_contact_range": gap is not None and gap <= survival.EPS}


def _capture(loaded, assignment, archives):
    seed, mode = assignment["seed"], assignment["mode"]
    ep = Episode(loaded.config, loaded.experiment.environment, seed=seed)
    rng = None if mode == "deterministic" else torch.Generator(device="cpu").manual_seed(seed)
    sample = Random(f"representation:1:{seed}")
    reservoirs, uniform = {}, Reservoir(UNIFORM_CAP)
    encoder, policy = loaded.checkpoint.encoder, loaded.model.policy
    trace, tickets, counts = [], {}, Counter()
    while ep.termination is None and ep.sim.t < MAX_TIME_S + cf.SHORT * DT:
        index, time = ep.decisions, ep.sim.t
        if index % 32 == 0:
            _check_stop()
        vector = encoder.encode(ep.observe())
        action, _ = survival._infer(policy, vector, rng)
        if time < MAX_TIME_S - survival.EPS:
            wave = survival._wave_at(ep.sim.cfg.waves, time)
            context = _context(ep)
            gap = context["gap_proxy_u"]
            band = sum(gap is None or gap > limit for limit in GAP_LIMITS)
            stratum = wave, band
            reservoir = reservoirs.setdefault(stratum, Reservoir(BAND_CAPS[band]))
            natural = uniform.offer(index, sample)
            enrolled = reservoir.offer(index, sample)
            archive = archives.get((seed, mode, index))
            wanted = natural or enrolled or archive is not None
        else:
            wanted = False
        if wanted:
            runtime = ep.sim.progression.inventory["HorizontalSlash"].runtime
            deadline = runtime.next_fire_at
            row = {**assignment, **context, "i": index, "time_s": time, "wave": wave, "gap_band": band,
                   "action": action, "whip_active": bool(runtime.attacks),
                   "whip_remaining_s": None if deadline is None else max(0.0, deadline - time)}
            tickets[index] = {"row": row, "vector_hash": survival.sha256(vector.tobytes()).hexdigest(),
                              "rng_after_action": history._pack({"rng_after_action": rng.get_state()
                                                               if rng is not None else None})["rng_after_action"],
                              "archive": archive}
        step = survival._transition(ep, action)
        trace.append({"action": action, "level_after": ep.sim.player.level, **step})
        if time < MAX_TIME_S - survival.EPS:
            counts[f"wave_{wave}/band_{band}"] += 1
            counts[f"wave_{wave}/chosen_damage"] += step["hp_lost"] > survival.EPS
        if wanted:
            tickets[index]["state_after"] = survival._state_hash(ep)
    selected = set(uniform.indices).union(*(r.indices for r in reservoirs.values()))
    return trace, {i: ticket for i, ticket in tickets.items() if i in selected or ticket["archive"] is not None}, (
        set(uniform.indices)), counts, survival._state_hash(ep)


def _measure(ep, target, *, loaded=None, ticket=None, trace=None):
    short = loaded is not None
    ticks = cf.SHORT if short else cf.IMMEDIATE
    before = survival._state_hash(ep)
    rows, valid = [], True
    for a in Action:
        chosen = ticket is not None and a == ticket["row"]["action"]
        case = ticket if short else {**ticket, "rng_after_action": None} if chosen else None
        values, reproduced = cf._rollout(ep, a, (ticks,), target, loaded=loaded, case=case,
                                       trace=trace if chosen else None, verify_follow=short)
        rows.append(values["windows"][str(ticks)])
        valid &= reproduced
    isolated = survival._state_hash(ep) == before
    if not isolated:
        raise ValueError("Uma ramificação modificou o estado-fonte")
    return rows, valid and all(row["status"] in ("observed", "earlier_death") for row in rows)


def _risk(rows):
    n = sum(r["hp_lost"] > survival.EPS or r["death"] for r in rows)
    return "all_safe" if n == 0 else "all_danger" if n == len(Action) else "mixed"


def _target(ep, observation):
    sim = ep.sim
    published = {tuple(pin["xy_u"]) for pin in observation["perception"]["enemies"]}
    candidates = [e for e in sim.enemies if e.kind in cf.KINDS
                  and (e.x - sim.player.x, sim.player.y - e.y) in published]
    return min(candidates, key=lambda e: cf._gap(sim.player, e), default=None)


def _record(ep, observation, vector, encoder, row, outcomes, layout=None):
    loss = [item["hp_lost"] for item in outcomes]
    gap = [item["min_gap_u"] for item in outcomes]
    risk = _risk(outcomes)
    hp_edits = None if layout is None else np.stack([
        geom.hp_patch(geom.hp_projection(ep, encoder, kind), encoder, layout) for kind in geom.HP_MODES])
    return {"row": {**row, "risk": risk}, "vector": vector, "geometry": geom.geometry(observation, encoder),
            "hp_edits": hp_edits, "loss": loss, "gap": [v if v is not None else 0.0 for v in gap],
            "gap_valid": [v is not None for v in gap],
            "contact": [g is not None and g <= survival.EPS for g in gap],
            "death": [item["death"] for item in outcomes], "elapsed_s": [item["elapsed_s"] for item in outcomes]}


def _variants(ep, target):
    player = ep.sim.player
    for name, factor, branch, excluded in cf._scenarios(ep, target.id):
        if factor in ("radius", "speed", "density", "composition"):
            if branch is None:
                yield name, factor, None, excluded, {}
            else:
                sim = branch.sim
                enemy = next(e for e in sim.enemies if e.id == target.id)
                density = sum(hypot(e.x - player.x, e.y - player.y) <= DENSITY_U for e in sim.enemies)
                yield name, factor, branch, None, {"radius_before_u": target.radius, "radius_after_u": enemy.radius,
                                                    "speed_before_u_s": target.speed, "speed_after_u_s": enemy.speed,
                                                    "density_before_1u": _context(ep)["density_1u"],
                                                    "density_after_1u": density, "kind": target.kind}


def _replay(loaded, label, assignment, captured):
    start = perf_counter()
    trace, tickets, uniform, counts, expected = captured
    ep = Episode(loaded.config, loaded.experiment.environment, seed=assignment["seed"])
    encoder = loaded.checkpoint.encoder
    spec = encoder.specification()["groups"]
    outside = assignment["split"] in ("validation", "test", "external")
    layout = geom.hp_layout(spec) if outside else None
    transfer_limit = {"external": 2, "test": 1}.get(assignment["split"], 0)
    short_counts, transfer_counts = Counter(), Counter()
    records, variants, short, rejected = [], [], [], []
    for i, step in enumerate(trace):
        action = step["action"]
        if i % 32 == 0:
            _check_stop()
        if i in tickets:
            ticket = tickets[i]
            observation = ep.observe()
            vector = encoder.encode(observation)
            before = survival._state_hash(ep)
            if survival.sha256(vector.tobytes()).hexdigest() != ticket["vector_hash"]:
                raise ValueError(f"Observação divergente no replay de {label}, {assignment['seed']}, {i}")
            row = {**ticket["row"], "source": label, "key": f"{assignment['seed']}:{label}:{i}", "uniform": i in uniform,
                   "vector_sha256": ticket["vector_hash"], "state_sha256": before,
                   "chosen_hp_loss": step["hp_lost"]}
            target = _target(ep, observation)
            target_id = target.id if target is not None else None
            archived = ticket["archive"]
            outcomes, valid = _measure(ep, target_id, ticket=ticket, trace=trace)
            if not valid:
                rejected.append({"key": row["key"], "reason": "invalid_immediate"})
            else:
                if archived is not None:
                    original = archived["variants"]["base"]["outcomes"]
                    comparable = archived["state_before_sha256"] == before and original == outcomes
                    # A folga específica do alvo pode diferir; os alvos para as nove ações usam todos os corpos.
                    if not comparable and archived["state_before_sha256"] == before:
                        comparable = all({k: v for k, v in lhs.items() if k != "min_target_gap_u"}
                                         == {k: v for k, v in rhs.items() if k != "min_target_gap_u"}
                                         for lhs, rhs in zip(original, outcomes, strict=True))
                    row["archived_verified"] = comparable
                    if not comparable:
                        rejected.append({"key": row["key"], "reason": "archived_mismatch"})
                wave = row["wave"]
                risk = _risk(outcomes)
                near = row["gap_proxy_u"] is not None and row["gap_proxy_u"] <= 0.11
                if outside and near and risk == "mixed" and short_counts[wave] < 1:
                    short_rows, verified = _measure(ep, target_id, loaded=loaded, ticket=ticket, trace=trace)
                    if verified:
                        short_counts[wave] += 1
                        short.append({"key": row["key"], "source": label, "split": assignment["split"], "mode": row["mode"],
                                      "seed": row["seed"], "wave": wave, "policy_continuation": label,
                                      "fixed_4_ticks": outcomes, "policy_24_ticks": short_rows})
                        row["short"] = True
                    else:
                        rejected.append({"key": row["key"], "reason": "invalid_short"})
                if (near and transfer_counts[wave] < transfer_limit and target is not None
                        and transfer_counts[(wave, risk)] < 1):
                    for name, factor, branch, excluded, edits in _variants(ep, target):
                        variant_row = {**row, "factor": factor, "variant": name, **edits}
                        if branch is None:
                            rejected.append({"key": row["key"], "variant": name, "reason": excluded})
                            continue
                        trial_obs = branch.observe()
                        physical, verified = _measure(branch, target.id)
                        if verified:
                            variant_row["density_1u"] = edits["density_after_1u"]
                            variants.append(_record(branch, trial_obs, encoder.encode(trial_obs), encoder, variant_row, physical))
                            row["transfer"] = True
                        else:
                            rejected.append({"key": row["key"], "variant": name, "reason": "invalid_variant"})
                    transfer_counts[wave] += 1
                    transfer_counts[(wave, risk)] += 1
                records.append(_record(ep, observation, vector, encoder, row, outcomes, layout))
            if survival._state_hash(ep) != before:
                raise ValueError("Instrumentação contaminou o replay")
        result = survival._transition(ep, action)
        if not cf._matches(ep, action, result, step):
            raise ValueError(f"Replay divergiu em {label}, seed {assignment['seed']}, decisão {i}")
    if survival._state_hash(ep) != expected:
        raise ValueError(f"Estado final do replay divergiu em {label}, seed {assignment['seed']}")
    return records, variants, short, rejected, {"decisions": len(trace), "population_counts": dict(counts),
        "verified_observations": len(tickets), "verified_native_trajectory": True,
        "wall_seconds": perf_counter() - start}


def _collect(label, path, assignments, archive, expected):
    start = perf_counter()
    loaded = history._initialize_policy(path)
    hashes = history._inference_hashes(loaded)
    if hashes != expected:
        raise ValueError("O checkpoint carregado difere do verificado")
    archives = _archived_rows(archive)
    records, variants, short, rejected, timings = [], [], [], [], []
    for assignment in assignments:
        _check_stop()
        began = perf_counter()
        capture = _capture(loaded, assignment, archives)
        capture_seconds = perf_counter() - began
        rows, transfer, continuation, exclusions, replay = _replay(loaded, label, assignment, capture)
        records.extend(rows)
        variants.extend(transfer)
        short.extend(continuation)
        rejected.extend(exclusions)
        timings.append({**assignment, **replay, "capture_seconds": capture_seconds, "candidates": len(rows),
                        "transfer": len(transfer), "short": len(continuation)})
    if history._inference_hashes(loaded) != hashes:
        raise ValueError("Pesos ou Adam do checkpoint foram modificados")
    return records, variants, short, rejected, {"trajectories": timings, "elapsed_s": perf_counter() - start,
                                               "peak_rss_bytes": peak_rss_bytes(), "unchanged": hashes}


def select(records, quotas):
    selected = []
    for split, quota in quotas.items():
        rng = Random(f"dataset-selection-v1:{split}")
        local = [r for r in records if r["row"]["split"] == split]
        chosen = [r for r in local if any(r["row"].get(k) for k in ("uniform", "transfer", "short", "archived_verified"))]
        chosen_keys = {r["row"]["key"] for r in chosen}
        groups = defaultdict(list)
        for r in sorted(local, key=lambda item: item["row"]["key"]):
            if r["row"]["key"] not in chosen_keys:
                groups[r["row"]["risk"]].append(r)
        for rows in groups.values():
            rng.shuffle(rows)
        target = max(quota, len(chosen))
        for risk, ratio in (("mixed", 0.55), ("all_danger", 0.15)):
            current = sum(r["row"]["risk"] == risk for r in chosen)
            size = max(0, min(target - len(chosen), round(target * ratio) - current))
            chosen.extend(groups[risk][:size])
            del groups[risk][:size]
        residual = [r for rows in groups.values() for r in rows]
        rng.shuffle(residual)
        chosen.extend(residual[:target - len(chosen)])
        selected.extend(chosen)
    return sorted(selected, key=lambda r: (r["row"]["seed"], r["row"]["i"]))


ARRAYS = {"vector": np.float32, "geometry": np.float32, "loss": np.float32, "gap": np.float32,
          "gap_valid": bool, "contact": bool, "death": bool, "elapsed_s": np.float32}


def save_panel(path, records):
    with path.open("xb") as stream:
        rows = [json.dumps(r["row"], separators=(",", ":"), allow_nan=False) for r in records]
        hp_indices = [i for i, r in enumerate(records) if r["hp_edits"] is not None]
        arrays = {key: np.asarray([r[key] for r in records], dtype=dtype) for key, dtype in ARRAYS.items()}
        np.savez_compressed(stream, rows=np.asarray(rows, dtype=str), **arrays, hp_indices=np.asarray(hp_indices, dtype=int),
                            hp_edits=np.asarray([records[i]["hp_edits"] for i in hp_indices], dtype=np.float32))


def read_panel(path):
    with np.load(path, allow_pickle=False) as bundle:
        rows = [json.loads(item) for item in bundle["rows"]]
        arrays = {name: bundle[name] for name in ARRAYS}
        hp = dict(zip(bundle["hp_indices"], bundle["hp_edits"], strict=True))
    return rows, arrays, hp


def restore_records(path):
    rows, arrays, hp = read_panel(path)
    return [{"row": row, **{name: values[i] for name, values in arrays.items()}, "hp_edits": hp.get(i)}
            for i, row in enumerate(rows)]


def check_partitions(rows, variants):
    domains = defaultdict(set)
    sources = {}
    for row in rows:
        split, seed, key = row["split"], row["seed"], row["key"]
        domains[split].add(seed)
        if key in sources:
            raise ValueError(f"Estado-base duplicado {key}")
        sources[key] = (seed, split, row["source"], row["mode"])
    partitions = list(domains.values())
    if (sum(map(len, partitions)) != len(set().union(*partitions))
            or set().union(*partitions).intersection(survival.RESERVED)
            or not domains["external"].issubset(survival.INDEPENDENT)):
        raise ValueError("Vazamento entre seeds")
    for row in variants:
        if sources.get(row["key"]) != (row["seed"], row["split"], row["source"], row["mode"]) or (
                row["split"] not in ("test", "external")):
            raise ValueError("Variante fora da partição do estado-fonte")
    return {name: sorted(seeds) for name, seeds in domains.items()}


def distribution(records):
    groups = defaultdict(Counter)
    for record in records:
        row = record["row"]
        counts = groups[row["split"]]
        counts["states"] += 1
        counts[row["risk"]] += 1
        counts["danger_actions"] += int(np.count_nonzero(np.asarray(record["loss"]) > survival.EPS))
        contacts = int(np.count_nonzero(record["contact"]))
        counts["contact_actions"] += contacts
        counts["contact_without_loss_actions"] += contacts - int(np.count_nonzero(
            np.asarray(record["contact"]) & (np.asarray(record["loss"]) > survival.EPS)))
        counts["death_actions"] += int(np.count_nonzero(record["death"]))
        for field in ("wave", "gap_band", "player_level", "elite", "whip_active", "global_invulnerable"):
            counts[f"{field}/{row[field]}"] += 1
    return {split: dict(counts) for split, counts in groups.items()}


def _collect_phase(output, jobs, phase, thermal):
    started = perf_counter()
    paths, meta = preflight()
    pilot = phase == "pilot"
    assignments = episodes_by_checkpoint(meta)
    quotas = PILOT_QUOTAS if pilot else QUOTAS
    stem = "pilot" if pilot else "dataset"
    if pilot:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(output)
    else:
        before = json.loads((output / "pilot-metadata.json").read_bytes())
        if meta["historical_hashes"] != before["historical_hashes"] or (output / "dataset.npz").exists():
            raise ValueError("A extensão precisa de um piloto compatível e uma saída nova")
    tasks = {label: (label, path, [row for row in assignments[label] if row["pilot"] is pilot],
                     meta["archives"].get(label), meta["checkpoints"][label]["in_memory"])
             for label, path in paths.items()}
    workers = run_jobs(_collect, tasks, jobs, thermal.poll)
    candidates = [r for result in workers.values() for r in result[0]]
    candidate_distribution = distribution(candidates)
    variants = [r for result in workers.values() for r in result[1]]
    short = [r for result in workers.values() for r in result[2]]
    rejected = [r for result in workers.values() for r in result[3]]
    if not pilot:
        pilot_base = restore_records(output / "pilot.npz")
        pilot_counts = Counter(row["row"]["split"] for row in pilot_base)
        candidates = pilot_base + select(candidates, {key: max(0, amount - pilot_counts[key]) for key, amount in quotas.items()})
        variants = restore_records(output / "pilot-transfer.npz") + variants
        short = json.loads((output / "pilot-short.json").read_bytes()) + short
        rejected = json.loads((output / "pilot-exclusions.json").read_bytes()) + rejected
    selected = select(candidates, quotas) if pilot else candidates
    included = {r["row"]["key"] for r in selected}
    transfer = [r for r in variants if r["row"]["key"] in included]
    short = [r for r in short if r["key"] in included]
    splits = check_partitions([r["row"] for r in selected], [r["row"] for r in transfer])
    if pilot:
        output.mkdir(parents=True, exist_ok=True)
    panel_file, transfer_file = output / f"{stem}.npz", output / f"{stem}-transfer.npz"
    save_panel(panel_file, selected)
    save_panel(transfer_file, transfer)
    history._write_json(output / f"{stem}-short.json", short)
    history._write_json(output / f"{stem}-exclusions.json", rejected)
    history._verify_artifacts(meta["historical_hashes"])
    meta.update(phase=phase, partitions=splits, trajectories=assignments, jobs=jobs, numeric_threads=1,
                thermal=thermal.summary(), workers={k: v[4] for k, v in workers.items()},
                population_uniform=distribution([r for r in candidates if r["row"]["uniform"]]),
                new_candidates=candidate_distribution, selected=distribution(selected), quotas=quotas, transfer=len(transfer),
                short=len(short), exclusions=dict(Counter(r["reason"] for r in rejected)),
                archived_states=sum(r["row"].get("archived_verified", False) for r in selected),
                seconds=perf_counter() - started, peak_rss_bytes=peak_rss_bytes(),
                files={p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
                       for p in (panel_file, transfer_file)})
    history._write_json(output / f"{stem}-metadata.json", meta)
    print(f"{phase}: {len(selected)} estados, {len(transfer)} variantes, {len(short)} janelas de 24 ticks, "
          f"{meta['seconds']:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    _collect_phase(args.output, args.jobs, args.phase, thermal_from_args(args))


if __name__ == "__main__":
    main()
