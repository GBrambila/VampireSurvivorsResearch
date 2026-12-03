"""Completa o fatorial dos híbridos nos 20 pares independentes por modo."""

from contextlib import closing
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import EARLY_DEATH_S, INDEPENDENT_SEEDS
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.rl import Action

from .diagnose_ppo_behavior import CELLS, EPISODE_METRICS, ORIGINALS, STEPS, load_models, make_policies
from .ppo_behavior_replay import play_episode
from .ppo_confirmation_common import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, collect, descriptive, guarded, input_hashes,
                                      interval, parser_for, read_json, require_partitions, run_workers, start_worker)
from .ppo_observation_panel import REFERENCE, load_history


CORE = ("return", "time_s", "xp_collected", "kills", "xp_per_minute", "hp_remaining")
BLOCK_COUNTS = ("full_wall_steps", "partial_wall_steps", "blocked_decisions")
REPLAY_KEYS = (*EPISODE_METRICS, "decisions", "ticks", "termination", "level", "reward_components")
COEFFICIENTS = {
    "AB-AA": (-1, 1, 0, 0), "BA-AA": (-1, 0, 1, 0), "BB-AA": (-1, 0, 0, 1),
    "BB-AB": (0, -1, 0, 1), "BB-BA": (0, 0, -1, 1), "BA-AB": (0, -1, 1, 0),
    "interaction": (1, -1, -1, 1),
}


def episode_id(mode, seed, cell):
    return f"{mode}/{seed}/{cell}"


def add_exposure(row, actions, waves, horizon):
    seconds = row["time_s"]
    moving = row["decisions"] - actions[Action.IDLE.name]
    if sum(actions.values()) != row["decisions"] or not 0 <= row["blocked_decisions"] <= moving:
        raise ValueError("Contagem de comandos incompatível com os bloqueios")
    return {**row, "actions": actions, "movement_decisions": moving,
            "xp_per_minute": 60 * row["xp_collected"] / seconds if seconds else 0.0,
            "early_deaths": {str(t): row["termination"] == "death" and seconds < t - 1e-8 for t in EARLY_DEATH_S},
            "waves": [{"wave": i, "start_s": start, "end_s": min(end, horizon),
                       "reached": seconds > start + 1e-8, "survived": seconds >= min(end, horizon) - 1e-8,
                       "exposure_s": max(0.0, min(seconds, end, horizon) - start)}
                      for i, (start, end) in enumerate(waves, 1) if start < horizon]}


def require_pilot_match(actual, previous):
    mismatch = [key for key in REPLAY_KEYS if actual[key] != previous[key]]
    if mismatch:
        raise ValueError(f"Replay de {previous['mode']}/{previous['seed']}/{previous['cell']} divergiu em {mismatch}")


def prepare_jobs(history, pilot, selected, waves, horizon):
    previous = {episode_id(r["mode"], r["seed"], r["cell"]): r for r in pilot}
    wanted = {episode_id(mode, seed, cell) for mode, seeds in selected.items() for seed in seeds for cell in CELLS}
    if len(previous) != len(pilot) or set(previous) != wanted:
        raise ValueError("Os resultados do piloto não cobrem o plano de oito seeds por modo")
    reused, tasks = [], {}
    for mode in INFERENCE_KEYS:
        for seed in INDEPENDENT_SEEDS:
            for cell in CELLS:
                key = episode_id(mode, seed, cell)
                prior = previous.get(key)
                archive = history[ORIGINALS[cell]]["policies"][mode][seed] if cell in ORIGINALS else None
                if archive is not None and prior is not None:
                    normal = {k: archive[k] for k in REPLAY_KEYS if k not in (*BLOCK_COUNTS, "blocked_decision_fraction")}
                    require_pilot_match({**prior, **normal}, prior)
                    row = add_exposure(prior, archive["actions"], waves, horizon)
                    reused.append({**row, "id": key, "provenance": "pilot_walls_and_independent_archive"})
                else:
                    tasks[key] = (mode, seed, cell, archive, prior)
    return reused, tasks


_worker = None


def initialize(run, settings, stop):
    global _worker
    start_worker()
    models = load_models(run)
    reference = models[REFERENCE]
    _worker = (make_policies(models), reference.config, reference.checkpoint.encoder, settings, stop)


def measure(task):
    policies, config, encoder, settings, stop = _worker
    mode, seed, cell, archive, prior = task

    def poll():
        if stop.is_set():
            raise InterruptedError("Confirmação interrompida")

    started = perf_counter()
    actual, _ = play_episode(policies[cell], config, settings, encoder, seed, mode, poll, archive=archive)
    if prior is not None:
        require_pilot_match(actual, prior)
    if archive is not None:
        actions, source = archive["actions"], "independent_archive_wall_replay"
    else:
        actions = actual["defense"]["actions"]
        source = "pilot_hybrid_movement_replay" if prior is not None else "new_hybrid"
    row = {key: (prior if prior is not None else actual)[key] for key in REPLAY_KEYS}
    waves = [(wave.start, wave.end) for wave in config.waves]
    data = add_exposure(row, actions, waves, settings.horizon_s)
    return {**data, "id": episode_id(mode, seed, cell), "seed": seed, "cell": cell, "mode": mode,
            "provenance": source, "measurement_seconds": perf_counter() - started}


def paired_summary(samples, draws):
    valid = np.isfinite(samples)
    values = samples[valid]
    if not values.size:
        return {"n": 0, "mean_ci95": None}
    estimates = samples[draws]
    counts = np.isfinite(estimates).sum(axis=1)
    usable = counts > 0
    means = np.nansum(estimates[usable], axis=1) / counts[usable]
    return {**descriptive(values), "mean_ci95": interval(means),
            "positive": int((values > 1e-8).sum()), "negative": int((values < -1e-8).sum()),
            "equal": int((np.abs(values) <= 1e-8).sum()),
            "paired_values": [float(value) if np.isfinite(value) else None for value in samples]}


def episode_scalars(row):
    values = {key: row[key] for key in (*CORE, *BLOCK_COUNTS, "movement_decisions")}
    for key in BLOCK_COUNTS:
        values[f"{key}_per_minute"] = 60 * row[key] / row["time_s"] if row["time_s"] else None
        values[f"{key}_per_100_movement"] = 100 * row[key] / row["movement_decisions"] if row["movement_decisions"] else None
    values.update({f"death_before_{key}_s": float(flag) for key, flag in row["early_deaths"].items()})
    for wave in row["waves"]:
        for key in ("reached", "survived", "exposure_s"):
            values[f"wave_{wave['wave']}_{key}"] = float(wave[key])
    return values


def summarize(rows, selections):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    table = {row["id"]: row for row in rows}
    summaries = {}
    for mode, chosen in selections.items():
        cohorts = {"all": INDEPENDENT_SEEDS, "pilot": sorted(chosen),
                   "remaining": sorted(set(INDEPENDENT_SEEDS) - set(chosen))}
        summaries[mode] = {}
        for scope, seeds in cohorts.items():
            per_cell = [[table[episode_id(mode, seed, cell)] for seed in seeds] for cell in CELLS]
            scalar_rows = [[episode_scalars(row) for row in cell] for cell in per_cell]
            fields = tuple(scalar_rows[0][0])
            matrix = np.array([[[row[field] for field in fields] for row in cell] for cell in scalar_rows], dtype=np.float64)
            draws = rng.integers(0, len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
            cohorts_summary = {"seeds": list(seeds), "cells": {}, "paired": {}}
            for cell, block, entries in zip(CELLS, matrix, per_cell, strict=True):
                summary = {field: descriptive(v[np.isfinite(v)]) for field, v in zip(fields, block.T, strict=True)}
                moving = sum(r["movement_decisions"] for r in entries)
                seconds = sum(r["time_s"] for r in entries)
                wall = {key: {"count": (count := sum(r[key] for r in entries)),
                              "per_minute": 60 * count / seconds if seconds else None,
                              "per_100_movement": 100 * count / moving if moving else None} for key in BLOCK_COUNTS}
                cohorts_summary["cells"][cell] = {"metrics": summary, "pooled_walls": wall, "exposure_s": seconds,
                                                   "movement_decisions": moving}
            for key, weights in COEFFICIENTS.items():
                # Zeros ficam fora da soma para preservar diferenças válidas se outra célula não se moveu.
                contrast = sum(block * w for block, w in zip(matrix, weights, strict=True) if w)
                cohorts_summary["paired"][key] = {field: paired_summary(v, draws) for field, v in zip(fields, contrast.T, strict=True)}
            summaries[mode][scope] = cohorts_summary
    return {"bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "paired_episode_seed"},
            "factorial_coefficients": COEFFICIENTS, "modes": summaries}


def run_confirmation(args, thermal):
    history, raw = load_history(args.evaluations, args.run)
    settings = EpisodeSettings.from_dict(raw)
    pilot_file = args.pilot / "results.json"
    episodes_file = args.pilot / "hybrid-episodes.json"
    source = input_hashes(args, STEPS, (pilot_file, episodes_file))
    pilot = read_json(pilot_file)
    if pilot["status"] != "completed" or not pilot["sources_unchanged"] or pilot["settings"] != raw:
        raise ValueError("O piloto não é comparável com as avaliações independentes")
    if any(digest != source.get(name) for name, digest in pilot["source_sha256"].items() if name in source):
        raise ValueError("Os checkpoints ou as avaliações divergem da origem aprovada")
    selected = {mode: [row["seed"] for row in rows] for mode, rows in pilot["seed_plan"].items()}
    if set(selected) != INFERENCE_KEYS.keys() or any(len(set(seeds)) != 8 or not set(seeds) <= set(INDEPENDENT_SEEDS)
                                                    for seeds in selected.values()):
        raise ValueError("Plano de oito seeds por modo incompatível")
    with preserve_training_rng():
        models = load_models(args.run)
    require_partitions(models, INDEPENDENT_SEEDS)
    waves = [(w.start, w.end) for w in models[REFERENCE].config.waves]
    reused, work = prepare_jobs(history, read_json(episodes_file)["episodes"], selected, waves, settings.horizon_s)
    plan = {"source_sha256": source, "settings": raw, "wave_limits_s": waves, "originals": ORIGINALS,
            "selected_seeds": selected, "seeds": INDEPENDENT_SEEDS, "modes": list(INFERENCE_KEYS),
            "episode_ids": sorted(set(work) | {r["id"] for r in reused})}
    collect(args, thermal, plan, plan["episode_ids"],
            lambda missing: closing(run_workers([task for key, task in work.items() if key in missing], measure,
                                                initialize, (args.run, settings), args.jobs, thermal.poll)),
            lambda rows: summarize(rows, selected), reused=reused)


def main():
    parser = parser_for(__doc__)
    args = parser.parse_args()
    with guarded(args, parser) as thermal:
        run_confirmation(args, thermal)


if __name__ == "__main__":
    main()
