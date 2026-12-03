"""Avalia híbridos PPO e decisões contrafactuais no painel V4 já validado."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from dataclasses import asdict
from itertools import product
import json
import multiprocessing
from pathlib import Path
import signal
from statistics import mean, median
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads, numeric_thread_limits

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from vs_sim.research.checkpoint import _file_digest, load_policy, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.policy_panel import policy_outputs, preserve_training_rng
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.validation import DT

from .diagnose_ppo_policy_comparison import EVALUATIONS, RUN
from .diagnose_ppo_update_equivalence import model_state
from .ppo_behavior_replay import (WINDOWS_S, play_episode, rng_copy, rollout_window, state_signature, verify_restore)
from .ppo_observation_panel import REFERENCE, REGRESSION, load_history, select_control
from .ppo_update_trace import fingerprint


PANEL = Path("reports/ppo-policy-diagnostics/frozen-policy-comparison-20261203")
STEPS = (REFERENCE, REGRESSION)
ORIGINALS = {"AA": REFERENCE, "BB": REGRESSION}
CELLS = ("AA", "AB", "BA", "BB")
WALL_METRICS = ("partial_wall_steps", "full_wall_steps", "blocked_decisions", "blocked_decision_fraction")
EPISODE_METRICS = ("return", "time_s", "xp_collected", "kills", "hp_remaining", "hp_lost", *WALL_METRICS)
WINDOW_METRICS = ("return", "elapsed_s", "xp_collected", "kills", "hp", "hp_lost", *WALL_METRICS)
EPS = 1e-8


def seed_plan(history, trajectories):
    """Fixe os contrastes pelas avaliações originais antes de executar os híbridos."""
    plan = {}
    for mode in INFERENCE_KEYS:
        old, new = (history[step]["policies"][mode] for step in STEPS)
        delta = {seed: new[seed]["time_s"] - old[seed]["time_s"] for seed in old}
        replay_seeds = {int(t["id"].split("/")[2]) for t in trajectories if t["id"].split("/")[1] == mode}
        if len(replay_seeds) != 1 or any(delta.get(seed, 0.0) >= 0 for seed in replay_seeds):
            raise ValueError("É esperada uma seed de regressão pareada nos replays de cada modo")
        strong = sorted((seed for seed in delta if seed not in replay_seeds), key=lambda s: (delta[s], s))[:2]
        drops = sorted((*replay_seeds, *strong), key=lambda s: (delta[s], s))
        gains = sorted((seed for seed in delta if seed not in drops), key=lambda s: (-delta[s], s))[:2]
        steady = sorted((seed for seed in delta if seed not in (*drops, *gains)), key=lambda s: (abs(delta[s]), s))[:3]
        if not (len(set(drops + gains + steady)) == 8 and delta[drops[-1]] < 0 < delta[gains[-1]]):
            raise ValueError("A avaliação não tem cobertura para o piloto de oito seeds por modo")
        plan[mode] = [{"seed": seed, "group": group, "archived_survival_delta_s": delta[seed]}
                      for group, seeds in (("regression", drops), ("stable", steady), ("improvement", gains))
                      for seed in seeds]
    return plan


def select_cases(rows, actions):
    selected, waves = [], Counter()
    for trajectory in dict.fromkeys(row["trajectory"] for row in rows):
        candidates = [index for index, row in enumerate(rows) if row["trajectory"] == trajectory]
        used = []
        targets = ("obstacle", "surrounded", "xp_collected", "combat", "near_xp", "representative",
                   "control_representative", "control_critical")
        for target in targets:
            control = target.startswith("control_")
            pool = [i for i in candidates if i not in used and bool(actions[i, 0] == actions[i, 1]) == control]
            if not pool:
                raise ValueError(f"Painel sem cobertura para {target} em {trajectory}")

            def rank(index):
                row = rows[index]
                tags = row["situations"]
                fits = (bool(set(tags) & {"wall_block", "near_obstacle"}) if target == "obstacle"
                        else bool(tags) if target == "control_critical"
                        else row["sample"] == "representative" if target.endswith("representative")
                        else target in tags)
                separated = all(abs(rows[prev]["time_s"] - row["time_s"]) >= 10.0 - EPS for prev in used)
                return (not separated, not fits, sum(rows[prev]["wave"] == row["wave"] for prev in used),
                        waves[row["wave"]], index)

            index = min(pool, key=rank)
            used.append(index)
            waves[rows[index]["wave"]] += 1
            selected.append({"index": index, "target": target, "row": rows[index], "actions": actions[index].tolist()})
    if len(selected) > 32:
        raise ValueError("A seleção excede o piloto de 32 estados")
    return selected


def read_panel(directory, models, hashes, poll):
    panel = json.loads((directory / "panel.json").read_bytes())
    origin = json.loads((directory / "results.json").read_bytes())
    if origin["status"] != "completed" or not origin["checkpoints_unchanged"]:
        raise ValueError("O diagnóstico que originou o painel não está validado")
    if panel["npz_sha256"] != hashes[str(directory / "panel.npz")]:
        raise ValueError("O NPZ diverge do painel arquivado")
    with np.load(directory / "panel.npz", allow_pickle=False) as data:
        vectors = data["vectors"]
    prediction = json.loads((directory / "predictions.json").read_bytes())
    rows = panel["rows"]
    if (len(rows) != len(vectors) or fingerprint(vectors) != panel["tensor"]
            or prediction["observation_sha256"] != panel["tensor"]["sha256"]
            or any(fingerprint(v)["sha256"] != r["observation_sha256"] for v, r in zip(vectors, rows, strict=True))):
        raise ValueError("Vetores, hashes ou previsões incompatíveis com o painel")
    columns = []
    for step in STEPS:
        loaded = models[step]
        encoder, manifest = loaded.checkpoint.encoder, loaded.checkpoint.manifest
        if encoder.version != 4 or manifest["scenario_sha256"] != panel["scenario_sha256"]:
            raise ValueError("Cenário ou contrato do checkpoint diverge do painel V4")
        archived = np.asarray(prediction["policies"][str(step)]["raw_logits"], dtype=np.float32)
        current = policy_outputs(loaded.model.policy, vectors, poll)["raw_logits"]
        np.testing.assert_array_equal(current, archived)
        columns.append(current.argmax(axis=1))
    return panel, select_cases(rows, np.column_stack(columns))


def actor_hybrid(extractor_source, decision_source):
    if extractor_source.share_features_extractor or decision_source.share_features_extractor:
        raise ValueError("A troca isolada exige extratores separados de ator e crítico")
    hybrid = deepcopy(extractor_source)
    hybrid.mlp_extractor.policy_net.load_state_dict(decision_source.mlp_extractor.policy_net.state_dict(), strict=True)
    hybrid.action_net.load_state_dict(decision_source.action_net.state_dict(), strict=True)
    return hybrid


def make_policies(models):
    old, new = (models[step].model.policy for step in STEPS)
    policies = {"AA": old, "AB": actor_hybrid(old, new), "BA": actor_hybrid(new, old), "BB": new}
    for policy in policies.values():
        policy.set_training_mode(False)
    return policies


def result_row(metrics, *, seconds, archived, **identity):
    keys = (*EPISODE_METRICS, "seed", "termination", "reward_components", "decisions", "ticks", "level")
    return {**identity, **{key: metrics[key] for key in keys},
            "outcome": "archive_verified_by_replay" if archived else "in_memory_hybrid",
            "wall_measurement_seconds": seconds}


def capture_sources(panel, cases, models, policies, history, settings, poll):
    captured, reused = [], []
    for trajectory in panel["trajectories"]:
        name = trajectory["id"]
        raw_step, mode, raw_seed = name.split("/")
        step, seed = int(raw_step), int(raw_seed)
        cell = "AA" if step == REFERENCE else "BB"
        loaded = models[step]
        start = perf_counter()
        metrics, states = play_episode(policies[cell], loaded.config, settings, loaded.checkpoint.encoder, seed, mode, poll,
                                       archive=history[step]["policies"][mode][seed], tape=trajectory["actions"],
                                       panel_rows=[r for r in panel["rows"] if r["trajectory"] == name],
                                       selected=[r for r in cases if r["row"]["trajectory"] == name])
        if metrics["blocked_decisions"] != trajectory["observed_decisions_by_situation"].get("wall_block", 0):
            raise ValueError(f"Contagem de bloqueios divergente do painel no replay {name}")
        reused.append(result_row(metrics, seconds=perf_counter() - start, archived=True, mode=mode, cell=cell,
                                 replayed_panel=True))
        captured.extend(states)
        print(f"Replay V4 {name} | {len(states)} estados | {metrics['decisions']} decisões verificadas", flush=True)
    if len(captured) != len(cases):
        raise ValueError("O número de estados restaurados diverge da seleção")
    return captured, reused


def run_branches(captured, policies, encoder, poll):
    results = []
    for case in captured:
        outcomes = {}
        for context, policy in (("AA", policies["AA"]), ("BB", policies["BB"])):
            outcomes[context] = {direction: rollout_window(case, action, policy, encoder, poll)
                                 for direction, action in zip(("old", "new"), case.selection["actions"], strict=True)}
            if len(set(case.selection["actions"])) == 1 and outcomes[context]["old"] != outcomes[context]["new"]:
                raise ValueError("Ramos de controle divergiram com a mesma ação e política")
        if state_signature(case.episode, rng_copy(case.before_rng)) != case.before:
            raise ValueError("Um ramo contrafactual alterou o estado-fonte")
        results.append({**case.selection, "outcomes": outcomes})
    return results


def differences(values):
    return {"n": len(values), "mean": mean(values) if values else None, "median": median(values) if values else None,
            "negative": sum(x < -EPS for x in values), "positive": sum(x > EPS for x in values),
            "equal": sum(abs(x) <= EPS for x in values)}


def summarize_branches(rows):
    report = {}
    disagreed = [row for row in rows if row["actions"][0] != row["actions"][1]]
    for mark, context in product(map(str, WINDOWS_S), ("AA", "BB")):
        def pair(row, ctx=context):
            return tuple(row["outcomes"][ctx][action][mark] for action in ("old", "new"))

        groups = {"all": disagreed, **{mode: [r for r in disagreed if r["row"]["mode"] == mode] for mode in INFERENCE_KEYS}}
        summaries = {}
        for name, group in groups.items():
            pairs = [pair(row) for row in group]
            valid = [(old, new) for old, new in pairs if all(r["survived_to_deadline"] is not None for r in (old, new))]
            deltas = {field: differences([new[field] - old[field] for old, new in valid]) for field in WINDOW_METRICS}
            summaries[name] = {"n": len(pairs), "censored": len(pairs) - len(valid), "deltas_new_minus_old": deltas,
                               "extra_deaths_new": sum(old["survived_to_deadline"] and not new["survived_to_deadline"]
                                                       for old, new in valid),
                               "extra_deaths_old": sum(new["survived_to_deadline"] and not old["survived_to_deadline"]
                                                       for old, new in valid),
                               "more_damage_without_xp_or_kills_gain_new": sum(
                                   new["hp_lost"] > old["hp_lost"] + EPS and new["xp_collected"] <= old["xp_collected"]
                                   and new["kills"] <= old["kills"] for old, new in valid),
                               "more_damage_without_xp_or_kills_gain_old": sum(
                                   old["hp_lost"] > new["hp_lost"] + EPS and old["xp_collected"] <= new["xp_collected"]
                                   and old["kills"] <= new["kills"] for old, new in valid)}
        report[f"{context}/{mark}"] = summaries
    return report


_worker = None


def set_worker(run, settings, stop):
    global _worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    set_torch_runtime()
    models = load_models(run)
    loaded = models[REFERENCE]
    _worker = (make_policies(models), loaded.config, settings, loaded.checkpoint.encoder, stop)


def evaluate_task(task, worker=None, poll_parent=lambda: None):
    policies, config, settings, encoder, stop = worker if worker is not None else _worker

    def poll():
        poll_parent()
        if stop is not None and stop.is_set():
            raise InterruptedError("Diagnóstico interrompido")

    mode, seed, cell, archive = task
    started = perf_counter()
    metrics, _ = play_episode(policies[cell], config, settings, encoder, seed, mode, poll, archive=archive)
    return result_row(metrics, seconds=perf_counter() - started, archived=archive is not None, mode=mode, cell=cell,
                      replayed_panel=False)


def evaluate_hybrids(run, history, plan, settings, policies, loaded, existing, jobs, poll, record):
    indexed = {(row["mode"], row["seed"], row["cell"]) for row in existing}
    tasks = []
    for mode, rows in plan.items():
        for row in rows:
            seed = row["seed"]
            for cell in CELLS:
                if (mode, seed, cell) not in indexed:
                    archive = history[ORIGINALS[cell]]["policies"][mode][seed] if cell in ORIGINALS else None
                    tasks.append((mode, seed, cell, archive))
    if jobs == 1:
        worker = (policies, loaded.config, settings, loaded.checkpoint.encoder, None)
        for task in tasks:
            record(evaluate_task(task, worker=worker, poll_parent=poll))
        return
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    with numeric_thread_limits(), ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=set_worker,
                                                     initargs=(run, settings, stop)) as executor:
        pending = {executor.submit(evaluate_task, task) for task in tasks}
        try:
            while pending:
                poll()
                done, pending = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
                for job in done:
                    record(job.result())
        except BaseException:
            stop.set()
            for job in pending:
                job.cancel()
            raise


def summarize_hybrids(episodes, plan):
    report = {}
    metrics = {(r["mode"], r["seed"], r["cell"]): r for r in episodes}
    comparisons = (("AA", "AB"), ("AA", "BA"), ("AA", "BB"), ("AB", "BB"), ("BA", "BB"))
    for mode, rows in plan.items():
        paired = []
        for row in rows:
            cells = {cell: metrics[mode, row["seed"], cell] for cell in CELLS}
            deltas = {f"{before}_to_{after}": {field: cells[after][field] - cells[before][field] for field in EPISODE_METRICS}
                      for before, after in comparisons}
            interaction = {field: cells["BB"][field] - cells["BA"][field] - cells["AB"][field] + cells["AA"][field]
                           for field in EPISODE_METRICS}
            paired.append({**row, "deltas": deltas, "interaction": interaction})
        report[mode] = {"paired": paired, "means_by_cell": {
            cell: {key: mean(metrics[mode, row["seed"], cell][key] for row in rows) for key in EPISODE_METRICS} for cell in CELLS},
            "contrasts": {key: {field: differences([p["deltas"][key][field] for p in paired]) for field in EPISODE_METRICS}
                          for key in paired[0]["deltas"]},
            "interaction": {key: differences([p["interaction"][key] for p in paired]) for key in EPISODE_METRICS}}
    return report


def critic_protocol(models, control, decisions_per_second, cases, jobs):
    configs = {}
    for step, loaded in models.items():
        settings, ppo = loaded.experiment.environment, loaded.experiment.ppo
        if (loaded.model.gamma != ppo.gamma or (settings.reward.hp_potential_v1_gamma is not None
                                               and settings.reward.hp_potential_v1_gamma != ppo.gamma)):
            raise ValueError(f"Gamma do objetivo do crítico diverge no checkpoint {step}")
        randomization = loaded.experiment.domain_randomization
        configs[str(step)] = {"gamma": ppo.gamma, "gae_lambda": ppo.gae_lambda,
                              "reward": asdict(settings.reward), "horizon_s": settings.horizon_s,
                              "domain_randomization": asdict(randomization) if randomization is not None else None}
    horizon = models[REFERENCE].experiment.environment.horizon_s
    decision_s = models[REFERENCE].experiment.environment.action_ticks * DT
    draws, states, n_critics = 16, 8, 4
    return {"status": "protocol_only", "training_contract": configs, "control_pair": list(control[-2:]),
            "states": states, "draws_per_state_per_policy": draws, "trajectories": draws * states * n_critics,
            "observed_starts_s": [min(r["row"]["time_s"] for r in cases), max(r["row"]["time_s"] for r in cases)],
            "terminal_target": "sum(gamma**k * r_train[k] for k in range(N))",
            "truncation_target": "terminal_target + gamma**N * V_same_checkpoint(s_final), report separately",
            "estimate": {"observed_parallel_decisions_per_s": decisions_per_second, "observed_workers": jobs,
                         "wall_seconds_at_mean_remaining_120_or_240_s": [draws * states * n_critics * s / decision_s /
                                                                         decisions_per_second for s in (120, 240)],
                         "wall_seconds_at_mean_remaining_full_horizon": draws * states * n_critics * horizon /
                                                                         decision_s / decisions_per_second}}


def load_models(run):
    return {step: load_policy(run / "checkpoints" / f"step-{step}") for step in STEPS}


def set_torch_runtime():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def run_diagnostic(args, thermal):
    started = perf_counter()
    history, raw_settings = load_history(args.evaluations, args.run)
    settings = EpisodeSettings.from_dict(raw_settings)
    control, _ = select_control(history)
    inputs = [args.panel / name for name in ("panel.json", "predictions.json", "panel.npz", "results.json")]
    inputs += [args.run / "checkpoints" / f"step-{step}" / name for step in STEPS for name in ("manifest.json", "model.zip")]
    hashes = {str(path): _file_digest(path) for path in inputs}
    hashes.update({row["path"]: row["sha256"] for row in history.values()})
    args.output.mkdir(parents=True, exist_ok=False)
    results_file = args.output / "results.json"
    report = {"format_version": 1, "status": "running", "stage": "preflight", "versions": runtime_versions(),
              "settings": raw_settings, "physics": "nominal", "checkpoint_cells": ORIGINALS,
              "source_sha256": hashes, "workers": args.jobs, "seconds_by_stage": {}}
    atomic_json(results_file, report)
    try:
        with preserve_training_rng():
            models = load_models(args.run)
            signatures = {step: model_state(loaded.model) for step, loaded in models.items()}
            policies = make_policies(models)
            loaded = models[REFERENCE]
            encoder = loaded.checkpoint.encoder
            panel, cases = read_panel(args.panel, models, hashes, thermal.poll)
            plan = seed_plan(history, panel["trajectories"])
            for model in models.values():
                seeds = model.experiment.seeds
                excluded = set(range(seeds.train_start, seeds.train_start + seeds.train_count)) | set(seeds.development + seeds.evaluation)
                if any(row["seed"] in excluded for rows in plan.values() for row in rows):
                    raise ValueError("O piloto conflita com partições de treino, desenvolvimento ou avaliação final")
            report.update(stage="restoration", seed_plan=plan, selected_states=len(cases))
            atomic_json(results_file, report)
            atomic_json(args.output / "branch-plan.json", {"cases": cases, "windows_s": WINDOWS_S})
            start = perf_counter()
            captured, reused = capture_sources(panel, cases, models, policies, history, settings, thermal.poll)
            verified = {}
            for case in captured:
                cell = "AA" if case.selection["row"]["checkpoint"] == REFERENCE else "BB"
                verified[case.selection["index"]] = {"before": case.before,
                                                      **verify_restore(case, policies[cell], encoder, thermal.poll)}
            atomic_json(args.output / "restoration.json", {"verified": verified, "n": len(verified)})
            report["seconds_by_stage"]["restoration"] = perf_counter() - start
            report.update(stage="counterfactual", restoration_count=len(verified))
            atomic_json(results_file, report)
            start = perf_counter()
            branches = run_branches(captured, policies, encoder, thermal.poll)
            atomic_json(args.output / "counterfactuals.json", {"cases": branches, "summary": summarize_branches(branches)})
            del captured
            report["seconds_by_stage"]["counterfactual"] = perf_counter() - start
            episodes = reused.copy()
            report.update(stage="hybrids", counterfactual_count=len(branches))
            atomic_json(results_file, report)
            episode_file = args.output / "hybrid-episodes.json"
            atomic_json(episode_file, {"episodes": episodes})

            def record(row):
                episodes.append(row)
                if len(episodes) % 8 == 0:
                    print(f"Híbridos | {len(episodes)}/64 episódios medidos", flush=True)
                    atomic_json(episode_file, {"episodes": episodes})

            start = perf_counter()
            try:
                evaluate_hybrids(args.run, history, plan, settings, policies, loaded, reused, args.jobs, thermal.poll, record)
            finally:
                episodes.sort(key=lambda row: (row["mode"], row["seed"], row["cell"]))
                atomic_json(episode_file, {"episodes": episodes})
            elapsed = perf_counter() - start
            report["seconds_by_stage"]["hybrids"] = elapsed
            throughput = sum(r["decisions"] for r in episodes if not r["replayed_panel"]) / elapsed
            atomic_json(args.output / "critic-protocol.json", critic_protocol(models, control, throughput, cases, args.jobs))
            if signatures != {step: model_state(loaded.model) for step, loaded in models.items()}:
                raise RuntimeError("Os pesos ou estados do Adam de origem mudaram")
            report.update(status="completed", stage="complete", hybrid_episode_count=len(episodes),
                          hybrid_summary=summarize_hybrids(episodes, plan), models_unchanged=True)
    except (ThermalStop, KeyboardInterrupt) as exc:
        report.update(status="interrupted", error=type(exc).__name__, reason=str(exc))
        raise
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__, reason=str(exc))
        raise
    finally:
        unchanged = all(Path(file).is_file() and _file_digest(Path(file)) == digest for file, digest in hashes.items())
        report.update(seconds=perf_counter() - started, thermal=thermal.summary(), sources_unchanged=unchanged)
        atomic_json(results_file, report)
    if not unchanged:
        raise RuntimeError("Um artefato de origem divergiu durante o diagnóstico")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--evaluations", type=Path, default=EVALUATIONS)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("../../.."))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.no_thermal_monitor or any(args.output.resolve().is_relative_to(path.resolve())
                                      for path in (args.run, args.evaluations, args.panel)):
        parser.error("Use proteção térmica estrita e um novo destino fora dos diretórios de origem")
    args.require_thermal = True
    args.hwinfo_csv = args.hwinfo_csv or args.project / DEFAULT_HWINFO_CSV
    set_torch_runtime()
    thermal = thermal_from_args(args)
    with writer_lock(args.project / "runs/rl-fresh-training"), writer_lock(args.run):
        thermal.poll()
        run_diagnostic(args, thermal)


if __name__ == "__main__":
    main()
