"""Calibração Monte Carlo dos quatro críticos PPO em oito estados restaurados."""

from contextlib import closing
from dataclasses import asdict, replace
import hashlib
from math import isfinite, sqrt
import os
from statistics import mean, stdev
from time import perf_counter
from unittest.mock import patch

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from vs_sim.research.checkpoint import load_policy
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.policy_panel import preserve_training_rng

from .diagnose_ppo_behavior import STEPS
from .ppo_behavior_replay import choose_action, clone_episode, make_episode, state_signature
from .ppo_confirmation_common import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, collect, descriptive, guarded, input_hashes,
                                      interval, parser_for, read_json, require_partitions, run_workers, start_worker)
from .ppo_observation_panel import load_history, select_control
from .ppo_update_trace import fingerprint


# Uma discordância e um controle por trajetória. Seleção por onda e contexto antes dos retornos.
STATE_IDS = (22, 118, 221, 177, 335, 382, 418, 509)
DRAWS = 8
PRECISION = 2.0
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
LEGACY_HASH_SEED = "0"


def select_states(cases, panel):
    by_index = {row["index"]: row for row in cases}
    states = [by_index[index] for index in STATE_IDS]
    trajectories = {row["row"]["trajectory"] for row in states}
    for name in trajectories:
        pair = [row for row in states if row["row"]["trajectory"] == name]
        if sorted(len(set(row["actions"])) for row in pair) != [1, 2]:
            raise ValueError("Cada trajetória deve conter uma discordância e um controle")
    if len(trajectories) != 4 or any(row["row"] != panel["rows"][row["index"]] for row in states):
        raise ValueError("A seleção diverge do painel aprovado")
    return states


def restore_states(config, settings, encoder, panel, selection, witnesses, poll):
    """Usa os prefixos já validados e confere novamente o estado antes da ação."""
    result = {}
    for trajectory in panel["trajectories"]:
        wanted = {case["row"]["decision"]: case for case in selection if case["row"]["trajectory"] == trajectory["id"]}
        if not wanted:
            continue
        seed = int(trajectory["id"].rsplit("/", 1)[1])
        episode = make_episode(config, settings, encoder, seed)
        for decision in range(max(wanted) + 1):
            poll()
            if episode.termination is not None:
                raise ValueError("A trajetória original terminou antes do estado planejado")
            if (case := wanted.pop(decision, None)) is not None:
                row = case["row"]
                proof = witnesses[str(case["index"])]["before"]
                current = state_signature(episode, None)
                mismatch = [key for key in current if key != "action_rng" and current[key] != proof[key]]
                if episode.sim.t != row["time_s"]:
                    mismatch.append("time_s")
                if fingerprint(encoder.encode(episode.observe()))["sha256"] != row["observation_sha256"]:
                    mismatch.append("observation_sha256")
                if mismatch:
                    raise ValueError(f"O replay físico divergiu na restauração do estado {case['index']} em {mismatch}")
                result[case["index"]] = clone_episode(episode)
            if wanted:
                episode.step(trajectory["actions"][decision])
    if result.keys() != {case["index"] for case in selection}:
        raise ValueError("Estados faltantes após restauração dos prefixos")
    return result


def draw_seed(case, replica):
    row = case["row"]
    key = f"ppo-critic-v4/{row['trajectory']}/{row['decision']}/{replica}"
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest()[:8], "big")


@torch.inference_mode()
def critic_value(policy, observation):
    tensor, _ = policy.obs_to_tensor(observation)
    value = float(policy.predict_values(tensor).item())
    if not isfinite(value):
        raise FloatingPointError("Valor do crítico não finito")
    return value


def discounted_target(prefix, gamma_power, terminated, truncated, terminal_value):
    if terminated == truncated or (terminal_value is not None) != truncated:
        raise ValueError("O bootstrap exige uma observação final de truncamento sem terminação verdadeira")
    adjustment = gamma_power * terminal_value if truncated else 0.0
    return prefix + adjustment, adjustment


def continuation(source, loaded, seed, poll, expected_observation_sha256):
    episode = clone_episode(source)
    model, experiment = loaded.model, loaded.experiment
    policy, encoder = model.policy, loaded.checkpoint.encoder
    training = experiment.environment
    episode.settings = replace(source.settings, reward=training.reward)
    if episode.settings != training or model.gamma != experiment.ppo.gamma:
        raise ValueError("Configuração de treinamento incompatível com o estado restaurado")
    if training.reward.hp_potential_v1_gamma not in (None, model.gamma):
        raise ValueError("Descontos do PPO e do potencial de HP divergem")
    # A coleta condicional começa no estado restaurado, com novos acumuladores de recompensa.
    episode.reward_components = dict.fromkeys(("survival", "xp", "death"), 0.0)
    if training.reward.hp_potential_v1_gamma is not None:
        episode.reward_components["hp_potential"] = 0.0
    components = episode.reward_components.copy()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    vector = encoder.encode(episode.observe())
    if fingerprint(vector)["sha256"] != expected_observation_sha256:
        raise ValueError("Trocar a recompensa alterou o vetor entregue à política")
    predicted = critic_value(policy, vector)
    discount = 1.0
    while episode.termination is None:
        poll()
        action = choose_action(policy, vector, rng)
        _, terminated, truncated, info = episode.step(action)
        for key, value in info["reward_components"].items():
            components[key] += discount * value
        discount *= model.gamma
        if not terminated or truncated:
            vector = encoder.encode(episode.observe())
    observed = sum(components.values())
    terminal_value = critic_value(policy, vector) if truncated else None
    target, adjustment = discounted_target(observed, discount, terminated, truncated, terminal_value)
    return {"predicted_value": predicted, "discounted_observed": observed, "discounted_target": target,
            "discounted_reward_components": components, "bootstrap_adjustment": adjustment,
            "gamma_power": discount, "terminal_value": terminal_value, "terminated": terminated, "truncated": truncated,
            "termination": episode.termination, "decisions": episode.decisions - source.decisions,
            "elapsed_s": episode.sim.t - source.sim.t,
            "terminal_observation_sha256": fingerprint(vector)["sha256"] if truncated else None}


def mc(values):
    n = len(values)
    if not n:
        return {"n": 0, "mean": None, "se": None, "ci95": None, "ci95_half_width": None}
    center = mean(values)
    se = stdev(values) / sqrt(n) if n > 1 else None
    width = T975[n] * se if se is not None else None
    return {**descriptive(values), "se": se, "ci95": [center - width, center + width] if width is not None else None,
            "ci95_half_width": width}


def summarize_state(rows):
    predicted = rows[0]["predicted_value"]
    if any(row["predicted_value"] != predicted for row in rows):
        raise ValueError("O mesmo crítico mudou de valor no mesmo estado entre continuações")
    exact = [r for r in rows if r["terminated"]]
    cutoff = [r for r in rows if r["truncated"]]
    values = [r["discounted_target"] for r in rows]
    return {"predicted": predicted, "target_sb3": mc(values), "error_predicted_minus_empirical": mc([predicted - r for r in values]),
            "true_terminal": mc([r["discounted_observed"] for r in exact]),
            "truncated": {"observed_prefix": mc([r["discounted_observed"] for r in cutoff]),
                          "with_bootstrap": mc([r["discounted_target"] for r in cutoff]),
                          "bootstrap_adjustment": mc([r["bootstrap_adjustment"] for r in cutoff])}}


def error_metrics(error):
    return {"bias": error.mean(axis=-1), "mae": np.abs(error).mean(axis=-1),
            "rmse": np.sqrt(np.square(error).mean(axis=-1))}


def summarize(rows, states, steps, pairs):
    ids = [case["index"] for case in states]
    lookup = {(row["checkpoint"], row["state"], row["replica"]): row for row in rows}
    panels = {step: [[lookup[step, state, replica] for replica in range(DRAWS)] for state in ids] for step in steps}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Os mesmos índices são reamostrados em todos os críticos e nos deltas pareados.
    draws = rng.integers(0, DRAWS, size=(BOOTSTRAP_DRAWS, len(ids), DRAWS))
    trajectories = sorted({case["row"]["trajectory"] for case in states})
    clusters = np.asarray([[i for i, case in enumerate(states) if case["row"]["trajectory"] == name] for name in trajectories])
    clustered = clusters[rng.integers(0, len(clusters), size=(BOOTSTRAP_DRAWS, len(clusters)))].reshape(BOOTSTRAP_DRAWS, len(ids))
    model_results, predictions, returns, boot = {}, {}, {}, {}
    for step, panel in panels.items():
        state_reports = [summarize_state(row) for row in panel]
        predicted = np.array([item["predicted"] for item in state_reports])
        target = np.array([[row["discounted_target"] for row in state] for state in panel])
        error = predicted - target.mean(axis=1)
        samples = np.take_along_axis(target[np.newaxis, ...], draws, axis=2).mean(axis=2)
        e_samples = predicted - samples
        predictions[step], returns[step], boot[step] = predicted, target, samples
        points = error_metrics(error)
        c_mc = error_metrics(e_samples)
        c_cluster = error_metrics(np.take_along_axis(e_samples, clustered, axis=1))
        categories = {f"wave_{wave}": [i for i, case in enumerate(states) if case["row"]["wave"] == wave]
                      for wave in sorted({case["row"]["wave"] for case in states})}
        categories.update({"value_lt_20": np.where(predicted < 20)[0], "value_20_to_40": np.where((predicted >= 20) & (predicted < 40))[0],
                           "value_ge_40": np.where(predicted >= 40)[0]})
        all_rows = [row for state in panel for row in state]
        exact = [row for row in all_rows if row["terminated"]]
        cutoff = [row for row in all_rows if row["truncated"]]
        model_results[str(step)] = {"states": dict(zip(map(str, ids), state_reports, strict=True)),
                                    "aggregate": {key: {"estimate": float(value), "mc_fixed_panel_ci95": interval(c_mc[key]),
                                                        "clustered_trajectory_ci95": interval(c_cluster[key])}
                                                  for key, value in points.items()},
                                    "by_stratum": {key: {"n_states": len(indices), **{
                                        k: float(v) for k, v in error_metrics(error[indices]).items()}}
                                                  for key, indices in categories.items() if len(indices)},
                                    "true_terminal": descriptive([r["discounted_observed"] for r in exact]),
                                    "truncated_prefix": descriptive([r["discounted_observed"] for r in cutoff]),
                                    "truncated_with_bootstrap": descriptive([r["discounted_target"] for r in cutoff])}
    contrasts = {}
    for name, (old, new) in pairs.items():
        dv = predictions[new] - predictions[old]
        realized = returns[new] - returns[old]
        residual = dv[:, np.newaxis] - realized
        by_state = {}
        for i, index in enumerate(ids):
            left, right = panels[old][i], panels[new][i]
            matched = list(zip(left, right, strict=True))
            if any(a["action_seed"] != b["action_seed"] for a, b in matched):
                raise ValueError("As continuações do contraste perderam o pareamento das amostras")
            by_state[str(index)] = {"delta_predicted": float(dv[i]), "delta_empirical": mc(realized[i].tolist()),
                                    "delta_calibration_error": mc(residual[i].tolist()),
                                    "delta_empirical_both_true_terminal": mc([b["discounted_target"] - a["discounted_target"]
                                                                             for a, b in matched if a["terminated"] and b["terminated"]])}
        dboot = boot[new] - boot[old]
        contrasts[name] = {"checkpoints": (old, new), "by_state": by_state, "delta_predicted_mean": float(dv.mean()),
                           "delta_empirical_mean": float(realized.mean()), "delta_calibration_error_mean": float(residual.mean()),
                           "delta_empirical_mc_ci95": interval(dboot.mean(axis=1)),
                           "delta_empirical_clustered_ci95": interval(np.take_along_axis(dboot, clustered, axis=1).mean(axis=1)),
                           "delta_calibration_error_mc_ci95": interval((dv - dboot).mean(axis=1)),
                           "delta_calibration_error_clustered_ci95": interval(
                               np.take_along_axis(dv - dboot, clustered, axis=1).mean(axis=1))}
    widths = [entry["target_sb3"]["ci95_half_width"] for m in model_results.values() for entry in m["states"].values()]
    late = contrasts["regression"]["by_state"]
    paired_widths = [item["delta_empirical"]["ci95_half_width"] for item in late.values()]
    expected_scale = 2.131 / T975[DRAWS] / sqrt(2)
    return {"critics": model_results, "paired_contrasts": contrasts,
            "precision": {"t_ci95_target_half_width": PRECISION, "actual_per_state_critic": descriptive(widths),
                          "actual_regression_delta_per_state": descriptive(paired_widths),
                          "criteria_met_now": sum(w <= PRECISION for w in paired_widths),
                          "criteria_expected_at_16_same_variance": sum(w * expected_scale <= PRECISION for w in paired_widths),
                          "expected_16_to_8_half_width_ratio": expected_scale, "executed_draws_per_state": DRAWS},
            "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "trajectory_clusters": len(clusters),
                          "distinct_scenario_seeds": len({case["row"]["seed"] for case in states})}}


_worker = None


def initialize(run, steps, settings, trajectories, selection, witnesses, stop):
    global _worker
    start_worker()
    models = {step: load_policy(run / "checkpoints" / f"step-{step}") for step in steps}
    for loaded in models.values():
        loaded.model.policy.set_training_mode(False)
    reference = models[steps[0]]

    def poll():
        if stop.is_set():
            raise InterruptedError("Restauração do crítico interrompida")

    # Reproduza os prefixos uma vez por worker para validar o grafo original.
    snapshots = restore_states(reference.config, settings, reference.checkpoint.encoder, {"trajectories": trajectories},
                               selection, witnesses, poll)
    _worker = (models, snapshots, stop)


def measure(task):
    models, snapshots, stop = _worker
    step, case, replica, key = task
    state = case["index"]
    seed = draw_seed(case, replica)

    def poll():
        if stop.is_set():
            raise InterruptedError("Calibração interrompida")

    start = perf_counter()
    source = snapshots[state]
    signature = state_signature(source, None)
    result = continuation(source, models[step], seed, poll, case["row"]["observation_sha256"])
    if state_signature(source, None) != signature:
        raise ValueError("A continuação do crítico alterou o estado-fonte")
    return {**result, "id": key, "checkpoint": step, "state": state, "replica": replica, "action_seed": str(seed),
            "wall_seconds": perf_counter() - start}


def run_calibration(args, thermal):
    history, raw = load_history(args.evaluations, args.run)
    controls, _ = select_control(history)
    pairs = {"regression": STEPS, "stable_control": controls[-2:]}
    steps = (*STEPS, *controls[-2:])
    panel_file = args.panel / "panel.json"
    branches_file = args.pilot / "branch-plan.json"
    restore_file = args.pilot / "restoration.json"
    result_file = args.pilot / "results.json"
    source = input_hashes(args, steps, (panel_file, branches_file, restore_file, result_file))
    pilot = read_json(result_file)
    if (pilot["status"] != "completed" or not pilot["sources_unchanged"] or pilot["settings"] != raw
            or any(digest != source.get(name) for name, digest in pilot["source_sha256"].items() if name in source)):
        raise ValueError("O piloto ou os checkpoints de origem divergem do protocolo aprovado")
    panel = read_json(panel_file)
    selection = select_states(read_json(branches_file)["cases"], panel)
    settings = EpisodeSettings.from_dict(raw)
    witnesses = read_json(restore_file)["verified"]
    with preserve_training_rng():
        models = {step: load_policy(args.run / "checkpoints" / f"step-{step}") for step in steps}
    require_partitions(models, INDEPENDENT_SEEDS)
    ref = models[STEPS[0]]
    for loaded in models.values():
        if (loaded.checkpoint.manifest["scenario_sha256"] != panel["scenario_sha256"]
                or loaded.checkpoint.manifest["encoder"] != ref.checkpoint.manifest["encoder"]
                or loaded.experiment.environment != ref.experiment.environment
                or loaded.model.gamma != ref.model.gamma
                or replace(settings, reward=loaded.experiment.environment.reward) != loaded.experiment.environment):
            raise ValueError("Os quatro críticos exigem a mesma física, encoder e objetivo de treinamento")
    selected_witnesses = {str(case["index"]): {"before": witnesses[str(case["index"])]["before"]} for case in selection}
    print("Cada worker restaurará os oito estados a partir dos prefixos arquivados", flush=True)
    tasks = {}
    for replica in range(DRAWS):
        for case in selection:
            for step in steps:
                key = f"{step}/{case['index']:03d}/{replica}"
                tasks[key] = (step, case, replica, key)
    plan = {"source_sha256": source, "states": selection, "pairs": pairs, "physics": "nominal",
            "restoration_witnesses": selected_witnesses,
            "worker_python_hash_seed": LEGACY_HASH_SEED,
            "training_environment": asdict(ref.experiment.environment), "gamma": ref.model.gamma,
            "draws_per_state_and_policy": DRAWS, "episode_ids": sorted(tasks),
            "mc_ci95_precision_target": PRECISION}
    # A testemunha legada usa pickle. Este seed reproduz a ordem do frozenset relocation_kinds no arquivo.
    with patch.dict(os.environ, {"PYTHONHASHSEED": LEGACY_HASH_SEED}):
        collect(args, thermal, plan, plan["episode_ids"],
                lambda missing: closing(run_workers([task for key, task in tasks.items() if key in missing], measure,
                                                    initialize, (args.run, steps, settings, panel["trajectories"], selection,
                                                                 selected_witnesses), args.jobs, thermal.poll)),
                lambda rows: summarize(rows, selection, steps, pairs))


def main():
    parser = parser_for(__doc__)
    args = parser.parse_args()
    with guarded(args, parser) as thermal:
        run_calibration(args, thermal)


if __name__ == "__main__":
    main()
