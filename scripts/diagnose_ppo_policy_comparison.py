"""Compara checkpoints V4 sobre um painel congelado de trajetórias reais."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from vs_sim.research.checkpoint import _file_digest, load_policy, runtime_versions
from vs_sim.research.encoder import OBSTACLE_ENCODER_VERSION
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.policy_panel import _categorical, policy_outputs, preserve_training_rng
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.rl import Action

from .diagnose_ppo_update_equivalence import assert_same_rng, model_state, rng_state
from .ppo_observation_panel import (
    FINAL, REFERENCE, REGRESSION, TARGETS, capture_trajectory, choose_replays, historical_pair, load_history, select_control,
)
from .ppo_update_trace import fingerprint


RUN = Path("runs/ppo-experiments/g5-obstacles-v4-7m")
EVALUATIONS = Path("reports/independent-obstacles-v4-7m")
EXTRACTOR_MODULES = ("global_encoder", "weapon_encoder", "enemy_encoder", "contextual_encoder", "gem_encoder",
                     "region_encoder", "passive_encoder")


def strata(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        wave, sample = f"wave_{row['wave']}", row["sample"]
        groups["all"].append(i)
        groups[sample].append(i)
        groups[wave].append(i)
        groups[f"{sample}/{wave}"].append(i)
        groups[f"trajectory/{row['trajectory']}"].append(i)
        for label in row["situations"]:
            groups[label].append(i)
            groups[f"{sample}/{label}"].append(i)
    return {name: np.asarray(indices) for name, indices in groups.items()}


def stats(values):
    if not values.size:
        return None
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)), "max": float(values.max())}


def compare_outputs(before, after, groups):
    p, log_p, left_v = _categorical(before)
    q, log_q, right_v = _categorical(after)
    log_m = np.logaddexp(log_p, log_q) - np.log(2.0)
    source, target = p.argmax(axis=1), q.argmax(axis=1)
    diffs = {
        "kl_before_after": np.maximum(0, (p * (log_p - log_q)).sum(1)),
        "kl_after_before": np.maximum(0, (q * (log_q - log_p)).sum(1)),
        "js": np.maximum(0, 0.5 * (p * (log_p - log_m) + q * (log_q - log_m)).sum(1)),
        "tv": 0.5 * np.abs(p - q).sum(1),
        "raw_logit_delta_rms": np.sqrt(np.mean((after["raw_logits"].astype(np.float64) - before["raw_logits"]) ** 2, axis=1)),
        "value_delta": right_v - left_v,
        "value_absolute_delta": np.abs(right_v - left_v),
    }
    for name, probs, logs, value in (("before", p, log_p, left_v), ("after", q, log_q, right_v)):
        ordered = np.sort(probs, axis=1)
        diffs.update({f"margin_{name}": ordered[:, -1] - ordered[:, -2], f"entropy_{name}": -(probs * logs).sum(1),
                      f"value_{name}": value})
    transitions = np.zeros((len(Action), len(Action)), dtype=int)
    np.add.at(transitions, (source, target), 1)
    return {"action_transitions": transitions.tolist(), "by_stratum": {
        group: {"states": len(indices), "argmax_agreement": float(np.mean(source[indices] == target[indices])),
                **{key: stats(values[indices]) for key, values in diffs.items()}}
        for group, indices in groups.items()
    }}


def inspect_policy(policy, vectors, encoder, poll):
    # Os hooks capturam os dois ramos em uma única chamada por lote.
    buffers = defaultdict(list)
    handles = []

    def register(name, module):
        handles.append(module.register_forward_hook(lambda _module, _args, out: buffers[name].append(out.detach().numpy())))

    try:
        for branch, extractor, mlp in (
            ("actor", policy.pi_features_extractor, policy.mlp_extractor.policy_net),
            ("critic", policy.vf_features_extractor, policy.mlp_extractor.value_net),
        ):
            register(f"{branch}/features", extractor)
            for name in EXTRACTOR_MODULES:
                register(f"{branch}/{name}", getattr(extractor, name))
            for i, layer in enumerate(mlp):
                if isinstance(layer, torch.nn.Tanh):
                    register(f"{branch}/mlp_{i}", layer)
        outputs = policy_outputs(policy, vectors, poll)
    finally:
        for handle in handles:
            handle.remove()

    masks = {field: encoder.view(vectors, field)[..., -1] > 0 for field in ("common", "priority", "gems")}
    activations = {}
    for name, chunks in buffers.items():
        values = np.concatenate(chunks)
        if len(values) != len(vectors) or not np.isfinite(values).all():
            raise ValueError(f"Ativações desalinhadas ou não finitas em {name}")
        if name.endswith(("enemy_encoder", "contextual_encoder")):
            common = masks["common"].shape[1]
            for group, slot_values in (("common", values[:, :common]), ("priority", values[:, common:])):
                masked = np.where(masks[group][..., None], slot_values, 0)
                activations[f"{name}/{group}"] = masked.reshape(len(vectors), -1)
        else:
            if name.endswith("gem_encoder"):
                values = np.where(masks["gems"][..., None], values, 0)
            activations[name] = values.reshape(len(vectors), -1)
    return outputs, activations


def activation_drift(left, right, groups):
    if left.keys() != right.keys():
        raise ValueError("Componentes neurais incompatíveis")
    result = {}
    for name, old in left.items():
        a, b = old.astype(np.float64), right[name].astype(np.float64)
        norm_a, norm_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        comparable = (norm_a > 0) & (norm_b > 0)
        cosines = np.einsum("ij,ij->i", a[comparable], b[comparable]) / (norm_a[comparable] * norm_b[comparable])
        cosines = np.clip(cosines, -1, 1)
        cosine = np.zeros(len(a))
        cosine[comparable] = cosines
        delta_sq = np.linalg.norm(b - a, axis=1) ** 2
        result[name] = {}
        for group, indices in groups.items():
            baseline = np.linalg.norm(norm_a[indices])
            change = float(np.sqrt(delta_sq[indices].sum()))
            valid = indices[comparable[indices]]
            result[name][group] = {"states": len(indices), "nonzero_pairs": len(valid), "cosine": stats(cosine[valid]),
                                   "delta_l2": change, "relative_delta_l2": change / float(baseline) if baseline else None}
    return result


def weight_drift(left, right):
    a, b = (dict(policy.named_parameters()) for policy in (left, right))
    if a.keys() != b.keys() or any(a[name].shape != b[name].shape for name in a):
        raise ValueError("Parâmetros incompatíveis entre checkpoints")
    groups = defaultdict(list)
    for name, param in a.items():
        original = param.detach().double().numpy()
        delta = b[name].detach().double().numpy() - original
        record = (float(np.square(original).sum()), float(np.square(delta).sum()), float(np.abs(delta).max()), delta.size)
        critic = name.startswith(("vf_features_extractor.", "mlp_extractor.value_net.", "value_net."))
        branch = "critic" if critic else "actor"
        block = "extractor" if name.startswith(("features_extractor.", "vf_features_extractor.")) else "decision"
        for group in ("all", branch, f"{branch}/{block}", name.rsplit(".", 1)[0]):
            groups[group].append(record)
    result = {}
    for name, values in groups.items():
        original, delta, maximum, sizes = zip(*values, strict=True)
        count, baseline, diff = sum(sizes), sum(original) ** 0.5, sum(delta) ** 0.5
        result[name] = {"parameters": count, "delta_l2": diff, "relative_delta_l2": diff / baseline if baseline else None,
                        "delta_rms": diff / count ** 0.5, "max_abs": max(maximum)}
    return result


def hybrid_policy(extractor_source, decision_source):
    # A cópia mantém os dois extratores. Trocam-se somente os módulos posteriores.
    hybrid = deepcopy(extractor_source)
    for name in ("mlp_extractor", "action_net", "value_net"):
        getattr(hybrid, name).load_state_dict(getattr(decision_source, name).state_dict(), strict=True)
    return hybrid


def swap_interaction(aa, ab, ba, bb, groups):
    result = {}
    for output in ("probs", "value"):
        a, h, f, b = (value[output].astype(np.float64) for value in (aa, ab, ba, bb))
        delta = b - a
        feature_effect = ((f - a) + (b - h)) / 2
        cross = b - f - h + a
        result[output] = {}
        for name, indices in groups.items():
            full, feature = delta[indices], feature_effect[indices]
            norm_sq = np.square(full).sum()
            contribution = float((feature * full).sum() / norm_sq) if norm_sq else None
            result[output][name] = {"full_delta_rms": float(np.sqrt(np.mean(full ** 2))),
                                    "interaction_rms": float(np.sqrt(np.mean(cross[indices] ** 2))),
                                    "extractor_projection_share": contribution,
                                    "decision_projection_share": 1.0 - contribution if contribution is not None else None}
    return result


def analyze(models, vectors, rows, control, poll):
    groups = strata(rows)
    before_hash, random_before = fingerprint(vectors), rng_state()
    originals = {step: model_state(loaded.model) for step, loaded in models.items()}
    modes = {step: loaded.model.policy.training for step, loaded in models.items()}
    outputs, activations = {}, {}
    for step, loaded in models.items():
        outputs[step], activations[step] = inspect_policy(loaded.model.policy, vectors, loaded.checkpoint.encoder, poll)
    pairs = [(REFERENCE, REGRESSION), (REGRESSION, FINAL), (REFERENCE, FINAL),
             *zip(control, control[1:]), (control[0], control[-1])]
    swap_pairs = {(REFERENCE, REGRESSION), (REFERENCE, FINAL), *zip(control, control[1:])}
    combined = {}
    for before, after in pairs:
        poll()
        left, right = (models[step].model.policy for step in (before, after))
        a, b = (outputs[step] for step in (before, after))
        key = f"{before}-{after}"
        combined[key] = {"outputs": compare_outputs(a, b, groups), "weights": weight_drift(left, right),
                         "activations": activation_drift(activations[before], activations[after], groups)}
        if (before, after) in swap_pairs:
            heads = policy_outputs(hybrid_policy(left, right), vectors, poll)
            extractors = policy_outputs(hybrid_policy(right, left), vectors, poll)
            combined[key]["swaps"] = {
                "before_to_heads_donor": compare_outputs(a, heads, groups),
                "before_to_extractors_donor": compare_outputs(a, extractors, groups),
                "after_to_heads_donor": compare_outputs(b, heads, groups),
                "after_to_extractors_donor": compare_outputs(b, extractors, groups),
                "factorial": swap_interaction(a, heads, extractors, b, groups),
            }
    reference = models[REFERENCE].model.policy
    identity = policy_outputs(hybrid_policy(reference, reference), vectors, poll)
    for key, expected in outputs[REFERENCE].items():
        np.testing.assert_array_equal(identity[key], expected, err_msg=f"Troca de identidade em {key}")
    assert_same_rng(random_before, rng_state())
    if (fingerprint(vectors) != before_hash or originals != {step: model_state(item.model) for step, item in models.items()}
            or modes != {step: item.model.policy.training for step, item in models.items()}):
        raise ValueError("A comparação alterou entradas, checkpoints carregados ou modo de inferência")
    return combined, {str(step): {key: value.tolist() for key, value in output.items()} for step, output in outputs.items()}


def collect_panel(models, history, settings, poll):
    wave_starts = [wave.start for wave in models[REFERENCE].config.waves]
    rows, chunks, trajectories = [], [], []
    for step, mode, expected in choose_replays(history, wave_starts):
        start = perf_counter()
        metadata, vectors, trajectory = capture_trajectory(models[step], step, mode, expected, settings, wave_starts, poll)
        rows.extend(metadata)
        chunks.append(vectors)
        trajectories.append({**trajectory, "wall_seconds": perf_counter() - start})
        print(f"{trajectory['id']} | {len(metadata)} estados | {expected['time_s']:.1f} s ativos", flush=True)
    return np.concatenate(chunks), rows, trajectories, wave_starts


def run_diagnostic(args, thermal):
    work = perf_counter()
    history, settings = load_history(args.evaluations, args.run)
    control, score = select_control(history)
    steps = (*TARGETS, *control)
    paths = [args.run / "checkpoints" / f"step-{step}" / name for step in steps for name in ("manifest.json", "model.zip")]
    hashes = {str(file): _file_digest(file) for file in paths}
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "results.json"
    report = {"format_version": 1, "status": "running", "versions": runtime_versions(), "input_checkpoints": hashes,
              "evaluation_count": len(history), "evaluations": {step: {k: v for k, v in row.items() if k != "policies"}
                                                               for step, row in history.items()},
              "control": {"steps": control, "mean_abs_change_of_mean_survival_s": score},
              "settings": settings, "actions": [action.name for action in Action]}
    try:
        with preserve_training_rng():
            models = {step: load_policy(args.run / "checkpoints" / f"step-{step}") for step in steps}
            if any(model.checkpoint.encoder.version != OBSTACLE_ENCODER_VERSION for model in models.values()):
                raise ValueError("O painel exige encoder V4")
            for loaded in models.values():
                plan = loaded.experiment.seeds
                train_seeds = range(plan.train_start, plan.train_start + plan.train_count)
                if any(seed in train_seeds or seed in (*plan.development, *plan.evaluation)
                       for row in history[REFERENCE]["policies"].values() for seed in row):
                    raise ValueError("As seeds independentes conflitam com as partições do checkpoint")
            report["stage"] = "collection"
            atomic_json(report_path, report)
            vectors, rows, trajectories, waves = collect_panel(models, history, settings, thermal.poll)
            if not (0 < len(vectors) <= 512 and vectors.dtype == np.float32 and np.isfinite(vectors).all()):
                raise ValueError("Painel fora do orçamento, dtype ou valores esperados")
            panel = args.output / "panel.npz"
            with panel.open("xb") as stream:
                np.savez_compressed(stream, vectors=vectors)
            panel_meta = {"tensor": fingerprint(vectors), "npz_sha256": _file_digest(panel), "wave_starts_s": waves,
                          "rows": rows, "trajectories": trajectories, "scenario_sha256": models[REFERENCE].checkpoint.manifest["scenario_sha256"]}
            atomic_json(args.output / "panel.json", panel_meta)
            report.update(stage="comparison", panel={key: value for key, value in panel_meta.items() if key not in ("rows", "trajectories")},
                          stratum_sizes={name: len(indices) for name, indices in strata(rows).items()})
            atomic_json(report_path, report)
            comparisons, predictions = analyze(models, vectors, rows, control, thermal.poll)
            atomic_json(args.output / "predictions.json", {"observation_sha256": panel_meta["tensor"]["sha256"], "policies": predictions})
            for key, comparison in comparisons.items():
                left, right = map(int, key.split("-"))
                comparison["independent_evaluations"] = historical_pair(history, left, right)
                comparison["rollout_gap"] = (right - left) // models[left].experiment.ppo.rollout_steps
            report.update(status="completed", stage="complete", comparisons=comparisons,
                          checks={"identity_swap": True, "same_tensor": True, "models_and_optimizer_unchanged": True,
                                  "rng_unchanged": True, "matched_archived_outcomes": True})
    except (ThermalStop, KeyboardInterrupt) as exc:
        report.update(status="interrupted", error=type(exc).__name__, reason=str(exc))
        raise
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__, reason=str(exc))
        raise
    finally:
        report.update(thermal=thermal.summary(), seconds=perf_counter() - work,
                      checkpoints_unchanged=all(_file_digest(Path(file)) == digest for file, digest in hashes.items()))
        atomic_json(report_path, report)
    if not report["checkpoints_unchanged"]:
        raise RuntimeError("Um checkpoint de origem divergiu durante a análise")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--evaluations", type=Path, default=EVALUATIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("../../.."))
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if (args.no_thermal_monitor or args.output.resolve().is_relative_to(args.run.resolve())
            or args.output.resolve().is_relative_to(args.evaluations.resolve())):
        parser.error("Use proteção térmica estrita e um novo destino fora da run e das avaliações")
    args.require_thermal = True
    args.hwinfo_csv = args.hwinfo_csv or args.project / DEFAULT_HWINFO_CSV
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    thermal = thermal_from_args(args)
    with writer_lock(args.project / "runs/rl-fresh-training"):
        thermal.poll()
        run_diagnostic(args, thermal)


if __name__ == "__main__":
    main()
