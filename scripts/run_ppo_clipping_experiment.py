"""Executa dois contrastes PPO pareados de clipping por ramo."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, replace
import json
from math import isclose
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch
from stable_baselines3 import PPO

from vs_sim.research.checkpoint import _file_digest, load_checkpoint_model, read_checkpoint
from vs_sim.research.monitoring import atomic_json, published_checkpoint, read_status, writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.research.training_env import WorkerSeeds

from . import run_ppo_selective_experiment as shared
from .ppo_clipping_updates import BRANCHES, ClippingLog, ClippingObserver, ClippingPPO
from .ppo_confirmation_common import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, collect, descriptive, interval, read_json,
                                      run_workers)


CONTROL = Path("reports/ppo-policy-diagnostics/selective-learning-20261203")
EQUIVALENCE = Path("reports/ppo-policy-diagnostics/update-equivalence-validated-20261203/step-15368704")
RUNS = {"stream1": ("s1-global", "s1-independent"), "stream2": ("s2-global", "s2-independent")}
SECOND_STREAM_SEED = 7_124
SAMPLES = ("origin", *(arm for pair in RUNS.values() for arm in pair))
KIND = "independent_gradient_clipping_v1"


def json_value(value):
    return json.loads(json.dumps(value))


def read_updates(path, source, plan):
    with path.open(encoding="utf-8") as log:
        rows = [json.loads(line) for line in log]
    ppo = source.experiment.ppo
    batches = ppo.epochs * ppo.rollout_steps // ppo.batch_size
    if len(rows) != plan["new_rollouts"] or any(
        row["timesteps"] != plan["parent_timesteps"] + i * ppo.rollout_steps
        or tuple(batch["minibatch"] for batch in row["minibatches"]) != tuple(range(1, batches + 1))
        or row["frozen_invariant_checked"] for i, row in enumerate(rows, 1)
    ):
        raise ValueError("O registro de atualizações diverge do orçamento ou contém congelamento")
    return rows


def archived_control(args, source, prior, initial, effective):
    """Admite o controle completo, seu primeiro minibatch e as partidas reaproveitáveis."""
    control, proof = args.control, args.equivalence
    arm = control / "A"
    status = read_status(arm)
    path = published_checkpoint(arm, status, "latest")
    original = shared.checkpoint_dir(arm, prior["parent_timesteps"])
    start, final = read_checkpoint(original), read_checkpoint(path)
    training = read_json(arm / "training.json")
    verified = read_json(control / "training-verification.json")
    result = read_json(control / "results.json")
    prior_sha = _file_digest(control / "plan.json")
    hashes = shared.file_hashes(path / "manifest.json", path / "model.zip")
    evidence = read_json(proof / "updates.json")
    collected = read_json(proof / "collection.json")
    first_rollout = {key: collected["fingerprints"][key] for key in shared.BUFFER_FIELDS}
    steps = shared.ROLLOUTS * source.experiment.ppo.epochs * source.experiment.ppo.rollout_steps // source.experiment.ppo.batch_size
    expected_experiment = replace(source.experiment, ppo=replace(source.experiment.ppo, transitions=shared.TRANSITIONS))
    if (read_json(control / "plan.json") != prior or result["status"] != "completed" or not result["sources_unchanged"]
            or not verified["sources_unchanged"] or not verified["first_rollout_equals_archived_pilot"]
            or not (prior_sha == result["plan_sha256"] == verified["plan_sha256"] == training["plan_sha256"])
            or status["status"] != "completed" or status["stop_reason"] != "transition_budget"
            or path != Path(training["checkpoint"]) or hashes != training["checkpoint_files_sha256"]
            or training["rollouts"] != shared.ROLLOUTS or training["steps"] != steps or training["frozen"]
            or training["initial"] != initial or training["final"]["timesteps"] != prior["target_step"]
            or training["execution"]["effective_ppo"] != effective
            or training["first_rollout"] != read_json(arm / "first-rollout.json")
            or training["first_rollout"] != first_rollout or not evidence["identical"]):
        raise ValueError("O controle já treinado diverge do protocolo")
    expected_seed_state = json_value(asdict(WorkerSeeds.restore(source.experiment.ppo.n_envs, start.manifest)))
    if (expected_seed_state != prior["starting_worker_seeds"]
            or shared.training_state(load_checkpoint_model(start, PPO)) != initial
            or shared.training_state(load_checkpoint_model(final, PPO)) != training["final"]
            or evidence["state_before"]["weights"] != initial["weights_sha256"]
            or evidence["state_before"]["optimizer"] != initial["adam_sha256"]
            or any(count != initial["adam_steps_by_component"][key] + steps
                   for key, count in training["final"]["adam_steps_by_component"].items())):
        raise ValueError("O estado inicial ou final do controle arquivado divergiu")
    for checkpoint in (start, final):
        meta = checkpoint.manifest["experiment_run"]
        if (checkpoint.experiment != expected_experiment
                or checkpoint.manifest["scenario_sha256"] != prior["scenario_sha256"]
                or meta["intervention"] != {"freeze": []} or meta["parent_model_sha256"] != source.manifest["model_sha256"]
                or meta["parent_manifest_sha256"] != prior["source_sha256"][str(source.directory / "manifest.json")]):
            raise ValueError("A proveniência do controle arquivado é incompatível")

    updates = read_updates(arm / "updates.jsonl", source, prior)
    observed = updates[0]["minibatches"][0]
    trace = evidence["local_steps"][0]
    # Os dois logs somam as parcelas L2 em ordens diferentes no float64.
    if (observed["clip_factor"] != trace["clip"]["coefficient"]
            or observed["native_norm_before"] != trace["clip"]["native_norm_before"]
            or any(not isclose(observed[stage][key], trace[field][key]["l2"], rel_tol=4 * np.finfo(np.float64).eps)
                   for key in BRANCHES
                   for stage, field in (("before", "grad_pre"), ("after", "grad_post")))):
        raise ValueError("O primeiro minibatch do controle arquivado divergiu do piloto SB3")
    first = {**observed, "mode": "global", "clip_factors": dict.fromkeys(BRANCHES, observed["clip_factor"]),
             "fingerprints": trace["fingerprints"],
             "weight_delta_by_branch": {k: {"l2": v["delta_l2"], "relative_l2": v["relative_l2"]}
                                        for k, v in trace["branch_updates"].items()},
             "weight_delta_by_layer": trace["layer_updates"]}

    evaluation = control / "evaluation"
    eval_plan = read_json(evaluation / "plan.json")
    eval_result = read_json(evaluation / "results.json")
    if (any(eval_plan[key] != value for key, value in prior["evaluation"].items())
            or eval_plan["experiment_plan_sha256"] != prior_sha or eval_plan["runtime"] != prior["runtime"]
            or eval_result["status"] != "completed" or not eval_result["sources_unchanged"]
            or any(eval_plan["source_sha256"].get(file) != digest for file, digest in {
                **prior["source_sha256"], **hashes}.items())):
        raise ValueError("A avaliação arquivada diverge do painel diagnóstico")
    reused = []
    for row in read_json(evaluation / "episodes.json")["episodes"]:
        if row["sample"] in ("A", "origin"):
            sample = "s1-global" if row["sample"] == "A" else "origin"
            reused.append({**row, "sample": sample, "id": shared.episode_id(row["mode"], row["seed"], sample)})
    expected_ids = {shared.episode_id(mode, seed, sample) for mode in shared.INFERENCE_KEYS
                    for seed in shared.SEEDS for sample in ("origin", "s1-global")}
    if len(reused) != len(expected_ids) or {row["id"] for row in reused} != expected_ids:
        raise ValueError("Episódios arquivados incompletos ou duplicados")
    sources = shared.file_hashes(control / "plan.json", control / "results.json", control / "training-verification.json",
                                 arm / "training.json", arm / "updates.jsonl", arm / "first-rollout.json", arm / "monitor.json",
                                 original / "manifest.json", original / "model.zip", proof / "updates.json", proof / "collection.json",
                                 evaluation / "plan.json", evaluation / "results.json", evaluation / "episodes.json")
    return training, first, updates, reused, {**hashes, **sources}


def first_comparison(control, intervention):
    a, b = (row["fingerprints"] for row in (control, intervention))
    if any(a[key] != b[key] for key in ("batch", "grad_pre")):
        raise ValueError("A primeira atualização não partiu dos mesmos dados e gradientes")
    counts = {key: sum(a[key][name] != b[key][name] for name in a[key]) for key in
              ("grad_post", "weights_after", "adam_after")}
    branches = {}
    for branch in BRANCHES:
        grad_a, grad_b = (row["after"][branch] for row in (control, intervention))
        weight_a, weight_b = (row["weight_delta_by_branch"][branch]["l2"] for row in (control, intervention))
        branches[branch] = {"post_gradient_l2": [grad_a, grad_b], "weight_update_l2": [weight_a, weight_b],
                            "gradient_ratio": grad_b / grad_a if grad_a else None,
                            "update_ratio": weight_b / weight_a if weight_a else None}
    return {"batch_and_pre_gradient_bitwise_equal": True, "different_tensors": counts, "branches": branches,
            "order": ["global", "independent"]}


def update_summary(rows):
    def norms(batches):
        return {"minibatches": len(batches),
                "norms": {stage: {key: descriptive([row[stage][key] for row in batches])
                                  for key in ("global", *BRANCHES)} for stage in ("before", "after")},
                "clip_factor": {key: descriptive([row["clip_factors"][key] for row in batches]) for key in BRANCHES},
                "clipped": {key: sum(row["clip_factors"][key] < 1 for row in batches) for key in BRANCHES}}

    by_wave, by_situation, batches = defaultdict(list), defaultdict(list), []
    for rollout in rows:
        for batch in rollout["minibatches"]:
            if "clip_factors" not in batch:
                batch = {**batch, "clip_factors": dict.fromkeys(BRANCHES, batch["clip_factor"])}
            batches.append(batch)
            if situation := batch.get("situation"):
                counts = situation["wave_counts"]
                wave = int(np.argmax(counts))
                by_wave[str(wave + 1) if counts[wave] > sum(counts) / 2 else "mixed"].append(batch)
                for key in ("damage", "xp", "kills"):
                    by_situation[f"{key}:{'present' if situation[key] else 'absent'}"].append(batch)
    return {**norms(batches), "by_majority_wave": {k: norms(v) for k, v in by_wave.items()},
            "by_situation": {k: norms(v) for k, v in by_situation.items()},
            "ppo": {key: descriptive([row["sb3"][key] for row in rows if row["sb3"][key] is not None])
                    for key in ("approx_kl", "entropy_loss", "policy_gradient_loss", "value_loss",
                                "clip_fraction", "explained_variance")}}


def evaluation_summary(rows, seeds=shared.SEEDS):
    summaries = {stream: shared.summarize(rows, seeds, samples=("origin", a, b),
                                         contrasts=((a, b), ("origin", a), ("origin", b)))
                 for stream, (a, b) in RUNS.items()}
    scalars = {row["id"]: shared.episode_scalars(row) for row in rows}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    aggregate = {}
    for mode in shared.INFERENCE_KEYS:
        fields = tuple(scalars[shared.episode_id(mode, seeds[0], "origin")])
        draws = rng.integers(0, len(seeds), (BOOTSTRAP_DRAWS, len(seeds)))
        vectors = {sample: {key: np.asarray([scalars[shared.episode_id(mode, seed, sample)][key] for seed in seeds],
                                            dtype=np.float64) for key in fields} for sample in SAMPLES}
        effects = {key: shared.paired_summary(np.mean([vectors[b][key] - vectors[a][key] for a, b in RUNS.values()],
                                                     axis=0), draws) for key in fields}
        quantiles = {}
        for label, q in (("p10", .1), ("median", .5)):
            differences, samples = [], []
            for a, b in RUNS.values():
                x, y = (vectors[s]["time_s"] for s in (a, b))
                differences.append(np.quantile(y, q) - np.quantile(x, q))
                samples.append(np.quantile(y[draws], q, axis=1) - np.quantile(x[draws], q, axis=1))
            quantiles[label] = {"delta": float(np.mean(differences)), "ci95": interval(np.mean(samples, axis=0))}
        aggregate[mode] = {"paired_independent_minus_global": effects, "survival_quantile_deltas": quantiles}
    return {"training_pairs": len(RUNS), "seeds": list(seeds),
            "aggregation": "equal_weight_per_training_pair; evaluation_seed_resampled_jointly_across_pairs",
            "streams": summaries, "aggregate": aggregate}


def check_new_arm(path, result, initial, effective, plan, digest, arm):
    final = published_checkpoint(path, read_status(path), "latest")
    checkpoint = read_checkpoint(final)
    meta = checkpoint.manifest["experiment_run"]
    if (result["plan_sha256"] != digest or result["initial"] != initial
            or result["execution"]["effective_ppo"] != effective or result["frozen"]
            or result["checkpoint_files_sha256"] != shared.file_hashes(final / "model.zip", final / "manifest.json")
            or shared.training_state(load_checkpoint_model(checkpoint, PPO)) != result["final"]
            or checkpoint.manifest["timesteps"] != plan["target_step"]
            or meta["kind"] != KIND or meta["intervention"] != plan["arms"][arm]
            or checkpoint.manifest["scenario_sha256"] != plan["scenario_sha256"]):
        raise ValueError(f"O braço {arm} divergiu do plano publicado")
    return final


def execute(args, thermal):
    origin = read_checkpoint(shared.checkpoint_dir(args.run, shared.REFERENCE))
    previous, settings = shared.define(origin, args.evaluations / f"step-{shared.REFERENCE:08d}.json")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(origin.manifest["training_execution"]["torch_interop_threads"])
    torch.use_deterministic_algorithms(True)
    original_model = load_checkpoint_model(origin, PPO)
    initial = shared.training_state(original_model)
    effective = json_value(shared.effective_ppo(original_model, origin.experiment.ppo))
    thermal.poll()
    training, first, updates, reuse_rows, extra_hashes = archived_control(args, origin, previous, initial, effective)
    arms = {arm: {"clip_mode": mode, "max_grad_norm": .5, "freeze": [],
                  "collection_action_seed": None if stream == "stream1" else SECOND_STREAM_SEED}
            for stream, pair in RUNS.items() for arm, mode in zip(pair, ("global", "independent"), strict=True)}
    plan = json_value({**previous, "kind": KIND, "arms": arms, "training_pairs": RUNS,
                       "reused_control": training["checkpoint"], "effective_ppo": effective,
                       "source_sha256": {**previous["source_sha256"], **extra_hashes}})
    path = args.output / "plan.json"
    if args.evaluate_only:
        if read_json(path) != plan:
            raise ValueError("A avaliação exige o plano original da execução")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        atomic_json(path, plan)
    digest = _file_digest(path)
    with writer_lock(args.output):
        results = {"status": "running", "plan_sha256": digest, "arms": {}, "first_minibatches": {}}
        models = {"origin": origin.directory, "s1-global": Path(training["checkpoint"])}
        trained, firsts = {"s1-global": training}, {"s1-global": first}
        diagnostics = {"s1-global": update_summary(updates)}
        started = perf_counter()
        try:
            for arm in SAMPLES[1:]:
                if arm != "s1-global":
                    thermal.poll()
                    target = args.output / arm
                    control = "s1-global" if arm == "s1-independent" else "s2-global" if arm == "s2-independent" else None
                    match = trained[control]["first_rollout"] if control else None
                    reference = firsts[control] if control else None
                    intervention = arms[arm]

                    def observe(model, poll, record):
                        return ClippingObserver(model, poll, record, mode=intervention["clip_mode"],
                                                collection_seed=intervention["collection_action_seed"],
                                                first_path=target / "first-minibatch.json", reference=reference)

                    if not args.evaluate_only:
                        shared.train_arm(arm, target, origin, plan, digest, initial, thermal, match, model_type=ClippingPPO,
                                         log_type=ClippingLog, make_observer=observe, kind=KIND)
                    trained[arm] = read_json(target / "training.json")
                    firsts[arm] = read_json(target / "first-minibatch.json")
                    models[arm] = check_new_arm(target, trained[arm], initial, effective, plan, digest, arm)
                    if control:
                        if trained[arm]["first_rollout"] != match:
                            raise ValueError("Os rollouts iniciais do par divergem")
                        results["first_minibatches"][arm] = first_comparison(reference, firsts[arm])
                    elif trained[arm]["first_rollout"]["actions"] == training["first_rollout"]["actions"]:
                        raise ValueError("A segunda repetição reutilizou a sequência de ações da primeira")
                    diagnostics[arm] = update_summary(read_updates(target / "updates.jsonl", origin, plan))
                results["arms"][arm] = {"checkpoint": str(models[arm]), "training_json": str(models[arm].parents[1] / "training.json"),
                                        "checkpoint_sha256": trained[arm]["checkpoint_files_sha256"]}
                atomic_json(args.output / "optimization.json", {"runs": diagnostics, "first_minibatches": firsts,
                                                                "paired": results["first_minibatches"]})
                atomic_json(args.output / "results.json", results)
            evaluate = argparse.Namespace(output=args.output / "evaluation", jobs=args.jobs)
            tasks = {shared.episode_id(mode, seed, sample) for mode in shared.INFERENCE_KEYS
                     for seed in shared.SEEDS for sample in SAMPLES}
            hashes = {**plan["source_sha256"], **{k: v for t in trained.values() for k, v in t["checkpoint_files_sha256"].items()}}
            protocol = {**plan["evaluation"], "experiment_plan_sha256": digest, "source_sha256": hashes}
            collect(evaluate, thermal, protocol, tasks,
                    lambda pending: closing(run_workers(sorted(pending), shared.measure, shared.init_evaluation,
                                                        (models, settings), args.jobs, thermal.poll)),
                    evaluation_summary, reused=reuse_rows)
            results.update(status="completed", evaluation=str(evaluate.output / "results.json"),
                           evaluation_episodes_reused=len(reuse_rows))
        except (KeyboardInterrupt, InterruptedError, ThermalStop) as exc:
            results.update(status="interrupted", error=str(exc))
            raise
        except Exception as exc:
            results.update(status="failed", error=str(exc))
            raise
        finally:
            unchanged = all(Path(file).is_file() and _file_digest(Path(file)) == value for file, value in plan["source_sha256"].items())
            results.update(sources_unchanged=unchanged, thermal=thermal.summary(), wall_seconds=perf_counter() - started)
            if not unchanged:
                results.update(status="failed", error="Um artefato histórico mudou durante o piloto")
            atomic_json(args.output / "results.json", results)
        if not unchanged:
            raise ValueError("Um artefato histórico mudou durante o piloto")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("../../.."))
    parser.add_argument("--run", type=Path, default=shared.RUN)
    parser.add_argument("--evaluations", type=Path, default=shared.EVALUATIONS)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--equivalence", type=Path, default=EQUIVALENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4, 6), default=6)
    parser.add_argument("--evaluate-only", action="store_true", help="Reutiliza os braços concluídos")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    for key in ("project", "run", "evaluations", "control", "equivalence", "output"):
        setattr(args, key, getattr(args, key).resolve())
    inputs = (args.run, args.evaluations, args.control, args.equivalence)
    if (args.no_thermal_monitor or not all(path.is_relative_to(args.project) for path in (*inputs, args.output))
            or any(args.output.is_relative_to(path) or path.is_relative_to(args.output) for path in inputs)):
        parser.error("Use proteção térmica estrita e um destino no projeto separado dos artefatos de origem")
    args.require_thermal = True
    args.hwinfo_csv = args.hwinfo_csv or args.project / DEFAULT_HWINFO_CSV
    thermal = thermal_from_args(args)
    with writer_lock(args.project / "runs/rl-fresh-training"), writer_lock(args.run):
        thermal.poll()
        execute(args, thermal)


if __name__ == "__main__":
    main()
