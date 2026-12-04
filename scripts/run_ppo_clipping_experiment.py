"""Executa dois contrastes PPO pareados de clipping por ramo."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, replace
import json
from itertools import combinations
from math import hypot, isclose
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch
from stable_baselines3 import PPO

from vs_sim.research.checkpoint import _file_digest, load_checkpoint_model, read_checkpoint
from vs_sim.research.monitoring import atomic_json, checkpoint_history, published_checkpoint, read_status, writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.research.training_env import WorkerSeeds

from . import run_ppo_selective_experiment as shared
from .ppo_clipping_updates import BRANCHES, ClippingLog, ClippingObserver, ClippingPPO
from .ppo_confirmation_common import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, collect, descriptive, interval, read_json,
                                      run_workers)
from .ppo_selective_updates import components


CONTROL = Path("reports/ppo-policy-diagnostics/selective-learning-20261203")
EQUIVALENCE = Path("reports/ppo-policy-diagnostics/update-equivalence-validated-20261203/step-15368704")
RUNS = {"stream1": ("s1-global", "s1-independent"), "stream2": ("s2-global", "s2-independent")}
SECOND_STREAM_SEED = 7_124
SAMPLES = ("origin", *(arm for pair in RUNS.values() for arm in pair))
KIND = "independent_gradient_clipping_v1"
INTERMEDIATE_LIMITS = {"actor": .15, "critic": .5}
FOLLOWUP_RUNS = {stream: (*pair, pair[0].replace("-global", "-intermediate")) for stream, pair in RUNS.items()}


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


def first_comparison(control, intervention, order=("global", "independent")):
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
            "order": list(order)}


def verify_first_critic(reference, trial, names):
    a, b = (row["fingerprints"] for row in (reference, trial))
    for stage in ("grad_post", "weights_after", "adam_after"):
        keys = (name for name in a[stage] if name.rsplit(".", 1)[0] in names) if stage == "adam_after" else names
        if any(a[stage][key] != b[stage][key] for key in keys):
            raise ValueError(f"O primeiro passo do crítico divergiu entre os limites independentes em {stage}")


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


def evaluation_summary(rows, seeds=shared.SEEDS, *, runs=RUNS):
    samples = {stream: ("origin", *arms) for stream, arms in runs.items()}
    all_samples = dict.fromkeys(sample for arms in samples.values() for sample in arms)
    followup = len(next(iter(samples.values()))) == 4
    summaries = {stream: shared.summarize(rows, seeds, samples=arms, contrasts=tuple(combinations(arms, 2)))
                 for stream, arms in samples.items()}
    scalars = {row["id"]: shared.episode_scalars(row) for row in rows}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    aggregate = {}
    for mode in shared.INFERENCE_KEYS:
        fields = tuple(scalars[shared.episode_id(mode, seeds[0], "origin")])
        draws = rng.integers(0, len(seeds), (BOOTSTRAP_DRAWS, len(seeds)))
        vectors = {sample: {key: np.asarray([scalars[shared.episode_id(mode, seed, sample)][key] for seed in seeds],
                                            dtype=np.float64) for key in fields}
                   for sample in all_samples}
        names = ("origin", "global", "independent", "intermediate")
        pair_positions = combinations(range(len(names)), 2) if followup else ((1, 2),)
        contrasts = {}
        for i, j in pair_positions:
            pairs = [(arms[i], arms[j]) for arms in samples.values()]
            effects = {key: shared.paired_summary(np.mean([vectors[b][key] - vectors[a][key] for a, b in pairs],
                                                         axis=0), draws) for key in fields}
            quantiles = {}
            for label, q in (("p10", .1), ("median", .5)):
                x, y = (np.stack([vectors[pair[k]]["time_s"] for pair in pairs]) for k in (0, 1))
                quantiles[label] = {
                    "delta": float(np.mean(np.quantile(y, q, axis=1) - np.quantile(x, q, axis=1))),
                    "ci95": interval(np.mean(np.quantile(y[:, draws], q, axis=2)
                                             - np.quantile(x[:, draws], q, axis=2), axis=0)),
                }
            contrasts[f"{names[j]}-{names[i]}"] = {"paired": effects, "survival_quantile_deltas": quantiles}
        if followup:
            aggregate[mode] = {"contrasts": contrasts}
        else:
            legacy = contrasts["independent-global"]
            aggregate[mode] = {"paired_independent_minus_global": legacy["paired"],
                               "survival_quantile_deltas": legacy["survival_quantile_deltas"]}
    return {"training_pairs": len(runs), "seeds": list(seeds),
            "aggregation": "equal_weight_per_training_pair; evaluation_seed_resampled_jointly_across_pairs",
            "streams": summaries, "aggregate": aggregate}


def check_new_arm(path, result, initial, effective, plan, digest, arm):
    status = read_status(path)
    final = published_checkpoint(path, status, "latest")
    checkpoint = read_checkpoint(final)
    meta = checkpoint.manifest["experiment_run"]
    expected_steps = plan["new_rollouts"] * effective["n_epochs"] * effective["rollout_transitions"] // effective["batch_size"]
    if (status["status"] != "completed" or status["stop_reason"] != "transition_budget"
            or result["plan_sha256"] != digest or result["initial"] != initial
            or Path(result["checkpoint"]) != final or result["rollouts"] != plan["new_rollouts"] or result["steps"] != expected_steps
            or result["execution"]["effective_ppo"] != effective or result["frozen"]
            or result["checkpoint_files_sha256"] != shared.file_hashes(final / "model.zip", final / "manifest.json")
            or shared.training_state(load_checkpoint_model(checkpoint, PPO)) != result["final"]
            or any(result["final"]["adam_steps_by_component"][key] != tick + expected_steps
                   for key, tick in initial["adam_steps_by_component"].items())
            or checkpoint.manifest["timesteps"] != plan["target_step"]
            or meta["kind"] != KIND or meta["intervention"] != plan["arms"][arm]
            or meta["parent_model_sha256"] != plan["source_sha256"][str(Path(plan["origin"]) / "model.zip")]
            or meta["parent_manifest_sha256"] != plan["source_sha256"][str(Path(plan["origin"]) / "manifest.json")]
            or checkpoint.manifest["scenario_sha256"] != plan["scenario_sha256"]):
        raise ValueError(f"O braço {arm} divergiu do plano publicado")
    experiment = json_value(asdict(checkpoint.experiment))
    expected = {**plan["source_experiment"], "ppo": {**plan["source_experiment"]["ppo"], "transitions": plan["new_transitions"]}}
    if experiment != expected:
        raise ValueError(f"O experimento salvo de {arm} divergiu do checkpoint de origem")
    return final


def verify_checkpoint_cadence(run, result, plan, ppo, thermal):
    interval = ppo.checkpoint_rollouts
    rollouts = [*range(0, plan["new_rollouts"], interval), plan["new_rollouts"]]
    origin, stride = plan["parent_timesteps"], ppo.rollout_steps
    paths = [shared.checkpoint_dir(run, origin + n * stride) for n in rollouts]
    history = checkpoint_history(run, read_status(run))
    if [Path(path) for path in result["checkpoints"]] != paths or [path for path, _ in history] != paths:
        raise ValueError("A cadência publicada de checkpoints divergiu do plano")
    steps_per_rollout = ppo.epochs * ppo.rollout_steps // ppo.batch_size
    for n, (path, record) in zip(rollouts, history, strict=True):
        thermal.poll()
        checkpoint = read_checkpoint(path)
        counts = checkpoint.manifest["training_execution"]["adam_steps_by_component"]
        if (record["new_transitions"] != n * stride or checkpoint.manifest["timesteps"] != origin + n * stride
                or checkpoint.manifest["experiment_run"]["intervention"] != plan["arms"][run.name]
                or counts != {key: tick + n * steps_per_rollout for key, tick in result["initial"]["adam_steps_by_component"].items()}):
            raise ValueError(f"Manifesto incompatível com a publicação no rollout {n}")
    return rollouts


def archived_references(root, plan, initial, effective, trained, firsts, reused):
    """Confere os três braços adicionais e preserva as 200 partidas aprovadas."""
    path = root / "plan.json"
    digest = _file_digest(path)
    result = read_json(root / "results.json")
    if (read_json(path) != plan or result["plan_sha256"] != digest
            or result["status"] != "completed" or not result["sources_unchanged"]):
        raise ValueError("O piloto arquivado divergiu do protocolo a reproduzir")

    hashes = shared.file_hashes(path, root / "results.json", root / "optimization.json")
    verification = root / "integrity.json"
    if verification.is_file():
        record = read_json(verification)
        if not record["sources_unchanged"] or any(_file_digest(root / name) != sha for name, sha in record["results_sha256"].items()):
            raise ValueError("Os resultados arquivados divergem dos hashes aprovados")
        hashes.update(shared.file_hashes(verification))

    archived = read_json(root / "optimization.json")
    for arm in SAMPLES[2:]:
        run = root / arm
        files = (run / "training.json", run / "first-minibatch.json", run / "first-rollout.json", run / "monitor.json")
        trained[arm] = read_json(files[0])
        firsts[arm] = read_json(files[1])
        checkpoint = check_new_arm(run, trained[arm], initial, effective, plan, digest, arm)
        if (result["arms"][arm]["checkpoint"] != str(checkpoint)
                or result["arms"][arm]["checkpoint_sha256"] != trained[arm]["checkpoint_files_sha256"]
                or trained[arm]["first_rollout"] != read_json(files[2])):
            raise ValueError(f"O braço arquivado {arm} divergiu do piloto aprovado")
        hashes.update(shared.file_hashes(*files))
    if archived["first_minibatches"] != firsts:
        raise ValueError("Minibatches arquivados divergiram da instrumentação aprovada")
    for a, b in RUNS.values():
        if (trained[a]["first_rollout"] != trained[b]["first_rollout"]
                or first_comparison(firsts[a], firsts[b]) != archived["paired"][b]):
            raise ValueError("Pareamento incompleto nos braços arquivados")

    eval_files = tuple(root / "evaluation" / name for name in ("plan.json", "results.json", "episodes.json"))
    evaluation, eval_result, bundle = (read_json(file) for file in eval_files)
    model_hashes = {path: sha for training in trained.values() for path, sha in training["checkpoint_files_sha256"].items()}
    expected_eval = {"format_version": 1, "runtime": plan["runtime"], **plan["evaluation"], "experiment_plan_sha256": digest,
                     "source_sha256": {**plan["source_sha256"], **model_hashes}}
    ids = {shared.episode_id(mode, seed, arm) for mode in shared.INFERENCE_KEYS for seed in shared.SEEDS for arm in SAMPLES}
    rows = {row["id"]: row for row in bundle["episodes"]}
    if (evaluation != expected_eval or eval_result["status"] != "completed" or not eval_result["sources_unchanged"]
            or eval_result["completed"] != len(ids) or len(bundle["episodes"]) != len(ids) or rows.keys() != ids
            or any(row["id"] != shared.episode_id(row["mode"], row["seed"], row["sample"]) for row in rows.values())
            or any(rows[row["id"]] != row for row in reused)):
        raise ValueError("O painel reaproveitado divergiu das seeds, pesos ou avaliações planejadas")
    return list(rows.values()), archived["runs"], {**hashes, **model_hashes, **shared.file_hashes(*eval_files)}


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
    models = {"origin": origin.directory}
    trained, firsts = {"s1-global": training}, {"s1-global": first}
    diagnostics = {"s1-global": update_summary(updates)}
    runs = RUNS
    if args.intermediate_from is not None:
        reuse_rows, diagnostics, hashes = archived_references(
            args.intermediate_from, plan, initial, effective, trained, firsts, reuse_rows)
        runs = FOLLOWUP_RUNS
        for _, b, trial in runs.values():
            arms[trial] = {**arms[b], "branch_max_norms": INTERMEDIATE_LIMITS,
                           "joint_max_norm": hypot(*INTERMEDIATE_LIMITS.values())}
        plan.update(arms=arms, training_pairs=json_value(runs), source_sha256={**plan["source_sha256"], **hashes},
                    reference_experiment=str(args.intermediate_from))
        print("Referências validadas | 4 checkpoints treinados | 200 episódios preservados", flush=True)
    samples = ("origin", *(arm for members in runs.values() for arm in members))
    controls = {arm: a for a, *other in runs.values() for arm in other}
    critic_names = {name for key, group in components(original_model.policy).items() if key.startswith("critic") for name in group}
    models.update({arm: Path(entry["checkpoint"]) for arm, entry in trained.items()})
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
        reused_arms = set(trained)
        started = perf_counter()
        try:
            for arm in samples[1:]:
                cadence = {}
                if arm not in reused_arms:
                    thermal.poll()
                    target = args.output / arm
                    control = controls.get(arm)
                    match = trained[control]["first_rollout"] if control else None
                    reference = firsts[control] if control else None
                    intervention = arms[arm]

                    def observe(model, poll, record):
                        return ClippingObserver(model, poll, record, mode=intervention["clip_mode"],
                                                collection_seed=intervention["collection_action_seed"],
                                                first_path=target / "first-minibatch.json", reference=reference,
                                                branch_max_norms=intervention.get("branch_max_norms"))

                    if not args.evaluate_only:
                        shared.train_arm(arm, target, origin, plan, digest, initial, thermal, match, model_type=ClippingPPO,
                                         log_type=ClippingLog, make_observer=observe, kind=KIND)
                    trained[arm] = read_json(target / "training.json")
                    firsts[arm] = read_json(target / "first-minibatch.json")
                    models[arm] = check_new_arm(target, trained[arm], initial, effective, plan, digest, arm)
                    if control:
                        if trained[arm]["first_rollout"] != match:
                            raise ValueError("Os rollouts iniciais do par divergem")
                        comparison = first_comparison(reference, firsts[arm], ("global", "intermediate")
                                                      if "branch_max_norms" in intervention else ("global", "independent"))
                        if "branch_max_norms" in intervention:
                            baseline = firsts[arm.replace("-intermediate", "-independent")]
                            verify_first_critic(baseline, firsts[arm], critic_names)
                            comparison = {"versus_global": comparison,
                                          "versus_independent": first_comparison(baseline, firsts[arm],
                                                                                 ("independent", "intermediate")),
                                          "first_critic_bitwise_equal_to_independent": True}
                        results["first_minibatches"][arm] = comparison
                    elif trained[arm]["first_rollout"]["actions"] == training["first_rollout"]["actions"]:
                        raise ValueError("A segunda repetição reutilizou a sequência de ações da primeira")
                    diagnostics[arm] = update_summary(read_updates(target / "updates.jsonl", origin, plan))
                    if limits := intervention.get("branch_max_norms"):
                        post = diagnostics[arm]["norms"]["after"]
                        caps = {**limits, "global": intervention["joint_max_norm"]}
                        if firsts[arm]["branch_max_norms"] != limits or any(post[k]["maximum"] > v + 1e-6 for k, v in caps.items()):
                            raise ValueError("O clipping por ramo ultrapassou os limites do plano")
                        cadence["checkpoint_rollouts"] = verify_checkpoint_cadence(target, trained[arm], plan,
                                                                                  origin.experiment.ppo, thermal)
                results["arms"][arm] = {"checkpoint": str(models[arm]), "training_json": str(models[arm].parents[1] / "training.json"),
                                        "checkpoint_sha256": trained[arm]["checkpoint_files_sha256"], **cadence}
                atomic_json(args.output / "optimization.json", {"runs": diagnostics, "first_minibatches": firsts,
                                                                "paired": results["first_minibatches"]})
                atomic_json(args.output / "results.json", results)
            evaluate = argparse.Namespace(output=args.output / "evaluation", jobs=args.jobs)
            tasks = {shared.episode_id(mode, seed, sample) for mode in shared.INFERENCE_KEYS
                     for seed in shared.SEEDS for sample in samples}
            hashes = {**plan["source_sha256"], **{k: v for t in trained.values() for k, v in t["checkpoint_files_sha256"].items()}}
            protocol = {**plan["evaluation"], "experiment_plan_sha256": digest, "source_sha256": hashes}
            pending_models = {k: v for k, v in models.items() if k not in reused_arms and k != "origin"}
            collect(evaluate, thermal, protocol, tasks,
                    lambda pending: closing(run_workers(sorted(pending), shared.measure, shared.init_evaluation,
                                                        (pending_models, settings), args.jobs, thermal.poll)),
                    lambda rows: evaluation_summary(rows, runs=runs), reused=reuse_rows)
            results.update(status="completed", evaluation=str(evaluate.output / "results.json"),
                           evaluation_episodes_reused=len(reuse_rows),
                           training_arms_reused=[arm for arm in samples if arm in reused_arms])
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
    parser.add_argument("--intermediate-from", type=Path, help="Reaproveita o piloto anterior e executa apenas o limite de ator 0,15")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4, 6), default=6)
    parser.add_argument("--evaluate-only", action="store_true", help="Reutiliza os braços concluídos")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    for key in ("project", "run", "evaluations", "control", "equivalence", "output"):
        setattr(args, key, getattr(args, key).resolve())
    inputs = (args.run, args.evaluations, args.control, args.equivalence)
    if args.intermediate_from is not None:
        args.intermediate_from = args.intermediate_from.resolve()
        inputs = (*inputs, args.intermediate_from)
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
