"""Calibra na fita de A1 e valida continuidade em até quatro rollouts descartáveis."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import pickle
from shutil import copy2, copytree
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import zlib

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from vs_sim.research.checkpoint import CONTINUATION_FILE, load_checkpoint_model, read_checkpoint
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.policy_panel import preserve_training_rng

from .diagnose_ppo_late_weighting import TAPE, rng_signature, worker_signature
from .diagnose_ppo_update_equivalence import copy_rollout, read_archived_rollout
from .ppo_confirmation_common import read_json
from .ppo_continuation_inventory import boundary_arrays
from .ppo_late_weighting import update_digest
from .ppo_preference_protocol import PROOF, run_arm, training_binding, verify_sources
from .ppo_preference_update import MINIBATCHES, TARGET_RATIO, PreferenceBatch, PreferenceLog, PreferenceObserver, actor_network
from .ppo_progressive_training import ProgressivePPO, json_value, restore_rng, rng_state, verified_checkpoints
from .ppo_selective_updates import training_state
from .ppo_update_trace import _squared_norm, fingerprint
from .run_ppo_selective_experiment import BUFFER_FIELDS
from .validate_ppo_retention import same_episode


class ProofLog(PreferenceLog):
    def _on_rollout_end(self):
        super()._on_rollout_end()
        buffer = self.model.rollout_buffer
        hashes = {name: fingerprint(getattr(buffer, name)) for name in BUFFER_FIELDS}
        step = self.model.num_timesteps
        atomic_json(self.output / f"buffer-{step}.json", hashes)


def continuation(checkpoint):
    raw = (checkpoint.directory / CONTINUATION_FILE).read_bytes()
    if sha256(raw).hexdigest() != checkpoint.manifest["continuation_sha256"]:
        raise ValueError("Fronteira de continuação mudou")
    return pickle.loads(zlib.decompress(raw))


def frozen_update(origin, tape, start, order, batch_for, coefficient, scratch, poll):
    started = perf_counter()
    with preserve_training_rng():
        model = load_checkpoint_model(origin, ProgressivePPO, force_reset=False)
        initial = training_state(model)
        model.num_timesteps += model.n_steps * model.n_envs
        model.set_logger(configure(None, []))
        buffer = model.rollout_buffer
        copy_rollout(tape, buffer)
        updates, actual_order, first_values = [], [], {}
        observer = model.observer = PreferenceObserver(model, poll, updates.append, mode="global", collection_seed=None,
                                                       batch_for=batch_for, coefficient=coefficient,
                                                       first_path=scratch / "minibatch.json")
        observer.rollout_context = np.zeros((*tape.rewards.shape, 5), dtype=np.int32)
        observer.wave_count = len(origin.config.waves)
        sample, evaluate = buffer._get_samples, model.policy.evaluate_actions

        def samples(indices, env=None):
            actual_order.append(indices.tolist())
            return sample(indices, env)

        def actions(observations, actions):
            results = evaluate(observations, actions)
            if not first_values:
                first_values.update({key: fingerprint(value) for key, value in zip(
                    ("values", "log_prob", "entropy"), results, strict=True)})
            return results

        restore_rng(start)
        with patch.object(buffer, "_get_samples", samples), patch.object(model.policy, "evaluate_actions", actions):
            model.train()
        if actual_order != order:
            raise ValueError("A ordem dos minibatches diverge da fita A1")
        return {"initial": initial, "final": training_state(model), "first": observer.first,
                "update": updates[0], "final_rng": rng_signature(rng_state()), "first_forward": first_values,
                "seconds": perf_counter() - started}


def calibrate(origin, plan, batch_for, rows, vectors, scratch, poll):
    arrays, _, archived, hashes = read_archived_rollout(TAPE, replace(origin, directory=origin.directory.resolve()), poll)
    control = plan["controls"]["F1"]
    current = {name: fingerprint(arrays[name]) for name in BUFFER_FIELDS}
    if current != control["first_rollout"]:
        raise ValueError("A fita verificada não corresponde à primeira coleta de A1")
    tape = SimpleNamespace(**{name: arrays[name] for name in BUFFER_FIELDS}, full=True,
                           generator_ready=False, pos=arrays["rewards"].shape[0])
    zero = read_checkpoint(Path(control["start"]))
    start = continuation(zero)["rng"]
    order = [entry["indices"] for entry in archived["local_steps"]]
    native = frozen_update(origin, tape, start, order, batch_for, 0., scratch, poll)
    neutral = (native["initial"] == plan["initial"] and native["first"]["fingerprints"] == control["first_minibatch"]
               and update_digest(native["update"]) == control["first_update_sha256"])
    if not neutral:
        raise ValueError("A atualização neutra não reproduziu A1")

    ppo = [row["before"]["actor"] for row in native["update"]["minibatches"]]
    aux = []
    with preserve_training_rng():
        model = load_checkpoint_model(origin, ProgressivePPO)
        actor = actor_network(model.policy)
        for epoch in range(1, 5):
            poll()
            batch = batch_for(7123, 1, epoch)
            gradient = torch.autograd.grad(batch.loss(actor(batch.observations)), tuple(actor.parameters()))
            aux.append(sum(_squared_norm(value) for value in gradient)**.5)
        # Acompanha uma única preferência real de ajuste em uma cópia descartável.
        first = rows[0]
        bad, choices = next(iter(first["preferred_by_dominated"].items()))
        single = PreferenceBatch.from_rows([{**first, "preferred_by_dominated": {bad: choices[:1]}}], vectors)
        parameters = tuple(actor.parameters())
        logits = actor(single.observations)
        margin_before = float(single.margins(logits).detach().item())
        move = torch.autograd.grad(single.loss(logits), parameters)
        with torch.no_grad():
            for parameter, gradient in zip(parameters, move, strict=True):
                parameter.add_(gradient, alpha=-1e-4)
            margin_after = float(single.margins(actor(single.observations)).item())

    median_ppo, median_aux = float(np.median(ppo)), float(np.median(aux))
    if not np.isfinite((median_ppo, median_aux)).all() or min(median_ppo, median_aux) <= 0:
        raise FloatingPointError("A escala auxiliar não pode ser calibrada")
    coefficient = TARGET_RATIO * median_ppo / median_aux
    selected = frozen_update(origin, tape, start, order, batch_for, coefficient, scratch, poll)
    zero_first, active_first = (x["first"]["fingerprints"] for x in (native, selected))
    critic_names = [key for key in active_first["grad_pre"] if key.startswith(("vf_features_extractor", "mlp_extractor.value_net", "value_net"))]
    actor_names = set(active_first["grad_pre"]) - set(critic_names)
    checks = {
        "A1_archived_first_rollout_and_all_32_updates_exact": neutral,
        "same_initial_parameters_and_adam": selected["initial"] == native["initial"],
        "same_first_batch_and_PPO_rng": active_first["batch"] == zero_first["batch"] and selected["final_rng"] == native["final_rng"],
        "same_first_forward_values_log_prob_and_entropy": selected["first_forward"] == native["first_forward"],
        "preserved_raw_first_critic_gradient": bool(critic_names) and all(active_first["grad_pre"][k] == zero_first["grad_pre"][k] for k in critic_names),
        "first_actor_gradient_changed": any(active_first["grad_pre"][k] != zero_first["grad_pre"][k] for k in actor_names),
        "global_clipping_bounded": all(row["after"]["global"] <= .500001 for row in selected["update"]["minibatches"]),
        "auxiliary_adam_changed_parameters": selected["final"]["weights_sha256"] != native["final"]["weights_sha256"]
        and selected["final"]["adam_sha256"] != native["final"]["adam_sha256"],
        "one_real_pair_margin_increased": margin_after > margin_before,
    }
    return {"checks": checks, "calibration": {"coefficient": coefficient, "ppo_actor_norms_32": ppo,
            "initial_unscaled_auxiliary_norms_4": aux, "median_ppo_actor_l2": median_ppo,
            "median_auxiliary_actor_l2": median_aux, "relative_target": coefficient * median_aux / median_ppo,
            "excluded_splits": ["validation", "test"], "tape_sha256": hashes},
            "pair_margin_probe": {"index": single.indices[0], "before": margin_before, "after": margin_after},
            "frozen_update": {"neutral": native, "active": selected, "critic_parameters": len(critic_names),
                              "first_global_clip_delta": selected["first"]["clip_factor"] - native["first"]["clip_factor"],
                              "first_critic_postclip_changed": any(active_first["grad_post"][k] != zero_first["grad_post"][k]
                                                                  for k in critic_names)}}


def smoke_plan(plan, count, coefficient, arm):
    budget = count * plan["rollout_transitions"]
    return {**plan, "new_rollouts": count, "new_transitions": budget, "publications": list(range(count + 1)),
            "arms": {arm: {**plan["arms"][arm], "coefficient": coefficient}},
            "experiment": {**plan["experiment"], "ppo": {**plan["experiment"]["ppo"], "transitions": budget}}}


def copy_prefix(source, destination, step):
    destination.mkdir()
    (destination / "checkpoints").mkdir()
    for path in sorted((source / "checkpoints").iterdir()):
        copytree(path, destination / "checkpoints" / path.name)
    for name in ("monitor.json", "checkpoint-publications.jsonl", "updates.jsonl", "first-rollout.json",
                 "first-minibatch.json", f"buffer-{step}.json"):
        copy2(source / name, destination / name)


def comparison_at_resume(left, right):
    previous, resumed = continuation(left), continuation(right)
    ranks = []
    for a, b in zip(previous["workers"], resumed["workers"], strict=True):
        x, y = (worker_signature(value) for value in (a, b))
        for row in (x, y):
            del row["physics"]["episode_sha256"]
        am, bm = (pickle.loads(value)[0] for value in (a, b))
        monitor_fields = ("rewards", "needs_reset", "episode_returns", "episode_lengths", "total_steps", "current_reset_info")
        ranks.append(x == y and same_episode(am.unwrapped.episode, bm.unwrapped.episode)
                     and all(getattr(am, name) == getattr(bm, name) for name in monitor_fields))
    return {"all_eight_workers_and_physical_rng": ranks == [True] * 8,
            "global_rng": rng_signature(previous["rng"]) == rng_signature(resumed["rng"]),
            "action_stream": np.array_equal(previous["action_rng"], resumed["action_rng"]),
            "reset_infos": previous["reset_infos"] == resumed["reset_infos"],
            "collection_windows": vars(previous["windows"]) == vars(resumed["windows"]),
            "cursors_domain_and_adam_counters": left.manifest["training_execution"] == right.manifest["training_execution"],
            "boundary_observations_and_flags": all(np.array_equal(a, b) for a, b in zip(
                boundary_arrays(left, 8), boundary_arrays(right, 8), strict=True))}


def stable_update(row):
    data = json_value(row)
    aux = data["counterfactual_preference"]
    del aux["seconds"]
    for step in aux["steps"]:
        del step["seconds"]
    return data


def prove(origin, plan, batch_for, rows, vectors, thermal):
    if PROOF.exists():
        raise ValueError("A validação já tem resultados. Preserve o registro antes de qualquer nova coleta")
    started = perf_counter()
    report = {"status": "running", "binding_sha256": training_binding(plan), "decisions": 0,
              "maximum_decisions": 8192, "checks": {}, "source_hashes_unchanged": False}
    atomic_json(PROOF, report)

    def reserve(n):
        report["decisions"] += n
        if report["decisions"] > report["maximum_decisions"]:
            raise ValueError("Orçamento preparatório excedido")
        atomic_json(PROOF, report)

    try:
        with TemporaryDirectory(prefix=".preference-proof-", dir="runs") as temp:
            scratch = Path(temp).resolve()
            report.update(calibrate(origin, plan, batch_for, rows, vectors, scratch, thermal.poll))
            if not all(report["checks"].values()):
                raise ValueError("A validação matemática do gradiente falhou")
            reserve(2048)
            zero = smoke_plan(plan, 1, 0., "F2")
            neutral = scratch / "neutral-F2"
            run_arm(neutral, "F2", origin, zero, training_binding(zero), thermal, lambda *_: None,
                    batch_for=batch_for, log_type=ProofLog)
            control = plan["controls"]["F2"]
            record = json.loads((neutral / "updates.jsonl").read_bytes())
            report["checks"]["A2_first_rollout_and_all_32_updates_exact"] = (
                read_json(neutral / "first-rollout.json") == control["first_rollout"]
                and read_json(neutral / "first-minibatch.json")["fingerprints"] == control["first_minibatch"]
                and update_digest(record) == control["first_update_sha256"])
            if not report["checks"]["A2_first_rollout_and_all_32_updates_exact"]:
                raise ValueError("O modo neutro não reproduziu A2")

            reserve(4096)
            trial = smoke_plan(plan, 2, report["calibration"]["coefficient"], "F1")
            digest = training_binding(trial)
            uninterrupted, restarted = (scratch / name for name in ("continuous-F1", "resume-F1"))

            def stage(rollout, elapsed, published):
                if rollout == published == 1:
                    copy_prefix(uninterrupted, restarted, plan["parent_timesteps"] + trial["rollout_transitions"])

            run_arm(uninterrupted, "F1", origin, trial, digest, thermal, stage, batch_for=batch_for, log_type=ProofLog)
            reserve(2048)
            run_arm(restarted, "F1", origin, trial, digest, thermal, lambda *_: None, batch_for=batch_for, log_type=ProofLog)
            a, b = (verified_checkpoints(folder, "F1", trial, digest, thermal.poll)[-1] for folder in (uninterrupted, restarted))
            step = a[1]["state"]["timesteps"]
            hashes = [read_json(folder / f"buffer-{step}.json") for folder in (uninterrupted, restarted)]
            raw, resumed = [[json.loads(line) for line in (folder / "updates.jsonl").read_bytes().splitlines()]
                            for folder in (uninterrupted, restarted)]
            report["resume"] = {**comparison_at_resume(a[0], b[0]),
                                "same_next_rollout_all_arrays": hashes[0] == hashes[1],
                                "same_PPO_and_auxiliary_updates": stable_update(raw[-1]) == stable_update(resumed[-1]),
                                "same_weights_adam_and_epochs": a[1]["state"] == b[1]["state"]}
            report["checks"]["exact_resume"] = all(report["resume"].values())
            report["smoke"] = {"uninterrupted": read_json(uninterrupted / "training.json"),
                               "resumed": read_json(restarted / "training.json"),
                               "checkpoint_bytes": [sum(p.stat().st_size for p in cp.directory.iterdir())
                                                    for cp, _ in verified_checkpoints(uninterrupted, "F1", trial, digest, thermal.poll)],
                               "auxiliary_seconds_per_rollout": [row["counterfactual_preference"]["seconds"] for row in raw],
                               "gradient_ratio_actual": [row["counterfactual_preference"]["mean_ratio_on_active_steps"] for row in raw]}
            verify_sources(plan["sources_sha256"], thermal.poll)
            report["source_hashes_unchanged"] = True
            if not all(report["checks"].values()):
                raise ValueError("Fronteira de retomada incompatível")
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(duration_s=perf_counter() - started, thermal=thermal.summary())
        atomic_json(PROOF, report)
