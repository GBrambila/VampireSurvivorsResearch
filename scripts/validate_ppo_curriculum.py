"""Validação limitada em cópias descartáveis do PPO V4 e do banco congelado."""

from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import torch

from vs_sim.research.checkpoint import _file_digest, load_checkpoint_model, load_policy, read_checkpoint
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.train import CpuRolloutBuffer

from .diagnose_ppo_late_weighting import gae_reference, rng_signature, worker_signature
from .ppo_continuation_inventory import boundary_arrays
from .ppo_curriculum_bank import INVENTORY, REPORT
from .ppo_curriculum_protocol import ARMS, BANK, CONTROL_RUN, VALIDATION, prepare_inputs, training_chain
from .ppo_curriculum_training import CurriculumLog, CurriculumObserver, curriculum_worker
from .ppo_late_weighting import update_digest
from .ppo_progressive_training import (ProgressivePPO, read_update_prefix, restore_continuation, resumed_workers,
                                       rng_state, train_arm, verified_checkpoints)
from .ppo_selective_updates import training_state
from .ppo_update_trace import fingerprint
from .run_ppo_selective_experiment import BUFFER_FIELDS, checkpoint_dir


SHORT_STEPS = 96
BUDGET = 8192


def verify_rewards_and_gae(buffer, raw, dones, terminal_values, last_values, initial_starts, gamma, lambda_):
    expected = raw.copy()
    truncated = np.isfinite(terminal_values)
    if np.any(truncated & ~dones):
        raise ValueError("Bootstrap de truncamento aplicado a episódio não terminado")
    expected[truncated] += (gamma * terminal_values[truncated]).astype(expected.dtype)
    np.testing.assert_allclose(buffer.rewards, expected, rtol=1e-7, atol=1e-7)
    np.testing.assert_array_equal(buffer.episode_starts[0], initial_starts)
    np.testing.assert_array_equal(buffer.episode_starts[1:], dones[:-1])
    adv, returns = gae_reference(expected, buffer.values, dones, last_values, gamma, lambda_)
    np.testing.assert_allclose(buffer.advantages, adv, rtol=3e-5, atol=1.5e-4)
    np.testing.assert_allclose(buffer.returns, returns, rtol=3e-5, atol=1.5e-4)
    return {"truncations": int(truncated.sum()), "true_terminals": int((dones & ~truncated).sum()),
            "initial_episode_starts": int(np.count_nonzero(initial_starts)),
            "max_gae_error": float(np.abs(adv - buffer.advantages).max()),
            "max_bootstrap_reward_error": float(np.abs(expected - buffer.rewards).max())}


class RolloutAudit(BaseCallback):
    def __init__(self, poll):
        super().__init__()
        self.poll = poll

    def _on_rollout_start(self):
        self.rows, self.dones, self.raw, self.terminal_values = [], [], [], []
        self.inputs, self.actions = [], []
        self.initial_starts = self.model._last_episode_starts.copy()

    def _on_step(self):
        self.poll()
        infos, rewards, dones = (self.locals[key] for key in ("infos", "rewards", "dones"))
        self.inputs.append(fingerprint(self.model._last_obs))
        self.actions.append(self.locals["actions"].copy())
        self.raw.append(rewards.copy())
        self.dones.append(dones.copy())
        terms = [sum(info["reward_components"].values()) for info in infos]
        np.testing.assert_array_equal(np.array(terms, dtype=rewards.dtype), rewards)
        values = []
        report = []
        for done, info in zip(dones, infos, strict=True):
            truncated = info["TimeLimit.truncated"]
            reason = info["termination"]
            if done != (reason is not None) or (truncated and reason != "horizon") or (done and not truncated and reason != "death"):
                raise ValueError("Os terminais do currículo devem ser morte ou truncamento externo")
            value = np.nan
            if truncated:
                if abs(info["time_s"] - 487.0) > 1e-8:
                    raise ValueError("Truncamento antes do horizonte absoluto")
                with torch.no_grad():
                    obs = self.model.policy.obs_to_tensor(info["terminal_observation"])[0]
                    value = float(self.model.policy.predict_values(obs).flatten()[0])
            values.append(value)
            if done:
                metrics = info["episode_metrics"]
                start = metrics["curriculum"]
                if (abs(metrics["time_s"] + start["absolute_start_s"] - info["time_s"]) > 1e-8
                        or abs(metrics["return"] - sum(metrics["reward_components"].values())) > 1e-8):
                    raise ValueError("Retorno ou duração do sufixo contabilizado incorretamente")
                report.append({"termination": reason, "restored": info["curriculum_restored"],
                               "seed": start["seed"], "reset_s": start["absolute_start_s"], "end_s": info["time_s"],
                               "xp": metrics["xp_collected"], "kills": metrics["kills"]})
        self.terminal_values.append(values)
        self.rows.extend(report)
        return True

    def _on_rollout_end(self):
        model = self.model
        buffer = model.rollout_buffer
        np.testing.assert_array_equal(buffer.actions[:, :, 0], self.actions)
        if [fingerprint(obs) for obs in buffer.observations] != self.inputs:
            raise ValueError("Observações e ações desalinhadas no buffer do currículo")
        last = self.locals["values"].detach().numpy().reshape(-1)
        self.report = {**verify_rewards_and_gae(buffer, np.asarray(self.raw), np.asarray(self.dones),
                                                np.asarray(self.terminal_values), last, self.initial_starts,
                                                model.gamma, model.gae_lambda),
                       "endings": self.rows, "buffer": {key: fingerprint(getattr(buffer, key)) for key in BUFFER_FIELDS}}


class AuditLog(CurriculumLog):
    def _on_training_start(self):
        self.audit = RolloutAudit(self._poll_thermal)
        self.audit.init_callback(self.model)
        super()._on_training_start()

    def _on_rollout_start(self):
        self.audit.on_rollout_start()
        super()._on_rollout_start()

    def _on_step(self):
        self.audit.update_locals(self.locals)
        return self.audit.on_step() and super()._on_step()

    def _on_rollout_end(self):
        self.audit.update_locals(self.locals)
        self.audit.on_rollout_end()
        atomic_json(self.output / "rollout-audit.json", self.audit.report)
        super()._on_rollout_end()


def short_plan(base, arms, *, bank_sha=None):
    count = base["rollout_transitions"]
    plan = {**base, "new_rollouts": 1, "new_transitions": count, "publications": [0, 1],
            "pilots": {}, "arms": arms, "experiment": {**base["experiment"],
             "ppo": {**base["experiment"]["ppo"], "transitions": count}}}
    if bank_sha is not None:
        plan.update(kind="authentic_curriculum_v1", bank={"manifest": (BANK / "manifest.json").as_posix(), "sha256": bank_sha})
    return json.loads(json.dumps(plan))


def disabled_trial(scratch, control, origin, base, archived, thermal):
    trial = short_plan(base, {control: base["arms"][control]})
    digest = "0" * 64
    train_arm(scratch / control, control, origin, trial, digest, thermal, lambda *_: None, worker_type=curriculum_worker)
    (initial, init_progress), (final, progress) = verified_checkpoints(
        scratch / control, control, trial, digest, thermal.poll)
    reference = read_checkpoint(checkpoint_dir(CONTROL_RUN / control, base["parent_timesteps"]))
    tensors = [boundary_arrays(item, origin.experiment.ppo.n_envs) for item in (initial, reference)]
    first = json.loads((scratch / control / "first-minibatch.json").read_bytes())["fingerprints"]
    update = update_digest(json.loads(read_update_prefix(scratch / control / "updates.jsonl", progress, trial)))
    checks = {"initial_boundary_exact": all(np.array_equal(a, b) for a, b in zip(*tensors, strict=True)),
              "initial_cursor_and_dr": (initial.manifest["training_seed_cursor"] == reference.manifest["training_seed_cursor"]
                                        and initial.manifest["training_execution"] == reference.manifest["training_execution"]),
              "initial_policy_and_adam": init_progress["state"] == base["initial"],
              "collection": progress["first_rollout"] == archived["first_rollout"],
              "first_minibatch": first == archived["first_minibatch"],
              "update": update == archived["unit_update_sha256"][0]}
    if not all(checks.values()):
        raise ValueError(f"O currículo desligado divergiu do controle {control}: {checks}")
    return {"checks": checks, "first_rollout": progress["first_rollout"], "first_minibatch": first,
            "first_update_sha256": update, "after": progress["state"],
            "collection_seconds": load_checkpoint_model(final, ProgressivePPO).collection_seconds}


def resumed_suffix(checkpoint, progress, plan, digest, worker, thermal, directory):
    with (preserve_training_rng(),
          resumed_workers(checkpoint, thermal.poll, wrapper=worker) as (seeds, vec, wrapped)):
        model = load_checkpoint_model(checkpoint, ProgressivePPO, env=wrapped, force_reset=False)
        model.effective_ppo = plan["effective_ppo"]
        initial = training_state(model)
        model.observer = observer = CurriculumObserver(
            model, thermal.poll, lambda _: None, mode="global", collection_seed=None, first_path=None)
        observer.completed = plan["minibatches"]
        observer.initial_steps = plan["initial"]["adam_steps_by_component"]
        log = CurriculumLog(directory, checkpoint.manifest["scenario"], checkpoint.experiment, seeds,
                            plan["parent_timesteps"], perf_counter(), None, thermal, None,
                            journal=None, stop_requested=lambda: False, arm="D1", plan=plan, digest=digest, vec=vec,
                            updates=None, previous=progress, show=None)
        restore_continuation(checkpoint, model, vec, log, observer)
        model.rollout_buffer = CpuRolloutBuffer(SHORT_STEPS, model.observation_space, model.action_space,
                                                device="cpu", gamma=model.gamma, gae_lambda=model.gae_lambda,
                                                n_envs=model.n_envs)
        audit = RolloutAudit(thermal.poll)
        _, callback = model._setup_learn(SHORT_STEPS * model.n_envs, audit, reset_num_timesteps=False)
        if not model.collect_rollouts(wrapped, callback, model.rollout_buffer, SHORT_STEPS):
            raise RuntimeError("Coleta congelada interrompida antes da fronteira de validação")
        after = training_state(model)
        if ({key: v for key, v in initial.items() if key != "timesteps"} !=
                {key: v for key, v in after.items() if key != "timesteps"}):
            raise ValueError("Pesos ou Adam alterados na verificação da retomada")
        subsequent = []
        # Compara também a sequência de sorteios futuros mesmo se nenhum episódio terminar no trecho.
        # Estes resets deliberados pertencem à validação de retomada. Eles executam zero decisões.
        for _ in range(3):
            observations = vec.reset()
            subsequent.append({"obs": fingerprint(observations), "infos": vec.reset_infos,
                               "cursors": vec.get_attr("cursor"), "progress": vec.get_attr("curriculum_progress")})
        return {"rollout": audit.report, "subsequent_resets": subsequent, "rng": rng_signature(rng_state()),
                "workers": [worker_signature(blob) for blob in vec.env_method("continuation_state")]}


def verify_sources(sources, poll):
    for path, digest in sources.items():
        poll()
        if _file_digest(Path(path)) != digest:
            raise ValueError(f"Fonte histórica mudou em {path}")


def smoke(thermal):
    if VALIDATION.is_file():
        raise FileExistsError(f"Validação já publicada em {VALIDATION}")
    started = perf_counter()
    origin, baseline, baseline_sha, code, controls, _, bank_sha, bank, sources = prepare_inputs(thermal.poll)
    historical = json.loads(INVENTORY.read_bytes())["sources_sha256"]
    sources = {**historical, **baseline["sources_sha256"], **sources, **bank["source_sha256"]}
    verify_sources(sources, thermal.poll)
    scratch = REPORT / f"smoke-{time_ns()}"
    scratch.mkdir()
    result = {"format_version": 1, "status": "running", "scratch": str(scratch), "bank_sha256": bank_sha,
              "original_progressive_plan_sha256": baseline_sha, "code_sha256": code, "decisions": 0, "controls": {}}
    partial_result = scratch / "validation.json"
    try:
        for control, case in (("A1", "C1"), ("A2", "C2")):
            result["controls"][control] = disabled_trial(scratch, control, origin, baseline, controls[case], thermal)
            result["decisions"] += baseline["rollout_transitions"]
            atomic_json(partial_result, result)
        plan = short_plan(baseline, {"D1": ARMS["D1"]}, bank_sha=bank_sha)
        digest = "1" * 64
        worker = partial(curriculum_worker, directory=BANK.resolve(), digest=bank_sha, stream=7123)
        train_arm(scratch / "D1", "D1", origin, plan, digest, thermal, lambda *_: None, worker_type=worker,
                  observer_type=CurriculumObserver, log_type=AuditLog)
        result["decisions"] += baseline["rollout_transitions"]
        (initial, first), (last, progress) = training_chain(scratch, "D1", plan, digest, thermal.poll, complete=True)
        update = json.loads(read_update_prefix(scratch / "D1" / "updates.jsonl", progress, plan))
        audit = json.loads((scratch / "D1" / "rollout-audit.json").read_bytes())
        stats = update["curriculum"]
        initial_counts = initial.manifest["training_execution"]["curriculum"]["workers"]
        mixed = {row["current"]["state"] is not None for row in initial_counts}
        states = {source["id"]: source for source in bank["states"]}
        crossed_rank = any(event["state"] and states[event["state"]]["worker"] != event["worker"]
                           for event in stats["resets"])
        checks = {"mixed_reset": mixed == {True, False} and 0 < stats["restored_decisions"] < stats["decisions"],
                  "different_source_rank": crossed_rank, "original_adam": first["state"] == plan["initial"],
                  "natural_evaluation_loader": load_policy(last.directory).model.get_env() is None,
                  "eight_episode_starts": audit["initial_episode_starts"] == origin.experiment.ppo.n_envs,
                  "global_clipping": all(item["after"]["global"] <= .5 + 1e-6 for item in update["minibatches"])}
        result["mixed"] = {"rollout": stats, "audit": audit, "adam_final": progress["state"]["adam_steps_by_component"]}
        if result["decisions"] + 2 * SHORT_STEPS * origin.experiment.ppo.n_envs > BUDGET:
            raise ValueError("A validação de retomada ultrapassaria o orçamento de decisões")
        left = resumed_suffix(last, progress, plan, digest, worker, thermal, scratch / "D1")
        right = resumed_suffix(last, progress, plan, digest, worker, thermal, scratch / "D1")
        result["decisions"] += 2 * SHORT_STEPS * origin.experiment.ppo.n_envs
        checks["continuation_exact"] = left == right
        result["resumed"] = {"decisions_each": SHORT_STEPS * origin.experiment.ppo.n_envs,
                             "audit": left["rollout"], "next_reset_batches": len(left["subsequent_resets"]),
                             "next_restored_resets": sum(item["curriculum"]["state"] is not None
                                                        for batch in left["subsequent_resets"] for item in batch["infos"])}
        checks["future_bank_selection_exercised"] = result["resumed"]["next_restored_resets"] > 0
        result["checks"] = checks
        if not all(checks.values()):
            raise ValueError(f"A validação do currículo indica falhas: {checks}")
        verify_sources(sources, thermal.poll)
        result.update(status="completed", sources_unchanged=True, source_files_checked=len(sources))
    except BaseException as exc:
        result.update(status="failed", reason=str(exc))
        raise
    finally:
        result.update(seconds=perf_counter() - started, thermal=thermal.summary())
        atomic_json(partial_result, result)
    atomic_json(VALIDATION, result)
    print(f"Validação concluída | {result['decisions']} decisões | {result['seconds']:.1f} s | {VALIDATION}", flush=True)
