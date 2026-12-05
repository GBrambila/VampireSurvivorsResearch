"""Valida ponderação com quatro rollouts congelados e reaproveita a fita de A1."""

import argparse
from bisect import bisect_right
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import zlib

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch
from torch.nn import functional as F

from vs_sim.research.checkpoint import CONTINUATION_FILE, _file_digest, load_checkpoint_model, runtime_versions
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop
from vs_sim.research.training_windows import EPS

from .diagnose_ppo_behavior import set_torch_runtime
from .diagnose_ppo_update_equivalence import BUFFER_FIELDS, copy_rollout, gae_reference, read_archived_rollout
from .ppo_behavior_replay import state_signature
from .ppo_clipping_updates import ClippingObserver
from .ppo_confirmation_common import read_json
from .ppo_late_protocol import (BOUNDARIES, CONTROL_RUN, DIAGNOSTIC, HASH_SEED, checkpoint_hashes, checkpoints_for,
                                controls_and_evaluations, historical_plan)
from .ppo_late_weighting import LateEnv, LateObserver, LatePPO, temporal_weights, update_digest
from .ppo_observation_panel import WallProbe
from .ppo_progressive_training import ProgressiveLog, ProgressivePPO, restore_continuation, restore_rng, resumed_workers, rng_state
from .ppo_selective_updates import training_state
from .ppo_update_trace import fingerprint
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import RUN, check_space, require_live_csv


TAPE = DIAGNOSTIC.parent / "update-equivalence-validated-20261203" / "step-15368704"
BUDGET = 8192


def digest_pickle(value):
    return sha256(pickle.dumps(value, protocol=5)).hexdigest()


class DiagnosticEnv(LateEnv):
    def step(self, action):
        sim = self.unwrapped.episode.sim
        whip = sim.progression.inventory["HorizontalSlash"]
        x, y = sim.player.x, sim.player.y
        before = {"seed": sim.seed, "enemy_count": len(sim.enemies), "whip_level": whip.level,
                  "enemies_within_1u": sum((enemy.x - x)**2 + (enemy.y - y)**2 <= 1 for enemy in sim.enemies),
                  "hp_before": sim.player.hp, "max_hp_before": sim.player.max_hp}
        probe = WallProbe(sim)
        with patch.object(sim, "_clip_player_at_walls", probe):
            observation, reward, terminated, truncated, info = super().step(action)
        info["diagnostics"] = {**before, "full_wall_ticks": probe.full, "partial_wall_ticks": probe.partial,
                               "blocked": bool(probe.full or probe.partial)}
        return observation, reward, terminated, truncated, info


def rng_signature(state):
    python, numpy, pytorch = state
    return {"python": digest_pickle(python), "numpy": [numpy[0], fingerprint(numpy[1]), *numpy[2:]],
            "torch": fingerprint(pytorch)}


def worker_signature(payload):
    env, rng = pickle.loads(payload)
    episode = env.unwrapped.episode
    # Cópias locais para o hash. A iteração do frozenset pode mudar num round-trip de pickle.
    for spec in (episode._base_config.encounter, episode.sim.cfg.encounter, episode.sim.encounter.spec):
        object.__setattr__(spec, "relocation_kinds", tuple(sorted(spec.relocation_kinds)))
    seeded = env.env
    return {"physics": state_signature(episode, None), "worker_rng": rng_signature(rng),
            "gym_rng_sha256": digest_pickle(None if env.unwrapped._np_random is None
                                            else env.unwrapped._np_random.bit_generator.state),
            "seed_cursor": seeded.cursor, "domain": seeded.domain_episode,
            "domain_counts": seeded.domain_counts, "monitor_rewards_sha256": digest_pickle(env.rewards)}


def snapshot_boundaries(plan, digest, poll):
    rows = {}
    for label, arm, number in BOUNDARIES:
        checkpoint, progress = checkpoints_for(arm, plan, digest, poll)[number]
        saved = pickle.loads(zlib.decompress((checkpoint.directory / CONTINUATION_FILE).read_bytes()))
        states = [pickle.loads(data)[0].unwrapped.episode.sim.t for data in saved["workers"]]
        if ((label == "early" and sum(t < 120 for t in states) <= len(states) / 2)
                or (label == "late" and max(states) < 300)):
            raise ValueError(f"O checkpoint não cobre a condição {label}")
        rows[label] = (arm, number, checkpoint, progress, saved, states)
    return rows


class ScalarCapture(BaseCallback):
    def __init__(self, vec, waves, poll):
        super().__init__()
        self.vec, self.waves, self.poll = vec, waves, poll

    def _on_rollout_start(self):
        self.rows, self.terminals, self.actions, self.raw, self.dones = [], [], [], [], []
        self.inputs = []
        self.previous_observation = self.model._last_obs
        self.initial_starts = self.previous_starts = self.model._last_episode_starts.copy()
        # O reset_info interno do subprocesso só volta a ser preenchido após um reset natural.
        self.domains = self.vec.get_attr("domain_episode")

    def _on_step(self):
        self.poll()
        actions, rewards, dones, infos, observations = (self.locals[key] for key in
                                                         ("actions", "rewards", "dones", "infos", "new_obs"))
        np.testing.assert_array_equal(self.previous_observation, self.model._last_obs)
        np.testing.assert_array_equal(actions, [info["action"] for info in infos])
        rows, terminals = [], []
        for rank, info in enumerate(infos):
            start, finish = info["start_time_s"], info["time_s"]
            cursor, nominal = info["training_episode"]
            domain = self.domains[rank]
            terminated = bool(dones[rank]) and not info["TimeLimit.truncated"]
            truncated = bool(info["TimeLimit.truncated"])
            if (start < 0 or abs(start + info["active_s"] - finish) > EPS
                    or (rank, cursor, nominal, info["diagnostics"]["seed"]) != (
                        domain["worker"], domain["episode_cursor"], domain["original"], domain["scenario_seed"])
                    or (terminated or truncated) != (info["termination"] is not None)
                    or (self.previous_starts[rank] and start != 0.0)):
                raise ValueError("Metadados pré-ação, domínio, relógio ou terminal incompatíveis")
            if self.rows:
                prior = self.rows[-1][rank]
                expected = 0.0 if self.previous_starts[rank] else prior["end_s"]
                if start != expected:
                    raise ValueError("O tempo pré-ação divergiu da decisão anterior no mesmo worker")
            terminal = None
            if truncated:
                with torch.no_grad():
                    tensor = self.model.policy.obs_to_tensor(info["terminal_observation"])[0]
                    terminal = float(self.model.policy.predict_values(tensor).flatten()[0])
            if dones[rank]:
                self.domains[rank] = self.vec.reset_infos[rank]["domain_episode"]
            row = {"worker": rank, "step_in_rollout": len(self.rows), "episode_cursor": cursor,
                   "domain": "nominal" if nominal else "randomized", "multipliers": domain["physics"],
                   "start_s": start, "end_s": finish, "wave": min(bisect_right(self.waves, start + EPS) + 1, len(self.waves)),
                   "action": int(actions[rank]), "ticks": info["ticks"], "active_s": info["active_s"],
                   "hp_after": info["hp"], "hp_lost": info["hp_lost"], "xp": info["xp_collected"], "kills": info["kills"],
                   "reward_components": info["reward_components"], "termination": info["termination"],
                   "terminated": terminated, "truncated": truncated, **info["diagnostics"]}
            rows.append(row)
            terminals.append(terminal)
        self.rows.append(rows)
        self.terminals.append(terminals)
        self.actions.append(actions.copy())
        self.inputs.append(fingerprint(self.model._last_obs))
        self.raw.append(rewards.copy())
        self.dones.append(dones.copy())
        self.previous_observation, self.previous_starts = observations, dones.copy()
        return True

    def _on_rollout_end(self):
        self.last_values = self.locals["values"].detach().numpy().reshape(-1).copy()

    def finish(self, model, rng):
        buffer = model.rollout_buffer
        raw, dones = np.asarray(self.raw), np.asarray(self.dones)
        np.testing.assert_array_equal(buffer.actions[:, :, 0], self.actions)
        if [fingerprint(obs) for obs in buffer.observations] != self.inputs:
            raise ValueError("As observações gravadas divergem dos tensores pré-ação")
        np.testing.assert_array_equal(buffer.episode_starts[0], self.initial_starts)
        np.testing.assert_array_equal(buffer.episode_starts[1:], dones[:-1])
        reward_check = np.asarray([[sum(row["reward_components"].values()) for row in rows] for rows in self.rows])
        np.testing.assert_array_equal(reward_check.astype(raw.dtype), raw)
        values = buffer.values
        recomputed = raw.copy()
        effective_next = np.vstack((values[1:], self.last_values)).astype(np.float64)
        effective_next[dones] = 0
        for t, rows in enumerate(self.rows):
            for worker, row in enumerate(rows):
                terminal = self.terminals[t][worker]
                if terminal is not None:
                    recomputed[t, worker] += model.gamma * np.float32(terminal)
                    effective_next[t, worker] = terminal
        np.testing.assert_allclose(buffer.rewards, recomputed, rtol=1e-7, atol=1e-7)
        advantage, returns = gae_reference(recomputed, values, dones, self.last_values, model.gamma, model.gae_lambda)
        np.testing.assert_allclose(buffer.advantages, advantage, rtol=3e-5, atol=1.5e-4)
        np.testing.assert_allclose(buffer.returns, returns, rtol=3e-5, atol=1.5e-4)
        times = np.asarray([[row["start_s"] for row in rows] for rows in self.rows])
        cursors = np.asarray([[row["episode_cursor"] for row in rows] for rows in self.rows])
        context = np.asarray([[(row["wave"] - 1, row["hp_lost"] > 0, row["xp"] > 0, row["kills"] > 0,
                                row["domain"] == "randomized") for row in rows] for rows in self.rows], dtype=np.int32)
        eligible, weights = temporal_weights(times)
        state = np.random.RandomState()
        state.set_state(rng[1])
        flat_adv = buffer.swap_and_flatten(buffer.advantages).ravel()
        batches = []
        for epoch in range(1, model.n_epochs + 1):
            order = state.permutation(weights.size)
            for slot, start in enumerate(range(0, len(order), model.batch_size), 1):
                indices = order[start:start + model.batch_size]
                sample = torch.from_numpy(flat_adv[indices])
                batches.append({"epoch": epoch, "minibatch": slot, "indices": indices.tolist(),
                                "advantage_mean": float(sample.mean()), "advantage_sample_std": float(sample.std())})
        rows = []
        for worker in range(weights.shape[1]):
            for t in range(weights.shape[0]):
                row = self.rows[t][worker]
                row.update(flat_index=worker * weights.shape[0] + t, eligible=bool(eligible[t, worker]),
                           weight=float(weights[t, worker]), env_reward=float(raw[t, worker]),
                           buffer_reward=float(buffer.rewards[t, worker]), value=float(values[t, worker]),
                           next_value=float(effective_next[t, worker]), terminal_value=self.terminals[t][worker],
                           td=float(raw[t, worker] + model.gamma * effective_next[t, worker] - values[t, worker]),
                           advantage=float(buffer.advantages[t, worker]), value_target=float(buffer.returns[t, worker]),
                           old_log_prob=float(buffer.log_probs[t, worker]))
                rows.append(row)
        report = {"rows": rows, "minibatches": batches, "decisions": len(rows), "eligible": int(eligible.sum()),
                  "relative_late_weight": float(weights[eligible].sum() / weights.size),
                  "weight_min": float(weights.min()), "weight_max": float(weights.max()),
                  "weight_mean": float(weights.mean()), "true_terminals": sum(row["terminated"] for row in rows),
                  "truncations": sum(row["truncated"] for row in rows), "gae_max_error": float(np.abs(advantage - buffer.advantages).max()),
                  "fingerprints": {key: fingerprint(getattr(buffer, key)) for key in BUFFER_FIELDS}}
        return report, (times, cursors, context, len(self.waves)), [row["indices"] for row in batches]


def update_copy(checkpoint, raw, shape, rng, indices, scratch, poll, *, weighted=False, diagnostics=True,
                aggregates=True):
    model = load_checkpoint_model(checkpoint, LatePPO if weighted else ProgressivePPO, force_reset=False)
    before = training_state(model)
    model.num_timesteps += model.n_steps * model.n_envs
    model.set_logger(configure(None, []))
    buffer = model.rollout_buffer
    copy_rollout(raw, buffer)
    records, observed_indices, auxiliary = [], [], {}
    observer_type = LateObserver if weighted else ClippingObserver
    observer = model.observer = observer_type(model, poll, records.append, mode="global", collection_seed=None,
                                             first_path=scratch / "first.json")
    times, cursors, context, observer.wave_count = shape
    observer.rollout_context = context
    if weighted:
        observer.set_temporal(times, cursors, [])
        if not aggregates:
            observer.actor_terms = lambda *args: None
            observer._rollout_details = lambda before: ClippingObserver._rollout_details(observer, before)
    ref_samples, ref_actions = buffer._get_samples, model.policy.evaluate_actions
    backward = torch.Tensor.backward
    first_expected_loss = None
    weight_by_index = temporal_weights(times)[1].T.ravel() if weighted else np.ones(times.size)
    flat = {key: buffer.swap_and_flatten(getattr(buffer, key)) for key in BUFFER_FIELDS} if diagnostics else None

    def sample(selected, env=None):
        batch = ref_samples(selected, env)
        if diagnostics:
            for key, observed in (("actions", batch.actions), ("log_probs", batch.old_log_prob),
                                  ("advantages", batch.advantages), ("observations", batch.observations)):
                np.testing.assert_array_equal(observed.numpy().reshape(flat[key][selected].shape), flat[key][selected])
            observed_indices.append(selected.tolist())
        return batch

    def actions(obs, actions):
        nonlocal first_expected_loss
        value, log_prob, entropy = ref_actions(obs, actions)
        if not auxiliary:
            with torch.no_grad():
                batch_indices = np.asarray(observed_indices[-1])
                returns = torch.from_numpy(flat["returns"][batch_indices].ravel())
                value_loss, entropy_loss = F.mse_loss(returns, value.flatten()), -entropy.mean()
                auxiliary.update(value_loss=float(value_loss), entropy_loss=float(entropy_loss))
                old_log = torch.from_numpy(flat["log_probs"][batch_indices].ravel())
                adv = torch.from_numpy(flat["advantages"][batch_indices].ravel())
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ratio = (log_prob - old_log).exp()
                clip = model.clip_range(model._current_progress_remaining)
                chosen_ratio = torch.where(adv >= 0, ratio.clamp(max=1 + clip), ratio.clamp(min=1 - clip))
                w = torch.from_numpy(weight_by_index[batch_indices]).to(adv.dtype)
                first_expected_loss = -(adv * chosen_ratio * w).mean()
                first_expected_loss += model.ent_coef * entropy_loss + model.vf_coef * value_loss
        return value, log_prob, entropy

    def verify_backward(loss, *args, **kwargs):
        if len(observed_indices) == 1:
            torch.testing.assert_close(loss.detach(), first_expected_loss, atol=1e-7, rtol=1e-7)
        return backward(loss, *args, **kwargs)

    def verify_actor_terms(raw_terms, weighted_terms, advantages):
        indices = np.asarray(observed_indices[-1])
        weights = torch.from_numpy(weight_by_index[indices]).to(advantages.dtype)
        torch.testing.assert_close(weighted_terms, raw_terms * weights, rtol=0, atol=0)
        actor_terms(raw_terms, weighted_terms, advantages)

    if weighted and diagnostics:
        actor_terms = observer.actor_terms
        observer.actor_terms = verify_actor_terms

    restore_rng(rng)
    started = perf_counter()
    if diagnostics:
        with (patch.object(buffer, "_get_samples", sample), patch.object(model.policy, "evaluate_actions", actions),
              patch.object(torch.Tensor, "backward", verify_backward)):
            model.train()
        if observed_indices != indices:
            raise ValueError("Ordem dos minibatches incompatível com o stream arquivado")
    else:
        model.train()
    seconds = perf_counter() - started
    critic = {name for group, parameters in observer.components.items() if group.startswith("critic") for name in parameters}
    return {"before": before, "after": training_state(model), "update": records[0], "first": observer.first,
            "auxiliary": auxiliary, "rng_sha256": digest_pickle(rng_state()), "seconds": seconds}, observer, critic


def compare(checkpoint, buffer, shape, rng, indices, scratch, poll, *, neutral):
    with preserve_training_rng():
        native, n_observer, critic = update_copy(checkpoint, buffer, shape, rng, indices, scratch, poll)
        trial, t_observer, _ = update_copy(checkpoint, buffer, shape, rng, indices, scratch, poll, weighted=True)
        first_native, first_trial = (item["first"]["fingerprints"] for item in (native, trial))
        properties = {"weights_aligned_in_all_minibatches": True, "first_losses_match_independent_formula": True,
                      "same_initial_model_and_adam": native["before"] == trial["before"],
                      "same_first_minibatch": first_native["batch"] == first_trial["batch"],
                      "same_final_rng": native["rng_sha256"] == trial["rng_sha256"],
                      "same_value_and_entropy_first_minibatch": native["auxiliary"] == trial["auxiliary"],
                      "same_preclip_first_critic_gradients": all(first_native["grad_pre"][name] == first_trial["grad_pre"][name]
                                                                for name in critic)}
        if neutral:
            properties.update(identical_final_model_and_adam=native["after"] == trial["after"],
                              identical_update_metrics=update_digest(native["update"]) == update_digest(trial["update"]),
                              identical_first_optimizer_step=first_native == first_trial)
        else:
            properties.update(actor_gradient_changed=any(first_native["grad_pre"][name] != first_trial["grad_pre"][name]
                                                         for name in first_trial["grad_pre"].keys() - critic),
                              finite_global_clips=all(item["after"]["global"] <= .5 + 1e-6
                                                      for row in (native, trial) for item in row["update"]["minibatches"]))
        if not all(properties.values()):
            raise ValueError(f"Comparação numérica incompatível: {properties}")
        difference = t_observer._weight_delta(n_observer._weights(), t_observer.branches)
        return {"properties": properties, "native": native, "weighted": trial, "final_weight_difference": difference}


def benchmark(checkpoint, buffer, shape, rng, scratch, poll):
    names = ("native", "weighted_without_extra_aggregates", "weighted_with_aggregates")
    times = {name: [] for name in names}
    final = {name: [] for name in names}
    with preserve_training_rng():
        for i in range(3):
            for name in (*names[i:], *names[:i]):
                poll()
                row, _, _ = update_copy(checkpoint, buffer, shape, rng, [], scratch, poll, weighted=name != "native",
                                        diagnostics=False, aggregates=name != "weighted_without_extra_aggregates")
                times[name].append(row["seconds"])
                final[name].append(row["after"])
    # Retesta as mesmas operações usando os agregados completos, sem as capturas de auditoria por lote.
    return {"repetitions": 3, "seconds": times, "median_seconds": {name: median(values) for name, values in times.items()},
            "same_state_each_repetition": all(all(row == states[0] for row in states) for states in final.values()),
            "instrumentation_preserves_update": final[names[1]] == final[names[2]]}


def proof_of_control(control, comparison, first_rollout):
    native = comparison["native"]
    proof = {"first_rollout": first_rollout, "first_minibatch": native["first"]["fingerprints"],
             "historical_update_sha256": update_digest(native["update"]),
             "identical": all(comparison["properties"].values())}
    if (proof["first_rollout"] != control["first_rollout"] or proof["first_minibatch"] != control["first_minibatch"]
            or proof["historical_update_sha256"] != control["unit_update_sha256"][0]):
        raise ValueError("O rollout inicial ou a atualização unitária divergiu do controle arquivado")
    return proof


def frozen_buffer(buffer):
    return SimpleNamespace(**{key: getattr(buffer, key).copy() for key in BUFFER_FIELDS},
                           full=True, generator_ready=False, pos=buffer.pos)


def compare_archived(origin, checkpoint, control, scratch, thermal):
    arrays, collection, previous, hashes = read_archived_rollout(TAPE, replace(origin, directory=origin.directory.resolve()), thermal.poll)
    saved = pickle.loads(zlib.decompress((checkpoint.directory / CONTINUATION_FILE).read_bytes()))
    active = arrays["active_s"]
    times = np.vstack((np.zeros(active.shape[1]), np.cumsum(active, axis=0)[:-1]))
    shape = times.shape
    context = np.zeros((*shape, 5), dtype=np.int32)
    context[:, :, -1] = [not row["original"] for row in collection["episodes"]]
    cursors = np.broadcast_to([row["episode_cursor"] for row in collection["episodes"]], shape)
    buffer = SimpleNamespace(**{key: arrays[key] for key in BUFFER_FIELDS},
                             full=True, generator_ready=False, pos=shape[0])
    result = compare(origin, buffer, (times, cursors, context, len(origin.config.waves)), saved["rng"],
                     [row["indices"] for row in previous["local_steps"]], scratch, thermal.poll, neutral=True)
    return proof_of_control(control, result, {key: fingerprint(arrays[key]) for key in BUFFER_FIELDS}), result, hashes


def replay_rollout(model, vec, callback, archived):
    """Restaura a fronteira com a fita de ações já obtida e confere o stream de ação."""
    shape = model.n_envs, model.n_steps
    actions = np.asarray([row["action"] for row in archived["rows"]], dtype=np.int64).reshape(shape).T
    original = vec.step
    step = 0

    def recorded(proposed):
        nonlocal step
        fixed = actions[step]
        np.testing.assert_array_equal(proposed, fixed, err_msg="A reprodução divergiu da ação arquivada")
        step += 1
        return original(fixed)

    with patch.object(vec, "step", recorded):
        complete = model.collect_rollouts(vec, callback, model.rollout_buffer, model.n_steps)
    if not complete or step != len(actions):
        raise ValueError("A reprodução não atingiu a fronteira congelada")


def partial_recovery_status(root):
    status = read_json(root / "summary.json")
    # A exceção ocorreu em on_rollout_start, antes de o segundo rollout enviar ações.
    # Uma reserva sem esta evidência não pode ser liberada por este mecanismo.
    if (status["status"], status["error"], status["decisions"], status["reserved_decisions"],
            set(status["rollouts"])) != ("failed", "'domain_episode'", 2048, 4096, {"A2/1"}):
        raise ValueError("O estado parcial não corresponde à interrupção pré-ação auditada")
    return status


def recover_partial(output, previous, status):
    if ((previous["source_sha256"], previous["unit_controls"], previous["historical_plan_sha256"]) !=
            (status["source_sha256"], status["unit_controls"], status["historical_plan_sha256"])
            or not previous["sources_unchanged"]
            or (output / "before-recovery.json").exists()):
        raise ValueError("A recuperação exige a mesma origem e a prova da sessão interrompida")
    for name, digest in previous["artifact_sha256"].items():
        if Path(name).name != name or _file_digest(output / name) != digest:
            raise ValueError("Um artefato prévio do diagnóstico mudou")
    atomic_json(output / "before-recovery.json", previous)
    status.update(decisions=previous["decisions"], reserved_decisions=previous["decisions"],
                  rollouts=previous["rollouts"], artifact_sha256=previous["artifact_sha256"])
    return read_json(output / previous["rollouts"]["A2/1"]["file"])


def collect_two(origin, case, plan, digest, output, scratch, status, thermal, *, replay=None):
    arm, number, checkpoint, progress, saved, start_times = case
    poll = thermal.poll
    started = perf_counter()
    with resumed_workers(checkpoint, poll, wrapper=DiagnosticEnv) as (seeds, vec, wrapped):
        model = load_checkpoint_model(checkpoint, ProgressivePPO, env=wrapped, force_reset=False)
        model.set_logger(configure(None, []))
        state = training_state(model)
        if state != progress["state"]:
            raise ValueError("Pesos, Adam ou contadores divergem da fronteira congelada")
        model.effective_ppo = plan["effective_ppo"]
        observer = model.observer = ClippingObserver(
            model, poll, lambda _: None, mode=plan["arms"][arm]["clip_mode"], first_path=scratch / "unused.json",
            collection_seed=None if plan["arms"][arm]["stream"] == 7123 else plan["arms"][arm]["stream"])
        log = ProgressiveLog(scratch, origin.manifest["scenario"], checkpoint.experiment, seeds, plan["parent_timesteps"],
                             perf_counter(), None, thermal, None, origin.manifest.get("geometry_migration"),
                             journal=None, stop_requested=lambda: False, arm=arm, plan=plan, digest=digest,
                             vec=vec, updates=None, previous=progress, show=lambda *_: None)
        restore_continuation(checkpoint, model, vec, log, observer)
        originals = [worker_signature(data) for data in saved["workers"]]
        actual = [worker_signature(data) for data in vec.env_method("continuation_state")]
        mismatch = {rank: [key for key in left if left[key] != right[key]]
                    for rank, (left, right) in enumerate(zip(originals, actual, strict=True)) if left != right}
        parent_rng_exact = rng_signature(rng_state()) == rng_signature(saved["rng"])
        action_rng_exact = np.array_equal(observer.collection_rng, saved["action_rng"])
        if mismatch or not parent_rng_exact or not action_rng_exact:
            raise ValueError(f"Restauração divergente em {arm}/{number}. Workers {mismatch}, RNG pai {parent_rng_exact}, "
                             f"RNG ações {action_rng_exact}.")
        ends = tuple(wave.end for wave in origin.config.waves)
        callback = ScalarCapture(vec, ends, poll)
        _, callback = model._setup_learn(2 * plan["rollout_transitions"], callback=callback, reset_num_timesteps=False)
        callback.on_training_start({}, {})
        for i in range(2):
            stride = plan["rollout_transitions"]
            recovering = replay is not None and i == 0
            if not recovering:
                if status["reserved_decisions"] + stride > BUDGET:
                    raise ValueError("O orçamento congelado de diagnósticos foi esgotado")
                status["reserved_decisions"] += stride
                atomic_json(output / "summary.json", status)
            step_started = perf_counter()
            if recovering:
                replay_rollout(model, wrapped, callback, replay)
            elif not model.collect_rollouts(wrapped, callback, model.rollout_buffer, model.n_steps):
                raise InterruptedError("Rollout diagnóstico incompleto")
            collect_seconds = perf_counter() - step_started
            update_rng = rng_state()
            data, metadata, indices = callback.finish(model, update_rng)
            if (data["decisions"] != stride or model.num_timesteps != state["timesteps"] + (i + 1) * stride
                    or training_state(model) != {**state, "timesteps": model.num_timesteps}):
                raise ValueError("A coleta congelada alterou os parâmetros ou excedeu o orçamento")
            if i == 0 and [row["start_s"] for row in data["rows"] if row["step_in_rollout"] == 0] != start_times:
                raise ValueError("O relógio inicial divergiu do snapshot publicado")
            if recovering:
                if data != replay:
                    raise ValueError("A reprodução da fronteira parcial divergiu da fita já publicada")
                first = frozen_buffer(model.rollout_buffer), metadata, update_rng, indices
                status["restoration_replay"] = {"archived_actions": stride, "new_decisions": 0,
                                                 "wall_seconds": collect_seconds, "exact": True}
                atomic_json(output / "summary.json", status)
                continue
            local = f"{arm}-rollout-{number + i + 1:03d}.json"
            atomic_json(output / local, data)
            key = f"{arm}/{number + i + 1}"
            status["rollouts"][key] = {
                "checkpoint": str(checkpoint.directory), "first_start_s_by_worker": [
                    row["start_s"] for row in data["rows"] if row["step_in_rollout"] == 0],
                "file": local, "decisions": stride, "collect_seconds": collect_seconds,
                **{k: data[k] for k in ("eligible", "relative_late_weight", "weight_min", "weight_mean", "weight_max",
                                        "true_terminals", "truncations", "gae_max_error")},
                "weights_adam_unchanged": True,
            }
            status["decisions"] += stride
            status["artifact_sha256"][local] = _file_digest(output / local)
            atomic_json(output / "summary.json", status)
            print(f"{key} | {data['eligible']}/{stride} decisões a partir de 300 s | "
                  f"{collect_seconds:.2f} s | CPU {thermal.current_c:.1f} °C", flush=True)
            if i == 0:
                first = frozen_buffer(model.rollout_buffer), metadata, update_rng, indices
        callback.on_training_end()
    return first, {"checkpoint": str(checkpoint.directory), "workers": originals,
                   "parent_rng": rng_signature(saved["rng"]), "action_rng": fingerprint(saved["action_rng"]), "restored_exactly": True,
                   "wall_seconds": perf_counter() - started}



def diagnose(output, thermal, *, archived_only=False, recovery=None):
    started = perf_counter()
    poll = thermal.poll
    origin, plan, digest, _, archived = historical_plan()
    controls, _, sources = controls_and_evaluations(plan, digest, archived, poll)
    a1, _ = checkpoints_for("A1", plan, digest, poll)[0]
    cases = snapshot_boundaries(plan, digest, poll) if not archived_only else {}
    for arm, _, checkpoint, _, _, _ in cases.values():
        sources.update(checkpoint_hashes(checkpoint, continuation=True))
        sources.update({str(CONTROL_RUN / arm / "updates.jsonl"): _file_digest(CONTROL_RUN / arm / "updates.jsonl")})
    check_space(output, 256 * 1024**2)
    require_live_csv(thermal)
    with TemporaryDirectory(prefix="late-diagnostic-", dir=output) as temporary:
        scratch = Path(temporary)
        if recovery is None:
            proof, comparison, hashes = compare_archived(origin, a1, controls["C1"], scratch, thermal)
            atomic_json(output / "A1-unit-update.json", comparison)
        else:
            proof = recovery["unit_controls"]["C1"]
            hashes = {name: _file_digest(TAPE / name) for name in ("collection.json", "rollout.npz", "updates.json")}
        sources.update({str(TAPE / name): value for name, value in hashes.items()})
        sources.update({str(TAPE.parent / "results.json"): _file_digest(TAPE.parent / "results.json")})
        if archived_only:
            print("A1 | oito hashes de coleta, primeiro Adam e métricas dos 32 passos conferidos", flush=True)
            return
        status = {"format_version": 1, "status": "running", "historical_plan_sha256": digest,
                  "versions": runtime_versions(), "unit_controls": {"C1": proof}, "budget": BUDGET,
                  "reserved_decisions": 0, "decisions": 0, "rollouts": {}, "restoration": {},
                  "artifact_sha256": {"A1-unit-update.json": _file_digest(output / "A1-unit-update.json")},
                  "source_sha256": sources}
        prior = None
        if recovery is not None:
            prior = recover_partial(output, recovery, status)
        try:
            samples, scratch_files = {}, []
            for label, case in cases.items():
                samples[label], status["restoration"][label] = collect_two(
                    origin, case, plan, digest, output, scratch, status, thermal, replay=prior if label == "early" else None)
                # Guarda só os dois buffers usados na comparação enquanto a validação estiver em curso.
                file = output / f".{label}-pending-update.pkl"
                with file.open("xb") as stream:
                    pickle.dump(samples[label], stream, protocol=5)
                scratch_files.append(file)
            checkpoint = cases["early"][2]
            buffer, shape, rng, indices = samples["early"]
            result = compare(checkpoint, buffer, shape, rng, indices, scratch, poll, neutral=True)
            first = {key: fingerprint(getattr(buffer, key)) for key in BUFFER_FIELDS}
            status["unit_controls"]["C2"] = proof_of_control(controls["C2"], result, first)
            atomic_json(output / "A2-unit-update.json", result)
            status["artifact_sha256"]["A2-unit-update.json"] = _file_digest(output / "A2-unit-update.json")

            checkpoint = cases["late"][2]
            buffer, shape, rng, indices = samples["late"]
            if not temporal_weights(shape[0])[0].any():
                raise ValueError("O primeiro rollout tardio não cobriu casos elegíveis. Revise a cobertura, sem ampliar a coleta.")
            result = compare(checkpoint, buffer, shape, rng, indices, scratch, poll, neutral=False)
            arm, number = cases["late"][:2]
            original = (CONTROL_RUN / arm / "updates.jsonl").read_bytes().splitlines()[number]
            native = result["native"]["update"]
            context_equal = ([batch["situation"] for batch in native["minibatches"]] ==
                             [batch["situation"] for batch in json.loads(original)["minibatches"]])
            if not context_equal:
                raise ValueError("A composição dos minibatches não reproduziu a primeira coleta tardia arquivada")
            result["properties"]["archived_late_context_identical"] = context_equal
            result["benchmark"] = benchmark(checkpoint, buffer, shape, rng, scratch, poll)
            if not result["benchmark"]["instrumentation_preserves_update"] or not result["benchmark"]["same_state_each_repetition"]:
                raise ValueError("A instrumentação alterou a atualização sem modificar a ponderação")
            atomic_json(output / "mixed-update.json", result)
            status["mixed_test"] = {"properties": result["properties"], "benchmark": result["benchmark"]}
            status["artifact_sha256"]["mixed-update.json"] = _file_digest(output / "mixed-update.json")
            if status["decisions"] != BUDGET:
                raise ValueError("Quantidade de decisões congeladas inesperada")
            status["status"] = "completed"
            for file in scratch_files:
                file.unlink()
        except BaseException as exc:
            status.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError, ThermalStop))
                          else "failed", error=str(exc))
            raise
        finally:
            status["sources_unchanged"] = all(_file_digest(Path(name)) == value for name, value in sources.items())
            if not status["sources_unchanged"]:
                status["status"] = "failed"
            status.update(thermal=thermal.summary(), wall_seconds=perf_counter() - started)
            atomic_json(output / "summary.json", status)
    if not status["sources_unchanged"]:
        raise ValueError("Uma origem arquivada mudou durante o diagnóstico")
    print(f"{status['decisions']} decisões congeladas e comparações salvas em {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIAGNOSTIC)
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--archived-only", action="store_true", help="Confere A1 sem abrir workers ou coletar decisões")
    modes.add_argument("--recover", action="store_true", help="Recupera a interrupção pré-ação no segundo rollout de A2")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED} antes de chamar o Python")
    root = args.output.resolve()
    if root.parent != DIAGNOSTIC.parent.resolve() or (root.exists() and not args.recover):
        parser.error("Use um diretório de diagnóstico novo em reports/ppo-policy-diagnostics")
    if not args.archived_only and not args.recover and DIAGNOSTIC.exists():
        parser.error("Já existe uma tentativa da coleta de 8.192 decisões. Consulte seu resumo e preserve o orçamento.")
    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    with writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN), writer_lock(CONTROL_RUN):
        if args.recover:
            previous = partial_recovery_status(root)
        else:
            root.mkdir()
            previous = None
        diagnose(root, thermal, archived_only=args.archived_only, recovery=previous)


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        raise SystemExit(f"Proteção térmica PPO. Motivo {exc}. Confira a leitura do HWiNFO.") from exc
