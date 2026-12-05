"""Ponderação do objetivo do ator em um protocolo V4 isolado."""

from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
from time import perf_counter
from unittest.mock import patch

from gymnasium.spaces import Discrete
import numpy as np
import torch
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F

from .ppo_clipping_updates import ClippingObserver
from .ppo_progressive_training import ContinuationEnv, ProgressiveLog, ProgressivePPO
from .ppo_selective_updates import training_state


LATE_S = 300.0
MULTIPLIER = 2.0
CONTROL_PREFIX = 8
STEP_TOTALS = ("active_s", "xp_collected", "kills", "hp_lost")


def temporal_weights(start_times):
    times = np.asarray(start_times, dtype=np.float64)
    if not times.size or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Tempos pré-ação inválidos")
    eligible = times >= LATE_S
    raw = np.where(eligible, MULTIPLIER, 1.0)
    return eligible, raw / raw.mean()


def surrogate_terms(advantages, ratio, clip_range, weights):
    terms = torch.min(advantages * ratio, advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range))
    return terms, terms * weights


def update_digest(row):
    data = {key: value for key, value in row.items() if key != "temporal"}
    # Situações são telemetria, com cobertura parcial na fita reutilizada de A1.
    data["minibatches"] = [{key: value for key, value in batch.items() if key != "situation"}
                           for batch in row["minibatches"]]
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class LateEnv(ContinuationEnv):
    def step(self, action):
        start = self.unwrapped.episode.sim.t
        observation, reward, terminated, truncated, info = super().step(action)
        info["start_time_s"] = start
        return observation, reward, terminated, truncated, info


class LateObserver(ClippingObserver):
    def set_temporal(self, times, cursors, episodes, *, outcomes=None):
        buffer = self.model.rollout_buffer
        shape = (buffer.buffer_size, buffer.n_envs)
        if times.shape != shape or cursors.shape != shape or self.rollout_context.shape[:2] != shape:
            raise ValueError("Tempos, episódios ou ondas não correspondem às linhas do buffer")
        self.times, self.cursors = times, cursors
        self.eligible, self.weights = temporal_weights(times)
        self.episodes, self.outcomes = episodes, outcomes

    @contextmanager
    def _batch_scope(self):
        buffer = self.model.rollout_buffer
        if self.weights.shape != buffer.advantages.shape or buffer.generator_ready:
            raise ValueError("A ponderação exige o rollout bruto completo")
        self.raw_advantages = buffer.advantages.copy()
        waves = self.rollout_context[:, :, 0]
        varied = self.rollout_context[:, :, -1]
        # Estrato conjunto, com elegibilidade separada até numa onda de fronteira.
        group_ids = waves * 4 + varied * 2 + self.eligible
        weights = buffer.swap_and_flatten(self.weights).ravel()
        groups = buffer.swap_and_flatten(group_ids).ravel()
        self.group_ids = group_ids
        self.batch_totals = np.zeros((5, self.wave_count * 4))
        with super()._batch_scope():
            sample = buffer._get_samples

            def get_samples(indices, env=None):
                batch = sample(indices, env)
                self.batch_weights = torch.from_numpy(weights[indices].astype(batch.advantages.numpy().dtype))
                self.batch_groups = groups[indices]
                return batch

            with patch.object(buffer, "_get_samples", get_samples):
                yield

    def actor_terms(self, raw, weighted, advantages):
        values = (raw, weighted, advantages)
        raw, weighted, advantages = (item.detach().numpy() for item in values)
        for output, per_sample in zip(self.batch_totals, (raw, weighted, np.abs(weighted),
                                                         advantages, np.square(advantages)), strict=True):
            output += np.bincount(self.batch_groups, weights=per_sample, minlength=len(output))

    def _rollout_details(self, before):
        details = super()._rollout_details(before)
        count = int(self.eligible.sum())
        per_stratum = {}
        for group in np.unique(self.group_ids):
            mask = self.group_ids == group
            n = int(mask.sum())
            by_epochs = n * self.model.n_epochs
            advantages = self.raw_advantages[mask]
            raw, weighted, abs_weighted, adv_sum, adv_sq = self.batch_totals[:, group]
            wave = int(group // 4 + 1)
            domain = "randomized" if group % 4 >= 2 else "nominal"
            eligible = bool(group % 2)
            key = f"wave_{wave}/{domain}/{'late' if eligible else 'early'}"
            per_stratum[key] = {
                "wave": wave, "domain": domain, "eligible": eligible, "decisions": n,
                "weight_sum": float(self.weights[mask].sum()),
                "advantage": {"mean": float(advantages.mean()), "std": float(advantages.std()),
                              "p05_p50_p95": np.quantile(advantages, (.05, .50, .95)).tolist(),
                              "positive_fraction": float((advantages > 0).mean())},
                "normalized_advantage": {"mean": float(adv_sum / by_epochs),
                                         "std": float(np.sqrt(max(0, adv_sq / by_epochs - (adv_sum / by_epochs)**2)))},
                "actor_loss_term_sum": {"unit": float(-raw), "weighted": float(-weighted),
                                        "absolute_weighted": float(abs_weighted)},
                "actor_loss_mean_contribution": float(-weighted / (self.weights.size * self.model.n_epochs)),
            }
        episodes = []
        varied = self.rollout_context[:, :, -1]
        for rank in range(self.weights.shape[1]):
            cursors = self.cursors[:, rank]
            for cursor in np.unique(cursors):
                selected = cursors == cursor
                mask = selected & self.eligible[:, rank]
                if mask.any():
                    episodes.append({"worker": rank, "episode_cursor": int(cursor), "late_decisions": int(mask.sum()),
                                     "first_late_s": float(self.times[mask, rank].min()),
                                     "last_late_s": float(self.times[mask, rank].max()),
                                     "domain": "randomized" if varied[selected, rank][0] else "nominal"})
        domains = defaultdict(list)
        for episode in self.episodes:
            domain = episode["domain_episode"]
            domains["nominal" if domain["original"] else "randomized"].append(episode)
        finished = {domain: {"n": len(rows), "deaths": sum(row["termination"] == "death" for row in rows),
                             **{f"{key}_sum": sum(row[key] for row in rows)
                                for key in ("time_s", "xp_collected", "kills", "hp_lost", "return")}}
                    for domain, rows in domains.items()}
        total = self.weights.size
        details["temporal"] = {
            "decisions": total, "eligible": count, "empty": count == 0, "eligible_fraction": count / total,
            "relative_late_weight": float(self.weights[self.eligible].sum() / total),
            "weight_mean": float(self.weights.mean()),
            "nominal_weight_sum": float(self.weights[self.rollout_context[:, :, -1] == 0].sum()),
            "randomized_weight_sum": float(self.weights[self.rollout_context[:, :, -1] != 0].sum()),
            "strata": per_stratum, "late_episodes_by_worker": episodes, "completed_episodes": finished,
        }
        if self.outcomes is not None:
            details["temporal"]["transition_totals"] = self.outcomes
        return details



class LatePPO(ProgressivePPO):
    """Rotina restrita ao PPO discreto de SB3 2.7.1 congelado no plano."""

    def train(self):
        observer = self.observer
        if observer is None or observer.mode != "global":
            raise ValueError("A ponderação exige o observador e o clipping global")
        if (not isinstance(self.action_space, Discrete) or self.use_sde or not self.normalize_advantage
                or self.clip_range_vf is not None or self.target_kl is not None):
            raise ValueError("O protocolo de ponderação não cobre esta variante de PPO")
        self.session_rollouts += 1
        with observer.observe():
            started = perf_counter()
            self._train_weighted(observer)
            self.optimization_seconds += perf_counter() - started
        if self.after_update is not None:
            self.after_update()

    def _train_weighted(self, observer):
        # Ordem, normalização por minibatch, losses auxiliares e métricas do PPO.train do SB3 2.7.1.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        pg_losses, value_losses, entropy_losses, clip_fractions = [], [], [], []
        for _ in range(self.n_epochs):
            approx_kl_divs = []
            for batch in self.rollout_buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions.long().flatten())
                advantages = batch.advantages
                if len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - batch.old_log_prob)
                terms, weighted = surrogate_terms(advantages, ratio, clip_range, observer.batch_weights)
                policy_loss = -weighted.mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(torch.mean((torch.abs(ratio - 1) > clip_range).float()).item())
                value_loss = F.mse_loss(batch.returns, values.flatten())
                value_losses.append(value_loss.item())
                entropy_loss = -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                with torch.no_grad():
                    log_ratio = log_prob - batch.old_log_prob
                    approx_kl_divs.append(torch.mean((torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy())
                    observer.actor_terms(terms, weighted, advantages)
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
        metrics = {"entropy_loss": np.mean(entropy_losses), "policy_gradient_loss": np.mean(pg_losses),
                   "value_loss": np.mean(value_losses), "approx_kl": np.mean(approx_kl_divs),
                   "clip_fraction": np.mean(clip_fractions), "loss": loss.item(),
                   "explained_variance": explained_variance(self.rollout_buffer.values.flatten(),
                                                           self.rollout_buffer.returns.flatten())}
        for key, value in metrics.items():
            self.logger.record(f"train/{key}", value)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)


class LateLog(ProgressiveLog):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        control = self.plan["controls"][self.arm]
        self.matching_rollout = control["first_rollout"]
        self.control = control

    def _on_training_start(self):
        super()._on_training_start()
        observer = self.model.observer
        record = observer.record

        def checked(row):
            rollout = (row["timesteps"] - self.initial_step) // self.plan["rollout_transitions"]
            prefix = self.control["unit_update_sha256"]
            if 1 <= rollout <= len(prefix):
                if row["temporal"]["eligible"] or update_digest(row) != prefix[rollout - 1]:
                    raise ValueError(f"{self.arm} divergiu do controle no rollout sem ponderação {rollout}")
                if rollout == 1 and observer.first["fingerprints"] != self.control["first_minibatch"]:
                    raise ValueError(f"{self.arm} divergiu do Adam de referência no primeiro minibatch")
                if rollout == len(prefix) and training_state(self.model) != self.control["unit_prefix_final"]:
                    raise ValueError(f"{self.arm} divergiu dos pesos ou Adam do controle no prefixo comum")
            record(row)

        observer.record = checked

    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.times, self.cursors = [], []
        self.episode_offset = len(self.episodes)
        self.outcomes = dict.fromkeys(STEP_TOTALS, 0)

    def _on_step(self):
        infos = self.locals["infos"]
        self.times.append([row["start_time_s"] for row in infos])
        self.cursors.append([row["training_episode"][0] for row in infos])
        for key in STEP_TOTALS:
            self.outcomes[key] += sum(row[key] for row in infos)
        return super()._on_step()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        self.model.observer.set_temporal(np.asarray(self.times), np.asarray(self.cursors),
                                         self.episodes[self.episode_offset:], outcomes=self.outcomes)
