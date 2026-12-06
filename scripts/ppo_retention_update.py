"""KL seletiva no ator, sobre amostras da coleta corrente do PPO V4."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from math import sqrt
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from vs_sim.research.checkpoint import load_checkpoint_model, read_checkpoint
from vs_sim.research.policy_panel import preserve_training_rng

from .ppo_curriculum_training import CurriculumLog, CurriculumObserver, CurriculumWorker, curriculum_worker
from .ppo_progressive_training import ProgressivePPO
from .ppo_update_trace import _squared_norm, fingerprint
from .run_ppo_selective_experiment import BUFFER_FIELDS


COEFFICIENT = .01
EARLY_S = 120.0
DIAGNOSTIC_EVERY = 8


def eligible_observations(times):
    times = np.asarray(times, dtype=np.float64)
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Relógio absoluto pré-ação inválido")
    return times < EARLY_S


def actor_network(policy):
    if (policy.share_features_extractor or policy.action_space.n != 9
            or len(policy.observation_space.shape) != 1 or policy.device.type != "cpu"):
        raise ValueError("A KL seletiva exige o ator V4 discreto em CPU")
    return nn.Sequential(policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net)


def actor_digest(actor):
    return sha256(json.dumps({name: fingerprint(p) for name, p in actor.state_dict().items()},
                             sort_keys=True).encode()).hexdigest()


def log_probabilities(logits):
    return torch.log_softmax(logits.to(torch.float64), dim=-1)


def kl_terms(logits, reference_logp, mask, coefficient):
    """KL(ref || atual) e derivada em relação aos logits do minibatch inteiro."""
    current = log_probabilities(logits[mask])
    reference_logp = reference_logp[mask]
    ref_prob = reference_logp.exp()
    terms = (ref_prob * (reference_logp - current)).sum(dim=-1)
    gradient = torch.zeros_like(logits)
    gradient[mask] = ((current.exp() - ref_prob) * (coefficient / len(logits))).to(logits.dtype)
    return terms, gradient


def reference_cache(actor, buffer, eligible, batch_size, poll):
    """Usa (worker, tempo), a mesma ordem canônica de RolloutBuffer.get."""
    mask = buffer.swap_and_flatten(eligible).ravel()
    cache = torch.zeros((mask.size, 9), dtype=torch.float64)
    indices = np.flatnonzero(mask)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            poll()
            batch = indices[start:start + batch_size]
            worker, time = np.divmod(batch, buffer.buffer_size)
            obs = torch.from_numpy(buffer.observations[time, worker]).float()
            cache[batch] = log_probabilities(actor(obs))
    return mask, cache


def gradient_comparison(ppo, regularizer):
    ppo_sq = sum(_squared_norm(g) for g in ppo)
    kl_sq = sum(_squared_norm(g) for g in regularizer)
    dot = sum(float((a.detach().double() * b.detach().double()).sum()) for a, b in zip(ppo, regularizer, strict=True))
    scale = sqrt(ppo_sq * kl_sq)
    return {"ppo_actor_l2": sqrt(ppo_sq), "kl_actor_l2": sqrt(kl_sq),
            "kl_to_ppo": sqrt(kl_sq / ppo_sq) if ppo_sq else None,
            "cosine": max(-1.0, min(1.0, dot / scale)) if scale else None}


class RetentionWorker(CurriculumWorker):
    def step(self, action):
        time = self.unwrapped.episode.sim.t
        observation, reward, terminated, truncated, info = super().step(action)
        info["retention_start_s"] = time
        return observation, reward, terminated, truncated, info


def retention_worker(env, *, directory, digest, stream):
    return RetentionWorker(curriculum_worker(env, directory=directory, digest=digest, stream=stream).env)


def preserve_reset_infos(current, previous):
    # O processo do SB3 envia {} até o primeiro reset depois de desserializar o worker.
    return tuple(info or saved for info, saved in zip(current, previous, strict=True))


class RetentionObserver(CurriculumObserver):
    def __init__(self, *args, coefficient, start_step, reference_checkpoint, reference_sha256, **kwargs):
        super().__init__(*args, **kwargs)
        if coefficient not in (0, COEFFICIENT) or self.mode != "global" or self.model.max_grad_norm != .5:
            raise ValueError("Configuração de KL ou clipping fora do piloto")
        self.coefficient, self.start_step = coefficient, start_step
        self.reference_sha256 = reference_sha256
        self.reference_actor = None
        if coefficient:
            with preserve_training_rng():
                source = load_checkpoint_model(read_checkpoint(reference_checkpoint), ProgressivePPO)
                self.reference_actor = deepcopy(actor_network(source.policy)).eval().requires_grad_(False)
            self.verify_reference()

    def verify_reference(self):
        actor = self.reference_actor
        if actor is not None and (actor_digest(actor) != self.reference_sha256
                or any(module.training for module in actor.modules())
                or any(p.requires_grad or p.grad is not None for p in actor.parameters())):
            raise ValueError("O ator de referência deixou de estar congelado")

    @contextmanager
    def _batch_scope(self):
        model, buffer = self.model, self.model.rollout_buffer
        self.eligible = eligible_observations(self.start_times)
        if self.eligible.shape != (buffer.buffer_size, buffer.n_envs):
            raise ValueError("Relógios desalinhados com o rollout")
        self.gradient_probe = None
        self.cache_s = self.penalty_s = self.probe_s = 0.0
        self.kl_by_group = np.zeros(self.wave_count * 2)
        rollout = (model.num_timesteps - self.start_step) // self.eligible.size
        self.sample_gradient = rollout == 1 or rollout % DIAGNOSTIC_EVERY == 0
        with super()._batch_scope():
            if not self.coefficient or not self.eligible.any():
                yield
                return
            started = perf_counter()
            eligible, ref_logp = reference_cache(self.reference_actor, buffer, self.eligible, model.batch_size, self.poll)
            groups = buffer.swap_and_flatten(self.rollout_context[:, :, 0] * 2 +
                                             self.rollout_context[:, :, -1]).ravel()
            self.cache_s = perf_counter() - started
            get_samples = buffer._get_samples
            evaluate_actions = model.policy.evaluate_actions
            self.batch = None
            logits = None

            def sample(indices, env=None):
                if self.batch is not None:
                    raise ValueError("Minibatch anterior sem passagem pelo ator")
                batch = get_samples(indices, env)
                self.batch = batch, eligible[indices], ref_logp[indices], groups[indices]
                return batch

            def capture(_module, _inputs, output):
                nonlocal logits
                logits = output

            def evaluate(obs, actions):
                nonlocal logits
                if self.batch is None or obs is not self.batch[0].observations:
                    raise ValueError("As âncoras da coleta não acompanham o minibatch PPO")
                batch, mask, reference, group = self.batch
                self.batch = None
                logits = None
                values, log_prob, entropy = evaluate_actions(obs, actions)
                if mask.any():
                    started = perf_counter()
                    terms, grad = kl_terms(logits.detach(), reference, mask, self.coefficient)
                    self.kl_by_group += np.bincount(group[mask], weights=terms.numpy(), minlength=len(self.kl_by_group))
                    self.penalty_s += perf_counter() - started
                    if self.sample_gradient and self.gradient_probe is None:
                        start_probe = perf_counter()
                        self.gradient_probe = {"eligible": int(mask.sum()),
                                               **self._probe_gradients(batch, logits, log_prob, entropy, grad)}
                        self.probe_s += perf_counter() - start_probe
                    # Derivada aditiva da loss no último tensor do ator. O backward,
                    # o clipping e o Adam continuam no mesmo loop nativo do SB3.
                    logits.register_hook(lambda native: native + grad)
                return values, log_prob, entropy

            with (model.policy.action_net.register_forward_hook(capture),
                  patch.object(buffer, "_get_samples", sample),
                  patch.object(model.policy, "evaluate_actions", evaluate)):
                yield
            if self.batch is not None:
                raise ValueError("Minibatch final sem passagem pelo ator")

    def _probe_gradients(self, batch, logits, log_prob, entropy, grad):
        model = self.model
        advantages = batch.advantages
        if model.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = torch.exp(log_prob - batch.old_log_prob)
        clip = model.clip_range(model._current_progress_remaining)
        surrogate = -torch.minimum(advantages * ratio, advantages * ratio.clamp(1 - clip, 1 + clip)).mean()
        ppo = surrogate - model.ent_coef * entropy.mean()
        actor = tuple(self.branches["actor"].values())
        raw = torch.autograd.grad(ppo, actor, retain_graph=True)
        kl = torch.autograd.grad(logits, actor, grad_outputs=grad, retain_graph=True)
        return {"minibatch": self.completed % (model.n_epochs * self.eligible.size // model.batch_size) + 1,
                **gradient_comparison(raw, kl)}

    def _rollout_details(self, before):
        waves, varied = self.rollout_context[:, :, 0], self.rollout_context[:, :, -1]
        counts = np.bincount((waves * 2 + varied)[self.eligible], minlength=len(self.kl_by_group))
        eligible = int(counts.sum())
        decisions = int(self.eligible.size)
        total_terms = decisions * self.model.n_epochs
        strata = {}
        for i, count in enumerate(counts):
            if count:
                label = f"{i // 2 + 1}/{'randomized' if i % 2 else 'nominal'}"
                strata[label] = {"decisions": int(count), "kl_mean_nats": float(
                    self.kl_by_group[i] / (count * self.model.n_epochs)) if self.coefficient else None}
        return {**super()._rollout_details(before), "selective_kl": {
            "reference_actor_sha256": self.reference_sha256, "coefficient": self.coefficient,
            "decisions": decisions, "eligible": eligible, "eligible_fraction": eligible / decisions,
            "strata": strata, "kl_mean_full_nats": float(self.kl_by_group.sum() / total_terms) if self.coefficient else None,
            "penalty_mean_full": float(self.coefficient * self.kl_by_group.sum() / total_terms),
            "gradient_probe": self.gradient_probe, "reference_seconds": self.cache_s,
            "penalty_seconds": self.penalty_s, "probe_seconds": self.probe_s, "clock_seconds": self.clock_seconds,
            "neutral_buffer_sha256": self.neutral_buffer_sha256 if not self.coefficient else None}}


class RetentionLog(CurriculumLog):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.start_times = []
        self.clock_seconds = 0.0
        self.reset_cache = self.vec.reset_infos

    def _on_step(self):
        started = perf_counter()
        self.vec.reset_infos = self.reset_cache = preserve_reset_infos(self.vec.reset_infos, self.reset_cache)
        self.start_times.append([row["retention_start_s"] for row in self.locals["infos"]])
        self.clock_seconds += perf_counter() - started
        return super()._on_step()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        self.model.observer.start_times = np.asarray(self.start_times, dtype=np.float64)
        self.model.observer.clock_seconds = self.clock_seconds
        if not self.model.observer.coefficient:
            buffer = self.model.rollout_buffer
            self.model.observer.neutral_buffer_sha256 = {key: fingerprint(getattr(buffer, key)) for key in BUFFER_FIELDS}

    def save(self):
        self.model.observer.verify_reference()
        super().save()
