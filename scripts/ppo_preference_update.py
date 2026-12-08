"""Gradiente supervisionado do ator antes do clipping global do PPO nativo."""

from dataclasses import dataclass
from math import isfinite, sqrt
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .ppo_clipping_updates import ClippingObserver
from .ppo_progressive_training import ProgressiveLog
from .ppo_retention_update import actor_network, preserve_reset_infos
from .ppo_update_trace import _squared_norm


BATCH_STATES = 16
PREFERENCE_SEED = 20261208
MINIBATCHES = (1, 9, 17, 25)
TARGET_RATIO = .05


def preference_indices(n, stream, rollout, epoch):
    # Chave reproduzível a partir da fronteira publicada. Cada época tem um RNG próprio.
    rng = np.random.default_rng(np.random.SeedSequence((PREFERENCE_SEED, stream, rollout, epoch)))
    return rng.choice(n, size=BATCH_STATES, replace=False)


@dataclass(frozen=True)
class PreferenceBatch:
    indices: list
    observations: torch.Tensor
    rows: torch.Tensor
    dominated: torch.Tensor
    preferred: torch.Tensor
    safe_mask: torch.Tensor
    dominated_mask: torch.Tensor
    pair_weights: torch.Tensor

    @classmethod
    def from_rows(cls, rows, vectors):
        triples, weights = [], []
        indices = [item["index"] for item in rows]
        safe_mask = torch.zeros((len(rows), 9), dtype=torch.bool)
        dominated_mask = torch.zeros_like(safe_mask)
        for i, item in enumerate(rows):
            pairs = [(int(bad), good) for bad, choices in item["preferred_by_dominated"].items() for good in choices]
            if not pairs:
                raise ValueError("O lote contém um estado sem preferência")
            triples.extend((i, bad, good) for bad, good in pairs)
            weights.extend([1 / (len(rows) * len(pairs))] * len(pairs))
            safe_mask[i, item["safe"]] = True
            dominated_mask[i, [bad for bad, _ in pairs]] = True
        row, bad, good = torch.tensor(triples, dtype=torch.long).T
        return cls(indices, torch.from_numpy(vectors[indices]), row, bad, good,
                   safe_mask, dominated_mask, torch.tensor(weights, dtype=torch.float32))

    def margins(self, logits):
        return logits[self.rows, self.preferred] - logits[self.rows, self.dominated]

    def loss(self, logits):
        return torch.dot(F.softplus(-self.margins(logits)), self.pair_weights.to(logits.dtype))

    @torch.no_grad()
    def metrics(self, logits):
        margins = self.margins(logits)
        prob = torch.softmax(logits, dim=-1)
        action_mass = prob.mean(dim=0)
        chosen = logits.argmax(dim=1)
        return {"states": len(self.indices), "pairs": len(self.rows), "loss": float(self.loss(logits)),
                "accuracy": float(torch.dot(((margins > 0).float() + .5 * (margins == 0)), self.pair_weights)),
                "margin_mean": float(torch.dot(margins, self.pair_weights.to(margins.dtype))),
                "dominated_mass": float((prob * self.dominated_mask).sum(dim=1).mean()),
                "safe_mass": float((prob * self.safe_mask).sum(dim=1).mean()),
                "action_mass": action_mass.tolist(), "argmax_fraction": (chosen.bincount(minlength=9) / len(chosen)).tolist(),
                "action_mass_max": float(action_mass.max()), "action_concentration": float(action_mass.square().sum())}


def adjustment_batch(rows, vectors, stream, rollout, epoch):
    indices = preference_indices(len(rows), stream, rollout, epoch)
    return PreferenceBatch.from_rows([rows[i] for i in indices], vectors)


def apply_preference(actor, parameters, batch, coefficient):
    """Soma ∂(coef × loss)/∂θ_ator ao gradiente que o SB3 já calculou."""
    logits = actor(batch.observations)
    loss = batch.loss(logits)
    auxiliary = torch.autograd.grad(coefficient * loss, parameters)
    original = tuple(p.grad for p in parameters)
    ppo_sq = sum(_squared_norm(g) for g in original)
    aux_sq = sum(_squared_norm(g) for g in auxiliary)
    dot = sum(float((a.detach().double() * b.detach().double()).sum())
              for a, b in zip(original, auxiliary, strict=True))
    if not all(isfinite(x) for x in (float(loss.detach()), ppo_sq, aux_sq, dot)):
        raise FloatingPointError("Gradiente ou preferência não finitos")
    for parameter, addition in zip(parameters, auxiliary, strict=True):
        parameter.grad.add_(addition)
    return {**batch.metrics(logits.detach()), "weighted_loss": coefficient * float(loss.detach()),
            "ppo_actor_l2": sqrt(ppo_sq), "auxiliary_actor_l2": sqrt(aux_sq),
            "auxiliary_to_ppo": sqrt(aux_sq / ppo_sq) if ppo_sq else None,
            "cosine": max(-1., min(1., dot / sqrt(ppo_sq * aux_sq))) if ppo_sq and aux_sq else None}


class PreferenceObserver(ClippingObserver):
    def __init__(self, *args, batch_for=None, stream=7123, coefficient=0., **kwargs):
        super().__init__(*args, **kwargs)
        if self.mode != "global" or self.model.max_grad_norm != .5 or not isfinite(coefficient) or coefficient < 0:
            raise ValueError("A preferência requer PPO com clipping global de 0,5 e escala finita")
        self.batch_for, self.stream, self.coefficient = batch_for, stream, coefficient
        self.actor = actor_network(self.model.policy) if coefficient else None
        self.actor_parameters = tuple(self.branches["actor"].values())
        if self.actor and {id(p) for p in self.actor.parameters()} != {id(p) for p in self.actor_parameters}:
            raise ValueError("Parâmetros do ator e do objetivo supervisionado divergem")

    def _batch_scope(self):
        self.preference_steps = []
        size = self.model.n_steps * self.model.n_envs
        if self.coefficient and (size, self.model.batch_size, self.model.n_epochs) != (2048, 256, 4):
            raise ValueError("Cadência auxiliar incompatível com o orçamento PPO")
        self.steps_per_rollout = self.model.n_epochs * (size // self.model.batch_size)
        return super()._batch_scope()

    def _clip_batch(self, native, parameters, max_norm, *args, **kwargs):
        minibatch = self.completed % self.steps_per_rollout + 1
        if self.coefficient and minibatch in MINIBATCHES:
            self.poll()
            started = perf_counter()
            rollout = self.completed // self.steps_per_rollout + 1
            epoch = MINIBATCHES.index(minibatch) + 1
            batch = self.batch_for(self.stream, rollout, epoch)
            details = apply_preference(self.actor, self.actor_parameters, batch, self.coefficient)
            self.preference_steps.append({**details, "epoch": epoch, "minibatch": minibatch,
                                          "state_indices": batch.indices, "seconds": perf_counter() - started})
        return super()._clip_batch(native, parameters, max_norm, *args, **kwargs)

    def _rollout_details(self, before):
        row = super()._rollout_details(before)
        if self.coefficient:
            if tuple(x["minibatch"] for x in self.preference_steps) != MINIBATCHES:
                raise ValueError("A intervenção precisa ocorrer quatro vezes por rollout")
            ratios = [x["auxiliary_to_ppo"] for x in self.preference_steps]
            row["counterfactual_preference"] = {
                "coefficient": self.coefficient, "split": "train", "steps": self.preference_steps,
                "seconds": sum(x["seconds"] for x in self.preference_steps),
                "mean_ratio_on_active_steps": sum(ratios) / len(ratios) if None not in ratios else None,
                "mean_ratio_on_all_steps": sum(ratios) / self.steps_per_rollout if None not in ratios else None,
            }
        return row


class PreferenceLog(ProgressiveLog):
    def __init__(self, *args, **kwargs):
        kwargs["matching_rollout"] = kwargs["plan"]["controls"][kwargs["arm"]]["first_rollout"]
        super().__init__(*args, **kwargs)

    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.reset_cache = self.vec.reset_infos

    def _on_step(self):
        self.vec.reset_infos = self.reset_cache = preserve_reset_infos(self.vec.reset_infos, self.reset_cache)
        return super()._on_step()
