"""Observa o PPO nativo e permite fixar apenas a decisão do ator neste experimento."""

from contextlib import contextmanager, nullcontext
from math import isfinite, sqrt
from unittest.mock import patch

import numpy as np
import torch

from vs_sim.research.checkpoint import optimizer_sha256
from vs_sim.research.train import TimedPPO, _weights_sha256

from .ppo_update_trace import _squared_norm, fingerprint


HEAD = ("actor_policy_net", "actor_action_net")


def components(policy):
    if policy.share_features_extractor:
        raise ValueError("O experimento exige extratores independentes")
    modules = {
        "actor_extractor": policy.pi_features_extractor,
        "actor_policy_net": policy.mlp_extractor.policy_net,
        "actor_action_net": policy.action_net,
        "critic_extractor": policy.vf_features_extractor,
        "critic_value_mlp": policy.mlp_extractor.value_net,
        "critic_value_net": policy.value_net,
    }
    names = {id(parameter): name for name, parameter in policy.named_parameters()}
    groups = {key: {names[id(p)]: p for p in module.parameters()} for key, module in modules.items()}
    assigned = [name for group in groups.values() for name in group]
    owned = [id(p) for group in policy.optimizer.param_groups for p in group["params"]]
    if sorted(assigned) != sorted(names.values()) or sorted(owned) != sorted(names):
        raise ValueError("Componentes neurais ou grupos do Adam incompatíveis")
    return groups


def adam_component_steps(model):
    optimizer = model.policy.optimizer
    result = {}
    for key, parameters in components(model.policy).items():
        steps = {float(optimizer.state[p]["step"]) for p in parameters.values()}
        if len(steps) != 1 or any(not isfinite(n) or n < 0 or n != int(n) for n in steps):
            raise ValueError(f"Contador inválido do Adam em {key}")
        result[key] = int(steps.pop())
    return result


def training_state(model):
    return {"weights_sha256": _weights_sha256(model), "adam_sha256": optimizer_sha256(model),
            "adam_steps_by_component": adam_component_steps(model),
            "timesteps": model.num_timesteps, "ppo_epochs": model._n_updates}


class UpdateObserver:
    def __init__(self, model, freeze_head, poll, record):
        self.model, self.poll, self.record = model, poll, record
        self.components = components(model.policy)
        self.optimizer = model.policy.optimizer
        self.frozen = {name: p for key in HEAD for name, p in self.components[key].items()} if freeze_head else {}
        if any(not p.requires_grad for group in self.components.values() for p in group.values()):
            raise ValueError("A origem já contém parâmetros congelados")
        self.initial_steps = adam_component_steps(model)
        self.initial_weights = self._weights()
        self.completed = 0
        for param in self.frozen.values():
            param.requires_grad_(False)
            param.grad = None
        self.frozen_identity = self._frozen_state()
        self._require_frozen()

    def _frozen_state(self):
        return {name: {"weight": fingerprint(p),
                       "adam": {key: fingerprint(value) for key, value in self.optimizer.state[p].items()}}
                for name, p in self.frozen.items()}

    def _require_frozen(self):
        if any(p.requires_grad or p.grad is not None for p in self.frozen.values()):
            raise ValueError("Um parâmetro congelado ficou elegível para atualização")
        if self._frozen_state() != self.frozen_identity:
            raise ValueError("Pesos ou estado do Adam mudaram na cabeça congelada")

    def verify(self, model):
        expected = {key: initial + (0 if self.frozen and key in HEAD else self.completed)
                    for key, initial in self.initial_steps.items()}
        if adam_component_steps(model) != expected:
            raise ValueError("O número de atualizações por componente divergiu do experimento")
        self._require_frozen()
        for _, parameters in components(model.policy).items():
            for p in parameters.values():
                for key in ("exp_avg", "exp_avg_sq"):
                    slot = model.policy.optimizer.state[p][key]
                    if slot.shape != p.shape or not torch.isfinite(slot).all():
                        raise FloatingPointError("Momento inválido do Adam")
        return expected

    def _gradient_norms(self):
        parts = {key: sum(_squared_norm(p.grad) for p in parameters.values() if p.grad is not None)
                 for key, parameters in self.components.items()}
        norms = {"global": sqrt(sum(parts.values())), "components": {key: sqrt(v) for key, v in parts.items()}}
        norms.update({branch: sqrt(sum(v for key, v in parts.items() if key.startswith(branch)))
                      for branch in ("actor", "critic")})
        return norms

    def _weights(self):
        return {name: p.detach().numpy().copy() for group in self.components.values() for name, p in group.items()}

    def _weight_delta(self, before, groups=None):
        result = {}
        for key, group in (self.components if groups is None else groups).items():
            deltas = [(p.detach().numpy().astype(np.float64) - before[name]) for name, p in group.items()]
            norm = sqrt(sum(_squared_norm(d) for d in deltas))
            base = sqrt(sum(_squared_norm(before[name]) for name in group))
            result[key] = {"l2": norm, "relative_l2": norm / base if base else None,
                           "max_abs": max(float(np.abs(d).max()) for d in deltas)}
        return result

    def final_weight_delta(self):
        return self._weight_delta(self.initial_weights)

    def _apply_clip(self, native, parameters, max_norm, *args, **kwargs):
        norm = native(parameters, max_norm, *args, **kwargs)
        return norm, {"clip_factor": float(torch.clamp(max_norm / (norm + 1e-6), max=1.0))}

    def _clip_batch(self, native, parameters, max_norm, *args, **kwargs):
        pre = self._gradient_norms()
        norm, factors = self._apply_clip(native, parameters, max_norm, *args, **kwargs)
        if not isfinite(float(norm)):
            raise FloatingPointError("Norma global não finita")
        return norm, {"before": pre, "after": self._gradient_norms(), "native_norm_before": float(norm), **factors}

    def _after_step(self, *_):
        self._require_frozen()
        self.completed += 1

    def _batch_scope(self):
        return nullcontext()

    def _rollout_details(self, before):
        return {}

    @contextmanager
    def observe(self):
        model = self.model
        before, rows = self._weights(), []
        native_clip = torch.nn.utils.clip_grad_norm_
        expected = tuple(id(p) for p in model.policy.parameters())

        def clip(parameters, max_norm, *args, **kwargs):
            parameters = tuple(parameters)
            if tuple(map(id, parameters)) != expected or max_norm != model.max_grad_norm:
                raise ValueError("O clipping do PPO mudou durante o experimento")
            self._require_frozen()
            norm, row = self._clip_batch(native_clip, parameters, max_norm, *args, **kwargs)
            rows.append({"minibatch": len(rows) + 1, **row})
            return norm

        start = self.completed
        pre_hook = self.optimizer.register_step_pre_hook(lambda *_: self.poll())
        post_hook = self.optimizer.register_step_post_hook(self._after_step)
        try:
            with self._batch_scope(), patch.object(torch.nn.utils, "clip_grad_norm_", clip):
                yield
        finally:
            post_hook.remove()
            pre_hook.remove()
        expected_steps = model.n_epochs * (model.n_steps * model.n_envs // model.batch_size)
        if len(rows) != expected_steps or self.completed - start != expected_steps:
            raise ValueError("Rollout com contagem inesperada de passos do Adam")
        metrics = {key.removeprefix("train/"): float(v) for key, v in model.logger.name_to_value.items()
                   if key.startswith("train/")}
        if not isfinite(metrics["explained_variance"]):
            metrics["explained_variance"] = None
        if any(not isfinite(v) for v in metrics.values() if v is not None):
            raise FloatingPointError("Métrica PPO não finita")
        self.record({"timesteps": model.num_timesteps, "ppo_epochs": model._n_updates, "minibatches": rows,
                     "approx_kl": metrics["approx_kl"], "entropy": -metrics["entropy_loss"], "sb3": metrics,
                     "weights_delta": self._weight_delta(before), "adam_steps_by_component": self.verify(model),
                     "frozen_invariant_checked": bool(self.frozen), **self._rollout_details(before)})


class ObservedPPO(TimedPPO):
    observer = None

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "observer"]

    def train(self):
        if self.observer is None:
            super().train()
        else:
            with self.observer.observe():
                super().train()
