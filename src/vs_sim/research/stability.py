"""Métricas amostradas de PPO a partir de minibatches e do buffer reais."""

from contextlib import contextmanager
import json
from math import isfinite, sqrt

import numpy as np
import torch


def _distribution(values) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values)),
            "p05": float(np.quantile(values, .05)), "p95": float(np.quantile(values, .95))}


def learning_rate_diagnostics(model) -> dict:
    return {"scheduled_learning_rate": float(model.lr_schedule(model._current_progress_remaining)),
            "optimizer_learning_rates": [float(group["lr"]) for group in model.policy.optimizer.param_groups]}


@contextmanager
def record_update(model, path):
    """Registra normas após o clipping, sem alterar a otimização do SB3."""
    params = tuple(model.policy.parameters())
    before = tuple(parameter.detach().clone() for parameter in params)
    norms = []

    def collect(*_):
        gradients = [p.grad.detach() for p in params if p.grad is not None]
        norms.append(float(torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))))

    hook = model.policy.optimizer.register_step_pre_hook(collect)
    try:
        yield
    finally:
        hook.remove()
    with torch.no_grad():
        update = sqrt(sum(float((parameter - previous).square().sum())
                          for parameter, previous in zip(params, before, strict=True)))
        weight = sqrt(sum(float(parameter.square().sum()) for parameter in before))
    buffer = model.rollout_buffer
    metrics = {key: float(value) if isfinite(value) else None
               for key, value in model.logger.name_to_value.items() if key.startswith("train/")}
    row = {"timesteps": model.num_timesteps, "optimizer_steps_sampled": len(norms), "sb3": metrics,
           **learning_rate_diagnostics(model),
           "gradient_norm_post_clip": _distribution(norms) if norms else None,
           "update_l2": update, "relative_update_l2": update / weight if weight else None,
           "advantages": _distribution(buffer.advantages), "returns": _distribution(buffer.returns),
           "rewards_with_truncation_bootstrap": _distribution(buffer.rewards),
           "critic_before_update": _distribution(buffer.values)}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
