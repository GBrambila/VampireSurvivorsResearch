"""Métricas amostradas de PPO a partir de minibatches e do buffer reais."""

from contextlib import contextmanager
import json
from math import isfinite, sqrt

import numpy as np
import torch

from .architecture import DEFAULT_ARCHITECTURE


def _distribution(values) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values)),
            "p05": float(np.quantile(values, .05)), "p95": float(np.quantile(values, .95))}


def learning_rate_diagnostics(model) -> dict:
    return {"scheduled_learning_rate": float(model.lr_schedule(model._current_progress_remaining)),
            "optimizer_learning_rates": [float(group["lr"]) for group in model.policy.optimizer.param_groups]}


def adam_steps(model, *, check_tensors=False, allow_empty=False) -> int:
    optimizer = model.policy.optimizer
    state = optimizer.state
    parameters = tuple(p for group in optimizer.param_groups for p in group["params"])
    if allow_empty and isinstance(optimizer, torch.optim.Adam) and not state:
        return 0
    if not isinstance(optimizer, torch.optim.Adam) or len(state) != len(parameters):
        raise ValueError("A bateria exige estado Adam para cada parâmetro")
    steps = set()
    for parameter in parameters:
        slot = state[parameter]
        counter = float(slot["step"])
        if not isfinite(counter) or counter < 0 or counter != int(counter):
            raise ValueError("Contador inválido do Adam")
        steps.add(int(counter))
        if check_tensors:
            for name in ("exp_avg", "exp_avg_sq"):
                value = slot[name]
                if value.shape != parameter.shape or not torch.isfinite(value).all():
                    raise FloatingPointError(f"Estado inválido do Adam em {name}")
    if len(steps) != 1:
        raise ValueError("Contadores divergentes entre os parâmetros do Adam")
    return steps.pop()


def effective_ppo(model, settings) -> dict:
    """Confere os valores após a carga, inclusive o buffer criado pelo SB3."""
    buffer = model.rollout_buffer
    rate = learning_rate_diagnostics(model)
    effective = dict(batch_size=model.batch_size, n_steps=model.n_steps, n_envs=model.n_envs, n_epochs=model.n_epochs,
                     gae_lambda=model.gae_lambda, gamma=model.gamma, ent_coef=model.ent_coef,
                     vf_coef=model.vf_coef, normalize_advantage=model.normalize_advantage,
                     clip_range=float(model.clip_range(1.0)), clip_range_vf=model.clip_range_vf,
                     max_grad_norm=model.max_grad_norm, target_kl=model.target_kl, use_sde=model.use_sde,
                     share_features_extractor=model.policy.share_features_extractor)
    expected = dict(batch_size=settings.batch_size, n_steps=settings.steps_per_env, n_envs=settings.n_envs,
                    n_epochs=settings.epochs, gae_lambda=settings.gae_lambda, gamma=settings.gamma,
                    ent_coef=settings.entropy_coefficient, vf_coef=0.5, normalize_advantage=True,
                    clip_range=0.2, clip_range_vf=None, max_grad_norm=0.5, target_kl=None, use_sde=False,
                    share_features_extractor=settings.architecture == DEFAULT_ARCHITECTURE)
    shape = (settings.steps_per_env, settings.n_envs, *model.observation_space.shape)
    if (effective != expected or model.clip_range(0.0) != 0.2
            or any(model.lr_schedule(progress) != settings.learning_rate for progress in (0.0, 0.5, 1.0))
            or not rate["optimizer_learning_rates"]
            or any(value != settings.learning_rate for value in rate["optimizer_learning_rates"])
            or buffer.observations.shape != shape or buffer.buffer_size != settings.steps_per_env
            or buffer.n_envs != settings.n_envs or buffer.gae_lambda != settings.gae_lambda
            or buffer.gamma != settings.gamma or buffer.full):
        raise ValueError(f"PPO carregado diverge do plano ou buffer inicial incompatível. {effective}")
    return {**effective, **rate, "rollout_transitions": settings.rollout_steps,
            "buffer_gamma": buffer.gamma, "buffer_observation_shape": shape,
            "buffer_array_bytes": sum(value.nbytes for value in vars(buffer).values() if isinstance(value, np.ndarray))}


def update_counts(model, transfer, *, check_tensors=False) -> dict:
    collected = model.num_timesteps - transfer["parent_timesteps"]
    start_adam = transfer.get("initial_adam_steps", transfer["parent_adam_steps"])
    steps = adam_steps(model, check_tensors=check_tensors, allow_empty=collected == 0 and start_adam == 0)
    new_steps = steps - start_adam
    epochs = model._n_updates - transfer["parent_ppo_updates"]
    rollouts, remainder = divmod(epochs, model.n_epochs)
    transitions = model.n_steps * model.n_envs
    if (remainder or rollouts < 0 or collected != rollouts * transitions
            or new_steps != epochs * (transitions // model.batch_size)):
        raise ValueError("A contagem efetiva de rollouts, épocas e passos Adam diverge do orçamento")
    return {"rollouts": rollouts, "epochs": epochs, "minibatches": new_steps, "adam_steps": new_steps,
            "adam_steps_total": steps, "ppo_epochs_total": model._n_updates}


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
    if model.update_transfer is not None:
        row.update(effective_ppo=model.effective_ppo, updates=update_counts(model, model.update_transfer))
        if any(value is None for key, value in metrics.items() if key != "train/explained_variance"):
            raise FloatingPointError("Métrica amostrada do PPO não finita")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
