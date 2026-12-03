"""Instrumentação temporária de uma atualização PPO para o diagnóstico offline."""

from contextlib import ExitStack
from hashlib import sha256
from math import sqrt
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from vs_sim.research.obstacle_migration import global_input_weights


def array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def fingerprint(value):
    if value is None:
        return None
    dense = array(value)
    return {"shape": list(dense.shape), "dtype": str(dense.dtype), "sha256": sha256(dense.tobytes()).hexdigest()}


def tensor_difference(expected, actual):
    if expected is None or actual is None:
        return {"max_abs": None}
    left, right = array(expected), array(actual)
    if left.shape != right.shape or left.dtype != right.dtype:
        return {"max_abs": None}
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return {"max_abs": float(delta.max(initial=0)), "different_values": int(np.count_nonzero(delta))}


def adam_bias_scale(step, betas):
    """Multiplicador de lr para m/sqrt(v) quando epsilon é desprezível."""
    beta1, beta2 = betas
    return sqrt(1 - beta2 ** step) / (1 - beta1 ** step)


def _adam_displacement_norm(first, second, step, group):
    beta1, beta2 = group["betas"]
    adjusted_first = first.astype(np.float64) / (1 - beta1 ** step)
    adjusted_second = second.astype(np.float64) / (1 - beta2 ** step)
    return float(np.linalg.norm(group["lr"] * adjusted_first / (np.sqrt(adjusted_second) + group["eps"])))


def _squared_norm(value):
    return float(np.square(array(value), dtype=np.float64).sum())


def _magnitude(value):
    values = array(value)
    norm = sqrt(_squared_norm(values))
    return {"l2": norm, "rms": norm / sqrt(values.size), "max_abs": float(np.abs(values).max()),
            "nonzero": int(np.count_nonzero(values)), "elements": values.size}


def _column_magnitude(value, detailed):
    stats = _magnitude(value)
    if detailed:
        stats["rms_by_column"] = np.sqrt(np.square(value, dtype=np.float64).mean(axis=0)).tolist()
    return stats


def _relative(delta, before):
    return delta / before if before else None


class UpdateTrace:
    """Compara os pontos observados do train nativo, sem substituir a otimização."""

    def __init__(self, model, legacy_columns, new_columns, poll, reference=None):
        self.model = model
        self.params = dict(model.policy.named_parameters())
        self.optimizer = model.policy.optimizer
        self.groups = {id(p): g for g in self.optimizer.param_groups for p in g["params"]}
        critic = model.policy
        critic_ids = {id(p) for module in (critic.vf_features_extractor, critic.mlp_extractor.value_net, critic.value_net)
                      for p in module.parameters()}
        self.branches = {name: "critic" if id(p) in critic_ids else "actor" for name, p in self.params.items()}
        self.global_weights = global_input_weights(model.policy) if new_columns else {}
        self.columns = {"legacy": list(legacy_columns), "v4": list(new_columns)}
        self.new_moments_zero = {name: all(
            not torch.count_nonzero(self.optimizer.state[p][key][:, self.columns["v4"]]).item()
            for key in ("exp_avg", "exp_avg_sq")) for name, p in self.global_weights.items()}
        self.poll, self.reference = poll, reference
        self.rows, self.snapshots = [], []
        self.first_difference = None

    def _record(self, stage, values):
        hashes = {key: fingerprint(value) for key, value in values.items()}
        self.row["fingerprints"][stage] = hashes
        number = self.row["step"] - 1
        if self.reference is None:
            # Os índices permitem recuperar as observações de referência do buffer.
            self.snapshots[number][stage] = {key: array(value).copy() if value is not None else None
                                              for key, value in values.items() if key != "observations"}
            return
        expected = self.reference.rows[number]["fingerprints"][stage]
        if hashes != expected:
            field = next(key for key in (*hashes, *expected) if hashes.get(key) != expected.get(key))
            saved = self.reference.snapshots[number][stage]
            ref = saved.get(field)
            if field == "observations":
                indices = self.reference.rows[number]["indices"]
                ref = self.reference.model.rollout_buffer.observations[indices]
            difference = {"step": number + 1, "epoch": self.row["epoch"], "minibatch": self.row["minibatch"],
                          "stage": stage, "tensor": field, "reference": expected.get(field),
                          "local": hashes.get(field), **tensor_difference(ref, values.get(field))}
            self.row["differences"].append(difference)
            if self.first_difference is None:
                self.first_difference = difference

    def _get_samples(self, indices, env=None):
        sample = self.get_samples(indices, env)
        number = len(self.rows)
        per_epoch = self.model.n_steps * self.model.n_envs // self.model.batch_size
        self.row = {"step": number + 1, "epoch": number // per_epoch + 1, "minibatch": number % per_epoch + 1,
                    "indices": indices.tolist(), "calls": [], "fingerprints": {}, "differences": []}
        self.rows.append(self.row)
        self.snapshots.append({})
        self.batch = sample
        self.before = {name: array(p).copy() for name, p in self.params.items()}
        self._record("batch", {"indices": indices, **sample._asdict()})
        return sample

    def _evaluate_actions(self, observations, actions):
        values, log_prob, entropy = self.evaluate_actions(observations, actions)
        with torch.no_grad():
            batch = self.batch
            advantages = batch.advantages
            if self.model.normalize_advantage and len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            ratio = (log_prob - batch.old_log_prob).exp()
            clip = self.model.clip_range(self.model._current_progress_remaining)
            policy_loss = -torch.minimum(advantages * ratio, advantages * ratio.clamp(1 - clip, 1 + clip)).mean()
            value_loss = F.mse_loss(batch.returns, values.flatten())
            entropy_loss = -entropy.mean()
            self.loss = policy_loss + self.model.ent_coef * entropy_loss + self.model.vf_coef * value_loss
            self._record("forward", {"values": values, "log_prob": log_prob, "entropy": entropy,
                                     "normalized_advantages": advantages, "ratio": ratio, "policy_loss": policy_loss,
                                     "value_loss": value_loss, "entropy_loss": entropy_loss})
            self.row["losses"] = {"policy": float(policy_loss), "value": float(value_loss), "entropy": float(entropy_loss)}
            self.row["max_abs_ratio_minus_one"] = float((ratio - 1).abs().max())
        return values, log_prob, entropy

    def _zero_grad(self, *args, **kwargs):
        self.row["calls"].append("zero_grad")
        result = self.zero_grad(*args, **kwargs)
        if any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in self.params.values()):
            raise AssertionError("Gradiente residual após zero_grad")
        return result

    def _backward(self, loss, *args, **kwargs):
        self.row["calls"].append("backward")
        torch.testing.assert_close(loss.detach(), self.loss, rtol=1e-7, atol=1e-7)
        self._record("loss", {"scalar": loss})
        self.row["losses"]["total"] = float(loss.detach())
        return self.backward(loss, *args, **kwargs)

    def _gradients(self, stage):
        gradients = {name: p.grad for name, p in self.params.items()}
        if any(g is not None and not torch.isfinite(g).all() for g in gradients.values()):
            raise FloatingPointError(f"Gradiente não finito em {stage}, passo {self.row['step']}")
        self._record(stage, gradients)
        counts = dict.fromkeys(("actor", "critic"), 0.0)
        for name, gradient in gradients.items():
            if gradient is not None:
                counts[self.branches[name]] += _squared_norm(gradient)
        combined = sum(counts.values())
        self.row[stage] = {"global_l2": sqrt(combined), "missing": [n for n, g in gradients.items() if g is None],
                           **{key: {"l2": sqrt(value), "squared_share": _relative(value, combined)}
                              for key, value in counts.items()}}
        return {name: {group: _column_magnitude(array(gradients[name])[:, cols], group == "v4")
                       if gradients[name] is not None else None
                       for group, cols in self.columns.items()} for name in self.global_weights}

    def _clip(self, parameters, max_norm, *args, **kwargs):
        self.row["calls"].append("clip_grad_norm_")
        parameters = tuple(parameters)
        if tuple(map(id, parameters)) != tuple(map(id, self.params.values())):
            raise AssertionError("O clipping não abrange os parâmetros únicos esperados")
        self.pre_columns = self._gradients("grad_pre")
        norm = self.clip(parameters, max_norm, *args, **kwargs)
        self.post_columns = self._gradients("grad_post")
        coefficient = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
        self._record("clip", {"norm_returned": norm, "coefficient": coefficient})
        self.row["clip"] = {"limit": float(max_norm), "native_norm_before": float(norm),
                            "coefficient": float(coefficient), "applied": bool(coefficient < 1)}
        return norm

    def _column_metrics(self, name, param, after):
        state = self.optimizer.state[param]
        first, second = array(state["exp_avg"]), array(state["exp_avg_sq"])
        result = {}
        for group, cols in self.columns.items():
            before = self.before[name][:, cols]
            weights = after[:, cols]
            detailed = group == "v4"
            delta = _column_magnitude(weights.astype(np.float64) - before, detailed)
            result[group] = {"grad_pre": self.pre_columns[name][group], "grad_post": self.post_columns[name][group],
                             "weight_before": _column_magnitude(before, detailed),
                             "weight_after": _column_magnitude(weights, detailed),
                             "delta": {**delta, "relative_l2": _relative(delta["l2"], sqrt(_squared_norm(before)))},
                             "exp_avg": _column_magnitude(first[:, cols], detailed),
                             "exp_avg_sq": _column_magnitude(second[:, cols], detailed)}
        group = self.groups[id(param)]
        step, local_step = int(state["step"]), self.row["step"]
        result["bias_correction"] = {"adam_step": step, "fresh_step": local_step, "betas": list(group["betas"]),
                                     "eps": group["eps"], "same_moments_epsilon_negligible_ratio":
                                     adam_bias_scale(step, group["betas"]) / adam_bias_scale(local_step, group["betas"]),
                                     "new_moments_initially_zero": self.new_moments_zero[name]}
        if self.new_moments_zero[name] and not (group["amsgrad"] or group["weight_decay"]):
            # Mantém os momentos do gradiente observado e muda somente o contador.
            cols = self.columns["v4"]
            aged = _adam_displacement_norm(first[:, cols], second[:, cols], step, group)
            fresh = _adam_displacement_norm(first[:, cols], second[:, cols], local_step, group)
            result["bias_correction"].update(delta_l2_inherited=aged, delta_l2_fresh=fresh,
                                             inherited_to_fresh=_relative(aged, fresh))
        return result

    def _after_step(self, *_):
        self.row["calls"].append("step")
        if self.row["calls"] != ["zero_grad", "backward", "clip_grad_norm_", "step"]:
            raise AssertionError(f"Sequência inesperada no minibatch: {self.row['calls']}")
        self._record("weights_after", self.params)
        adam = {f"{name}.{key}": value for name, p in self.params.items()
                for key, value in self.optimizer.state[p].items()}
        if any(not torch.isfinite(tensor).all() for tensor in (*self.params.values(), *adam.values())):
            raise FloatingPointError(f"Parâmetro ou Adam não finito no passo {self.row['step']}")
        self._record("adam_after", adam)
        totals, layers, columns = {}, {}, {}
        for name, param in self.params.items():
            after = array(param)
            before = self.before[name]
            changes = after.astype(np.float64) - before
            for sums, group in ((totals, self.branches[name]), (layers, name.rsplit(".", 1)[0])):
                row = sums.setdefault(group, [0., 0., 0., 0])
                row[0] += _squared_norm(before)
                row[1] += _squared_norm(changes)
                row[2] = max(row[2], float(np.abs(changes).max()))
                row[3] += changes.size
            if name in self.global_weights:
                columns[name] = self._column_metrics(name, param, after)
        def summarize(sums):
            return {group: {"weight_l2_before": sqrt(weight), "delta_l2": sqrt(delta),
                            "relative_l2": _relative(sqrt(delta), sqrt(weight)), "delta_max_abs": largest,
                            "delta_rms": sqrt(delta / size)} for group, (weight, delta, largest, size) in sums.items()}
        self.row.update(branch_updates=summarize(totals), layer_updates=summarize(layers), global_columns=columns)

    def run(self):
        self.get_samples = self.model.rollout_buffer._get_samples
        self.evaluate_actions = self.model.policy.evaluate_actions
        self.zero_grad = self.optimizer.zero_grad
        self.backward = torch.Tensor.backward
        self.clip = torch.nn.utils.clip_grad_norm_
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.model.rollout_buffer, "_get_samples", self._get_samples))
            stack.enter_context(patch.object(self.model.policy, "evaluate_actions", self._evaluate_actions))
            stack.enter_context(patch.object(self.optimizer, "zero_grad", self._zero_grad))
            stack.enter_context(patch.object(torch.Tensor, "backward", lambda loss, *a, **kw: self._backward(loss, *a, **kw)))
            stack.enter_context(patch.object(torch.nn.utils, "clip_grad_norm_", self._clip))
            stack.callback(self.optimizer.register_step_pre_hook(lambda *_: self.poll()).remove)
            stack.callback(self.optimizer.register_step_post_hook(self._after_step).remove)
            self.model.train()
        size = self.model.n_steps * self.model.n_envs
        per_epoch = size // self.model.batch_size
        if len(self.rows) != self.model.n_epochs * per_epoch or any("adam_after" not in r["fingerprints"] for r in self.rows):
            raise AssertionError("Contagem inesperada de passos completos do Adam")
        for offset in range(0, len(self.rows), per_epoch):
            order = [i for row in self.rows[offset:offset + per_epoch] for i in row["indices"]]
            if sorted(order) != list(range(size)):
                raise AssertionError("A época não consumiu todo o rollout uma vez")
        return self.rows
