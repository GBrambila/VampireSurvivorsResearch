"""Instrumentação do piloto de clipping por ramo, fora do treinador de produção."""

from bisect import bisect_right
from collections import defaultdict
from math import isfinite, sqrt
from unittest.mock import patch

import numpy as np
import torch

from vs_sim.research.monitoring import atomic_json
from vs_sim.research.training_windows import EPS

from .ppo_selective_updates import ObservedPPO, UpdateObserver
from .ppo_update_trace import _squared_norm, array, fingerprint
from .run_ppo_selective_experiment import ArmLog


BRANCHES = ("actor", "critic")
SITUATIONS = ("damage", "xp", "kills", "varied")


def verify_adam_update(weight, before, gradient, updated, state, group):
    """Referência float64 para um passo de Adam sem `weight_decay` ou AMSGrad."""
    if any(group.get(key) for key in ("weight_decay", "amsgrad", "maximize")):
        raise ValueError("Opções de Adam incompatíveis com a referência do piloto")
    tick = int(before["step"]) + 1
    if float(state["step"]) != tick:
        raise ValueError("O contador do Adam não avançou uma vez")
    beta1, beta2 = group["betas"]
    first, second = before["exp_avg"], before["exp_avg_sq"]
    g = gradient.astype(np.float64)
    corrections = ((1 - beta1) * g, (1 - beta2) * g**2)
    m, v = beta1 * first.astype(np.float64) + corrections[0], beta2 * second.astype(np.float64) + corrections[1]
    factor = (group["lr"] / (1 - beta1**tick)) / (np.sqrt(v / (1 - beta2**tick)) + group["eps"])
    moment_scale = np.abs(first) + np.abs(corrections[0])
    # A escala conserva o erro de arredondamento de m quando os termos se cancelam.
    reference = {"weight": (updated, weight - factor * m, np.abs(weight) + factor * moment_scale),
                 "exp_avg": (array(state["exp_avg"]), m, moment_scale),
                 "exp_avg_sq": (array(state["exp_avg_sq"]), v, second + corrections[1])}
    residual = {}
    for key, (observed, wanted, scale) in reference.items():
        error = np.abs(observed.astype(np.float64) - wanted)
        fp = np.finfo(observed.dtype)
        if not np.all(error <= 8 * fp.eps * scale + fp.tiny):
            raise ValueError(f"Primeiro passo do Adam incompatível com a referência em {key}")
        residual[key] = float(error.max())
    return residual


class ClippingObserver(UpdateObserver):
    def __init__(self, model, poll, record, *, mode, collection_seed, first_path, reference=None, branch_max_norms=None):
        super().__init__(model, False, poll, record)
        if mode not in ("global", "independent") or type(self.optimizer) is not torch.optim.Adam:
            raise ValueError("Modo de clipping ou Adam incompatível")
        if branch_max_norms is not None and (
            mode != "independent" or set(branch_max_norms) != set(BRANCHES)
            or any(not isfinite(limit) or limit <= 0 for limit in branch_max_norms.values())
        ):
            raise ValueError("Limites de clipping por ramo incompatíveis")
        self.mode, self.first_path, self.reference = mode, first_path, reference
        self.branch_max_norms = None if branch_max_norms is None else dict(branch_max_norms)
        self.collection_rng = (None if collection_seed is None else
                               torch.Generator(device="cpu").manual_seed(collection_seed).get_state())
        self.parameters = dict(model.policy.named_parameters())
        self.branches = {branch: {name: p for key, part in self.components.items() if key.startswith(branch)
                                  for name, p in part.items()} for branch in BRANCHES}
        self.layers = defaultdict(dict)
        for name, p in self.parameters.items():
            self.layers[name.rsplit(".", 1)[0]][name] = p
        self.adam_groups = {id(p): group for group in self.optimizer.param_groups for p in group["params"]}
        self.first = {}
        self.rollout_context = None

    def _batch_scope(self):
        buffer = self.model.rollout_buffer
        if self.rollout_context.shape[:2] != (buffer.buffer_size, buffer.n_envs):
            raise ValueError("Metadados do rollout desalinhados com o buffer")
        # Mesma ordem (worker, tempo) usada pelo RolloutBuffer.get do SB3.
        context = buffer.swap_and_flatten(self.rollout_context)
        sample = buffer._get_samples

        def get_samples(indices, env=None):
            batch = sample(indices, env)
            rows = context[indices]
            self.batch_context = {"wave_counts": np.bincount(rows[:, 0], minlength=self.wave_count).tolist(),
                                  **dict(zip(SITUATIONS, rows[:, 1:].sum(axis=0).tolist(), strict=True))}
            if self.completed == 0:
                self.first["fingerprints"] = {
                    "batch": {key: fingerprint(value) for key, value in {"indices": indices, **batch._asdict()}.items()}
                }
            return batch

        return patch.object(buffer, "_get_samples", get_samples)

    def _apply_clip(self, native, parameters, max_norm, *args, **kwargs):
        if self.mode == "global":
            norm, row = super()._apply_clip(native, parameters, max_norm, *args, **kwargs)
            return norm, {**row, "clip_factors": dict.fromkeys(BRANCHES, row["clip_factor"])}
        limits = self.branch_max_norms or dict.fromkeys(BRANCHES, max_norm)
        norms = {key: native(group.values(), limits[key], *args, **kwargs) for key, group in self.branches.items()}
        factors = {key: float(torch.clamp(limits[key] / (norm + 1e-6), max=1.0)) for key, norm in norms.items()}
        return torch.linalg.vector_norm(torch.stack(list(norms.values()))), {"clip_factors": factors}

    def _clip_batch(self, native, parameters, max_norm, *args, **kwargs):
        if any(p.grad is None or not p.requires_grad for p in parameters):
            raise ValueError("O piloto exige gradiente em todos os parâmetros")
        if self.completed == 0:
            hashes = self.first["fingerprints"]
            hashes["grad_pre"] = {name: fingerprint(p.grad) for name, p in self.parameters.items()}
            if self.reference is not None and any(hashes[key] != self.reference["fingerprints"][key]
                                                  for key in ("batch", "grad_pre")):
                raise ValueError("O primeiro minibatch ou o gradiente bruto divergiu antes do clipping")
            self.first_adam = {name: {key: array(value).copy() for key, value in self.optimizer.state[p].items()}
                               for name, p in self.parameters.items()}
        norm, row = super()._clip_batch(native, parameters, max_norm, *args, **kwargs)
        if self.completed == 0:
            hashes["grad_post"] = {name: fingerprint(p.grad) for name, p in self.parameters.items()}
            self.first.update(row)
        return norm, {**row, "situation": self.batch_context}

    def _after_step(self, *_):
        super()._after_step()
        if self.completed != 1:
            return
        hashes = self.first["fingerprints"]
        hashes["weights_after"] = {name: fingerprint(p) for name, p in self.parameters.items()}
        hashes["adam_after"] = {f"{name}.{key}": fingerprint(value) for name, p in self.parameters.items()
                                for key, value in self.optimizer.state[p].items()}
        errors = {key: {} for key in BRANCHES}
        for branch, group in self.branches.items():
            for name, p in group.items():
                row = verify_adam_update(self.initial_weights[name], self.first_adam[name], array(p.grad), array(p),
                                         self.optimizer.state[p], self.adam_groups[id(p)])
                for key, value in row.items():
                    errors[branch][key] = max(errors[branch].get(key, 0), value)
        moments = {branch: {key: sqrt(sum(_squared_norm(array(self.optimizer.state[p][key]).astype(np.float64)
                                                       - self.first_adam[name][key]) for name, p in group.items()))
                            for key in ("exp_avg", "exp_avg_sq")} for branch, group in self.branches.items()}
        self.first.update(mode=self.mode, weight_delta_by_branch=self._weight_delta(self.initial_weights, self.branches),
                          weight_delta_by_layer=self._weight_delta(self.initial_weights, self.layers),
                          adam_reference_max_abs_error=errors, adam_moment_deltas_l2=moments)
        if self.branch_max_norms is not None:
            self.first["branch_max_norms"] = self.branch_max_norms
        atomic_json(self.first_path, self.first)
        del self.first_adam

    def _rollout_details(self, before):
        return {"weights_delta_by_layer": self._weight_delta(before, self.layers)}


class ClippingPPO(ObservedPPO):
    def collect_rollouts(self, *args, **kwargs):
        observer = self.observer
        if observer is None or observer.collection_rng is None:
            return super().collect_rollouts(*args, **kwargs)
        # O stream de ações fica isolado do RNG usado pelo restante da sessão.
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(observer.collection_rng)
            result = super().collect_rollouts(*args, **kwargs)
            observer.collection_rng = torch.random.get_rng_state()
            return result


class ClippingLog(ArmLog):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.situations = []
        self.wave_ends = self.windows.ends

    def _on_step(self):
        info = self.locals["infos"]
        self.situations.append([
            (min(bisect_right(self.wave_ends, row["time_s"] - row["active_s"] + EPS), len(self.wave_ends) - 1),
             row["hp_lost"] > 0, row["xp_collected"] > 0, row["kills"] > 0, not row["training_episode"][1])
            for row in info
        ])
        return super()._on_step()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        observer = self.model.observer
        observer.rollout_context = np.asarray(self.situations, dtype=np.int32)
        observer.wave_count = len(self.wave_ends)
