"""Diagnóstico de uma política em observações arquivadas, fora da otimização."""

from collections import defaultdict
from contextlib import contextmanager
import json
import random

import numpy as np
import torch

from .checkpoint import _file_digest
from .encoder import Encoder, GEOMETRY_ENCODER_VERSION
from .geometry_migration import ENEMY_GROUPS, enemy_columns


OUTPUTS = ("probs", "raw_logits", "logits", "value", "entropy")


@contextmanager
def preserve_training_rng():
    python, numpy = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            random.setstate(python)
            np.random.set_state(numpy)


def expand_vectors(source, geometry, old, new):
    """Recoloca os canais da captura histórica no layout geométrico."""
    legacy, added = enemy_columns(old, new)
    slots = sum(old.groups[group].rows for group in ENEMY_GROUPS)
    if source.shape != (len(source), *old.shape) or geometry.shape != (len(source), slots, len(added)):
        raise ValueError("Forma do dataset incompatível com a migração")
    encoded = np.zeros((len(source), *new.shape), dtype=np.float32)
    first = 0
    for group in old.groups:
        left, right = old.view(source, group), new.view(encoded, group)
        if group in ENEMY_GROUPS:
            last = first + left.shape[1]
            right[..., legacy] = left
            right[..., added] = geometry[:, first:last]
            first = last
        else:
            right[:] = left
    if not np.isfinite(encoded).all():
        raise ValueError("Valores não finitos no painel arquivado")
    return encoded


@torch.inference_mode()
def policy_outputs(policy, vectors, poll):
    mode = policy.training
    policy.set_training_mode(False)
    batches = []
    try:
        for batch in np.array_split(vectors, 1 + len(vectors) // 128):
            poll()
            actor, critic = policy.extract_features(torch.from_numpy(batch))
            raw = policy.action_net(policy.mlp_extractor.forward_actor(actor))
            dist = torch.distributions.Categorical(logits=raw)
            value = policy.value_net(policy.mlp_extractor.forward_critic(critic)).squeeze(1)
            batches.append((dist.probs, raw, dist.logits, value, dist.entropy()))
    finally:
        policy.set_training_mode(mode)
    return {name: torch.cat(items).numpy() for name, items in zip(OUTPUTS, zip(*batches, strict=True), strict=True)}


def _categorical(output):
    raw = output["raw_logits"].astype(np.float64)
    log = raw - np.logaddexp.reduce(raw, axis=1, keepdims=True)
    value = output["value"].astype(np.float64)
    if not np.isfinite(log).all() or not np.isfinite(value).all():
        raise FloatingPointError("O painel produziu logits ou valores não finitos")
    return np.exp(log), log, value


def _stats(values):
    if not values.size:
        return None
    return dict(mean=float(np.mean(values)), median=float(np.median(values)), p95=float(np.quantile(values, .95)))


def _drift(initial, current, safe, groups):
    p, log_p, previous_value = initial
    q, log_q, value = current
    order_p, order_q = (np.sort(probabilities, axis=1) for probabilities in (p, q))
    values = {
        "kl_initial_to_current": np.maximum(0.0, np.sum(p * (log_p - log_q), axis=1)),
        "total_variation": 0.5 * np.abs(q - p).sum(1),
        "margin_initial": order_p[:, -1] - order_p[:, -2],
        "margin_current": order_q[:, -1] - order_q[:, -2],
        "entropy_initial": -(p * log_p).sum(1),
        "entropy_current": -(q * log_q).sum(1),
        "value_initial": previous_value,
        "value_current": value,
        "value_delta": value - previous_value,
        "value_absolute_delta": np.abs(value - previous_value),
    }
    switched = p.argmax(1) != q.argmax(1)
    mass_p, mass_q = (np.clip((prob * safe).sum(1), 0.0, 1.0) for prob in (p, q))
    safe_masses = {"safe_mass_initial": mass_p, "safe_mass_current": mass_q, "safe_mass_delta": mass_q - mass_p}
    mixed = safe.any(1) & ~safe.all(1)
    return {
        name: {"states": len(indices), "argmax_changes": int(switched[indices].sum()),
               "argmax_change_rate": float(switched[indices].mean()),
               **{metric: _stats(data[indices]) for metric, data in values.items()},
               **{metric: _stats(data[indices]) for metric, data in safe_masses.items()},
               "mixed_states": int(mixed[indices].sum()),
               "safe_mass_delta_on_mixed_states": _stats(safe_masses["safe_mass_delta"][indices[mixed[indices]]])}
        for name, indices in groups.items()
    }


class FrozenPolicyPanel:
    def __init__(self, directory, encoder, source_policy, poll):
        self.poll = poll
        self.hashes = {}
        self.parts = {}
        manifest = json.loads((directory / "dataset-metadata.json").read_bytes())
        common_limit = encoder.groups["common"].rows
        legacy, archived = Encoder(common_limit), Encoder(common_limit, version=GEOMETRY_ENCODER_VERSION)
        if encoder.shape != archived.shape:
            raise ValueError("A política precisa aceitar o layout geométrico do painel congelado")
        for name, count in (("dataset.npz", 4096), ("dataset-transfer.npz", 557)):
            poll()
            path = directory / name
            self.hashes[name] = _file_digest(path)
            if self.hashes[name] != manifest["files"][name]["sha256"]:
                raise ValueError(f"Hash divergente no painel congelado. {path}")
            with np.load(path, allow_pickle=False) as data:
                vectors = expand_vectors(data["vector"], data["geometry"], legacy, archived)
                safe = (data["loss"] <= 1e-8) & ~data["death"]
                rows = [json.loads(line) for line in data["rows"]]
            if len(rows) != count or safe.shape != (count, source_policy.action_space.n):
                raise ValueError(f"Dimensões divergentes no painel congelado. {path}")
            groups = defaultdict(list)
            for i, row in enumerate(rows):
                wave, risk, factor = f"wave_{row['wave']}", row["risk"], row.get("factor")
                inferred_risk = "all_safe" if safe[i].all() else "mixed" if safe[i].any() else "all_danger"
                if risk != inferred_risk or 3001 <= row["seed"] <= 3010:
                    raise ValueError("Rótulo de segurança ou partição inválida no painel")
                labels = ["all", wave, risk, f"{wave}/{risk}"]
                if factor:
                    labels.extend((factor, f"{wave}/{factor}"))
                for label in labels:
                    groups[label].append(i)
            initial = _categorical(policy_outputs(source_policy, vectors, poll))
            self.parts[name] = (vectors, safe, {name: np.asarray(idx) for name, idx in groups.items()}, initial)
        self.weights = {name: value.detach().double().clone() for name, value in source_policy.named_parameters()}

    @torch.inference_mode()
    def measure(self, policy):
        with preserve_training_rng():
            self.poll()
            parts = {name: _drift(initial, _categorical(policy_outputs(policy, vectors, self.poll)), safe, groups)
                     for name, (vectors, safe, groups, initial) in self.parts.items()}
            updates = defaultdict(float)
            norms = defaultdict(float)
            for name, value in policy.named_parameters():
                baseline = self.weights[name]
                critic = name.startswith(("vf_features_extractor.", "mlp_extractor.value_net.", "value_net."))
                group = "critic" if critic else "actor"
                updates[group] += float((value.double() - baseline).square().sum())
                norms[group] += float(baseline.square().sum())
            updates["all"], norms["all"] = sum(updates.values()), sum(norms.values())
        return {"dataset_sha256": self.hashes, "geometry": "archived_v2", "safety_labels": "archived_physics_four_ticks",
                "comparison": "initial_policy_to_current_on_frozen_observations", "panels": parts,
                "weights": {name: {"delta_l2": value ** .5, "relative_delta_l2": (value / norms[name]) ** .5}
                            for name, value in updates.items()}}
