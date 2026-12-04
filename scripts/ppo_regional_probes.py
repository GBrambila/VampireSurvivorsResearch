"""Intervenções locais e métricas de inferência do censo regional V4."""

from contextlib import contextmanager
from time import perf_counter_ns

import numpy as np
import torch

from vs_sim.research.contract import REGION_COUNT
from vs_sim.rl import Action

from .diagnose_ppo_policy_comparison import inspect_policy, stats


SECTORS = 8
RINGS = REGION_COUNT // SECTORS
MIXES = {"original": None, "identity": (0., 0.), "angular": (.25, 0.), "radial": (0., .25),
         "angular_radial": (.125, .125)}
MOVEMENT = np.arange(len(Action)) != int(Action.IDLE)


def mixing_matrix(angular, radial):
    """Discretização residual com contorno circular angular e borda radial refletida."""
    if not (0 <= angular <= 1 and 0 <= radial <= 1 and angular + radial <= 1):
        raise ValueError("Os pesos da mistura regional precisam somar no máximo um")
    matrix = torch.eye(REGION_COUNT, dtype=torch.float32) * (1 - angular - radial)
    for cell in range(REGION_COUNT):
        ring, sector = divmod(cell, SECTORS)
        for delta in (-1, 1):
            matrix[cell, ring * SECTORS + (sector + delta) % SECTORS] += angular / 2
            matrix[cell, min(RINGS - 1, max(0, ring + delta)) * SECTORS + sector] += radial / 2
    return matrix


@contextmanager
def mix_regions(policy, matrix):
    if matrix is None:
        yield
        return
    if policy.share_features_extractor or matrix.shape != (REGION_COUNT, REGION_COUNT):
        raise ValueError("A bancada regional exige extratores independentes e a grade V4")
    handles = []
    try:
        for extractor in (policy.pi_features_extractor, policy.vf_features_extractor):
            handles.append(extractor.region_encoder.register_forward_hook(
                lambda _module, _args, embeddings: matrix @ embeddings,
            ))
        yield
    finally:
        for handle in handles:
            handle.remove()


def infer(policy, vectors, encoder, matrices, poll):
    outputs, layers = {}, {}
    for name, matrix in matrices.items():
        with mix_regions(policy, matrix):
            output, trace = inspect_policy(policy, vectors, encoder, poll)
        layers[name] = {key: value for key, value in trace.items()
                        if key.endswith(("/region_encoder", "/features")) or "/mlp_" in key}
        outputs[name] = output
    if "identity" in matrices:
        for key, array in outputs["original"].items():
            np.testing.assert_array_equal(array, outputs["identity"][key])
        for key, array in layers["original"].items():
            np.testing.assert_array_equal(array, layers["identity"][key])
    return outputs, layers


def angular_retention(original, mixed, groups):
    """Mede a primeira harmônica e o contraste entre setores, por anel e canal."""
    result = {}
    for name, values in original.items():
        if not name.endswith("/region_encoder"):
            continue
        a, b = (np.fft.rfft(trace[name].reshape(len(values), RINGS, SECTORS, -1), axis=2)
                for trace in (original, mixed))
        features = {"first_harmonic": (a[:, :, 1], b[:, :, 1]),
                    "angular_contrast": (a[:, :, 1:], b[:, :, 1:])}
        result[name] = {}
        for feature, (left, right) in features.items():
            result[name][feature] = {}
            for group, indices in groups.items():
                x, y = left[indices].ravel(), right[indices].ravel()
                norm, after = np.linalg.norm(x), np.linalg.norm(y)
                result[name][feature][group] = {
                    "norm_ratio": float(after / norm) if norm else None,
                    "direction_cosine": float(np.clip(np.vdot(x, y).real / (norm * after), -1, 1))
                    if norm and after else None,
                }
    return result


def best_actions(outcomes, objective):
    """Preferência local por segurança, ou por oportunidade entre ações sem dano."""
    safe = np.array([row["hp_lost"] <= 1e-8 for row in outcomes])
    if objective == "hp_lost":
        return safe if safe.any() and not safe.all() else None
    opportunities = np.array([row[objective] for row in outcomes])
    if safe.sum() < 2 or opportunities[safe].min() == opportunities[safe].max():
        return None
    return safe & (opportunities == opportunities[safe].max())


def defensive_scores(probs, outcomes):
    safe = outcomes["hp_lost"] <= 1e-8
    mixed = safe.any(1) & ~safe.all(1)
    blocked = outcomes["partial_wall_ticks"] + outcomes["full_wall_ticks"] > 0
    wall_mixed = blocked[:, MOVEMENT].any(1) & ~blocked[:, MOVEMENT].all(1)
    chosen = probs.argmax(1)
    indices = np.arange(len(probs))
    moving = probs[:, MOVEMENT]
    all_rows = np.ones(len(probs), dtype=bool)
    scores = {
        "safe_mass": ((probs * safe).sum(1), mixed),
        "argmax_safe": (safe[indices, chosen].astype(float), mixed),
        "blocked_mass_given_movement": ((moving * blocked[:, MOVEMENT]).sum(1) / moving.sum(1), wall_mixed),
        "argmax_blocked": (blocked[indices, chosen].astype(float), wall_mixed),
        "argmax_idle": ((chosen == int(Action.IDLE)).astype(float), wall_mixed),
        **{f"expected_{key}": ((probs * outcomes[key]).sum(1), all_rows)
           for key in ("hp_lost", "hits", "xp_collected", "partial_wall_ticks", "full_wall_ticks")},
    }
    for key in ("hits", "xp_collected"):
        values = outcomes[key]
        maximum = np.where(safe, values, -np.inf).max(1)
        minimum = np.where(safe, values, np.inf).min(1)
        best_safe = safe & (values == maximum[:, None])
        scores[f"mass_best_safe_{key}"] = ((probs * best_safe).sum(1), maximum > minimum)
    return scores


def defense_contrasts(before, after, outcomes, groups):
    original, altered = (defensive_scores(p, outcomes) for p in (before, after))
    result = {}
    for group, indices in groups.items():
        result[group] = {}
        for key, (values, eligible) in original.items():
            selected = indices[eligible[indices]]
            x, y = values[selected], altered[key][0][selected]
            delta = y - x
            result[group][key] = {
                "n": len(x), "original": stats(x), "mixed": stats(y), "delta_mean": float(delta.mean()) if len(x) else None,
                "increased": int((delta > 1e-7).sum()), "decreased": int((delta < -1e-7).sum()),
            }
    return result


def physical_response(before, after, preferred_before, preferred_after, indices):
    """Aferição da resposta em pares em que alternativas ganham e perdem preferência física."""
    gained = preferred_after & ~preferred_before
    lost = preferred_before & ~preferred_after
    choice, next_choice = before.argmax(1), after.argmax(1)
    rows = np.arange(len(choice))
    needs_change = lost[rows, choice]
    recovered = needs_change & preferred_after[rows, next_choice]
    response = after - before
    effects = {
        "mass_preferred_before": (before * preferred_before).sum(1),
        "mass_preferred_after": (after * preferred_after).sum(1),
        "mass_response_to_new_set": (response * preferred_after).sum(1),
        "mass_gain_in_gained_actions": (response * gained).sum(1),
        "mass_removed_from_lost_actions": -(response * lost).sum(1),
    }
    return {"pairs": len(indices), "argmax_needed_change": int(needs_change[indices].sum()),
            "argmax_recovered": int(recovered[indices].sum()),
            **{name: stats(values[indices]) for name, values in effects.items()}}


@torch.inference_mode()
def benchmark(policy, vectors, matrices, poll):
    """Inferência com tensores residentes na CPU, tempos intercalados e aquecimento."""
    result = {}
    tensor = torch.from_numpy(vectors)
    for batch_size in (1, 128):
        batches = (list(tensor[::16].split(1)) if batch_size == 1 else list(tensor.split(batch_size)))
        for scope in ("actor", "actor_critic"):
            def forward(batch):
                if scope == "actor":
                    return policy.get_distribution(batch).distribution.probs
                actor, critic = policy.extract_features(batch)
                logits = policy.action_net(policy.mlp_extractor.forward_actor(actor))
                return logits.softmax(dim=-1), policy.value_net(policy.mlp_extractor.forward_critic(critic))

            repeats = 8
            cycles = 4 if batch_size == 1 else 2
            elapsed = {label: [] for label in matrices}
            labels = list(matrices)
            for rep in range(repeats):
                order = labels[rep % len(labels):] + labels[:rep % len(labels)]
                for label in order if rep % 2 == 0 else reversed(order):
                    poll()
                    with mix_regions(policy, matrices[label]):
                        for batch in batches:
                            forward(batch)
                        start = perf_counter_ns()
                        for _ in range(cycles):
                            for batch in batches:
                                forward(batch)
                        elapsed[label].append((perf_counter_ns() - start) / (1e3 * sum(map(len, batches)) * cycles))
            baseline = np.array(elapsed["original"])
            result[f"{scope}/{batch_size}"] = {
                "observations_per_repetition": sum(map(len, batches)) * cycles,
                "microseconds_per_observation": elapsed,
                "summary": {label: {**stats(np.array(samples)),
                                    "paired_overhead_us": stats(np.array(samples) - baseline),
                                    "paired_overhead_percent": stats(100 * (np.array(samples) / baseline - 1))}
                            for label, samples in elapsed.items()},
            }
    return result
