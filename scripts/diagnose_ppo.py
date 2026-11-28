"""Diagnostica checkpoints PPO confiáveis em observações reais de desenvolvimento."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from vs_sim.research.checkpoint import load_policy, runtime_versions
from vs_sim.research.contract import GEM_NEIGHBORS
from vs_sim.research.episode import Episode
from vs_sim.research.evaluate import baseline
from vs_sim.research.spatial_observation import region_index
from vs_sim.research.thermal import ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.rl import Action, discrete_direction
from vs_sim.validation import DT


STEPS = {"best": "step-06085120", "final": "step-06999040"}
HISTORICAL_FILES = ("monitor.json", "development.jsonl", "training.json")
BATCH_SIZE = 128
SAMPLE_STRIDE = 4
TIME_BINS_S = [0, 20, 40, 60, 120, 180, 240, 300, 315]
RESERVED_SEEDS = range(3001, 3011)
PERMUTATION_SEED = 619031
NEAR_DISTANCE_U = 0.05
ROTATION_DEG = 5
COMPARISON_ATOL = {"probability": 1e-7, "critic_value": 1e-5}
ENEMY_FIELDS = {"position": ("x", "y"), "distance": ("distance_u",), "velocity": ("vx", "vy"),
                "radius": ("radius_u",), "hp": ("hp",)}
GEM_FIELDS = {"position": ("x", "y"), "value": ("value_raw",)}
REMAINING = ("whip_native_remaining_s",)


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def optimizer_sha256(model):
    digest = sha256()

    def update(value):
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
            update([str(array.dtype), list(array.shape)])
            digest.update(array.tobytes())
        elif isinstance(value, dict):
            update(sorted(value.items()))
        elif isinstance(value, (list, tuple)):
            digest.update(f"[{len(value)}]".encode())
            for entry in value:
                update(entry)
        else:
            digest.update(json.dumps(value).encode() + b"\n")

    update(model.policy.optimizer.state_dict())
    return digest.hexdigest()


@torch.inference_mode()
def outputs(policy, vectors):
    policy.set_training_mode(False)
    probabilities, logs, values = [], [], []
    for start in range(0, len(vectors), BATCH_SIZE):
        tensor = policy.obs_to_tensor(vectors[start:start + BATCH_SIZE])[0]
        distribution = policy.get_distribution(tensor).distribution
        probabilities.append(distribution.probs.numpy())
        logs.append(distribution.logits.numpy())
        values.append(policy.predict_values(tensor).numpy().ravel())
    return np.concatenate(probabilities), np.concatenate(logs), np.concatenate(values)


def sample_episode(loaded, seed, navigator, count, poll, passive_first=False):
    preference = ("ArmorCharm", "AmountCharm") if seed % 2 else ("AmountCharm", "ArmorCharm")

    def select_upgrade(offers):
        available = {option.equipment_id for option in offers}
        return next((name for name in preference if name in available), offers[0].equipment_id)

    episode = Episode(loaded.config, loaded.experiment.environment, seed=seed,
                      upgrade_selector=select_upgrade if passive_first else None)
    learned = navigator in STEPS
    select = loaded.action if learned else baseline(navigator, seed)
    encoder = loaded.checkpoint.encoder
    candidates, times, decisions = [], [], []
    while episode.termination is None:
        poll()
        take = episode.decisions % SAMPLE_STRIDE == 0
        vector = encoder.encode(episode.observe()) if learned or take else None
        if take and passive_first:
            take = bool(np.any(encoder.view(vector, "passives")[:, -1]))
        if take:
            candidates.append(vector)
            times.append(episode.sim.t)
            decisions.append(episode.decisions)
        episode.step(select(vector if learned else episode.sim.t))

    # Um ponto no meio de cada estrato de tempo, sem repetir amostras curtas.
    times = np.asarray(times)
    if len(times):
        midpoints = times[0] + (np.arange(count) + 0.5) * (episode.sim.t - times[0]) / count
        after = np.searchsorted(times, midpoints).clip(0, len(times) - 1)
        before = np.maximum(0, after - 1)
        indices = np.unique(np.where(abs(times[before] - midpoints) < abs(times[after] - midpoints), before, after))
        rows = np.stack([candidates[index] for index in indices])
    else:
        indices = np.empty(0, dtype=int)
        rows = np.empty((0, *encoder.shape), np.float32)
    return rows, times[indices], {
        "navigator": navigator, "seed": seed, "passive_first": passive_first,
        "total_decisions": episode.decisions, "ticks": episode.ticks,
        "time_s": episode.sim.t, "termination": episode.termination,
        "sampled_decisions": [decisions[index] for index in indices],
    }


def sources(run, loaded):
    return {
        "run": {path: file_sha256(run / path) for path in HISTORICAL_FILES},
        "checkpoints": {
            name: {"step": STEPS[name], "model_sha256": item.checkpoint.manifest["model_sha256"],
                   "scenario_sha256": item.checkpoint.manifest["scenario_sha256"],
                   "manifest_sha256": file_sha256(item.checkpoint.directory / "manifest.json"),
                   "model_bytes": item.checkpoint.model_path.stat().st_size,
                   "optimizer_sha256": optimizer_sha256(item.model),
                   "optimizer_entries": len(item.model.policy.optimizer.state)}
            for name, item in loaded.items()
        },
    }


def passive_samples(loaded, seeds, poll):
    episodes, batches, times = [], [], []
    per_seed, remainder = divmod(64, len(seeds))
    for i, seed in enumerate(seeds):
        navigator = "best" if i % 2 == 0 else "final"
        subset, clock, episode = sample_episode(loaded[navigator], seed, navigator, per_seed + (i < remainder),
                                                poll, passive_first=True)
        batches.append(subset)
        times.extend(clock)
        episodes.append(episode)
        print(f"{navigator} + passivos / {seed} | {len(subset)} observações em {episode['time_s']:.2f} s", flush=True)
    return np.concatenate(batches), np.asarray(times), episodes


def write_capture(output, vectors, times, strata, metadata, loaded, thermal):
    arrays = {"vectors": vectors, "times": np.asarray(times), "strata": np.asarray(strata)}
    for name, item in loaded.items():
        thermal.poll()
        probabilities, _, values = outputs(item.model.policy, vectors)
        arrays.update({f"{name}_probabilities": probabilities, f"{name}_values": values})
    metadata["observations_sha256"] = sha256(vectors.tobytes()).hexdigest()
    with output.open("xb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), **arrays)
    print(f"{len(vectors)} observações e saídas de referência em {output}")


def capture(run, loaded, output, revision, thermal):
    started = perf_counter()
    settings = loaded["best"].experiment
    seeds = settings.seeds.development
    if any(seed in RESERVED_SEEDS for seed in seeds):
        raise ValueError("Uma seed reservada entrou no conjunto de desenvolvimento")
    if loaded["final"].experiment.environment != settings.environment:
        raise ValueError("Os checkpoints precisam usar o mesmo ambiente para a coleta")
    references = sources(run, loaded)
    if len({entry["scenario_sha256"] for entry in references["checkpoints"].values()}) != 1:
        raise ValueError("Os checkpoints precisam usar o mesmo cenário para a coleta")

    vectors, times, strata, episodes = [], [], [], []
    for navigator, count in (("best", 64), ("final", 64), ("east", 32), ("west", 32)):
        for seed in seeds:
            subset, clock, episode = sample_episode(loaded.get(navigator, loaded["best"]), seed, navigator,
                                                    count, thermal.poll)
            vectors.append(subset)
            times.extend(clock)
            strata.extend(["ppo" if navigator in STEPS else "fixed"] * len(subset))
            episodes.append(episode)
            print(f"{navigator} / {seed} | {len(subset)} observações em {episode['time_s']:.2f} s", flush=True)
    passive_vectors, passive_times, passive_episodes = passive_samples(loaded, seeds, thermal.poll)
    vectors.append(passive_vectors)
    times.extend(passive_times)
    strata.extend(["passive_first"] * len(passive_vectors))
    episodes.extend(passive_episodes)
    metadata = {"format": 1, "source_revision": revision, "versions": runtime_versions(),
                "sources": references, "dt_s": DT, "action_ticks": settings.environment.action_ticks,
                "horizon_s": settings.environment.horizon_s, "sample_stride": SAMPLE_STRIDE,
                "encoder": loaded["best"].checkpoint.encoder.specification(),
                "seeds": list(seeds), "episodes": episodes,
                "collection_wall_seconds": perf_counter() - started, "thermal": thermal.summary()}
    write_capture(output, np.concatenate(vectors), times, strata, metadata, loaded, thermal)


def stats(values):
    if not len(values):
        return {"n": 0, "mean": None, "median": None, "p95": None}
    return {"n": len(values), "mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))}


def by_stratum(strata):
    return {"all": np.ones(len(strata), dtype=bool),
            **{name: strata == name for name in ("ppo", "fixed", "passive_first")}}


class Fields:
    """Índices e escalas de um subconjunto de campos da especificação do encoder."""

    def __init__(self, group, names):
        lookup = {field["name"]: (i, field["scale"]) for i, field in enumerate(group["fields"])}
        self.columns, self.scales = zip(*(lookup[name] for name in names), strict=True)
        self.width = len(lookup)

    def valid(self, rows):
        return rows[..., self.width + np.asarray(self.columns)] == 1

    def raw(self, rows):
        values = rows[..., self.columns].astype(np.float64)
        for i, scale in enumerate(self.scales):
            if scale is not None:
                values[..., i] *= scale / (1 - np.abs(values[..., i]))
        return values

    def write(self, rows, selected, values):
        for i, (column, scale) in enumerate(zip(self.columns, self.scales, strict=True)):
            value = values[..., i][selected]
            rows[..., column][selected] = value / (np.abs(value) + scale) if scale is not None else value


def permutation(vectors, encoder, layout, group, kind, rng):
    variant = vectors.copy()
    rows = encoder.view(variant, group)
    eligible = np.zeros(len(vectors), dtype=bool)
    gaps, ranks = [], []
    distance = Fields(layout["common"], ENEMY_FIELDS["distance"])
    for i, row in enumerate(rows):
        present = np.flatnonzero(row[:, -1])
        if len(present) < 2:
            continue
        chosen = present
        if kind == "nearest":
            chosen = present[:2]
        elif kind == "adjacent_near":
            distances = distance.raw(row[present]).ravel()
            valid = distance.valid(row[present]).ravel()
            differences = np.abs(np.diff(distances))
            close = np.flatnonzero(valid[:-1] & valid[1:] & (differences <= NEAR_DISTANCE_U))
            if not len(close):
                continue
            first = close[0]
            chosen = present[first:first + 2]
            gaps.append(differences[first])
            ranks.append(int(chosen[0] + 1))
        if kind == "arbitrary":
            replacement = rng.permutation(chosen)
            while np.array_equal(replacement, chosen):
                replacement = rng.permutation(chosen)
        else:
            replacement = chosen[::-1]
        row[chosen] = row[replacement]  # Inclui as máscaras escalares e a presença.
        eligible[i] = True
    return variant, eligible, {"gap_u": gaps, "first_rank": ranks}


def first_eligible(eligible):
    return eligible & (np.cumsum(eligible, axis=1) == 1)


def both(values, mask):
    return np.all(values, axis=-1) & mask


def spatial_edit(vectors, encoder, layout, group, radial, sign):
    variant = vectors.copy()
    rows = encoder.view(variant, group)
    global_row = encoder.view(vectors, "global")[:, 0]
    xy_fields = Fields(layout[group], ("x", "y"))
    xy = xy_fields.raw(rows)
    eligible = both(xy_fields.valid(rows), rows[..., -1] == 1)
    radii_fields = Fields(layout["global"], ("near_radius", "mid_radius", "detail_radius"))
    radii = radii_fields.raw(global_row)
    eligible &= np.all(radii_fields.valid(global_row), axis=1)[:, None]
    distance = np.linalg.norm(xy, axis=-1)
    if radial:
        moved = xy * (1 + sign[..., None] * 0.05)
    else:
        angle = np.deg2rad(sign * ROTATION_DEG)
        x, y = xy[..., 0], xy[..., 1]
        moved = np.stack((x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle)), axis=-1)
    new_distance = np.linalg.norm(moved, axis=-1)
    if group == "gems":
        eligible[:, GEM_NEIGHBORS:] = False
    else:
        distance_field = Fields(layout[group], ENEMY_FIELDS["distance"])
        stored = distance_field.raw(rows)[..., 0]
        known = distance_field.valid(rows)[..., 0] & (rows[..., -1] == 1)
        eligible &= known
        if radial:
            eligible[:, 1:] &= ~known[:, :-1] | (new_distance[:, 1:] >= stored[:, :-1])
            eligible[:, :-1] &= ~known[:, 1:] | (new_distance[:, :-1] <= stored[:, 1:])
        camera = Fields(layout["global"], ("camera_width", "camera_height"))
        half_size = camera.raw(global_row)[:, None, :] / 2
        within = np.all(np.abs(xy) <= half_size, axis=-1)
        within_new = np.all(np.abs(moved) <= half_size, axis=-1)
        eligible &= ~np.all(camera.valid(global_row), axis=1)[:, None] | (within == within_new)

    chosen = np.zeros_like(eligible)
    for i, row in enumerate(eligible):
        for j in np.flatnonzero(row):
            old_region = region_index(*xy[i, j], distance[i, j], radii[i])
            if region_index(*moved[i, j], new_distance[i, j], radii[i]) == old_region:
                chosen[i, j] = True
                break
    xy_fields.write(rows, chosen, moved)
    if radial:
        distance_field.write(rows, chosen, new_distance[..., None])
    return variant


def scaled_enemies(vectors, encoder, layout, group, names, factor):
    variant = vectors.copy()
    rows = encoder.view(variant, group)
    fields = Fields(layout[group], names)
    raw = fields.raw(rows)
    valid = both(fields.valid(rows), rows[..., -1] == 1)
    if names[0] == "radius_u":
        circular = Fields(layout[group], ("body_circle",))
        valid &= circular.valid(rows)[..., 0] & (circular.raw(rows)[..., 0] == 1)
    chosen = first_eligible(valid & np.any(raw != 0, axis=-1))
    fields.write(rows, chosen, raw * factor[..., None])
    return variant


def merge_edits(vectors, *variants):
    result = vectors.copy()
    for variant in variants:
        changed = variant != vectors
        result[changed] = variant[changed]
    return result


def enemy_edits(vectors, encoder, layout, group, sign):
    changes = {
        "position": spatial_edit(vectors, encoder, layout, group, False, sign),
        "distance": spatial_edit(vectors, encoder, layout, group, True, sign),
        "velocity": scaled_enemies(vectors, encoder, layout, group, ENEMY_FIELDS["velocity"], 1 + sign * 0.10),
        "radius": scaled_enemies(vectors, encoder, layout, group, ("radius_u", "width_u", "height_u"), 1 + sign * 0.10),
        "hp": scaled_enemies(vectors, encoder, layout, group, ENEMY_FIELDS["hp"], np.asarray(0.90)),
    }
    yield group, merge_edits(vectors, *(changes[name] for name in ("position", "velocity", "radius", "hp")))
    for name, variant in changes.items():
        yield f"{group}.{name}", variant


def gem_edits(vectors, encoder, layout, sign):
    position = spatial_edit(vectors, encoder, layout, "gems", False, sign)
    value = vectors.copy()
    rows = encoder.view(value, "gems")
    fields = Fields(layout["gems"], GEM_FIELDS["value"])
    raw = np.rint(fields.raw(rows))
    trial = raw + 1
    eligible = both(fields.valid(rows), rows[..., -1] == 1)
    if rows.shape[1] > GEM_NEIGHBORS:
        extra = eligible[:, GEM_NEIGHBORS:]
        eligible[:, :GEM_NEIGHBORS] &= ~extra | (trial[:, :GEM_NEIGHBORS, 0] < raw[:, GEM_NEIGHBORS:, 0])
        eligible[:, GEM_NEIGHBORS:] = False
    fields.write(rows, first_eligible(eligible), trial)
    yield "gems", merge_edits(vectors, position, value)
    yield "gems.position", position
    yield "gems.value", value


def global_edit(vectors, encoder, layout):
    variant = vectors.copy()
    rows = encoder.view(variant, "global")
    fields = Fields(layout["global"], ("hp", "hp_max", "hp_fraction"))
    raw = fields.raw(rows)
    eligible = np.all(fields.valid(rows), axis=-1) & (raw[..., 1] > 0) & (raw[..., 0] > 0)
    # hp_max é lido para impor a relação, mas fica constante no vetor.
    health = raw[..., 0] * 0.90
    fields = Fields(layout["global"], ("hp", "hp_fraction"))
    fields.write(rows, eligible, np.stack((health, health / raw[..., 1]), axis=-1))
    return variant


def regions_edit(vectors, encoder, layout, sign):
    variant = vectors.copy()
    rows = encoder.view(variant, "regions")
    fields = Fields(layout["regions"], tuple(f"speed_u_s.{name}" for name in ("min", "max", "sum", "mean")))
    eligible = both(fields.valid(rows), rows[..., -1] == 1)
    fields.write(rows, eligible, fields.raw(rows) * (1 + sign[..., None] * 0.10))
    return variant


def weapon_edits(vectors, encoder, layout, sign):
    cooldown = vectors.copy()
    rows = encoder.view(cooldown, "weapons")
    clock = Fields(layout["weapons"], REMAINING)
    interval = Fields(layout["weapons"], ("interval_configured_raw",))
    global_row = encoder.view(vectors, "global")
    multiplier = Fields(layout["global"], ("cooldown_raw",))
    cycle = interval.raw(rows) * 0.001 * multiplier.raw(global_row)
    safe = clock.valid(rows) & interval.valid(rows) & multiplier.valid(global_row) & (cycle > 0)
    eligible = both(safe, rows[..., -1] == 1)
    raw = clock.raw(rows)
    target = raw + 0.05 * sign[..., None]
    target = np.where((0 <= target) & (target <= cycle), target, raw - 0.05 * sign[..., None])
    clock.write(rows, both((0 <= target) & (target <= cycle), eligible), target)

    geometry = vectors.copy()
    rows = encoder.view(geometry, "weapons")
    rectangles = encoder.view(geometry, "whip_geometry")
    area = Fields(layout["weapons"], ("area_configured_raw",))
    sizes = Fields(layout["whip_geometry"], ("width", "height"))
    present = rectangles[..., -1] == 1
    known = np.all(~present | np.all(sizes.valid(rectangles), axis=-1), axis=1, keepdims=True)
    eligible = known & np.any(present, axis=1, keepdims=True) & area.valid(rows)[..., 0] & (rows[..., -1] == 1)
    factor = 1 + sign[..., None] * 0.10
    area.write(rows, eligible, area.raw(rows) * factor)
    sizes.write(rectangles, eligible & present, sizes.raw(rectangles) * factor)
    yield "weapons_geometry", merge_edits(vectors, cooldown, geometry)
    yield "weapons.cooldown", cooldown
    yield "weapons_geometry.area", geometry


def passives_edit(vectors, encoder, layout, sign, max_levels):
    variant = vectors.copy()
    rows = encoder.view(variant, "passives")
    level = Fields(layout["passives"], ("level",))
    raw = np.rint(level.raw(rows))
    target = raw + sign[..., None]
    target = np.where((1 <= target) & (target <= max_levels), target, raw - sign[..., None])
    eligible = both(level.valid(rows) & (1 <= target) & (target <= max_levels), rows[..., -1] == 1)
    level.write(rows, first_eligible(eligible), target)
    return variant


def field_edits(vectors, encoder, layout, max_levels):
    sign = np.where(np.arange(len(vectors)) % 2 == 0, 1, -1)[:, None]
    for group in ("common", "priority"):
        yield from enemy_edits(vectors, encoder, layout, group, sign)
    yield from gem_edits(vectors, encoder, layout, sign)
    yield "global", global_edit(vectors, encoder, layout)
    yield "regions", regions_edit(vectors, encoder, layout, sign)
    yield from weapon_edits(vectors, encoder, layout, sign)
    yield "passives", passives_edit(vectors, encoder, layout, sign, max_levels)


def gradients(policy, vectors, poll):
    policy.set_training_mode(False)
    actor, critic = [], []
    for start in range(0, len(vectors), BATCH_SIZE):
        poll()
        tensor = policy.obs_to_tensor(vectors[start:start + BATCH_SIZE])[0].requires_grad_()
        logs = policy.get_distribution(tensor).distribution.logits
        probabilities = logs.detach().exp()
        diagonal = torch.zeros_like(tensor)
        for action in range(logs.shape[1]):
            grad, = torch.autograd.grad(logs[:, action].sum(), tensor, retain_graph=action + 1 < logs.shape[1])
            diagonal.add_(probabilities[:, action, None] * grad.square())
        grad, = torch.autograd.grad(policy.predict_values(tensor).sum(), tensor)
        actor.append(diagonal.sqrt().numpy())
        critic.append(grad.abs().numpy())
    return np.concatenate(actor), np.concatenate(critic)


def gradient_summary(vectors, actor, critic, encoder, layout, strata):
    probes = {name: [(name, slice(None), None)] for name in layout if name not in ("weapons", "whip_geometry")}
    probes["weapons_geometry"] = [(name, slice(None), None) for name in ("weapons", "whip_geometry")]
    for group, families in (("common", ENEMY_FIELDS), ("priority", ENEMY_FIELDS), ("gems", GEM_FIELDS),
                            ("weapons", {"cooldown": REMAINING}), ("passives", {"level": ("level",)})):
        probes.update({f"{group}.{name}": [(group, slice(None), fields)] for name, fields in families.items()})
    probes.update({"common.first_two": [("common", slice(0, 2), None)],
                   "common.remaining": [("common", slice(2, None), None)]})
    report = {}
    for name, groups in probes.items():
        size = np.zeros(len(vectors), dtype=int)
        actor_squared, critic_squared = np.zeros(len(vectors)), np.zeros(len(vectors))
        for group, subset, fields in groups:
            info = layout[group]
            selection = Fields(info, fields or tuple(field["name"] for field in info["fields"]))
            valid = selection.valid(encoder.view(vectors, group)[:, subset])
            # Zero conhecido em uma região ausente ou em um slot de passivo entra no cálculo.
            actor_part = encoder.view(actor, group)[:, subset, selection.columns]
            critic_part = encoder.view(critic, group)[:, subset, selection.columns]
            size += valid.sum(axis=(1, 2))
            actor_squared += (actor_part**2 * valid).sum(axis=(1, 2))
            critic_squared += (critic_part**2 * valid).sum(axis=(1, 2))
        denominator = np.maximum(size, 1)
        report[name] = {}
        for stratum, eligible in strata.items():
            chosen = eligible & (size > 0)
            report[name][stratum] = {
                "valid_scalars": stats(size[chosen]),
                "actor_score_rms": stats(np.sqrt(actor_squared[chosen] / denominator[chosen])),
                "critic_gradient_rms": stats(np.sqrt(critic_squared[chosen] / denominator[chosen])),
            }
    return report


def comparison(before, after):
    _, old_logs, old_values = before
    _, new_logs, new_values = after
    old_logs = old_logs.astype(np.float64)
    new_logs = new_logs.astype(np.float64)
    old_logs -= np.logaddexp.reduce(old_logs, axis=1, keepdims=True)
    new_logs -= np.logaddexp.reduce(new_logs, axis=1, keepdims=True)
    p, q = np.exp(old_logs), np.exp(new_logs)
    return (old_logs.argmax(axis=1), new_logs.argmax(axis=1), np.abs(p - q).sum(axis=1) / 2,
            np.maximum(0, (p * (old_logs - new_logs)).sum(axis=1)), np.abs(old_values - new_values))


def permutation_summary(before, after, eligible, metadata, strata):
    old, new, tv, kl, critic = comparison(before, after)
    directions = np.asarray([discrete_direction(action) for action in Action])
    azimuths = np.rad2deg(np.arctan2(directions[:, 1], directions[:, 0]))
    angle = np.abs((azimuths[new] - azimuths[old] + 180) % 360 - 180)
    old_idle, new_idle = old == Action.IDLE, new == Action.IDLE
    gap = np.full(len(old), np.nan)
    rank = gap.copy()
    if metadata["gap_u"]:
        gap[eligible], rank[eligible] = metadata["gap_u"], metadata["first_rank"]
    result = {}
    for name, subset in strata.items():
        chosen = eligible & subset
        both_moving = chosen & ~old_idle & ~new_idle
        result[name] = {
            "eligible": int(chosen.sum()), "argmax_change_pct": stats(100.0 * (old[chosen] != new[chosen])),
            "total_variation": stats(tv[chosen]), "kl_original_to_perturbed": stats(kl[chosen]),
            "critic_abs_change": stats(critic[chosen]), "angle_deg_both_moving": stats(angle[both_moving]),
            "moving_to_idle": int(np.sum(chosen & ~old_idle & new_idle)),
            "idle_to_moving": int(np.sum(chosen & old_idle & ~new_idle)),
            "idle_to_idle": int(np.sum(chosen & old_idle & new_idle)),
        }
        if metadata["gap_u"]:
            result[name].update(gap_u=stats(gap[chosen]), first_rank=stats(rank[chosen]),
                                nearest_pair=int(np.count_nonzero(rank[chosen] == 1)))
    return result


def perturbation_summary(before, after, norm, changed, strata):
    old, new, tv, _, critic = comparison(before, after)
    result = {}
    for name, subset in strata.items():
        chosen = subset & (norm > 0)
        result[name] = {
            "edited_scalars": stats(changed[chosen]), "input_l2": stats(norm[chosen]),
            "argmax_change_pct": stats(100.0 * (old[chosen] != new[chosen])),
            "total_variation": stats(tv[chosen]), "critic_abs_change": stats(critic[chosen]),
            "tv_per_input_l2": stats(tv[chosen] / norm[chosen]),
            "critic_abs_per_input_l2": stats(critic[chosen] / norm[chosen]),
        }
    return result


def sample_coverage(vectors, times, strata, encoder, spec):
    rows_present = {group: np.count_nonzero(encoder.view(vectors, group)[..., -1], axis=1) for group in spec["groups"]}
    sampling = {}
    for name, subset in strata.items():
        sampling[name] = {
            "count": int(subset.sum()), "time_bins_count": np.histogram(times[subset], TIME_BINS_S)[0].tolist(),
            "time_min_s": float(min(times[subset], default=0.0)), "time_max_s": float(max(times[subset], default=0.0)),
            "present_rows_histogram": {group: np.bincount(count[subset]).tolist()
                                       for group, count in rows_present.items()},
            "passive_present_counts": dict(zip(spec["passive_types"], np.count_nonzero(
                encoder.view(vectors[subset], "passives")[..., -1], axis=0).tolist(), strict=True)),
        }
    return sampling


def check_restore(item, reference, probabilities, values, name, source):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan

    from vs_sim.research.env import ResearchEnv
    from vs_sim.research.train import _training_model

    old_probabilities, old_values = reference[f"{name}_probabilities"], reference[f"{name}_values"]
    np.testing.assert_allclose(probabilities, old_probabilities, rtol=0, atol=COMPARISON_ATOL["probability"])
    np.testing.assert_allclose(values, old_values, rtol=0, atol=COMPARISON_ATOL["critic_value"])
    vectors = reference["vectors"]
    env = VecCheckNan(DummyVecEnv([
        lambda: ResearchEnv(item.config, item.experiment.environment) for _ in range(item.experiment.ppo.n_envs)
    ]), raise_exception=True, warn_once=False)
    try:
        resumed = _training_model(env, item.experiment, item.checkpoint, False)
        resumed_probabilities, _, resumed_values = outputs(resumed.policy, vectors)
        np.testing.assert_allclose(resumed_probabilities, old_probabilities, rtol=0, atol=COMPARISON_ATOL["probability"])
        np.testing.assert_allclose(resumed_values, old_values, rtol=0, atol=COMPARISON_ATOL["critic_value"])
        assert optimizer_sha256(resumed) == source["optimizer_sha256"]
    finally:
        env.close()
    return {
        "timesteps": item.model.num_timesteps, "architecture_in_manifest": item.checkpoint.manifest.get("architecture"),
        "probability_max_abs": float(np.max(np.abs(probabilities - old_probabilities))),
        "critic_value_max_abs": float(np.max(np.abs(values - old_values))),
        "argmax_changes": int(np.count_nonzero(probabilities.argmax(axis=1) != old_probabilities.argmax(axis=1))),
        "resume_probability_max_abs": float(np.max(np.abs(resumed_probabilities - old_probabilities))),
        "resume_critic_value_max_abs": float(np.max(np.abs(resumed_values - old_values))),
        "resume_optimizer_sha256": optimizer_sha256(resumed),
        "resume_optimizer_entries": len(resumed.policy.optimizer.state),
    }


@torch.inference_mode()
def inference_benchmark(item, vectors, poll, *, batches=(1, 4), forward_batch=None):
    policy = item.model.policy
    policy.set_training_mode(False)

    def parameter_count(*modules):
        parameters = {id(p): p for module in modules for p in module.parameters() if p.requires_grad}
        return sum(p.numel() for p in parameters.values())

    def actor_and_critic(tensor):
        return policy.get_distribution(tensor).distribution.probs, policy.predict_values(tensor)

    parameters = {
        "actor": parameter_count(policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net),
        "critic": parameter_count(policy.vf_features_extractor, policy.mlp_extractor.value_net, policy.value_net),
        "total": parameter_count(policy),
    }
    repetitions, calls = 24, 64

    def input_batches(batch_size):
        indices = np.linspace(0, len(vectors) - 1, calls * batch_size, dtype=int)
        return [vectors[index] for index in indices.reshape(calls, batch_size)]

    def measure(call, inputs):
        for values in inputs:
            call(values)
        elapsed = []
        for _ in range(repetitions):
            poll()
            start = perf_counter()
            for values in inputs:
                call(values)
            elapsed.append((perf_counter() - start) * 1_000_000 / calls)
        return stats(elapsed)

    latencies = {}
    for batch_size in batches:
        arrays = input_batches(batch_size)
        latencies[str(batch_size)] = {
            "predict_deterministic": measure(lambda obs: item.model.predict(obs, deterministic=True), arrays),
            "probabilities_and_critic": measure(actor_and_critic, [policy.obs_to_tensor(x)[0] for x in arrays]),
        }
    if forward_batch is not None:
        tensors = [policy.obs_to_tensor(x)[0] for x in input_batches(forward_batch)]
        latencies.setdefault(str(forward_batch), {})["policy_forward"] = measure(
            lambda obs: policy(obs, deterministic=True), tensors,
        )
    return {"parameters": parameters, "latency_us_per_batch": latencies, "calls_per_repetition": calls,
            "repetitions": repetitions, "warmup_calls": calls}


def diagnose(args, loaded, reference, thermal):
    started = perf_counter()
    vectors, times, strata = (reference[name] for name in ("vectors", "times", "strata"))
    strata = by_stratum(strata)
    meta = json.loads(reference["metadata"].item())
    current_sources = sources(args.run, loaded)
    if current_sources != meta["sources"] or sha256(vectors.tobytes()).hexdigest() != meta["observations_sha256"]:
        raise ValueError("O run, o estado do otimizador ou as observações divergem da captura")
    encoder = loaded["best"].checkpoint.encoder
    spec = encoder.specification()
    if spec != meta["encoder"]:
        raise ValueError("O layout atual diverge da captura")
    layout = spec["groups"]
    original = {name: outputs(item.model.policy, vectors) for name, item in loaded.items()}
    result = {name: {"compatibility": check_restore(item, reference, original[name][0], original[name][2],
                                                   name, current_sources["checkpoints"][name])}
              for name, item in loaded.items()}
    inference = inference_benchmark(loaded["best"], vectors, thermal.poll)
    for name, item in loaded.items():
        actor, critic = gradients(item.model.policy, vectors, thermal.poll)
        result[name]["gradients"] = gradient_summary(vectors, actor, critic, encoder, layout, strata)
        result[name]["permutations"] = {}
        result[name]["field_perturbations"] = {}
    rng = np.random.default_rng(PERMUTATION_SEED)
    trials = (("common", "nearest"), ("common", "adjacent_near"), ("common", "arbitrary"),
              ("priority", "arbitrary"), ("gems", "arbitrary"))
    for group, kind in trials:
        thermal.poll()
        variant, eligible, metadata = permutation(vectors, encoder, layout, group, kind, rng)
        for name, item in loaded.items():
            result[name]["permutations"][f"{group}.{kind}"] = permutation_summary(
                original[name], outputs(item.model.policy, variant), eligible, metadata, strata)
    equipment = {entry.id: entry.max_level for entry in loaded["best"].config.progression.equipment}
    max_levels = np.asarray([equipment[name] for name in spec["passive_types"]])[None, :, None]
    for probe, variant in field_edits(vectors, encoder, layout, max_levels):
        thermal.poll()
        delta = variant - vectors
        norm = np.linalg.norm(delta, axis=1)
        changed = np.count_nonzero(delta, axis=1)
        for name, item in loaded.items():
            result[name]["field_perturbations"][probe] = perturbation_summary(
                original[name], outputs(item.model.policy, variant), norm, changed, strata)
    return {
        "format": 1, "run": str(args.run), "capture": meta, "historical_sources_match": True,
        "versions": runtime_versions(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "threads": {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
        "sample_time_edges_s": TIME_BINS_S, "observations": sample_coverage(vectors, times, strata, encoder, spec),
        "protocol": {"atol": COMPARISON_ATOL, "inference_batch_for_diagnostics": BATCH_SIZE,
                     "permutation_seed": PERMUTATION_SEED, "adjacent_near_max_gap_u": NEAR_DISTANCE_U,
                     "rotation_deg": ROTATION_DEG, "statistics": ["mean", "median", "p95"]},
        "policies": result, "inference_benchmark": inference,
        "parallel_benchmark": json.loads(args.parallel_benchmark.read_bytes()) if args.parallel_benchmark else None,
        "diagnostics_wall_seconds": perf_counter() - started, "thermal": thermal.summary(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--revision", help="Revisão do código usada na coleta")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", type=Path, help="Caminho novo para a amostra e as saídas de referência")
    mode.add_argument("--reference", type=Path, help="Amostra com as saídas anteriores para reprodução e comparação")
    parser.add_argument("--output", type=Path, help="Novo JSON de resultados ao usar --reference")
    parser.add_argument("--parallel-benchmark", type=Path, help="JSON opcional da bancada de treino com quatro ambientes")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    destination = args.capture or args.output
    if destination is None:
        parser.error("--reference exige --output")
    if destination.exists():
        parser.error(f"Use um caminho novo: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    thermal = thermal_from_args(args)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        thermal.poll()
        loaded = {name: load_policy(args.run / "checkpoints" / step) for name, step in STEPS.items()}
        if args.capture is not None:
            capture(args.run, loaded, args.capture, args.revision, thermal)
        else:
            with np.load(args.reference, allow_pickle=False) as reference:
                report = diagnose(args, loaded, reference, thermal)
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            print(f"Relatório salvo em {args.output}")
    except ThermalStop as exc:
        parser.exit(2, f"Limite térmico atingido ({exc.current_c:g} °C).\n")


if __name__ == "__main__":
    main()
