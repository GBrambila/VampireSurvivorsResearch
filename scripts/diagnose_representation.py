"""Audite o encoder e compare ablações em políticas PPO congeladas."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from vs_sim.research.performance import limit_numeric_threads, peak_rss_bytes

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from . import diagnose_survival as survival
from . import diagnose_survival_v2 as history
from . import representation_dataset as dataset
from . import representation_geometry as geom
from .diagnose_ppo import Fields, file_sha256, outputs, stats
from vs_sim.research.episode import Episode
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args


MASKS = {"position": ("x", "y"), "distance": ("distance_u",), "radius": ("radius_u",),
         "body_size": ("radius_u", "width_u", "height_u"), "velocity": ("vx", "vy"),
         "contact_power": ("attack_power_raw",)}
FACTORS = (1.0, 0.75, 0.50, 0.25, 0.0)
INPUT_EDITS = ("original", "identity/hidden", "identity/standard",
               *(f"hp/{kind}/{scope}" for kind in ("hidden", *geom.HP_MODES)
                 for scope in ("individual", "regional", "both")),
               *(f"geometry/{name}" for name in MASKS))
ATTENUATIONS = tuple(f"embedding/{group}/{f:g}" for group in ("common", "priority", "regions") for f in FACTORS)
LIVE_FALLBACK = Path("tests/fixtures/observation_contract/live-0280.json")


@contextmanager
def attenuate(policy, group, factor):
    """Escala saídas aprendidas. Contagens e mínimos são calculados normalmente."""
    with ExitStack() as resources:
        for extractor in (policy.pi_features_extractor, policy.vf_features_extractor):
            if group == "regions":
                hook = extractor.region_encoder.register_forward_hook(lambda _module, _inputs, out: out * factor)
                resources.callback(hook.remove)
            else:
                index = 0 if group == "common" else 1

                def scaled(original, sizes):
                    def encode(*args):
                        parts = list(original(*args).split(sizes, dim=1))
                        parts[index] = parts[index] * factor
                        return torch.cat(parts, dim=1)
                    return encode

                resources.enter_context(patch.object(extractor, "_encode_enemies",
                                                     scaled(extractor._encode_enemies, extractor._enemy_counts)))
        yield


def edit_observations(vectors, encoder, edit, hp_edits=None, layout=None):
    changed = vectors.copy()
    family, _, rest = edit.partition("/")
    if family == "identity":
        geom.type_edit(changed, encoder, standard=rest == "standard")
    elif family == "geometry":
        for group in geom.ENEMIES:
            geom.mask_fields(changed, encoder, group, MASKS[rest])
    elif family == "hp":
        kind, scope = rest.split("/")
        if kind == "hidden":
            for group, fields in geom.HP_GROUPS.items():
                if scope == "both" or (group == "regions") == (scope == "regional"):
                    geom.mask_fields(changed, encoder, group, fields)
            if scope != "individual":
                geom.mask_fields(changed, encoder, "global", ("property_valid.hp",))
        else:
            geom.apply_hp_patch(changed, encoder, layout, hp_edits, scope)
    return changed


def _groups(rows):
    result = defaultdict(list)
    for i, row in enumerate(rows):
        prefix = row["split"]
        role = ("contact_with_loss" if row["chosen_hp_loss"] > survival.EPS else
                "close_without_loss" if row["gap_proxy_u"] is not None
                and row["gap_proxy_u"] <= survival.NEAR_THREAT else "ordinary")
        result[prefix].append(i)
        if prefix == "validation":
            continue
        for group in (role, f"wave{row['wave']}", f"wave{row['wave']}/{role}",
                      f"elite{int(row['elite'])}", f"density-{row['density_1u'] // 2 * 2}+"):
            result[f"{prefix}/{group}"].append(i)
    return dict(result)


def _entropy(probabilities):
    return -(probabilities * np.log(np.maximum(probabilities, 1e-38))).sum(axis=1)


def _effect(p, q, original_values, values, safe, eligible, group):
    a, b = p.argmax(axis=1), q.argmax(axis=1)
    i = np.arange(len(safe))
    before, after = safe[i, a], safe[i, b]
    mixed = (safe.any(axis=1) & ~safe.all(axis=1))[group]
    base_mass, mass = (p * safe).sum(axis=1), (q * safe).sum(axis=1)
    delta_value = (values - original_values)[group]
    selected = eligible[group]
    mean_mixed = lambda vector: float(vector[group][mixed].mean()) if mixed.any() else None
    variation = (0.5 * np.abs(p - q).sum(axis=1))[group]
    return {"states": len(group), "eligible": int(selected.sum()), "mixed_states": int(mixed.sum()),
            "tv": stats(variation), "eligible_tv": stats(variation[selected]),
            "argmax_changes": int((a[group] != b[group]).sum()),
            "argmax_change_rate": float((a[group] != b[group]).mean()),
            "entropy_original": float(_entropy(p[group]).mean()), "entropy": float(_entropy(q[group]).mean()),
            "safe_mass_original": mean_mixed(base_mass), "safe_mass": mean_mixed(mass),
            "safe_mass_delta": mean_mixed(mass - base_mass), "safe_original_mixed": mean_mixed(before),
            "safe_mixed": mean_mixed(after), "safe_delta_mixed": mean_mixed(after.astype(int) - before.astype(int)),
            "dangerous_argmax": float((~after[group]).mean()), "dangerous_argmax_original": float((~before[group]).mean()),
            "recoveries_mixed": int((~before[group] & after[group] & mixed).sum()),
            "regressions_mixed": int((before[group] & ~after[group] & mixed).sum()),
            "value_delta": stats(delta_value), "absolute_value_delta": stats(np.abs(delta_value))}


def _write_arrays(path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _ablate(rows, vectors, patches, loss, metadata, thermal, output, stem):
    began = perf_counter()
    groups = _groups(rows)
    safe = loss <= survival.EPS
    metrics = {}
    _write_arrays(output / f"{stem}-ablation-panel.npz", state_keys=np.array([r["key"] for r in rows]), safe=safe)
    for label, cp in metadata["checkpoints"].items():
        loaded = history._initialize_policy(Path(cp["directory"]))
        policy, encoder = loaded.model.policy, loaded.checkpoint.encoder
        layout = geom.hp_layout(encoder.specification()["groups"])
        if history._inference_hashes(loaded) != cp["in_memory"]:
            raise ValueError("O checkpoint carregado diverge do inventário")
        p, _, value = outputs(policy, vectors)
        predictions = {"original": p, "value/original": value}
        metrics[label] = model_metrics = {}
        for edit in (*INPUT_EDITS, *ATTENUATIONS):
            thermal.poll()
            context = nullcontext()
            if edit.startswith("embedding/"):
                _, group, scale = edit.split("/")
                context = attenuate(policy, group, float(scale))
                altered = vectors
                eligible = ((encoder.view(vectors, group)[..., -1] > 0).any(axis=1) if group != "regions"
                            else np.ones(len(vectors), dtype=bool))
            else:
                kind = edit.split("/")[1] if "/" in edit else None
                hp = patches[:, geom.HP_MODES.index(kind)] if kind in geom.HP_MODES else None
                altered = edit_observations(vectors, encoder, edit, hp, layout)
                eligible = np.any(altered != vectors, axis=1)
            with context:
                q, _, new_value = outputs(policy, altered)
            if edit == "original" or edit.endswith("/1"):
                np.testing.assert_array_equal(p, q)
                np.testing.assert_array_equal(value, new_value)
            model_metrics[edit] = {group: _effect(p, q, value, new_value, safe, eligible, indices)
                                   for group, indices in groups.items()}
            predictions[edit], predictions[f"value/{edit}"] = q, new_value
        _write_arrays(output / f"{stem}-ablation-{label}.npz", **predictions)
        if history._inference_hashes(loaded) != cp["in_memory"]:
            raise ValueError("Pesos ou Adam foram alterados em uma ablação")
        print(f"Ablações de {label} concluídas em {len(vectors)} estados", flush=True)
    return metrics, perf_counter() - began, encoder


def _coverage(vectors, encoder):
    table = {}
    spec = encoder.specification()["groups"]
    for group, description in spec.items():
        rows = encoder.view(vectors, group)
        present = rows[..., -1] > 0
        n = len(description["fields"])
        valid = rows[..., n:2 * n] > 0
        table[group] = {"slots": int(present.size), "present": int(present.sum()), "fields": {
            field["name"]: {"valid_any_slot": int(valid[..., i].sum()),
                            "valid_present": int((valid[..., i] & present).sum())}
            for i, field in enumerate(description["fields"])}}
    return table


def _redundancy(vectors, encoder):
    spec = encoder.specification()["groups"]
    pins = np.concatenate([encoder.view(vectors, group).reshape(-1, spec[group]["shape"][1])
                           for group in geom.ENEMIES])
    pins = pins[pins[:, -1] > 0]
    type_names = tuple(field["name"] for field in spec["common"]["fields"] if field["name"].startswith("type_"))
    identities = Fields(spec["common"], type_names)
    columns = ("hp", "radius_u", "width_u", "height_u", "attack_power_raw", "vx", "vy", "body_circle")
    props = Fields(spec["common"], columns)
    raw, valid = props.raw(pins), props.valid(pins)
    category = np.where(identities.valid(pins).all(axis=1), identities.raw(pins).argmax(axis=1), -1)
    result = {}
    for i, label in enumerate((*type_names, "unknown")):
        selected = category == (i if label != "unknown" else -1)
        if selected.any():
            result[label] = {"pins": int(selected.sum()), **{field: stats(raw[selected & valid[:, j], j])
                                                             for j, field in enumerate(columns[:5])}}
            hp = raw[selected & valid[:, 0], 0]
            values, counts = np.unique(np.round(hp, decimals=4), return_counts=True)
            order = sorted(zip(counts.tolist(), values.tolist()), reverse=True)[:6]
            result[label].update(hp_modes=[{"count": count, "hp": value} for count, value in order],
                                 hp_at_or_below_base_strike=int(np.count_nonzero((hp > 0) & (hp <= geom.WEAK_HP + 1e-6))))
    circle = valid[:, [1, 2, 3, 7]].all(axis=1) & (raw[:, 7] > 0)
    exact_sizes = np.isclose(raw[circle, 1] * 2, raw[circle, 2], atol=1e-6, rtol=0) & (
        np.isclose(raw[circle, 1] * 2, raw[circle, 3], atol=1e-6, rtol=0))
    xy = Fields(spec["common"], ("x", "y", "distance_u"))
    positions = xy.raw(pins[xy.valid(pins).all(axis=1)])
    difference = np.abs(np.hypot(positions[:, 0], positions[:, 1]) - positions[:, 2])
    return {"by_type": result, "diameter_equals_width_and_height": int(exact_sizes.sum()),
            "known_circle_size": int(circle.sum()), "center_distance_absolute_error_u": stats(difference),
            "region_species_counts_in_encoder": False, "region_boss_counts_are_classification": True}


def _live_vectors(path, encoder, thermal):
    stats_raw = Counter()
    samples, geoms = [], []
    count = 0
    with path.open("rb") as stream:
        lines = (json.loads(line) for line in stream) if path.suffix == ".jsonl" else (
            json.loads(stream.read()),)
        for row in lines:
            count += 1
            if count % 64 == 0:
                thermal.poll()
            base = row["base"]
            if row["perception_status"] != "observed" or (base.get("match") or {}).get("status") != "playing":
                continue
            perception = row["perception"]
            context = perception.get("context") or {}
            player = base.get("player") or {}
            for name in ("invulnerability_timer_raw", "invulnerable", "active_hitboxes", "whip_geometry_estimate"):
                stats_raw[f"context.{name}.known"] += context.get(name) is not None
            for name in ("invulnerability_remaining_s", "pickup_radius_u", "collision_body", "blocked_sides"):
                stats_raw[f"player.{name}.known"] += player.get(name) is not None
            stats_raw["context.invulnerable.true"] += context.get("invulnerable") is True
            stats_raw["context.invulnerability_timer_raw.positive"] += (context.get("invulnerability_timer_raw") or 0) > 0
            stats_raw["legacy.weapon.effective_damage_hp.known"] += any(
                weapon.get("effective_damage_hp") is not None for weapon in base.get("weapons") or [])
            shapes = [context.get("body")] + [p.get("body") for key in geom.ENEMIES.values() for p in perception.get(key) or []]
            for i, body in enumerate(shapes):
                stats_raw[f"{'player' if i == 0 else 'pin'}.shape.{(body or {}).get('shape')}"] += 1
            samples.append(encoder.encode(row))
            geoms.append(geom.geometry(row, encoder))
    if not samples:
        raise ValueError("A gravação indicada não contém estados ativos da Observação v2")
    return np.stack(samples), np.stack(geoms), {"path": path.as_posix(), "sha256": file_sha256(path),
                                               "records": count, "playing": len(samples), "raw": dict(stats_raw)}


def _geometry_coverage(block):
    values, valid = np.split(block, 2, axis=-1)
    return {name: {"valid": int(valid[..., i].sum()), "negative_known": int(((values[..., i] < 0)
                  & (valid[..., i] == 1)).sum())} for i, name in enumerate(geom.GEOMETRY_FIELDS)}


def _audit(vectors, geometry, encoder, live, thermal):
    began = perf_counter()
    real, real_geometry, source = _live_vectors(live, encoder, thermal)
    return {"encoder": encoder.specification(), "live_source": source, "seconds": perf_counter() - began,
            "simulator": {"states": len(vectors), "coverage": _coverage(vectors, encoder),
                          "redundancy": _redundancy(vectors, encoder), "geometry": _geometry_coverage(geometry)},
            "game": {"states": len(real), "coverage": _coverage(real, encoder),
                     "redundancy": _redundancy(real, encoder), "geometry": _geometry_coverage(real_geometry)}}


def _episode(loaded, seed, edit):
    ep = Episode(loaded.config, loaded.experiment.environment, seed=seed)
    encoder, policy = loaded.checkpoint.encoder, loaded.model.policy
    layout = geom.hp_layout(encoder.specification()["groups"])
    context = nullcontext()
    if edit.startswith("embedding/"):
        _, group, factor = edit.split("/")
        context = attenuate(policy, group, float(factor))
        edit = "original"
    actions = Counter()
    with context:
        while ep.termination is None:
            if ep.decisions % 32 == 0:
                dataset._check_stop()
            vector = encoder.encode(ep.observe())
            if edit != "original":
                kind = edit.split("/")[1]
                hp = (geom.hp_patch(geom.hp_projection(ep, encoder, kind), encoder, layout)
                      if kind in geom.HP_MODES else None)
                vector = edit_observations(vector, encoder, edit, hp, layout)
            action, _ = survival._infer(policy, vector, None)
            ep.step(action)
            actions[action] += 1
    return {**ep.metrics(), "actions": {str(k): v for k, v in actions.items()}}


def _paired_episodes(label, path, expected, edit, seeds):
    began = perf_counter()
    loaded = history._initialize_policy(path)
    if history._inference_hashes(loaded) != expected:
        raise ValueError("O modelo avaliado diverge do checkpoint")
    results = [{"seed": seed, "split": "development" if seed in survival.DEVELOPMENT else "external",
                "original": _episode(loaded, seed, "original"), "intervention": _episode(loaded, seed, edit)}
               for seed in seeds]
    if history._inference_hashes(loaded) != expected:
        raise ValueError("A inferência modificou o checkpoint")
    fields = ("time_s", "xp_collected", "hp_lost", "hp_remaining", "kills", "level", "return")
    return {"label": label, "edit": edit, "mode": "deterministic", "episodes": results,
            "paired_deltas": {cohort: {name: stats([r["intervention"][name] - r["original"][name]
                               for r in results if cohort == "all" or r["split"] == cohort]) for name in fields}
                               for cohort in ("all", "development", "external")}, "seconds": perf_counter() - began}


def _select_episode_tests(results):
    chosen = {}
    for arch in ("v1", "v2"):
        candidates = []
        for label in results:
            if not label.startswith(arch):
                continue
            for edit, groups in results[label].items():
                group = groups["validation"]
                delta, mass = group["safe_delta_mixed"], group["safe_mass_delta"]
                if group["argmax_changes"] >= 5 and delta is not None and delta > 0:
                    candidates.append((delta, mass, label, edit))
        if candidates:
            delta, mass, label, edit = max(candidates)
            chosen[label] = {"edit": edit, "validation_safe_choice_delta": delta, "validation_safe_mass_delta": mass}
    return chosen


def run(output, stem, live, jobs, episodes, thermal):
    began = perf_counter()
    rows, arrays, hp = dataset.read_panel(output / f"{stem}.npz")
    metadata = json.loads((output / f"{stem}-metadata.json").read_bytes())
    indices = [i for i, row in enumerate(rows) if row["split"] != "train"]
    if set(indices) != hp.keys():
        raise ValueError("Patches de HP não correspondem ao painel de ablação")
    if (output / f"{stem}-ablations.json").exists():
        raise FileExistsError("Resultados das ablações já existem")
    predictions, ablation_seconds, encoder = _ablate([rows[i] for i in indices], arrays["vector"][indices],
        np.stack([hp[i] for i in indices]), arrays["loss"][indices], metadata, thermal, output, stem)
    audit = _audit(arrays["vector"], arrays["geometry"], encoder, live, thermal)
    selected = _select_episode_tests(predictions) if episodes else {}
    seeds = (*survival.DEVELOPMENT, *survival.INDEPENDENT[:5])
    tasks = {label: (label, Path(metadata["checkpoints"][label]["directory"]),
                     metadata["checkpoints"][label]["in_memory"], entry["edit"], seeds) for label, entry in selected.items()}
    paired = dataset.run_jobs(_paired_episodes, tasks, max(1, min(jobs, len(tasks))), thermal.poll) if tasks else {}
    history._verify_artifacts(metadata["historical_hashes"])
    if audit["live_source"]["sha256"] != file_sha256(live):
        raise ValueError("A gravação fornecida foi alterada durante a auditoria")
    history._write_json(output / f"{stem}-audit.json", audit)
    history._write_json(output / f"{stem}-ablations.json", {
        "checkpoints": metadata["checkpoints"], "states": len(indices), "metrics": predictions, "selected": selected,
        "paired_episodes": paired, "peak_rss_bytes": peak_rss_bytes(), "seconds": perf_counter() - began,
        "ablation_seconds": ablation_seconds, "thermal": thermal.summary(), "historical_artifacts_unchanged": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=dataset.OUTPUT)
    parser.add_argument("--dataset", choices=("pilot", "dataset"), default="dataset")
    parser.add_argument("--live", type=Path, default=LIVE_FALLBACK)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--episodes", action="store_true", help="Reproduz as ablações selecionadas em episódios")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.output, args.dataset, args.live, args.jobs, args.episodes, thermal_from_args(args))


if __name__ == "__main__":
    main()
