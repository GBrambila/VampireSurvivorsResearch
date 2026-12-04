"""Sondas V4 de inferência, pooling e segurança com rótulos físicos imediatos."""

from collections import defaultdict

import numpy as np

from vs_sim.research.contract import MODIFIER_FIELDS
from vs_sim.research.policy_panel import policy_outputs
from vs_sim.rl import Action

from .diagnose_ppo import Fields
from .diagnose_ppo_behavior import actor_hybrid
from .diagnose_ppo_policy_comparison import activation_drift, compare_outputs, inspect_policy, stats, strata
from .diagnose_representation import _effect, attenuate
from .ppo_observation_panel import REFERENCE, REGRESSION
from .representation_geometry import ENEMIES, GEOMETRY_FIELDS, mask_fields


SETS = ("common", "priority", "gems")
PLAYER = ("hp", "hp_max", "hp_fraction", "level", "xp", "xp_next_raw", "facing_x", "last_move_x", "last_move_y",
          "vx", "vy", "player_radius_u", "invulnerable", "magnet_radius_raw", *MODIFIER_FIELDS)
EDITS = ("common", "priority", "regions", "gems", "geometry", "player", "whip", "walls", "player_wall",
         "enemy_pins", "enemy_regions", "enemy_pins_and_regions")
ATTENUATIONS = tuple((group, factor) for group in ("common", "priority", "regions") for factor in (0.5, 0.0))
PERMUTATION_SEED = 70241


def variants(vectors, encoder, edit):
    changed = vectors.copy()
    spec = encoder.specification()["groups"]

    def hide(group, prefix):
        names = tuple(field["name"] for field in spec[group]["fields"] if field["name"].startswith(prefix))
        mask_fields(changed, encoder, group, names)

    if edit in ("common", "priority", "enemy_pins", "enemy_pins_and_regions"):
        for group in (edit,) if edit in ENEMIES else ENEMIES:
            encoder.view(changed, group)[..., :-1] = 0
    if edit == "regions":
        encoder.view(changed, "regions").fill(0)
    if edit in ("gems", "enemy_regions", "enemy_pins_and_regions"):
        regions = encoder.view(changed, "regions")
        hidden_gems = edit == "gems"
        kept = Fields(spec["regions"], ("enemy_count" if hidden_gems else "gem_count",))
        known = kept.valid(regions)[..., 0] & (regions[..., kept.columns[0]] > 0)
        regions[..., -1] = known
        if hidden_gems:
            hide("regions", "gem")
            hide("global", "gems")
            encoder.view(changed, "gems").fill(0)
        else:
            hide("regions", "")  # restaura somente os campos de gemas e a presença correspondente
            names = tuple(f["name"] for f in spec["regions"]["fields"] if f["name"].startswith("gem"))
            fields = Fields(spec["regions"], names)
            columns = np.r_[fields.columns, fields.width + np.asarray(fields.columns)]
            regions[..., columns] = encoder.view(vectors, "regions")[..., columns]
    if edit == "geometry":
        for group in ENEMIES:
            mask_fields(changed, encoder, group, GEOMETRY_FIELDS)
    if edit == "player":
        mask_fields(changed, encoder, "global", PLAYER)
    if edit == "whip":
        for group in ("weapons", "whip_geometry"):
            encoder.view(changed, group).fill(0)
        mask_fields(changed, encoder, "global", ("weapons_available",))
    if edit in ("walls", "player_wall"):
        hide("global", f"obstacles.{edit}.")
    if edit not in EDITS:
        raise ValueError(f"Ablação desconhecida: {edit}")
    return changed


def permute(vectors, encoder, groups):
    result = vectors.copy()
    rng = np.random.default_rng(PERMUTATION_SEED)
    for group in groups:
        matrix = encoder.view(result, group)
        indices = rng.permuted(np.broadcast_to(np.arange(matrix.shape[1]), matrix.shape[:2]), axis=1)
        matrix[:] = np.take_along_axis(matrix, indices[..., None], axis=1)
    return result


def input_eligibility(vectors, encoder):
    return {
        **{f"input/{edit}": (variants(vectors, encoder, edit) != vectors).any(1) for edit in EDITS},
        **{f"embedding/{group}/{factor:g}": (encoder.view(vectors, group)[..., -1] > 0).any(1)
           if group != "regions" else np.ones(len(vectors), dtype=bool) for group, factor in ATTENUATIONS},
    }


def exposure(vectors, encoder, rows):
    groups = strata(rows)
    spec = encoder.specification()["groups"]
    global_view = encoder.view(vectors, "global")[:, 0]
    names = ("listed", "common_published", "priority_published", "common_cap_omitted", "priority_cap_omitted",
             "gems.listed", "gems.positioned")
    values = Fields(spec["global"], names).raw(global_view).round().astype(int)
    listed, common, priority, omitted, omitted_priority, gems, gems_positioned = values.T
    regions = encoder.view(vectors, "regions")
    counts = Fields(spec["regions"], ("enemy_count", "gem_count")).raw(regions).round().sum(1).astype(int)
    if not np.array_equal(counts, np.column_stack((listed, gems_positioned))):
        raise ValueError("A leitura do censo não confere com a população publicada no painel")
    gems_pinned = (encoder.view(vectors, "gems")[..., -1] > 0).sum(1)
    density = counts[:, 0]
    near = Fields(spec["regions"], ("enemy_count",)).raw(regions[:, :8]).round().sum((1, 2)).astype(int)
    groups.update({label: np.flatnonzero(mask) for label, mask in
                   (("density_0_to_2", near <= 2), ("density_3_to_7", (near >= 3) & (near <= 7)),
                    ("density_8_plus", near >= 8), ("common_cap_omission", omitted > 0),
                    ("priority_present", priority > 0), ("gems_present", gems_pinned > 0))
                   if mask.any()})
    return groups, {name: {
        "states": len(ix), "enemy_census_total": int(density[ix].sum()),
        "common_pins_total": int(common[ix].sum()), "priority_pins_total": int(priority[ix].sum()),
        "common_cap_omission_states": int((omitted[ix] > 0).sum()),
        "priority_cap_omission_states": int((omitted_priority[ix] > 0).sum()),
        "gem_census_total": int(gems[ix].sum()), "gem_pins_total": int(gems_pinned[ix].sum()),
        "near_enemies": stats(near[ix]),
    } for name, ix in groups.items()}, near, omitted


def pooling_coverage(vectors, encoder, activations, groups):
    result = {}
    for branch in ("actor", "critic"):
        for group in ENEMIES:
            present = encoder.view(vectors, group)[..., -1] > 0
            values = activations[f"{branch}/contextual_encoder/{group}"].reshape(*present.shape, -1)
            masked = np.where(present[..., None], values, -np.inf)
            maxima = (masked == masked.max(axis=1, keepdims=True)) & present[..., None]
            unique = maxima & (maxima.sum(1, keepdims=True) == 1)
            contributed = unique.any(2)
            widths = present.sum(1)
            fraction = contributed.sum(1) / np.maximum(widths, 1)
            result[f"{branch}/{group}"] = {name: {
                "exposed": int((widths[ix] > 0).sum()),
                "slot_fraction_with_unique_max": stats(fraction[ix[widths[ix] > 0]]),
                "nearest_slot_with_unique_max": stats(contributed[ix[widths[ix] > 0], 0].astype(float)),
            } for name, ix in groups.items()}
    return result


def permutation_check(original, shuffled):
    tolerances = {"raw_logits": 2e-5, "logits": 2e-5, "probs": 3e-6, "value": 2e-5, "entropy": 5e-6}
    deltas = {}
    for label, atol in tolerances.items():
        np.testing.assert_allclose(original[label], shuffled[label], rtol=0, atol=atol)
        deltas[label] = float(np.abs(original[label] - shuffled[label]).max())
    raw = original["raw_logits"]
    top = np.sort(raw, axis=1)[:, -2:]
    flips = raw.argmax(1) != shuffled["raw_logits"].argmax(1)
    if (flips & ((top[:, 1] - top[:, 0]) > 2 * tolerances["raw_logits"])).any():
        raise ValueError("Uma permutação mudou um argmax sem empate numérico")
    return {"max_absolute_delta": deltas, "atol": tolerances, "argmax_changes": int(flips.sum())}


def frozen(model, vectors, encoder, groups, poll):
    baseline, activations = inspect_policy(model, vectors, encoder, poll)
    permutation_groups = {**{name: (name,) for name in SETS}, "all_sets": SETS}
    permutations = {name: permutation_check(baseline, policy_outputs(model, permute(vectors, encoder, chosen), poll))
                    for name, chosen in permutation_groups.items()}
    summaries, outputs, eligibility = {}, {"original": baseline}, {}
    selected = {name: ix for name, ix in groups.items() if name == "all" or name.startswith("wave_")}

    def record(label, altered, eligible):
        output, observed = inspect_policy(model, altered, encoder, poll)
        outputs[label], eligibility[label] = output, eligible
        strata_with_eligibility = {**groups, **{f"eligible/{name}": ix[eligible[ix]] for name, ix in selected.items()
                                              if eligible[ix].any()}}
        summaries[label] = {
            "eligible": int(eligible.sum()), "outputs": compare_outputs(baseline, output, strata_with_eligibility),
            "activations": activation_drift(activations, observed, selected),
        }

    for edit in EDITS:
        altered = variants(vectors, encoder, edit)
        record(f"input/{edit}", altered, (altered != vectors).any(1))
    for group, factor in ATTENUATIONS:
        eligible = ((encoder.view(vectors, group)[..., -1] > 0).any(1) if group != "regions"
                    else np.ones(len(vectors), dtype=bool))
        with attenuate(model, group, factor):
            record(f"embedding/{group}/{factor:g}", vectors, eligible)
    saturation = {name: float((np.abs(values) >= 0.99).sum() / values.size)
                  for name, values in activations.items()
                  if any(part in name for part in ("mlp_", "global_encoder", "weapon_encoder", "region_encoder"))}
    return {"permutations": permutations, "ablation": summaries,
            "pooling": pooling_coverage(vectors, encoder, activations, selected),
            "tanh_fraction_abs_ge_099": saturation}, outputs, eligibility


def outcome_arrays(rows):
    return {key: np.asarray([[action[key] for action in row] for row in rows], dtype=np.float64)
            for key in ("hp_lost", "min_gap_u", "hits", "hp_dealt", "xp_collected", "kills", "contacts",
                        "partial_wall_ticks", "full_wall_ticks", "ticks")}


def safety_summary(probabilities, observed, groups):
    safe = observed["hp_lost"] <= 1e-8
    movement = np.arange(len(Action)) != int(Action.IDLE)
    argmax = probabilities.argmax(1)
    indices = np.arange(len(probabilities))
    mixed = safe.any(1) & ~safe.all(1)
    wall = observed["partial_wall_ticks"] + observed["full_wall_ticks"] > 0
    wall_mixed = wall[:, movement].any(1) & ~wall[:, movement].all(1)
    moving_probs = probabilities[:, movement]
    wall_probability = (moving_probs * wall[:, movement]).sum(1) / moving_probs.sum(1)
    chosen = {key: values[indices, argmax] for key, values in observed.items()}
    return {name: {
        "states": len(ix), "all_safe": int(safe[ix].all(1).sum()), "no_safe": int((~safe[ix].any(1)).sum()),
        "mixed": int(mixed[ix].sum()),
        "safe_mass": stats((probabilities * safe).sum(1)[ix[mixed[ix]]]),
        "safe_argmax": stats(safe[indices, argmax][ix[mixed[ix]]].astype(float)),
        "uniform_safe_mass": stats(safe.mean(1)[ix[mixed[ix]]]),
        "wall_mixed": int(wall_mixed[ix].sum()),
        "wall_probability_given_movement": stats(wall_probability[ix[wall_mixed[ix]]]),
        "idle_argmax": int((argmax[ix] == int(Action.IDLE)).sum()),
        "argmax_outcomes": {field: stats(data[ix][np.isfinite(data[ix])]) for field, data in chosen.items()},
    } for name, ix in groups.items()}


def labeled_inference(vectors, rows, models, all_outputs, eligibility, poll):
    indices = np.asarray([row["index"] for row in rows])
    groups = strata([row["row"] for row in rows])
    observed = outcome_arrays([row["outcomes"] for row in rows])
    safe = observed["hp_lost"] <= 1e-8
    evaluations = {}
    for model, outputs in all_outputs.items():
        baseline = outputs["original"]
        p, v = (baseline[key][indices] for key in ("probs", "value"))
        effects = {}
        for label, output in outputs.items():
            if label != "original":
                q, changed = (output[key][indices] for key in ("probs", "value"))
                effects[label] = {name: _effect(p, q, v, changed, safe, eligibility[model][label][indices], ix)
                                  for name, ix in groups.items()}
        evaluations[model] = {"baseline": safety_summary(p, observed, groups), "ablation": effects}
    hybrids = {}
    for before, after in ((REFERENCE, REGRESSION), (REGRESSION, REFERENCE)):
        hybrid = actor_hybrid(models[str(before)].model.policy, models[str(after)].model.policy)
        probs = policy_outputs(hybrid, vectors[indices], poll)["probs"]
        hybrids[f"extractor_{before}_decision_{after}"] = safety_summary(probs, observed, groups)
    return {"groups": {name: len(ix) for name, ix in groups.items()}, "models": evaluations, "actor_hybrids": hybrids}


def boundary_inference(rows, vectors, models, poll):
    kinds = defaultdict(list)
    for i, row in enumerate(rows):
        kinds[row["kind"]].append(i)
    groups = {name: np.asarray(ix) for name, ix in kinds.items()}
    if not groups:
        return {}
    arrays = {key: outcome_arrays([row["outcomes"][key] for row in rows]) for key in ("control", "before", "after")}
    safe = {key: observed["hp_lost"] <= 1e-8 for key, observed in arrays.items()}
    physical = {}
    for target, origin in (("before", "control"), ("after", "before")):
        a, b = arrays[origin], arrays[target]
        physical[f"{origin}_to_{target}"] = {name: {
            "pairs": len(ix), "safe_set_changes": int(np.any(safe[origin][ix] != safe[target][ix], axis=1).sum()),
            "other_outcome_changes": {key: int(np.any(a[key][ix] != b[key][ix], axis=1).sum())
                                      for key in ("hits", "xp_collected", "kills", "contacts", "ticks",
                                                  "partial_wall_ticks", "full_wall_ticks")},
            "absolute_gap_change_u": stats(np.abs(b["min_gap_u"][ix] - a["min_gap_u"][ix])[
                np.isfinite(b["min_gap_u"][ix] - a["min_gap_u"][ix])]),
        } for name, ix in groups.items()}
    comparisons = {}
    for name, loaded in models.items():
        packed = policy_outputs(loaded.model.policy, vectors, poll)
        output = {key: {field: values[i::4] for field, values in packed.items()}
                  for i, key in enumerate(("control", "before", "after", "fixed"))}
        switching = {}
        for group, ix in groups.items():
            n = len(rows)
            chosen = output["before"]["probs"].argmax(1)
            originally_safe = safe["before"][np.arange(n), chosen]
            eligible = originally_safe & ~safe["after"][np.arange(n), chosen] & safe["after"].any(1)
            recovered = safe["after"][np.arange(n), output["after"]["probs"].argmax(1)]
            switching[group] = {"eligible": int(eligible[ix].sum()), "recovered": int((eligible & recovered)[ix].sum())}
        comparisons[name] = {
            **{f"{a}_to_{b}": compare_outputs(output[a], output[b], groups) for a, b in
               (("control", "before"), ("before", "after"), ("before", "fixed"))},
            "safety": {key: safety_summary(output[key]["probs"], arrays[key if key != "fixed" else "before"], groups)
                       for key in output},
            "unsafe_after_crossing": switching,
        }
    return {"physical": physical, "models": comparisons}
