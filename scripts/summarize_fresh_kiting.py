"""Consolida as contagens e exposições do diagnóstico fresh de kiting."""

from collections import Counter, defaultdict
from time import perf_counter

from .diagnose_survival_v2 import _write_json
from .summarize_survival import _ratio, _rows, _stats
from .summarize_survival_v2 import _tail


def _sum_counters(rows, field):
    totals = defaultdict(Counter)
    for row in rows:
        for name, counts in row[field].items():
            totals[name].update(counts)
    return dict(totals)


def _factors(rows):
    totals = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for factor, bins in row["factors"].items():
            for label, counts in bins.items():
                totals[factor][label].update(counts)
    return {factor: {label: {**counts, "approach_share": counts["approach"] / counts["seconds"],
                            "retreat_share": counts["retreat"] / counts["seconds"]} for label, counts in bins.items()}
            for factor, bins in totals.items()}


def _standardized_change(before, after):
    """Compara as ondas nas faixas observadas em ambas, com pesos de exposição comuns."""
    out = {}
    for name in sorted((before.keys() & after.keys()) - {"time_15s"}):
        a, b = before[name], after[name]
        common = sorted(a.keys() & b.keys())
        if not common:
            continue
        weights = {key: a[key]["seconds"] + b[key]["seconds"] for key in common}
        contrasts = {}
        for direction in ("approach", "retreat"):
            delta = lambda key: b[key][f"{direction}_share"] - a[key][f"{direction}_share"]
            raw = (sum(b[key][direction] for key in common) / sum(b[key]["seconds"] for key in common)
                   - sum(a[key][direction] for key in common) / sum(a[key]["seconds"] for key in common))
            contrasts[direction] = {"raw_delta_on_common_support": raw,
                "standardized_delta": sum(delta(key) * weight for key, weight in weights.items()) / sum(weights.values())}
        out[name] = {"common_bins": common, "wave1_coverage": sum(a[key]["seconds"] for key in common) / sum(r["seconds"] for r in a.values()),
                     "wave2_coverage": sum(b[key]["seconds"] for key in common) / sum(r["seconds"] for r in b.values()), **contrasts}
    return out


def _geometry_summary(rows):
    arcs = [row for row in rows if row["fixed_centroid_turn_deg"] is not None]
    return {"n_windows": len(rows), "common_enemies": _stats(r["common_enemies"] for r in rows),
            "radius_change_u": _stats(r["radius_after_u"] - r["radius_before_u"] for r in rows),
            "centroid_shift_u": _stats(r["centroid_shift_u"] for r in rows),
            "absolute_turn_deg": _stats(abs(r["fixed_centroid_turn_deg"]) for r in arcs),
            "turn_ge30_with_radius_change_le020": sum(abs(r["fixed_centroid_turn_deg"]) >= 30
                                                      and abs(r["fixed_centroid_radius_change_u"]) <= .2 for r in arcs)}


def _wave(episodes, index):
    wave = str(index)
    rows = [row["kiting"]["waves"][wave] for row in episodes if wave in row["kiting"]["waves"]]
    xp, loss, seconds = (sum(r[key] for r in rows) for key in ("xp", "hp_lost", "exposure_s"))
    dense = [s for row in rows for s in row["dense_runs_s"]]
    moves = _sum_counters(rows, "moves")
    local_seconds = sum(data["seconds"] for name, data in moves.items() if name != "no_local_enemy")
    gems = _sum_counters(rows, "gems")
    offense = _sum_counters(rows, "offense")
    returns = [sample for row in episodes for sample in row["kiting"]["gem_returns"] if sample["wave"] == index]
    geometry = [sample for row in episodes for sample in row["kiting"]["group_samples"] if sample["wave"] == index]
    return {
        "reached": len(rows), "episodes": len(episodes), "exposure_s": seconds,
        "xp": xp, "xp_per_min": _ratio(60 * xp, seconds), "xp_per_hp_lost": _ratio(xp, loss), "hp_lost": loss,
        "hp_lost_per_min": _ratio(60 * loss, seconds), "dense_s": sum(dense), "dense_share": _ratio(sum(dense), seconds),
        "dense_runs_s": _stats(dense), "local_threat_s": local_seconds,
        "moves": {name: {**data, "decision_rate_per_min": _ratio(60 * data["decisions"], seconds),
                          "local_time_share": None if name == "no_local_enemy" else _ratio(data["seconds"], local_seconds)}
                  for name, data in moves.items()},
        "gem_approach": {band: {**r, "approach_share": _ratio(r["approaches"], r["opportunities"]),
                                "damage_share_while_approaching": _ratio(r["with_loss"], r["approaches"])}
                         for band, r in gems.items()},
        "offense": {name: {**r, "damage_per_attack": _ratio(r["damage"], r["attacks"]),
                           "hit_attack_rate": _ratio(r["attacks_hitting"], r["attacks"])} for name, r in offense.items()},
        "composition": _factors(rows), "geometry": _geometry_summary(geometry),
        "gem_returns": {"visits": len(returns), "with_xp": sum(r["xp_in_window"] > 0 for r in returns),
                        "with_old_gems_present": sum(r["old_gems_available"] > 0 for r in returns),
                        "with_old_gem_pickup": sum(r["old_gems_collected"] > 0 for r in returns),
                        "old_gems_collected": sum(r["old_gems_collected"] for r in returns), "xp_in_window": sum(r["xp_in_window"] for r in returns)},
    }


def _near_transition(rows):
    pairs = []
    for row in rows:
        waves = row["kiting"]["waves"]
        contexts = [waves.get(w, {}).get("factors", {}).get("time_15s", {}).get(t) for w, t in (("1", "45"), ("2", "60"))]
        if min((c["seconds"] if c else 0 for c in contexts)) >= 1:
            pairs.append(contexts)
    return {name: _stats(b[name] / b["seconds"] - a[name] / a["seconds"] for a, b in pairs)
            for name in ("approach", "retreat")}


def summarize(output, metadata):
    started = perf_counter()
    results = {}
    for label in metadata["checkpoints"]:
        rows = [r for path in sorted(output.glob(f"{label}.*.jsonl.gz")) for r in _rows(path)]
        results[label] = {}
        for mode in metadata["modes"]:
            cohort = sorted((r for r in rows if r["mode"] == mode), key=lambda r: r["seed"])
            if tuple(r["seed"] for r in cohort) != tuple(metadata["seeds"]):
                raise ValueError(f"Seeds ausentes ou repetidas em {label}/{mode}")
            waves = {str(w): _wave(cohort, w) for w in range(1, len(cohort[0]["waves"]) + 1)}
            results[label][mode] = {"survival_s": _tail(r["time_s"] for r in cohort),
                "xp": _tail(r["xp_collected"] for r in cohort), "waves": waves,
                "wave2_minus_wave1_by_factor": _standardized_change(waves["1"]["composition"], waves["2"]["composition"]),
                "same_episode_60_75_minus_45_60": _near_transition(cohort)}
    _write_json(output / "summary.json", {**metadata, "results": results, "summary_wall_seconds": perf_counter() - started})
