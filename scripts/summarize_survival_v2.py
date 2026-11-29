"""Consolida o diagnóstico V2, preservando pareamento por seed e por estado."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from math import ceil
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from .diagnose_survival_v2 import _verify_artifacts, _write_json
from .summarize_survival import _aggregate, _hp, _ratio, _rows, _stats


EPS = 1e-8
PAIRINGS = (("v1-best", "v2-best"), ("v1-near", "v2-latest"), ("v2-best", "v2-latest"))
FATES = ("ended_before_spawn", "removed", "killed", "persistent", "unknown")


def _tail(values):
    values = sorted(values)
    n = len(values)
    if not n:
        return {**_stats(values), "p05": None, "p10": None, "worst10_mean": None}
    p05, p10 = np.quantile(values, [0.05, 0.10])
    cutoff = 0.1 * n
    weights = [min(1.0, cutoff - i) for i in range(ceil(cutoff))]
    return {**_stats(values), "p05": float(p05), "p10": float(p10),
            "worst10_mean": sum(value * weight for value, weight in zip(values, weights)) / cutoff,
            "stddev": pstdev(values)}


def _delta(values, seeds=None):
    values = np.asarray(list(values), dtype=float)
    if len(values):
        rng = np.random.default_rng(711208)
        if seeds is None:
            boot = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
            clusters = len(values)
        else:
            grouped = defaultdict(list)
            for seed, value in zip(seeds, values, strict=True):
                grouped[seed].append(value)
            clusters = len(grouped)
            totals = np.array([sum(rows) for rows in grouped.values()])
            sizes = np.array([len(rows) for rows in grouped.values()])
            draws = rng.integers(clusters, size=(10000, clusters))
            boot = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        interval = np.quantile(boot, [0.025, 0.975]).tolist()
    else:
        interval = None
        clusters = 0
    return {**_stats(values.tolist()), "ci95_bootstrap": interval, "bootstrap_units": clusters,
            "positive": int((values > EPS).sum()), "negative": int((values < -EPS).sum()),
            "mean_absolute_delta": float(abs(values).mean()) if len(values) else None}


def _pairs(pairs, fn, seeds=None):
    deltas = []
    used_seeds = []
    for i, (left, right) in enumerate(pairs):
        a, b = fn(left), fn(right)
        if a is not None and b is not None:
            deltas.append(b - a)
            if seeds is not None:
                used_seeds.append(seeds[i])
    return _delta(deltas, used_seeds if seeds is not None else None)


def _group(rows):
    return {(row["mode"], row["seed"]): row for row in rows}


def _death_before(row, mark):
    return int(row["termination"] == "death" and row["time_s"] < mark - EPS)


def _hp_value(row, mark):
    return row["hp_marks"][str(mark)]["unconditional_hp"]


def _cohort(meta, episodes, contacts, decisions):
    result = _aggregate(episodes, contacts, decisions, [], [], meta)
    for key in ("counterfactuals", "sensitivity"):
        result.pop(key)
        for wave in result["waves"].values():
            wave.pop(key)
    for key in ("time_s", "xp_collected"):
        result[key] = _tail(row[key] for row in episodes)
    result["before_deaths"] = {str(t): {"n": sum(_death_before(row, t) for row in episodes),
                                      "rate": _ratio(sum(_death_before(row, t) for row in episodes), len(episodes))}
                               for t in (20, 30, 40, 60, 90)}
    result["xp_per_hp_lost"] = _stats(_ratio(row["xp_collected"], row["hp_lost"]) for row in episodes)
    result["xp_per_hp_lost_pooled"] = _ratio(sum(row["xp_collected"] for row in episodes),
                                              sum(row["hp_lost"] for row in episodes))
    result["lost_at_least_20_percent_of_starting_hp_in_wave1"] = sum(
        row["waves"][0]["hp_lost"] >= 0.2 * row["waves"][0]["entry_hp"]["max_hp"] - EPS for row in episodes)
    return result


def _paired_episodes(a, b, marks):
    sources = _group(a), _group(b)
    pairs = [(sources[0][key], sources[1][key]) for key in sorted(sources[0].keys() & sources[1].keys())]
    result = {name: _pairs(pairs, lambda row: row[name]) for name in ("time_s", "xp_collected", "kills", "level",
                                                                   "first_hp_loss_s", "hp_lost_per_minute")}
    result["hp"] = {str(mark): _pairs(pairs, lambda row: _hp_value(row, mark)) for mark in marks}
    result["deaths_before"] = {str(mark): _pairs(pairs, lambda row: _death_before(row, mark))
                               for mark in (20, 30, 40, 60, 90)}
    result["waves"] = {}
    for i in range(len(a[0]["waves"]) if a else 0):
        result["waves"][str(i + 1)] = {
            "arrival": _pairs(pairs, lambda row: int(row["waves"][i]["exposure_s"] > EPS)),
            "hp_lost": _pairs(pairs, lambda row: row["waves"][i]["hp_lost"]),
            "hp_lost_per_minute_when_both_exposed_1s": _pairs(
                pairs, lambda row: _ratio(60 * row["waves"][i]["hp_lost"], row["waves"][i]["exposure_s"])
                if row["waves"][i]["exposure_s"] >= 1 else None),
        }
    return result


def _intrinsic_fate(episodes, track_by_key, contacts):
    total_other = defaultdict(float)
    wave2_other = defaultdict(float)
    elite_by_seed = {}
    for row in episodes:
        key = row["mode"], row["seed"]
        elite_by_seed[key] = track_by_key[key]["enemy_id"]
    for row in contacts:
        key = row["mode"], row["seed"]
        if row["enemy_id"] != elite_by_seed[key]:
            total_other[key] += row["hp_lost"]
            if row["wave"] == 2:
                wave2_other[key] += row["hp_lost"]
    result = {}
    for status in FATES:
        rows = [r for r in episodes if r["elite_status"] == status]
        keys = [(row["mode"], row["seed"]) for row in rows]
        lives = [track_by_key[key]["lives"][0] for key in keys if track_by_key[key]["lives"]]
        damage = [hit["hp_before"] - hit["hp_after"] for life in lives for hit in life["combat_events"]
                  if hit["kind"] == "contact_damage"]
        result[status] = {"n": len(rows), "time_s": _tail(r["time_s"] for r in rows), "xp": _tail(r["xp_collected"] for r in rows),
                          "hp_60": _hp([r["hp_marks"]["60"] for r in rows]), "hp_90": _hp([r["hp_marks"]["90"] for r in rows]),
                          "other_hp_lost": _stats(total_other[key] for key in keys),
                          "other_hp_lost_w2": _stats(wave2_other[key] for key in keys),
                          "other_hp_lost_w2_per_minute_pooled": _ratio(60 * sum(wave2_other[key] for key in keys),
                                                                 sum(r["waves"][1]["exposure_s"] for r in rows)),
                          "seen_in_camera": sum(any(s["camera_body"] for s in (life["spawn"], *life["camera_transitions"]))
                                                for life in lives),
                          "first_elite_contacts": len(damage), "first_elite_hp_lost": sum(damage)}
    return result


def _wave_pair(rows, variant, compare_to="original", compare_full=True):
    included = [row for row in rows if row["valid"] and compare_to in row["trials"] and variant in row["trials"]]
    pairs = [(r["trials"][compare_to], r["trials"][variant]) for r in included]
    result = {"n": len(pairs), "seeds": [r["seed"] for r in included], "mark_deltas": {},
              "same_rng_at_end": sum(a["rng_end_sha256"] == b["rng_end_sha256"] for a, b in pairs)}
    for time in (60, 70, 80, 90):
        valid, seeds = [], []
        for seed, (a, b) in zip(result["seeds"], pairs, strict=True):
            x, y = a["wave_marks"][str(time)], b["wave_marks"][str(time)]
            if all(p["status"] in ("observed", "earlier_death") for p in (x, y)):
                valid.append((x, y))
                seeds.append(seed)
        metrics = {key: _pairs(valid, lambda r: r[key], seeds) for key in (
            "elapsed_s", "hp", "hp_lost", "hp_lost_other_than_first_elite", "hp_lost_first_elite",
            "xp_collected", "kills", "level", "contacts", "status_entered_alive")}
        metrics["base_alive"] = sum(a["status_entered_alive"] for a, _ in valid)
        metrics["trial_alive"] = sum(b["status_entered_alive"] for _, b in valid)
        metrics["same_rng"] = sum(a["rng_sha256"] == b["rng_sha256"] for a, b in valid)
        metrics["hp_lost_per_minute_when_both_exposed_1s"] = _pairs(
            valid, lambda r: _ratio(60 * r["hp_lost"], r["elapsed_s"]) if r["elapsed_s"] >= 1 else None, seeds)
        result["mark_deltas"][str(time)] = metrics
    result["density"] = {}
    for key in ("regular", "regular_within_1u", "regular_within_2u", "wave1_carryover"):
        averages, seeds = [], []
        for seed, (a, b) in zip(result["seeds"], pairs, strict=True):
            left, right = ({round(r["time_s"] * 4): r[key] for r in item["density_samples"]} for item in (a, b))
            common = left.keys() & right.keys()
            if common:
                averages.append((mean(left[t] for t in common), mean(right[t] for t in common)))
                seeds.append(seed)
        result["density"][key] = {"baseline": _stats(a for a, _ in averages), "variant": _stats(b for _, b in averages),
                                  "delta": _pairs(averages, lambda amount: amount, seeds)}
    if compare_full and all(a["full_episode"] and b["full_episode"] for a, b in pairs):
        full = [(a["episode"], b["episode"]) for a, b in pairs]
        result["full_episode"] = {name: {"baseline": _tail(a[name] for a, _ in full),
                                         "variant": _tail(b[name] for _, b in full),
                                         "delta": _pairs(full, lambda r: r[name], result["seeds"])}
                                 for name in ("time_s", "xp_collected", "hp_lost")}
    return result


def _cf_rollup(rows):
    result = {}
    for ticks in (4, 24, 81, 180):
        present = [(r, r["classification_by_ticks"][str(ticks)]) for r in rows if str(ticks) in r["classification_by_ticks"]]
        valid = [(r, c) for r, c in present if c["classification"] != "inconclusive"]
        avoidable = [(r, c) for r, c in valid if c["safe_actions"] and c["classification"] != "original_safe"]
        hp_saved = [r["alternatives"][r["original"]]["windows"][str(ticks)]["hp_lost"] -
                    min(alt["windows"][str(ticks)]["hp_lost"] for alt in r["alternatives"]) for r, _ in valid]
        optimal = lambda row: max(row["alternatives"][i]["windows"][str(ticks)]["xp_collected"] for i in
                                  row["classification_by_ticks"][str(ticks)]["safe_actions"])
        result[str(ticks)] = {
            "n": len(present), "n_valid": len(valid), "valid_seeds": sorted({r["seed"] for r, _ in valid}),
            "class_counts": dict(Counter(c["classification"] for _, c in present)), "with_safe_alternative": len(avoidable),
            "safe_mass_when_avoidable": _stats(c["safe_mass"] for _, c in avoidable),
            "best_safe_probability": _stats(c.get("best_safe_probability") for _, c in avoidable),
            "safe_mass_below_0_10": sum(c["safe_mass"] < 0.10 for _, c in avoidable),
            "all_initial_safe_later_damaged": sum(bool(c.get("all_initially_safe_later_damaged")) for _, c in valid),
            "all_initial_safe_later_worse_than_original": sum(bool(c.get("all_initially_safe_later_worse_than_original"))
                                                             for _, c in valid),
            "cases_with_less_damage": sum(hp > EPS for hp in hp_saved),
            "max_hp_saved_in_window": _stats(hp_saved),
            "best_safe_xp_minus_original": _stats(optimal(r) - r["alternatives"][r["original"]]["windows"]
                                                      [str(ticks)]["xp_collected"] for r, _ in avoidable),
        }
    return result


def _probe_summary(rows, labels):
    groups = defaultdict(list)
    excluded = Counter()
    for row in rows:
        if row.get("excluded"):
            excluded[row["excluded"]] += 1
            continue
        base = row["variants"]["base"]
        if base["excluded"]:
            excluded[base["excluded"]] += 1
            continue
        for name, variant in row["variants"].items():
            if variant["excluded"]:
                excluded[variant["excluded"]] += 1
                continue
            safe = set(variant["safe_actions"])
            factor = variant["factor"]
            flags = [factor]
            if factor == "bearing":
                crossing = base["region"] % 8 != variant["region"] % 8
                flags.append("bearing_cross_sector" if crossing else "bearing_same_sector")
            if factor in ("bearing", "distance", "radius", "speed"):
                flags.append("physical_geometry_or_speed")
            for flag in flags:
                groups[flag].append((row, variant, base, safe))
    stats = {}
    for factor, cases in groups.items():
        stats[factor] = {"variants": len(cases), "states": len({(r["checkpoint"], r["mode"], r["seed"], r["i"])
                                                              for r, _, _, _ in cases}),
                         "all_safe": sum(len(safe) == 9 for _, _, _, safe in cases),
                         "none_safe": sum(not safe for _, _, _, safe in cases),
                         "changed_safe_set": sum(safe != set(base["safe_actions"]) for _, _, base, safe in cases),
                         "by_policy": {}}
        for label in labels:
            p = [(safe != set(base["safe_actions"]), var, var["predictions"][label], base["predictions"][label], safe)
                 for row, var, base, safe in cases]
            nontrivial = [item for item in p if 0 < len(item[-1]) < 9]
            stats[factor]["by_policy"][label] = {
                "tv": _stats(0.5 * sum(abs(x - y) for x, y in zip(after["probabilities"], before["probabilities"]))
                             for _, _, after, before, _ in p),
                "safe_mass_nontrivial": _stats(after["safe_mass"] for _, _, after, _, _ in nontrivial),
                "deterministic_safe_nontrivial": sum(after["argmax_safe"] for _, _, after, _, _ in nontrivial),
                "nontrivial_n": len(nontrivial),
                "nontrivial_random_mass": _stats(len(safe) / 9 for _, _, _, _, safe in nontrivial),
                "moved_mass_toward_new_safe_set": _stats(after["safe_mass"] - sum(before["probabilities"][i] for i in safe)
                                                         for _, _, after, before, safe in nontrivial),
                "shift_when_safe_set_changes": _stats(after["safe_mass"] - sum(before["probabilities"][i] for i in safe)
                                                       for changed, _, after, before, safe in nontrivial if changed),
                "rescued_argmax": sum(after["argmax_safe"] and before["action"] not in safe
                                      for _, _, after, before, safe in nontrivial),
                "newly_unsafe_argmax": sum(not after["argmax_safe"] and before["action"] in safe
                                          for _, _, after, before, safe in nontrivial),
                "by_gap_u": {name: {"safe_mass": _stats(after["safe_mass"] for _, var, after, _, _ in nontrivial
                                                         if low < var["gap_u"] <= high),
                                     "argmax_safe": sum(after["argmax_safe"] for _, var, after, _, _ in nontrivial
                                                        if low < var["gap_u"] <= high)}
                             for name, low, high in (("le_0_03", -np.inf, 0.03), ("0_03_0_08", 0.03, 0.08),
                                                     ("gt_0_08", 0.08, np.inf))},
            }
        stats[factor]["paired_policies"] = {}
        for left, right in PAIRINGS:
            per_seed = defaultdict(list)
            for row, variant, _, safe in cases:
                if 0 < len(safe) < 9:
                    p = variant["predictions"]
                    per_seed[row["seed"]].append((p[right]["safe_mass"] - p[left]["safe_mass"],
                                                 int(p[right]["argmax_safe"]) - int(p[left]["argmax_safe"])))
            stats[factor]["paired_policies"][f"{right}_minus_{left}"] = {
                "safe_mass": _delta(mean(entry[0] for entry in pairs) for pairs in per_seed.values()),
                "argmax_safe": _delta(mean(entry[1] for entry in pairs) for pairs in per_seed.values())}
    return {"states_seen": len(rows), "exclusions": dict(excluded), "factors": stats}


def _check_development(meta, per_label):
    matches = {}
    for label, rows in per_label.items():
        manifest = json.loads((Path(meta["checkpoints"][label]["directory"]) / "manifest.json").read_bytes())
        historical = manifest["development_evaluation"]["episodes"]
        keys = ("time_s", "xp_collected", "kills", "level", "hp_lost", "hp_remaining", "return", "actions")
        current = {row["seed"]: row for row in rows if row["mode"] == "deterministic"}
        deltas = []
        for expected in historical:
            if expected["seed"] not in current:
                continue
            observed = current[expected["seed"]]
            bad = [key for key in keys if (abs(observed[key] - expected[key]) > EPS
                   if isinstance(expected[key], (float, int)) else observed[key] != expected[key])]
            deltas.append({"seed": expected["seed"], "different_fields": bad})
        matches[label] = deltas
    return matches


def summarize(output):
    meta = json.loads((output / "metadata.json").read_bytes())
    runs = json.loads((output / "interventions.json").read_bytes())
    _verify_artifacts(meta["historical_hashes"])
    labels = tuple(meta["checkpoints"])
    splits = {"development": set(meta["seed_audit"]["development"]),
              "independent": set(meta["seed_audit"]["independent"]), "all": set(meta["seeds_run"])}
    cohorts, episodes, probes, waves, all_cf = {}, {}, [], [], []
    for label in labels:
        directory = output / label
        primary = [_rows(directory / name) for name in ("episodes.jsonl", "contacts.jsonl.gz", "decisions.jsonl.gz",
                                                        "counterfactuals.jsonl.gz", "wave2-and-elite-trials.jsonl.gz")]
        episodes[label] = primary[0]
        tracks = _group(_rows(directory / "elite.jsonl.gz"))
        probes.extend(row | {"checkpoint": label} for row in _rows(directory / "generalization.jsonl.gz"))
        fates = {(r["mode"], r["seed"]): r["elite_status"] for r in episodes[label]}
        primary[4] = [r | {"baseline_elite_fate": fates[r["mode"], r["seed"]]} for r in primary[4]]
        waves.extend(primary[4])
        all_cf.extend(primary[3])
        cohorts[label] = {}
        for mode in meta["modes"]:
            cohorts[label][mode] = {}
            for name, seeds in splits.items():
                ep, contacts, decisions, cf, trials = ([r for r in group if r["mode"] == mode and r["seed"] in seeds]
                                                       for group in primary)
                interventions = {v: _wave_pair(trials, v, compare_full=v in ("no_elite", "protect_elite"))
                                 for v in ("no_elite", "protect_elite", "restore_hp", "wave1_composition", "wave1_density")}
                interventions["protect_vs_absent"] = _wave_pair(trials, "protect_elite", compare_to="no_elite")
                interventions["protect_vs_original_when_removed"] = _wave_pair(
                    [r for r in trials if r["baseline_elite_fate"] == "removed"], "protect_elite")
                cohorts[label][mode][name] = {
                    "trajectory": _cohort(meta, ep, contacts, decisions),
                    "elite_observed_fates": _intrinsic_fate(ep, tracks, contacts),
                    "counterfactuals": {str(w): _cf_rollup([r for r in cf if r["wave"] == w]) for w in (1, 2)},
                    "wave2_interventions": interventions,
                }
    paired = {f"{b}_minus_{a}": {mode: {name: _paired_episodes(
        *[[row for row in episodes[key] if row["seed"] in seeds and row["mode"] == mode] for key in (a, b)],
        meta["health_marks_s"]) for name, seeds in splits.items()} for mode in meta["modes"]} for a, b in PAIRINGS}
    development = _check_development(meta, episodes)
    variants = ("no_elite", "protect_elite", "restore_hp", "wave1_composition", "wave1_density")
    overall = {mode: {name: {
        "counterfactuals": {str(w): _cf_rollup([r for r in all_cf if r["mode"] == mode and r["seed"] in seeds
                                               and r["wave"] == w]) for w in (1, 2)},
        "interventions": {v: _wave_pair([r for r in waves if r["mode"] == mode and r["seed"] in seeds], v,
                                        compare_full=v in ("no_elite", "protect_elite")) for v in variants},
        "elite_trials_by_observed_fate": {fate: {v: _wave_pair([
            r for r in waves if r["mode"] == mode and r["seed"] in seeds and r["baseline_elite_fate"] == fate], v)
            for v in ("no_elite", "protect_elite")} for fate in FATES[1:]}}
        for name, seeds in splits.items()} for mode in meta["modes"]}
    target = json.loads((output / "v2-replay-2001" / "wave2-and-elite-trials.json").read_bytes())
    historic = meta.get("historical_reference")
    historical_reference = None
    if historic:
        path = Path(historic["path"])
        _verify_artifacts({path: historic["sha256"]})
        ref = json.loads(path.read_bytes())["checkpoints"]
        historical_reference = {key: {mode: {field: ref[key][mode]["independent"][field] for field in
                ("time_s", "xp_collected", "hp_marks", "first_hp_loss_s")} for mode in meta["modes"]} for key in
                ("deepsets-xp10-best", "deepsets-xp10-latest")}
    _write_json(output / "summary.json", {
        "checkpoints": cohorts, "paired_episode_deltas": paired, "pooled_by_mode_and_split": overall,
        "generalization": {**_probe_summary(probes, labels),
                           "by_source_wave": {str(w): _probe_summary([row for row in probes if row["wave"] == w], labels)
                                              for w in (1, 2)},
                           "by_source_role": {key: _probe_summary([row for row in probes if row["source_role"] == key], labels)
                                              for key in ("damage", "approach")}},
        "target_interventions": target, "development_replay_vs_manifest": development,
        "historical_reference": historical_reference, "verification": runs,
        "counts": {"episodes": sum(map(len, episodes.values())), "damage_states": len(all_cf),
                   "valid_damage_states": sum(r["valid_original_replay"] for r in all_cf),
                   "elite_pairs": len(waves), "valid_elite_pairs": sum(r["valid"] for r in waves),
                   "generalization_sources": len(probes), "valid_generalization_sources": sum("excluded" not in r for r in probes),
                   "development_exact": sum(not r["different_fields"] for r in chain.from_iterable(development.values()))},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("reports/rl-survival-diagnostics-v2-7m"))
    summarize(parser.parse_args().output)
