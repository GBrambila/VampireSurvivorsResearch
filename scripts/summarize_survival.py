"""Agrega os dados de um diagnóstico de sobrevivência, por checkpoint, modo, seed e onda."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


EPS = 1e-8


def _rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _verified_rows(path):
    rows = _rows(path)
    supplement = path.with_name(f"{path.stem}-reverified.jsonl")
    if not supplement.is_file():
        return rows
    def key(row):
        return row["mode"], row["seed"], row["i"]

    combined = {key(row): row for row in rows}
    combined.update((key(row), row) for row in _rows(supplement))
    return list(combined.values())


def _stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "min": min(values), "max": max(values)}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _hp(rows):
    return {"statuses": dict(Counter(row["status"] for row in rows)),
            "survivors": _stats(row["hp"] for row in rows if row["status"] == "observed_alive"),
            "unconditional": _stats(row["unconditional_hp"] for row in rows)}


def _contact_stats(rows):
    positive = [r for r in rows if r["hp_lost"] > 0]
    return {"contacts": len(rows), "damaging_contacts": len(positive), "hp_lost": sum(r["hp_lost"] for r in rows),
            "mean_hp_per_damaging_contact": _ratio(sum(r["hp_lost"] for r in rows), len(positive))}


def _decision_stats(rows):
    counts = len(rows)
    damaged = sum(r["hp_lost"] > 0 for r in rows)
    return {"decisions": counts, "damaging_decisions": damaged, "damage_probability": _ratio(damaged, counts),
            "hp_lost_per_100_decisions": _ratio(100 * sum(r["hp_lost"] for r in rows), counts),
            "immediate_xp_probability": _ratio(sum(r["xp_collected"] > 0 for r in rows), counts),
            "avg_xp_near": _ratio(sum(r["xp_near"] for r in rows), counts)}


def _contexts(decisions, whip_soon):
    near = [r for r in decisions if r["nearest_gap_u"] is not None]
    distances = {"all": decisions, "near": near,
                 "gap_le_005": [r for r in near if r["nearest_gap_u"] <= 0.05],
                 "gap_005_015": [r for r in near if r["nearest_gap_u"] > 0.05]}
    return {name: {"overall": _decision_stats(rows),
                   "whip_soon": _decision_stats([r for r in rows if r["whip_remaining_s"] is not None
                                                 and r["whip_remaining_s"] <= whip_soon]),
                   "whip_later": _decision_stats([r for r in rows if r["whip_remaining_s"] is not None
                                                  and r["whip_remaining_s"] > whip_soon]),
                   "whip_timer_unknown": _decision_stats([r for r in rows if r["whip_remaining_s"] is None]),
                   "whip_active": _decision_stats([r for r in rows if r["whip_active"]]),
                   "whip_inactive": _decision_stats([r for r in rows if not r["whip_active"]]),
                   "gem_near": _decision_stats([r for r in rows if r["gem_count_near"]]),
                   "gem_absent_near": _decision_stats([r for r in rows if not r["gem_count_near"]]),
                   "toward_gem": _decision_stats([r for r in rows if (r.get("toward_nearest_gem") or 0) >= 0.5]),
                   "other_with_gem": _decision_stats([r for r in rows if r["gem_count_near"]
                                                       and (r.get("toward_nearest_gem") or 0) < 0.5])}
            for name, rows in distances.items()}


def _counterfactuals(rows):
    immediate = [r for r in rows if r["immediate"] == "avoidable"]
    short = [r for r in rows if r["short"] == "avoidable"]

    def tradeoffs(pool, actions_field, interval):
        preserves_xp, gains_xp, sacrifices_xp, preserves_kills = 0, 0, 0, 0
        for case in pool:
            original = case["alternatives"][case["original"]][interval]
            safer = [case["alternatives"][action][interval] for action in case[actions_field]]
            best_xp = max(r["xp_collected"] for r in safer)
            preserves_xp += best_xp >= original["xp_collected"]
            gains_xp += best_xp > original["xp_collected"]
            sacrifices_xp += best_xp < original["xp_collected"]
            preserves_kills += any(r["kills"] >= original["kills"] for r in safer)
        return {"preserves_xp": preserves_xp, "gains_xp": gains_xp,
                "all_safe_lose_xp": sacrifices_xp, "preserves_kills": preserves_kills}

    return {"n": len(rows), "seeds": sorted({r["seed"] for r in rows}),
            "validated_first": sum(r["verified_observation"] and r["verified_original_transition"] for r in rows),
            "validated_follow": sum(r["verified_follow_actions"] for r in rows),
            "immediate": dict(Counter(r["immediate"] for r in rows)), "short": dict(Counter(r["short"] for r in rows)),
            "safe_mass_when_avoidable": _stats(r["safe_probability_mass"] for r in immediate),
            "best_safe_when_avoidable": _stats(r["best_safe_probability"] for r in immediate),
            "best_safe_p_ge_010": sum(r["best_safe_probability"] >= 0.10 for r in immediate),
            "best_safe_p_ge_020": sum(r["best_safe_probability"] >= 0.20 for r in immediate),
            "chosen_probability_when_avoidable": _stats(r["alternatives"][r["original"]]["probability"] for r in immediate),
            "immediate_tradeoff": tradeoffs(immediate, "safe_actions", "first"),
            "short_tradeoff": tradeoffs(short, "short_safe_actions", "short"),
            "types": dict(Counter(r["kind"] for r in rows))}


def _sensitivity(rows):
    groups = defaultdict(list)
    variants = defaultdict(list)
    for row in rows:
        for name, pair in row["variants"].items():
            if name != "base":
                variants[name].append(pair)
        for name in ("bearing", "distance", "speed", "radius", "power"):
            signed = [pair["tv"] for key, pair in row["variants"].items() if key in (f"{name}_-1", f"{name}_+1")]
            if signed:
                groups[name].append(max(signed))
    pooling = [r["pooling"] for r in rows if r["pooling"] is not None]
    return {"n": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)),
            "max_tv_by_field": {name: _stats(values) for name, values in groups.items()},
            "variants": {name: {"tv": _stats(row["tv"] for row in values),
                                "argmax_changes": sum(row["argmax_changed"] for row in values)}
                         for name, values in variants.items()},
            "whip_interaction_tv": _stats(r["interaction_tv"] for r in rows),
            "pooling": {"n": len(pooling), "max_channels": _stats(r["max_channels"] for r in pooling),
                        "zero_max": sum(r["max_channels"] == 0 for r in pooling),
                        "mean_weight": _stats(r["mean_weight"] for r in pooling)},
            "field_valid": {family: {name: _stats(r[family][name] for r in rows)
                                     for name in (rows[0][family] if rows else [])}
                            for family in ("cause_fields_valid", "global_fields_valid", "whip_fields_valid")},
            "whip_geometry_samples": sum(r["whip_rectangles_present"] > 0 for r in rows)}


def _aggregate(episodes, contacts, decisions, cases, probes, meta):
    time = sum(r["time_s"] for r in episodes)
    damage = sum(r["hp_lost"] for r in episodes)
    xp = sum(r["xp_collected"] for r in episodes)
    pos = [r for r in contacts if r["hp_lost"] > 0]
    actions = Counter()
    for row in episodes:
        actions.update(row["actions"])
    path = {k: _stats(r[k] for r in episodes) for k in
            ("time_s", "first_hp_loss_s", "hp_lost", "xp_collected", "kills", "level", "action_changes",
             "hp_lost_per_minute", "hp_lost_per_xp")}
    path.update(n=len(episodes), action_counts=dict(actions),
                zero_xp_episodes=sum(r["xp_collected"] == 0 for r in episodes),
                hp_lost_per_minute_pooled=_ratio(60 * damage, time), hp_lost_per_xp_pooled=_ratio(damage, xp),
                thresholds={str(percent): _stats(r["hp_loss_thresholds_s"][str(percent)] for r in episodes)
                            for percent in (25, 50, 75)},
                hp_marks={str(seconds): _hp([r["hp_marks"][str(seconds)] for r in episodes])
                          for seconds in meta["health_marks_s"]},
                contacts=_contact_stats(contacts),
                representation=dict(Counter(r["representation"]["source"] for r in pos)),
                by_enemy={kind: _contact_stats([r for r in contacts if r["kind"] == kind])
                          for kind in sorted({r["kind"] for r in contacts})},
                counterfactuals=_counterfactuals(cases), sensitivity=_sensitivity(probes), waves={})
    for wave in meta["waves"]:
        i, end = wave["wave"], wave["end_s"]
        w_episodes = [r["waves"][i - 1] for r in episodes]
        w_contacts = [r for r in contacts if r["wave"] == i]
        positive = [r for r in w_contacts if r["hp_lost"] > 0]
        w_decisions = [r for r in decisions if r["wave"] == i and r["time_s"] <= end + EPS]
        exposure = sum(row["exposure_s"] for row in w_episodes)
        loss = sum(row["hp_lost"] for row in w_episodes)
        by_enemy = {}
        for kind in sorted({r["kind"] for r in w_contacts} | {e for r in w_decisions for e in r["risk_types"]}):
            entries = [r for r in w_contacts if r["kind"] == kind]
            opportunities = {(r["seed"], r["i"]) for r in w_decisions if kind in r["risk_types"]}
            damaged = {(r["seed"], r["i"]) for r in entries if r["hp_lost"] > 0} & opportunities
            by_enemy[kind] = {**_contact_stats(entries), "hp_lost_per_minute": _ratio(60 * sum(r["hp_lost"] for r in entries), exposure),
                              "near_decisions": len(opportunities), "near_damaging_decisions": len(damaged),
                              "near_damage_probability": _ratio(len(damaged), len(opportunities))}
        attacks = sum(r["whip_attacks"] for r in w_episodes)
        hits = sum(r["whip_hits"] for r in w_episodes)
        whip_kills = sum(r["whip_kills"] for r in w_episodes)
        path["waves"][str(i)] = {
            "reached": sum(r["exposure_s"] > EPS for r in w_episodes),
            "hp_entry": _hp([r["entry_hp"] for r in w_episodes]), "exposure_s": exposure,
            "hp_lost": loss, "hp_lost_per_minute": _ratio(60 * loss, exposure), "contacts": _contact_stats(w_contacts),
            "representation": dict(Counter(r["representation"]["source"] for r in positive)),
            "damage_context": {"toward_attacker": _stats(r["toward_attacker"] for r in positive),
                               "xp_near": _stats(r["xp_near"] for r in positive),
                               "xp_prior_second": _stats(r["xp_last_1s_before_decision"] for r in positive),
                               "xp_following_second": _stats(r["xp_next_1s_after_contact"] for r in positive)},
            "by_enemy": by_enemy,
            "whip": {"attacks": attacks, "hits": hits, "kills": whip_kills,
                     "hits_per_attack": _ratio(hits, attacks), "kills_per_minute": _ratio(60 * whip_kills, exposure)},
            "contexts": _contexts(w_decisions, meta["whip_soon_s"]),
            "counterfactuals": _counterfactuals([r for r in cases if r["wave"] == i]),
            "sensitivity": _sensitivity([r for r in probes if r["wave"] == i]),
        }
    return path


def _paired(left, right):
    def difference(pairs):
        if not pairs:
            return {"n": 0, "mean_delta": None, "ci95_bootstrap": None}
        delta = np.array([b - a for a, b in pairs])
        rng = np.random.default_rng(132107)
        sampled = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        return {"n": len(delta), "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
                "ci95_bootstrap": np.quantile(sampled, [0.025, 0.975]).tolist(),
                "positive": int(np.count_nonzero(delta > EPS)), "negative": int(np.count_nonzero(delta < -EPS))}

    paired = [(left[seed], right[seed]) for seed in sorted(set(left) & set(right))]
    result = {name: difference([(a[name], b[name]) for a, b in paired]) for name in ("time_s", "xp_collected", "kills",
                                                                                   "level", "hp_lost_per_minute")}
    for i in range(2):
        waves = [(a["waves"][i], b["waves"][i]) for a, b in paired]
        result[f"wave_{i+1}_exposure_s"] = difference([(a["exposure_s"], b["exposure_s"]) for a, b in waves])
        result[f"wave_{i+1}_hp_lost_per_minute"] = difference([(60 * a["hp_lost"] / a["exposure_s"],
                                                                60 * b["hp_lost"] / b["exposure_s"])
            for a, b in waves if min(a["exposure_s"], b["exposure_s"]) > 1])
    result["hp_at_60_including_deaths"] = difference([(a["hp_marks"]["60"]["unconditional_hp"],
                                                         b["hp_marks"]["60"]["unconditional_hp"]) for a, b in paired
        if None not in (a["hp_marks"]["60"]["unconditional_hp"], b["hp_marks"]["60"]["unconditional_hp"])])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("reports/rl-survival-diagnostics"))
    directory = parser.parse_args().directory
    meta = json.loads((directory / "metadata.json").read_bytes())
    splits = {"development": set(meta["seed_audit"]["development"]),
              "independent": set(meta["seed_audit"]["independent"]), "all": set(meta["seeds_run"])}
    overview, all_episodes = {}, {}
    for label in meta["checkpoints"]:
        source = directory / label
        streams = [_verified_rows(source / name) for name in (
            "episodes.jsonl", "contacts.jsonl.gz", "decisions.jsonl.gz", "counterfactuals.jsonl", "sensitivity.jsonl")]
        all_episodes[label] = streams[0]
        overview[label] = {mode: {split: _aggregate(*[[r for r in rows if r["mode"] == mode and r["seed"] in seeds]
                                                        for rows in streams], meta)
                                  for split, seeds in splits.items()} for mode in meta["modes"]}
    historical_pairs = [("deepsets-xp10-best", "deepsets-xp1-latest"), ("deepsets-xp10-latest", "deepsets-xp1-latest"),
                        ("mlp-xp10-best", "deepsets-xp10-best"), ("deepsets-xp10-best", "deepsets-xp10-latest")]
    pairs = (historical_pairs if all_episodes.keys() == {label for pair in historical_pairs for label in pair}
             else combinations(all_episodes, 2))
    deltas = {f"{b} minus {a}": {mode: {split: _paired(*[{r["seed"]: r for r in all_episodes[label]
                      if r["mode"] == mode and r["seed"] in seeds} for label in (a, b)])
        for split, seeds in splits.items()} for mode in meta["modes"]} for a, b in pairs}
    with (directory / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump({"checkpoints": overview, "paired_seed_deltas": deltas}, stream, ensure_ascii=False,
                  indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
