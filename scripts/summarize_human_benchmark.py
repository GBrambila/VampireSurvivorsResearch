"""Consolida as partidas pareadas, as manobras e o fatorial A–E."""

import argparse
from collections import defaultdict
from math import log
from pathlib import Path
from time import perf_counter

from .benchmark_maneuvers import quantiles
from .diagnose_arm_e import GAMMA, MILESTONES, NAMES, OUTPUT, RUNS, _archive
from .diagnose_fresh_gamma999 import check_sources, _json, _write
from .diagnose_survival import INDEPENDENT, MODES
from .diagnose_ppo import file_sha256
from .summarize_fresh_gamma999 import summarize_damage, summarize_episodes
from .summarize_survival import _ratio, _rows
from .summarize_survival_v2 import _delta, _paired_episodes
from vs_sim.research.defense import HP_MARKS_S


def load_cohorts(output):
    paths = {}
    for arm in NAMES:
        for rank in ("best", "latest"):
            label = f"{arm}-{rank}"
            paths[label] = sorted((output / "policy-episodes").glob(f"{label}.*.jsonl.gz")) or _archive(label)
    groups, hashes = {}, {}
    expected = {(mode, seed) for seed in INDEPENDENT for mode in MODES}
    for label, files in paths.items():
        data = [r for path in files for r in _rows(path)]
        if len(data) != len(expected) or {(r["mode"], r["seed"]) for r in data} != expected:
            raise ValueError(f"Sementes incompletas ou repetidas em {label}")
        hashes.update({str(path): file_sha256(path) for path in files})
        for row in data:
            row["xp_per_minute"] = 60 * row["xp_collected"] / row["time_s"]
            row.setdefault("direction_runs", {"longest_s": None, "count": row["defense"]["direction_runs"]["count"]})
        groups[label] = {mode: sorted((r for r in data if r["mode"] == mode), key=lambda x: x["seed"]) for mode in MODES}
    return groups, hashes


def _curve(run):
    rows = list(_rows(run / "development.jsonl"))
    result = []
    for row in rows:
        s = row["summary"]
        result.append({"steps": row["timesteps"], "phase": row["phase"],
                       "checkpoint": row["checkpoint"], "best_at_publication": row["selected_as_best"],
                       "training_seconds": row["training_seconds"], "transitions_per_second": row["transitions_per_second"],
                       "survival": s["time_s"], "xp": s["xp_collected"], "xp_min": s["xp_per_minute"],
                       "hp_60": s["defense"]["hp_marks"]["60"], "level": s["level"], "kills": s["kills"],
                       "return": s["return"], "actions": s["action_frequencies"],
                       "survival_targets": s["milestone_rates"]})
    keys = {row["steps"] for row in result}
    if not {0, *MILESTONES} <= keys:
        raise ValueError("Marcos ausentes na curva arquivada")
    return result


def _by_wave(rows):
    grouped = defaultdict(list)
    for row in rows:
        for wave, record in (row.get("kiting") or {}).get("waves", {}).items():
            grouped[wave].append(record)
    result = {}
    for wave, records in grouped.items():
        xp = sum(r["xp"] for r in records)
        time = sum(r["exposure_s"] for r in records)
        lost = sum(r["hp_lost"] for r in records)
        totals = {name: sum(v.get(name, 0) for r in records for v in r["offense"].values())
                  for name in ("damage", "attacks", "hits", "attacks_hitting", "kills")}
        result[wave] = {"n_at_risk": len(records), "exposure_s": time, "xp": xp, "xp_min": _ratio(60*xp, time),
                        "hp_lost": lost, "xp_per_hp_lost": _ratio(xp, lost),
                        "damage_per_attack": _ratio(totals["damage"], totals["attacks"]), "offense": totals,
                        "move_seconds": {name: sum(r["moves"].get(name, {}).get("seconds", 0) for r in records)
                                         for name in ("approach", "retreat", "lateral", "idle", "no_local_enemy")},
                        "dense_seconds": sum(sum(r["dense_runs_s"]) for r in records)}
    return result


def _damage(rows, other=()):
    result = {}
    for wave in (1, 2):
        own = [c for row in rows for c in row.get("damage_cases", []) if c["wave"] == wave]
        cases = own or [c for c in other if c["wave"] == wave]
        if not cases:
            continue
        total = sum(sum(w["exposure_s"] for w in r["waves"] if w["wave"] == wave) for r in rows)
        result[str(wave)] = summarize_damage(cases, total)
    return result


def timing(moves):
    result = {}
    for key in ("away_s", "retreat_s", "return_travel_s", "release_duration_s", "elapsed_to_first_xp_s",
                "delay_from_opportunity_s", "max_separation_u"):
        result[key] = quantiles([r[key] for r in moves if r[key] is not None])
    delays = [row["elapsed_to_first_xp_s"] for row in moves]
    result["nominal_decisions_to_xp"] = quantiles([round(15 * s) for s in delays])
    result["discount_to_xp"] = {str(gamma): quantiles([gamma ** round(15 * s) for s in delays])
                                for gamma in (.995, .999)}
    result["coverage"] = {key: quantiles([row["coverage"].get(key, 0.) for row in moves]) for key in (
        "outside_camera_s", "outside_detail_s", "far_only_s", "no_individual_pin_s", "represented_in_regions_s",
        "shares_bin_with_other_xp_s", "unknown_s")}
    return result


def _interval_burden(moves):
    """Só conta uma vez o HP e o tempo compartilhados por regiões sobrepostas."""
    groups = defaultdict(list)
    for row in moves:
        series = row["trajectory"]
        first = max((sample for sample in series if sample[0] < row["departure_s"]), key=lambda sample: sample[0])
        last = series[-1]
        groups[tuple(row.get("episode", ()))].append((first[0], last[0], first[3], last[3]))
    intervals = []
    for group in groups.values():
        merged = []
        for a, b, hp_a, hp_b in sorted(group):
            if not merged or a > merged[-1][1]:
                merged.append((a, b, hp_a, hp_b))
            elif b > merged[-1][1]:
                start, _, hp_start, _ = merged[-1]
                merged[-1] = (start, b, hp_start, hp_b)
        intervals.extend(merged)
    # Nesta gravação e nestes perfis não houve cura. O endpoint mede perda efetiva.
    return sum(b-a for a, b, _, _ in intervals), sum(max(0, hp_a-hp_b) for _, _, hp_a, hp_b in intervals)


def move_stats(moves, seconds, opportunities):
    verified = [r for r in moves if r["displacement_confirmed"]]
    ids = {(tuple(row.get("episode", ())), ident) for row in moves for ident in row["gem_ids"]}
    xp = sum(row["xp_recovered"] for row in moves)
    span, lost = _interval_burden(moves)
    return {"n": len(moves), "n_displacement_and_net_density_drop": len(verified), "recovered_ids": len(ids),
            "exposure_s": seconds, "unique_gem_opportunities": opportunities,
            "per_100_opportunities": _ratio(100*len(moves), opportunities),
            "recovered_ids_per_100_opportunities": _ratio(100*len(ids), opportunities),
            "per_minute": _ratio(60*len(moves), seconds), "xp_recovered": xp, "hp_lost_during_intervals": lost,
            "duration_union_s": span, "xp_per_hp_lost": _ratio(xp, lost),
            "hp_source": "Perda líquida por união das janelas com endpoints amostrados; sem cura nestas partidas.",
            "drop_in_1p25u": quantiles([r["threat_effect"]["density_drop"] for r in moves]),
            "groups_returning_after_loss_of_camera": sum(r["coverage"].get("outside_camera_s", 0) > 0 for r in moves),
            "groups_returning_without_individual_pins_at_some_time": sum(r["coverage"].get("no_individual_pin_s", 0) > 0
                                                                       for r in moves),
            "timing": timing(moves), "timing_displacement_confirmed": timing(verified)}


def _compact_maneuvers(moves, highlights):
    fields = ("trajectory", "snapshots", "availability")
    return [row if index in highlights else {k: v for k, v in row.items() if k not in fields}
            for index, row in enumerate(moves)]


def _visual_example(moves):
    return max(range(len(moves)), key=lambda i: (moves[i]["displacement_confirmed"],
        moves[i]["xp_recovered"], moves[i]["threat_effect"]["density_drop"]), default=-1)


def _factors(groups):
    comparisons = {
        "same_budget_E_minus_C": ("C-latest", "E-latest"),
        "same_budget_E_minus_D": ("D-latest", "E-latest"),
        "same_budget_D_minus_B": ("B-latest", "D-latest"),
        "same_budget_C_minus_B": ("B-latest", "C-latest"),
        "E_latest_minus_best": ("E-best", "E-latest"),
        "C_latest_minus_best": ("C-best", "C-latest"),
        "D_latest_minus_best": ("D-best", "D-latest"),
        "best_E_minus_C": ("C-best", "E-best"),
        "best_E_minus_D": ("D-best", "E-best"),
    }
    result = {name: {mode: _paired_episodes(groups[a][mode], groups[b][mode], HP_MARKS_S) for mode in MODES}
              for name, (a, b) in comparisons.items()}
    endpoints = ("time_s", "xp_collected", "xp_per_minute", "damage_dealt", "damage_dealt_per_attack", "level", "kills")
    interaction = {}
    for mode in MODES:
        paired = list(zip(*(groups[f"{k}-latest"][mode] for k in "BCDE"), strict=True))
        interaction[mode] = {}
        for key in endpoints:
            values = [e[key]-c[key]-d[key]+b[key] for b, c, d, e in paired if all(r[key] is not None for r in (b, c, d, e))]
            interaction[mode][key] = _delta(values)
        for key in ("30", "60", "120"):
            interaction[mode][f"hp_unconditional_{key}"] = _delta(
                e["hp_marks"][key]["unconditional_hp"] - c["hp_marks"][key]["unconditional_hp"]
                - d["hp_marks"][key]["unconditional_hp"] + b["hp_marks"][key]["unconditional_hp"] for b, c, d, e in paired)
    result["interaction_low_xp_x_high_gamma_E_minus_C_minus_D_plus_B"] = interaction
    return result


def run(output):
    start = perf_counter()
    stage = _json(output / "policy-stage.json")
    groups, hashes = load_cohorts(output)
    check_sources(stage["source_sha256"])
    summaries, maneuver_panel, damage = {}, {}, {}
    for label, modes in groups.items():
        archive = sorted((GAMMA / "branches").glob(f"{label}.*.jsonl.gz"))
        branch_rows = [r for path in archive for r in _rows(path) if r["role"] == "damage"]
        hashes.update({str(p): file_sha256(p) for p in archive})
        summaries[label], damage[label] = {}, {}
        for mode, rows in modes.items():
            s = summarize_episodes(rows)
            s["offense_and_moves_by_wave"] = _by_wave(rows)
            s["additional_reach_counts"] = {str(t): sum(r["time_s"] >= t - 1e-7 for r in rows)
                                            for t in (60, 120, 180, 240, 300, 315)}
            summaries[label][mode] = s
            damage[label][mode] = _damage(rows, [r for r in branch_rows if r["mode"] == mode])
            if "return_maneuvers" not in rows[0]:
                continue
            source = [r["return_maneuvers"] for r in rows]
            moves = [{**m, "episode": [label, mode, r["seed"]]} for r in rows for m in r["return_maneuvers"]["maneuvers"]]
            totals = move_stats(moves, sum(s["exposure_s"] for s in source), sum(s["unique_gem_opportunities"] for s in source))
            totals.update(episodes=len(rows), unattributed_xp=sum(s["unattributed_xp"] for s in source))
            maneuver_panel.setdefault(label, {})[mode] = {
                "summary": totals, "maneuvers": _compact_maneuvers(moves, {_visual_example(moves)})}

    human = _json(output / "human-summary.json")
    h_moves = _json(output / "human-maneuvers.json")
    common = move_stats([m for m in h_moves["maneuvers"] if m["last_take_s"] <= 315], 315.,
                        h_moves["common_window_opportunities"])
    full = move_stats(h_moves["maneuvers"], human["end"]["time_s"], h_moves["unique_gem_opportunities"])
    arms = {arm: _curve(RUNS / name) for arm, name in NAMES.items()}
    e_run = RUNS / NAMES["E"]
    e_training = _json(e_run / "training.json")
    for path in (e_run / "training.json", output / "geometry-panel.json", output / "human-summary.json",
                 output / "human-maneuvers.json", output / "fidelity-summary.json"):
        hashes[str(path)] = file_sha256(path)
    geometry = _json(output / "geometry-panel.json")
    _write(output / "arm-e-summary.json", {"checkpoints": {label: row for label, row in stage["checkpoints"].items()
                                                          if label.startswith("E-")},
        "training": {k: e_training[k] for k in ("timesteps_before", "timesteps_after", "last_training_metrics",
                     "training_seconds", "stop_reason", "optimization_seconds", "training_execution", "experiment")},
        "development_curve": arms["E"], "milestones": MILESTONES,
        "independent": {lab: s for lab, s in summaries.items() if lab.startswith("E-")},
        "avoidable_damage": {lab: s for lab, s in damage.items() if lab.startswith("E-")},
        "geometry_panel": {step: payload["models"]["E"] for step, payload in geometry.items()},
        "validation": stage, "source_sha256": hashes})
    _write(output / "kiting-maneuvers.json", {"method": h_moves["method"], "human": {
        "full": full, "through_315s": common, "maneuvers": _compact_maneuvers(h_moves["maneuvers"],
            {i for i, row in enumerate(h_moves["maneuvers"])
             if {2242, 1340, 2147}.intersection(row["gem_ids"]) or row["coverage"].get("far_only_s", 0) > 20})},
        "discount_scales_15hz": {str(gamma): {"discount_after_15s": gamma**225,
            "half_life_s": log(.5)/log(gamma)/15, "discount_weights_sum_s": 1/(1-gamma)/15,
            "gae_lambda": .95, "gae_kernel_weights_sum_s": 1/(1-gamma*.95)/15} for gamma in (.995, .999)},
        "policy": maneuver_panel, "archive_note": "C-latest conferido por hash após reinferência para recuperar posições. "
            "D-latest usa a sequência de ações existente e o mesmo hash terminal. E-best/latest são inferências congeladas."})
    _write(output / "comparison.json", {"seeds": INDEPENDENT, "reserved_unused": stage["reserved_unused"],
        "independent": summaries, "paired": _factors(groups), "damage_by_case": damage,
        "geometry_panel_file": "geometry-panel.json", "training_curves": arms,
        "maneuvers_comparable_through_315s": {"human": common, **{k: {m: g["summary"] for m, g in v.items()}
                                                             for k, v in maneuver_panel.items()}},
        "source_sha256": {**stage["source_sha256"], **hashes},
        "aggregation_seconds": perf_counter() - start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
