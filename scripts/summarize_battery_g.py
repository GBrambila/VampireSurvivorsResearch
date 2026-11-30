"""Compara curvas e exposição da Bateria G a partir das publicações locais."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean, pstdev

from vs_sim.research.experiment import emit_report
from vs_sim.research.monitoring import STATUS_FILE, checkpoint_history, read_status

from .run_contact_training import BATTERY_G_PLAN, battery_root


METRICS = {"survival_s": "time_s", "return": "return", "xp": "xp_collected"}
HISTORIES = ("contact-v3-rollout2048", "contact-v3-rollout2048-lr005")
CONTRASTS = (
    ("G1", "G2", "learning_rate"), ("G1", "G3", "learning_rate"), ("G2", "G3", "learning_rate"),
    (HISTORIES[0], "G4", "learning_rate_b128"), (HISTORIES[1], "G4", "learning_rate_b128"),
    ("G1", "G5", "minibatch_lr005"), (HISTORIES[1], "G1", "minibatch_lr005"),
    (HISTORIES[1], "G5", "minibatch_lr005"), ("G2", "G4", "minibatch_lr001"),
    ("G1", "G6", "epochs"), ("G1", "G7", "rollout"), ("G1", "G8", "gae_lambda"),
)


def publications(run, *, battery):
    """Segue apenas checkpoints que chegaram ao monitor, inclusive após retomadas."""
    if not (run / STATUS_FILE).is_file():
        return [], None
    status = read_status(run)
    if not battery:
        return [(path, row) for path, row in checkpoint_history(run, status) if row.get("summary") is not None], status
    latest = status["latest"]
    if latest is None:
        return [], status
    chain, seen = [], set()
    relative = latest["checkpoint"]
    while relative is not None:
        path = Path(relative)
        if path in seen or path.parent != Path("checkpoints") or not path.name.startswith("step-"):
            raise ValueError(f"Cadeia de publicação inválida em {run}")
        seen.add(path)
        manifest = json.loads((run / path / "manifest.json").read_bytes())
        progress = manifest["training_progress"]
        chain.append((run / path, manifest))
        relative = progress["previous_checkpoint"]
    return list(reversed(chain)), status


def evaluations(run, *, battery):
    chain, status = publications(run, battery=battery)
    if battery:
        return [(path, manifest["development_evaluation"]) for path, manifest in chain
                if "development_evaluation" in manifest], status
    return chain, status


def _merge_counts(accumulated, new):
    for key, value in new.items():
        if key not in accumulated:
            accumulated[key] = deepcopy(value)
        elif isinstance(value, dict):
            _merge_counts(accumulated[key], value)
        elif isinstance(value, list):
            accumulated[key] = [a + b for a, b in zip(accumulated[key], value, strict=True)]
        else:
            accumulated[key] += value


def _collection(chain):
    windows, panel, cursor = {}, {}, 0
    bins, latest_unfinished, discards = None, None, []
    for path, manifest in chain:
        progress = manifest["training_progress"]
        if "policy_panel" in progress:
            panel[str(manifest["new_transitions"])] = {"checkpoint": str(path), **progress["policy_panel"]}
        publication = progress["collection_windows"]
        bins = {name: publication[name] for name in ("hp_bin_lower_bounds", "xp_bin_lower_bounds")}
        latest_unfinished = publication["unfinished_at_checkpoint"]
        for segment in publication["segments"]:
            if segment["after_new"] != cursor:
                raise ValueError(f"Lacuna nos segmentos de coleta em {path}")
            left, right = segment["window"]
            row = windows.setdefault(left, {"window": [left, right], "transitions": 0, "domains": {}})
            cursor = segment["until_new"]
            row["transitions"] += cursor - segment["after_new"]
            row["complete_window"] = cursor == right
            _merge_counts(row["domains"], segment["domains"])
            if "incomplete_at_window_end" in segment:
                row["incomplete_at_window_end"] = segment["incomplete_at_window_end"]
        if cursor != manifest["new_transitions"]:
            raise ValueError(f"A coleta publicada diverge do passo em {path}")
        if any(publication["episodes_discarded_on_resume"].values()):
            discards.append({"checkpoint": str(path), "domains": publication["episodes_discarded_on_resume"]})
    for row in windows.values():
        for domain in row["domains"].values():
            n = domain["episodes_completed"]
            domain["completed_episode_means"] = {key: domain[key + "_sum"] / n if n else None
                                                  for key in ("survival_s", "return", "xp_collected")}
    return {"windows": list(windows.values()), "histogram_bins": bins, "unfinished_at_latest": latest_unfinished,
            "discards_recorded_after_resume": discards, "policy_panel": panel}


def _point(step, evaluation, field):
    metric = evaluation["summary"][field]
    return {"new_transitions": step, "mean": metric["mean"], "episode_stddev": metric["stddev"],
            "minimum": metric["minimum"], "median": metric["median"], "maximum": metric["maximum"],
            "quantiles": metric.get("quantiles"), "training_seconds": evaluation.get("training_seconds"),
            "checkpoint": evaluation["checkpoint"]}


def curve(evaluations_by_step, steps, field):
    points = [_point(step, evaluations_by_step[step], field) if step in evaluations_by_step else None for step in steps]
    present = [p for p in points if p is not None]
    first = points[0] if steps and steps[0] == 0 else None
    last = points[-1] if steps else None
    best = max(present, key=lambda p: p["mean"], default=None)
    recovered, peak, drawdown = None, None, None
    below = False
    for point in present:
        value = point["mean"]
        if first is not None and point is not first:
            below |= value < first["mean"]
            if below and recovered is None and value >= first["mean"]:
                recovered = {key: point[key] for key in ("new_transitions", "training_seconds")}
        peak = value if peak is None else max(value, peak)
        drawdown = max(drawdown or 0.0, peak - value)
    neighbors = [(a, b) for a, b in zip(points, points[1:]) if a is not None and b is not None]
    changes = [b["mean"] - a["mean"] for a, b in neighbors]
    covered = sum(b["new_transitions"] - a["new_transitions"] for a, b in neighbors)
    area = sum((b["new_transitions"] - a["new_transitions"]) * (a["mean"] + b["mean"]) / 2 for a, b in neighbors)
    auc = area / covered if covered else None
    post = [p["mean"] for p in present if p["new_transitions"] > 0]
    trend = None
    if len(present) >= 2:
        x = [p["new_transitions"] / 1_000_000 for p in present]
        y = [p["mean"] for p in present]
        x_mean, y_mean = mean(x), mean(y)
        trend = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y, strict=True)) / sum((a - x_mean) ** 2 for a in x)
    change = last["mean"] - first["mean"] if first is not None and last is not None else None
    return {
        "points": points, "missing_new_transitions": [step for step, p in zip(steps, points, strict=True) if p is None],
        "initial": first, "final": last, "latest_observed": present[-1] if present else None, "best": best,
        "last_three_mean": mean(p["mean"] for p in points[-3:]) if len(points) >= 3 and all(points[-3:]) else None,
        "post_initial_mean": mean(post) if post else None, "post_initial_n": len(post), "final_minus_initial": change,
        "final_change_percent": 100 * change / first["mean"] if change is not None and first["mean"] else None,
        "normalized_trapezoid_auc": auc, "auc_covered_transitions": covered,
        "auc_as_fraction_of_horizon": auc / 315 if auc is not None and field == "time_s" else None,
        "worst_consecutive_drop": max(0.0, -min(changes)) if changes else None,
        "maximum_drawdown": drawdown if len(present) >= 2 else None,
        "best_minus_final": best["mean"] - last["mean"] if last is not None else None,
        "regressions": sum(change < 0 for change in changes) if changes else None,
        "consecutive_pairs": len(changes), "regression_rate": mean(change < 0 for change in changes) if changes else None,
        "checkpoint_mean_stddev": pstdev(p["mean"] for p in present) if len(present) >= 2 else None,
        "mean_within_checkpoint_episode_stddev": mean(p["episode_stddev"] for p in present) if present else None,
        "slope_per_million_transitions": trend, "ever_below_initial": below if first is not None and post else None,
        "first_recovery_after_drop": recovered,
    }


def _run_report(run, steps, origin, *, battery):
    chain, status = publications(run, battery=battery)
    rows = ({manifest["new_transitions"]: manifest["development_evaluation"] for _, manifest in chain
             if "development_evaluation" in manifest} if battery else
            {row["timesteps"] - origin: row for _, row in chain})
    mark_reports = {}
    for step in steps:
        row = rows.get(step)
        if row is not None:
            summary = row["summary"]
            mark_reports[str(step)] = {key: summary.get(key) for key in (
                "defense", "horizon_rate", "terminations", "milestone_rates", "xp_per_minute", "level", "kills")}
    report = {"path": str(run), "status": None if status is None else status["status"],
              "best_by_mean_return_monitor": None if status is None or status["best"] is None else status["best"]["checkpoint"],
              "common_milestones": {metric: curve(rows, steps, field) for metric, field in METRICS.items()},
              "all_evaluations": {metric: curve(rows, sorted(rows), field) for metric, field in METRICS.items()},
              "common_defense_and_progression": mark_reports}
    if battery:
        report.update(_collection(chain))
    return report


def battery_report(project, root, plan):
    steps = [0, *plan["new_transition_milestones"]]
    origin = int(Path(plan["source"]).name.removeprefix("step-"))
    runs = {name: _run_report(root / name, steps, origin, battery=True) for name in plan["arms"]}
    history = project / "runs/rl-infrastructure-v2"
    runs.update({name: _run_report(history / name, steps, origin, battery=False) for name in HISTORIES})
    names = {**{name.split("-")[0]: name for name in plan["arms"]}, **dict(zip(HISTORIES, HISTORIES, strict=True))}
    contrasts = []
    for lhs, rhs, factors in CONTRASTS:
        a, b = names[lhs], names[rhs]
        deltas = {}
        for metric in METRICS:
            left, right = (runs[name]["common_milestones"][metric]["points"] for name in (a, b))
            deltas[metric] = {str(step): y["mean"] - x["mean"] if x is not None and y is not None else None
                              for step, x, y in zip(steps, left, right, strict=True)}
        contrasts.append({"left": a, "right": b, "factor": factors, "right_minus_left_at_exact_budgets": deltas})
    return {"common_new_transitions": steps, "inherited_transitions": origin, "runs": runs, "contrasts": contrasts,
            "auc": "trapezoid_on_consecutive_available_pairs_divided_by_covered_transitions",
            "recovery": "first_observed_evaluation_at_or_above_initial_after_an_observed_drop"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=BATTERY_G_PLAN)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    report = battery_report(args.project, args.output_root or battery_root(plan), plan)
    print(f"{'Braço':34} {'Inicial (s)':>12} {'Final (s)':>12} {'Últimos 3':>12} {'AUC (s)':>12} {'Queda (s)':>12}")
    for name, row in report["runs"].items():
        survival = row["common_milestones"]["survival_s"]
        values = [(survival[key] or {}).get("mean") for key in ("initial", "final")]
        values += [survival[key] for key in ("last_three_mean", "normalized_trapezoid_auc", "maximum_drawdown")]
        cells = " ".join(f"{value:12.2f}" if value is not None else f"{'—':>12}" for value in values)
        print(f"{name:34} {cells}")
    emit_report(report, args.output)


if __name__ == "__main__":
    main()
