"""Audita métricas arquivadas dos braços A–F e a exposição registrada por episódio."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean

from vs_sim.research.checkpoint import _file_digest, read_checkpoint
from vs_sim.research.experiment import emit_report
from vs_sim.research.monitoring import published_checkpoint, read_status

from .profile_rl_performance import development_costs


_FINISH = re.compile(r"^Passo\s+(\d+)\s*\| seed (\d+)\s*\|")


def _cohorts(log_root, report):
    logs = sorted(log_root.glob("*.log"))
    episodes = report["episodes"]
    # O relatório de sessão guarda a mesma ordem dos episódios concluídos no console.
    for log in reversed(logs):
        pairs = []
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                if match := _FINISH.match(line):
                    pairs.append(tuple(map(int, match.groups())))
        if len(pairs) == len(episodes) and all(seed == row["seed"] for (_, seed), row in zip(pairs, episodes)):
            break
    else:
        return None
    bins = defaultdict(list)
    granularity = 500_000
    for (step, _), episode in zip(pairs, episodes, strict=True):
        phase = ("unknown" if "domain_episode" not in episode
                 else "original" if episode["domain_episode"]["original"] else "varied")
        bins[(step - 1) // granularity, phase].append(episode)
    rows = []
    for (index, phase), series in sorted(bins.items()):
        damage, exposure = defaultdict(float), defaultdict(float)
        for episode in series:
            for wave in episode.get("defense", {}).get("waves", ()):
                number = str(wave["wave"])
                damage[number] += wave["hp_lost"]
                exposure[number] += wave["exposure_s"]
        rows.append({"steps": [index * granularity + 1, (index + 1) * granularity], "domain": phase,
                     "episodes": len(series), "mean_time_s": mean(row["time_s"] for row in series),
                     "mean_xp": mean(row["xp_collected"] for row in series), "wave_exposure_s": dict(exposure),
                     "effective_damage": dict(damage)})
    return {"log": str(log), "log_sha256": _file_digest(log), "cohorts_by_completion": rows,
            "interpretation": "completed_episodes_of_session_only; exposure_may_cross_step_bin"}


def audit(root):
    arms = {}
    for run in sorted(root.glob("[A-F]-*")):
        status_path, report_path = run / "monitor.json", run / "training.json"
        status = read_status(run)
        report = json.loads(report_path.read_bytes())
        checkpoints = {}
        for label in ("best", "latest"):
            cp = read_checkpoint(published_checkpoint(run, status, label))
            record = status[label]
            summary = record["summary"]
            checkpoints[label] = {
                "path": str(cp.directory), "step": cp.manifest["timesteps"],
                "manifest_sha256": _file_digest(cp.directory / "manifest.json"), "model_sha256": cp.manifest["model_sha256"],
                "development": {key: summary[key] for key in ("time_s", "xp_collected", "return", "horizon_rate")},
            }
        arms[run.name] = {
            "status": status["status"], "stop_reason": status["stop_reason"], "experiment": report["experiment"],
            "execution": report["training_execution"], "checkpoints": checkpoints,
            "monitor_sha256": _file_digest(status_path), "training_report_sha256": _file_digest(report_path),
            "last_training_metrics": report["last_training_metrics"], "optimization_seconds": report["optimization_seconds"],
            "wall_seconds_reported_for_session": report["wall_seconds"],
            "intervals": development_costs(run),
            "training_cohorts": _cohorts(root / "logs" / run.name, report) if run.name.startswith(("E-", "F-")) else None,
        }
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    emit_report(audit(args.root), args.output)


if __name__ == "__main__":
    main()
