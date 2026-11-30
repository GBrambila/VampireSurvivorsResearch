"""Consolida os contrastes pareados de seleção e de fidelidade sem novas partidas."""

import argparse
import json
from pathlib import Path

from vs_sim.research.checkpoint import _file_digest
from vs_sim.research.defense import HP_MARKS_S
from vs_sim.research.experiment import emit_report

from .diagnose_survival import MODES
from .evaluate_domain_randomization import _cohorts, _summarize
from .summarize_survival_v2 import _paired_episodes


def _pair(left, right):
    return {mode: _paired_episodes(left[mode], right[mode], HP_MARKS_S) for mode in MODES}


def consolidate(results, pilot):
    files = {name: results / f"selection-{name}" for name in ("original", "corrected-legacy", "corrected-defensive")}
    reports = {name: json.loads((path / "summary.json").read_bytes()) for name, path in files.items()}
    legacy, defensive = reports["corrected-legacy"], reports["corrected-defensive"]
    if (legacy["evaluation_scenario_sha256"] != defensive["evaluation_scenario_sha256"]
            or legacy["inference_encoder_version"] != 2 or defensive["inference_encoder_version"] != 3
            or len({tuple(p["checkpoint_timesteps"].items()) for p in reports.values()}) != 1
            or len({tuple(p["checkpoints"].items()) for p in reports.values()}) != 1):
        raise ValueError("Os painéis precisam comparar os mesmos checkpoints e versões de percepção")
    source = json.loads((pilot / "summary.json").read_bytes())
    for path, digest in source["source_sha256"].items():
        if _file_digest(Path(path)) != digest:
            raise ValueError(f"O checkpoint arquivado mudou: {path}")
    if source["versions"] != reports["original"]["versions"]:
        raise ValueError("O ambiente Python do piloto diverge dos ensaios atuais")
    runs = {
        "original": {"E-latest": _cohorts(pilot, "original", ("control",), MODES)["control"],
                     "F-best": _cohorts(files["original"], "original", ("randomized",), MODES)["randomized"],
                     "F-latest": _cohorts(pilot, "original", ("randomized",), MODES)["randomized"]},
    }
    for name in ("corrected-legacy", "corrected-defensive"):
        records = _cohorts(files[name], "original", ("control", "randomized"), MODES)
        runs[name] = {"E-latest": records["control"], "F-best": records["randomized"]}
    pairings = {name: _pair(record["E-latest"], record["F-best"]) for name, record in runs.items()}
    paths = (pilot, *files.values())
    hashes = {str(path): _file_digest(path) for folder in paths for path in folder.glob("*.jsonl.gz")}
    hashes.update({str(path / "summary.json"): _file_digest(path / "summary.json") for path in paths})
    return {
        "source_sha256": hashes, "seeds": reports["original"]["independent_seeds"],
        "reserved_unused": reports["original"]["reserved_unused"], "checkpoint_paths": reports["original"]["checkpoints"],
        "checkpoint_timesteps": reports["original"]["checkpoint_timesteps"],
        "scenario_sha256": {name: report["evaluation_scenario_sha256"] for name, report in reports.items()},
        "absolute": {name: {agent: {mode: _summarize(rows) for mode, rows in modes.items()}
                            for agent, modes in record.items()} for name, record in runs.items()},
        "F-best_minus_E-latest": pairings,
        "F-latest_minus_F-best": _pair(runs["original"]["F-best"], runs["original"]["F-latest"]),
        "effect_physics": {agent: _pair(runs["original"][agent], runs["corrected-legacy"][agent])
                           for agent in ("E-latest", "F-best")},
        "effect_observation": {agent: _pair(runs["corrected-legacy"][agent], runs["corrected-defensive"][agent])
                               for agent in ("E-latest", "F-best")},
        "measured": {name: {"wall_seconds": report["wall_seconds"], "thermal": report["thermal"]}
                     for name, report in reports.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    emit_report(consolidate(args.results, args.pilot), args.output)


if __name__ == "__main__":
    main()
