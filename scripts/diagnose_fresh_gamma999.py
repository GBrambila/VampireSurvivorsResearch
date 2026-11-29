"""Compara A, B e D por inferência, com piloto de ramificações e painel arquivado."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from zipfile import ZipFile

from vs_sim.research.monitoring import read_status, writer_lock
from vs_sim.research.performance import limit_numeric_threads
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args


RUNS = Path("runs/rl-fresh-training")
OUTPUT = Path("reports/rl-fresh-gamma999-diagnostics")
PANEL = Path("reports/rl-representation-diagnostics")
ARMS = {"A": "A-v2-xp10", "B": "B-v2g-xp10", "D": "D-v2g-xp10-gamma999"}
BEST = {"A": 2_870_272, "B": 2_916_864, "D": 2_860_032}
STEPS = {"1m": 999_936, "2m": 1_999_872, "latest": 2_999_808}
DETAILED = ("B-latest", "D-latest")
INDEPENDENT = tuple(range(2101, 2121))
DEVELOPMENT = tuple(range(2001, 2006))
RESERVED = tuple(range(3001, 3011))


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def check_sources(hashes):
    for path, sha in hashes.items():
        if _digest(Path(path)) != sha:
            raise ValueError(f"Arquivo de referência alterado desde a preparação: {path}")


def prepare(output):
    started = perf_counter()
    if (output / "preflight.json").exists():
        raise FileExistsError(f"Inventário já existe em {output}")
    selections = {f"{arm}-{rank}": (arm, step) for arm in ARMS
                  for rank, step in (("latest", STEPS["latest"]), ("best", BEST[arm]))}
    selections.update({f"{arm}-{rank}": (arm, STEPS[rank]) for arm in ("B", "D") for rank in ("1m", "2m")})
    checkpoint_rows, manifests, hashes = {}, {}, {}
    for label, (arm, step) in selections.items():
        run = RUNS / ARMS[arm]
        path = run / "checkpoints" / f"step-{step:08d}"
        manifest_path, model_path = path / "manifest.json", path / "model.zip"
        manifest = _json(manifest_path)
        experiment, evaluation = manifest["experiment"], manifest["development_evaluation"]
        seeds = experiment["seeds"]
        training = range(seeds["train_start"], seeds["train_start"] + seeds["train_count"])
        if (manifest["algorithm"] != "PPO" or manifest["timesteps"] != step or evaluation["timesteps"] != step
                or (run / evaluation["checkpoint"]) != path or evaluation["split"] != "development"
                or tuple(seeds["development"]) != DEVELOPMENT or tuple(seeds["evaluation"]) != RESERVED
                or tuple(evaluation["seeds"]) != DEVELOPMENT or training != range(1000, 2000)
                or any(seed in training for seed in (*INDEPENDENT, *DEVELOPMENT, *RESERVED))):
            raise ValueError(f"Orçamento, avaliação ou seeds divergentes em {path}")
        if not label.endswith("-best") and step not in evaluation.get("milestones", ()):
            raise ValueError(f"Marco ausente no manifesto: {path}")
        with ZipFile(model_path) as archive:
            if not {"data", "policy.pth", "policy.optimizer.pth"}.issubset(archive.namelist()):
                raise ValueError(f"Pesos ou Adam ausentes no ZIP: {path}")
        hashes[manifest_path.as_posix()] = _digest(manifest_path)
        hashes[model_path.as_posix()] = _digest(model_path)
        if hashes[model_path.as_posix()] != manifest["model_sha256"]:
            raise ValueError(f"SHA-256 do modelo não confere: {path}")
        manifests[label] = manifest
        checkpoint_rows[label] = {"path": path.as_posix(), "step": step, "experiment": experiment,
                                  "encoder_version": manifest["encoder"]["version"], "versions": manifest["versions"],
                                  "development": {"mode": "deterministic", **evaluation}}

    reference = manifests["B-latest"]
    for label, manifest in manifests.items():
        arm = label[0]
        experiment = manifest["experiment"]
        ppo = reference["experiment"]["ppo"]
        expected = {**reference["experiment"], "ppo": {**ppo, "gamma": 0.999 if arm == "D" else 0.995,
                    "architecture": "deep_sets_contextual" if arm == "A" else "deep_sets_contextual_geometry"}}
        if (experiment != expected or manifest["scenario"] != reference["scenario"]
                or manifest["scenario_sha256"] != reference["scenario_sha256"] or manifest["actions"] != reference["actions"]
                or arm != "A" and manifest["encoder"] != reference["encoder"]
                or "reward_stage" in manifest or "geometry_migration" in manifest):
            raise ValueError(f"Condições do experimento divergentes: {label}")
    for panel in (PANEL / "dataset.npz", PANEL / "dataset-transfer.npz"):
        hashes[panel.as_posix()] = _digest(panel)
    c = read_status(RUNS / "C-v2g-xp050")
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "preflight.json", {
        "preflight_seconds": perf_counter() - started, "scenario_sha256": reference["scenario_sha256"],
        "checkpoints": checkpoint_rows, "source_sha256": hashes, "actions": reference["actions"],
        "seeds": {"development_archived": DEVELOPMENT, "independent": INDEPENDENT, "final_reserved": RESERVED},
        "C_at_preflight": {"status": c["status"], "latest_step": (c["latest"] or {}).get("timesteps")},
    })


def _paths(metadata):
    return {name: Path(row["path"]) for name, row in metadata["checkpoints"].items()}


def _episode_tasks(paths, destination):
    labels = (*DETAILED, "A-latest", "A-best", "B-best", "D-best")
    conditions = {name: (paths[name], False) for name in labels}
    conditions.update({f"{name}-ablated": (paths[name], True) for name in labels if name[0] in "BD"})
    tasks = {}
    for name, (path, ablated) in conditions.items():
        for i in range(0, len(INDEPENDENT), 5):
            key = f"{name}.{i // 5}"
            tasks[key] = (path, ablated, name in DETAILED, INDEPENDENT[i:i + 5], destination / f"{key}.jsonl.gz")
    return tasks


def _cases_in_file(path):
    from .summarize_survival import _rows

    return [case for row in _rows(path) for case in row["cases"]]


def _branch_tasks(output, paths, destination, *, pilot):
    from .gamma_survival import case_key
    from .summarize_survival import _rows

    done = set()
    if not pilot:
        if not (output / "pilot" / "stage.json").is_file():
            raise ValueError("Execute e confira o piloto antes de ampliar a amostra")
        for path in (output / "pilot").glob("*.jsonl.gz"):
            for row in _rows(path):
                done.add((row["condition"], row["mode"], row["seed"], row["i"], row["role"]))
    seen, tasks, population = set(), {}, Counter()
    prefixes = _json(output / "episodes" / "stage.json")["executions"]
    detailed_paths = {name: paths[name] for name in DETAILED}
    for key in prefixes:
        name = key.split(".")[0]
        if name not in DETAILED:
            continue
        path = output / "episodes" / f"{key}.jsonl.gz"
        selected = set()
        for case in _cases_in_file(path):
            mode, seed, index, role = case_key(case)
            population[role] += 1
            cohort = (name, mode, case["hit"]["wave"], role)
            if pilot and (cohort in seen or case["stratum"] == "other"):
                continue
            if (name, mode, seed, index, role) not in done:
                selected.add((mode, seed, index, role))
                seen.add(cohort)
        if selected:
            tasks[key] = (detailed_paths, name, path, selected, destination / f"{key}.jsonl.gz")
    return tasks, dict(population)


def _run_stage(stage, output, metadata, jobs, thermal):
    from .representation_dataset import run_jobs

    paths = _paths(metadata)
    destination = output / stage
    started = perf_counter()
    thermal.poll()
    check_sources(metadata["source_sha256"])
    destination.mkdir()
    stats = {}
    if stage == "episodes":
        from .gamma_survival import evaluate_batch

        stats["executions"] = run_jobs(evaluate_batch, _episode_tasks(paths, destination), jobs, thermal.poll)
        stats["episodes"] = sum(row["episodes"] for row in stats["executions"].values())
    elif stage in ("pilot", "branches"):
        from .gamma_survival import replay_batch
        from .summarize_survival import _rows

        tasks, counts = _branch_tasks(output, paths, destination, pilot=stage == "pilot")
        stats["population"] = counts
        stats["executions"] = run_jobs(replay_batch, tasks, jobs, thermal.poll)
        if stage == "pilot":
            rows = [row for f in destination.glob("*.jsonl.gz") for row in _rows(f)]
            stats["pilot"] = {}
            for role in counts:
                sample = [row for row in rows if row["role"] == role]
                average = mean(r["branch_wall_seconds"] for r in sample) if sample else None
                stats["pilot"][role] = {"cases": len(sample), "reproduced": sum(r["valid_original_replay"] for r in sample),
                                        "seconds_per_case": average,
                                        "estimated_worker_seconds_for_all_branches": average * counts[role] if sample else None}
    else:
        from .diagnose_geometry_panel import compare_panel

        for mark in STEPS:
            thermal.poll()
            result = compare_panel({arm: paths[f"{arm}-{mark}"] for arm in ("B", "D")}, poll=thermal.poll)
            _write(destination / f"{mark}.json", result)
            stats[mark] = result["wall_seconds"]
    check_sources(metadata["source_sha256"])
    _write(destination / "stage.json", {**stats, "wall_seconds": perf_counter() - started,
                                       "thermal": thermal.summary(), "jobs": 1 if stage == "panel" else jobs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "episodes", "pilot", "branches", "panel", "summarize"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output)
        return
    metadata = _json(args.output / "preflight.json")
    # Trava da fila cobre seus filhos. A trava de C cobre também retomada direta.
    with writer_lock(RUNS), writer_lock(RUNS / "C-v2g-xp050"):
        limit_numeric_threads()
        if args.stage == "summarize":
            from .summarize_fresh_gamma999 import summarize

            summarize(args.output, metadata)
        else:
            _run_stage(args.stage, args.output, metadata, args.jobs, thermal_from_args(args))


if __name__ == "__main__":
    main()
