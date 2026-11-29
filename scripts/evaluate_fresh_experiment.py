"""Avalia políticas nas seeds independentes e pareia a ablação em episódios completos."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from .diagnose_ppo import file_sha256
from .diagnose_survival import INDEPENDENT, MODES
from .diagnose_survival_v2 import _inference_hashes
from .representation_dataset import _check_stop, run_jobs
from .representation_geometry import zero_geometry
from .summarize_survival_v2 import _pairs, _tail
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE
from vs_sim.research.checkpoint import load_policy, read_checkpoint
from vs_sim.research.defense import HP_MARKS_S
from vs_sim.research.encoder import Encoder
from vs_sim.research.evaluate import _summary, evaluate
from vs_sim.research.experiment import emit_report
from vs_sim.research.geometry_migration import enemy_columns
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args


HISTORICAL = {
    "control-best": Path("runs/rl-315s-deepsets-v2-control/checkpoints/step-07718912"),
    "control-latest": Path("runs/rl-315s-deepsets-v2-control/checkpoints/step-08005120"),
    "geometry-best": Path("runs/rl-315s-deepsets-v2-g/checkpoints/step-07504896"),
    "geometry-latest": Path("runs/rl-315s-deepsets-v2-g/checkpoints/step-08005120"),
}


def _evaluate_batch(path, seeds, ablate):
    loaded = load_policy(path)
    frozen = _inference_hashes(loaded)
    encoder = loaded.checkpoint.encoder
    legacy = Encoder(encoder.groups["common"].rows)
    columns = enemy_columns(legacy, encoder)[1] if ablate else ()

    def select(policy):
        def action(vector):
            _check_stop()
            if ablate:
                zero_geometry(vector, encoder, columns)
            return policy(vector)
        return action

    settings = replace(loaded.experiment.environment, defense_metrics=True)
    result = evaluate(loaded.config, settings, seeds, references=(), encoder=encoder,
                      agent=select(loaded.action), stochastic_agent=lambda seed: select(loaded.stochastic_action(seed)))
    if _inference_hashes(loaded) != frozen:
        raise ValueError("A inferência alterou pesos ou Adam")
    return {mode: result["policies"][policy]["episodes"]
            for mode, policy in zip(MODES, ("ppo", "ppo_stochastic"), strict=True)}


def _compare(left, right):
    result = {}
    for mode in MODES:
        pairs = list(zip(left[mode], right[mode], strict=True))
        if tuple(a["seed"] for a, b in pairs if a["seed"] == b["seed"]) != INDEPENDENT:
            raise ValueError("O pareamento exige as mesmas seeds, na mesma ordem")
        result[mode] = {key: _pairs(pairs, lambda row: row[key]) for key in ("time_s", "xp_collected", "hp_lost")}
        result[mode]["hp_marks"] = {
            str(mark): _pairs(pairs, lambda row: row["defense"]["hp_marks"][str(mark)]["unconditional_hp"])
            for mark in HP_MARKS_S}
    return result


def run(paths, output, jobs, thermal):
    if (output / "evaluation.json").exists() or (output / "episodes.jsonl").exists():
        raise FileExistsError(f"Use uma saída de avaliação nova: {output}")
    started = perf_counter()
    files = [path / file for path in paths.values() for file in ("manifest.json", "model.zip")]
    hashes = {str(path): file_sha256(path) for path in files}
    checkpoints = {name: read_checkpoint(path) for name, path in paths.items()}
    first = next(iter(checkpoints.values()))
    settings = replace(first.experiment.environment, defense_metrics=True)
    for checkpoint in checkpoints.values():
        seeds = checkpoint.experiment.seeds
        used = set(range(seeds.train_start, seeds.train_start + seeds.train_count)) | set(seeds.development + seeds.evaluation)
        if used.intersection(INDEPENDENT):
            raise ValueError("O painel independente coincide com seeds do experimento")
        if (checkpoint.manifest["scenario_sha256"] != first.manifest["scenario_sha256"]
                or replace(checkpoint.experiment.environment, reward=settings.reward, defense_metrics=True) != settings):
            raise ValueError("Cenário ou condições físicas diferentes entre checkpoints")
    conditions = {name: (checkpoint.directory, False) for name, checkpoint in checkpoints.items()}
    conditions.update({f"{name}-ablated": (checkpoint.directory, True) for name, checkpoint in checkpoints.items()
                       if checkpoint.experiment.ppo.architecture == GEOMETRY_ARCHITECTURE})
    halves = (INDEPENDENT[:10], INDEPENDENT[10:])
    tasks = {f"{name}/{i}": (path, seeds, ablate) for name, (path, ablate) in conditions.items()
             for i, seeds in enumerate(halves)}
    batches = run_jobs(_evaluate_batch, tasks, jobs, thermal.poll)
    rows = {name: {mode: batches[f"{name}/0"][mode] + batches[f"{name}/1"][mode] for mode in MODES}
            for name in conditions}
    summary = {}
    for name, modes in rows.items():
        summary[name] = {}
        for mode, episodes in modes.items():
            if tuple(row["seed"] for row in episodes) != INDEPENDENT:
                raise ValueError("Episódios ausentes ou fora da ordem de seeds")
            if any(abs(sum(w["hp_lost"] for w in row["defense"]["waves"]) - row["hp_lost"]) > 1e-8
                   for row in episodes):
                raise ValueError("O dano total e o dano por onda divergem")
            summary[name][mode] = _summary(episodes)
            for field in ("time_s", "xp_collected"):
                summary[name][mode]["defense"]["lower_tail"][field] = _tail(row[field] for row in episodes)
    comparisons = [(name, f"{name}-ablated") for name in checkpoints if f"{name}-ablated" in rows]
    if paths.keys() == HISTORICAL.keys():
        comparisons.extend(("control-" + rank, "geometry-" + rank) for rank in ("best", "latest"))
    else:
        comparisons.extend((next(iter(checkpoints)), name) for name in tuple(checkpoints)[1:])
    if hashes != {str(path): file_sha256(path) for path in files}:
        raise ValueError("Um arquivo histórico mudou durante a avaliação")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for name, modes in rows.items():
            for mode, episodes in modes.items():
                for episode in episodes:
                    stream.write(json.dumps({"condition": name, "mode": mode, **episode},
                                            ensure_ascii=False, allow_nan=False) + "\n")
    emit_report({"seeds": list(INDEPENDENT), "action_rng": "episode_seed", "marks_s": HP_MARKS_S,
                 "checkpoints": {name: {"path": str(checkpoint.directory), "step": checkpoint.manifest["timesteps"],
                                        "reward": checkpoint.manifest["experiment"]["environment"]["reward"]}
                                 for name, checkpoint in checkpoints.items()},
                 "scenario_sha256": first.manifest["scenario_sha256"], "source_sha256": hashes,
                 "thermal": thermal.summary(), "wall_seconds": perf_counter() - started,
                 "summary": summary, "paired": {f"{b} minus {a}": _compare(rows[a], rows[b])
                                                 for a, b in comparisons}}, output / "evaluation.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs=2, action="append", metavar=("LABEL", "PATH"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    paths = HISTORICAL if args.checkpoint is None else {name: Path(path) for name, path in args.checkpoint}
    if args.checkpoint is not None and len(paths) != len(args.checkpoint):
        parser.error("Os nomes dos checkpoints devem ser únicos")
    run(paths, args.output, args.jobs, thermal_from_args(args))


if __name__ == "__main__":
    main()
