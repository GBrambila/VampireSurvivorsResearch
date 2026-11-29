"""Compara controle e randomização em seeds e condições físicas reservadas."""

import argparse
from dataclasses import asdict, replace
import gzip
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ in ("__main__", "__mp_main__"):
    limit_numeric_threads()

from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE
from vs_sim.research.checkpoint import read_checkpoint, runtime_versions
from vs_sim.research.defense import HP_MARKS_S
from vs_sim.research.domain_randomization import EnemyPhysics
from vs_sim.research.episode import Episode
from vs_sim.research.experiment import emit_report
from vs_sim.research.monitoring import writer_lock
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args

from . import diagnose_survival as survival
from .diagnose_fresh_kiting import KitingProbe
from .diagnose_geometry_panel import compare_panel
from .diagnose_ppo import file_sha256
from .diagnose_survival_v2 import _inference_hashes
from .fresh_training_queue import RUNS
from .gamma_survival import _movement, general_case, load_frozen
from .representation_dataset import _check_stop, run_jobs
from .summarize_fresh_gamma999 import summarize_episodes
from .summarize_fresh_kiting import _wave
from .summarize_survival import _ratio, _rows, _stats
from .summarize_survival_v2 import _paired_episodes
from .verify_geometry_migration import PANEL


# Painel independente dos sorteios e da avaliação de desenvolvimento do PPO.
CONDITIONS = {name: EnemyPhysics(speed, radius) for name, speed, radius in (
    ("original", 1., 1.), ("speed-080", .8, 1.), ("speed-120", 1.2, 1.),
    ("radius-080", 1., .8), ("radius-120", 1., 1.2),
    ("speed080-radius080", .8, .8), ("speed080-radius120", .8, 1.2),
    ("speed120-radius080", 1.2, .8), ("speed120-radius120", 1.2, 1.2),
    ("holdout-1", .88, 1.12), ("holdout-2", 1.13, .89), ("holdout-3", .93, .92), ("holdout-4", 1.07, 1.09),
)}


def _comparison(paths):
    control, randomized = (read_checkpoint(paths[name]) for name in ("control", "randomized"))
    a, b = control.experiment, randomized.experiment
    comparable = replace(b, domain_randomization=None, ppo=replace(b.ppo, transitions=a.ppo.transitions))
    for item in (control, randomized):
        seeds = item.experiment.seeds
        if (seeds.evaluation != survival.RESERVED or seeds.development != survival.DEVELOPMENT
                or any(seed in range(seeds.train_start, seeds.train_start + seeds.train_count)
                       for seed in survival.INDEPENDENT)):
            raise ValueError("As partições de seeds divergem do protocolo independente")
    fields = ("scenario_sha256", "timesteps", "encoder", "actions")
    if (a.ppo.architecture != GEOMETRY_ARCHITECTURE or a != comparable
            or a.domain_randomization is not None or b.domain_randomization is None
            or any(control.manifest[name] != randomized.manifest[name] for name in fields)):
        raise ValueError("Controle e randomização devem compartilhar orçamento, cenário e hiperparâmetros")
    return {"timesteps": control.manifest["timesteps"], "scenario_sha256": control.manifest["scenario_sha256"],
            "randomization": asdict(b.domain_randomization)}


def _damage_cases(loaded, seed, physics, trace, cases):
    ep = Episode(loaded.config, loaded.experiment.environment, seed=seed, physics=physics)
    results = []
    for case in sorted(cases, key=lambda item: item["hit"]["i"]):
        hit = case["hit"]
        while ep.decisions < hit["i"]:
            _check_stop()
            survival._transition(ep, trace[ep.decisions]["action"])
        result = general_case(ep, trace, {**case, "condition": "current"}, {"current": loaded})
        results.append({"wave": hit["wave"], "decision": hit["i"], "population": case["population"],
                        "hp_lost": trace[hit["i"]]["hp_lost"], "valid": result["valid_original_replay"],
                        "safe_actions": result["safe_actions"], **result["policies"]["current"]})
    return results


def _episode(loaded, seed, mode, physics):
    probe = KitingProbe(seed, mode)
    row, _, trace, candidates = survival.collect_episode(
        loaded, seed, mode, marks=HP_MARKS_S, before_decision=probe.before, on_decision=probe.after,
        after_tick=probe.tick, poll=_check_stop, physics=physics)
    durations = [sum(step["active_s"] for step in steps) for _, steps in groupby(trace, itemgetter("action"))]
    row.update(enemy_physics=asdict(physics), kiting=probe.result(row, trace), movement=_movement(trace),
               xp_per_minute=_ratio(60 * row["xp_collected"], row["time_s"]),
               direction_runs={"count": len(durations), "longest_s": max(durations, default=0.)},
               immediate_damage=_damage_cases(loaded, seed, physics, trace, probe.cases(candidates)) if candidates else [])
    return row


def _batch(path, condition, seeds, modes, destination):
    start = perf_counter()
    loaded, hashes = load_frozen(path)
    with gzip.open(destination, "xt", encoding="utf-8", compresslevel=3) as stream:
        for mode in modes:
            for seed in seeds:
                _check_stop()
                row = _episode(loaded, seed, mode, CONDITIONS[condition])
                survival._append(stream, ({**row, "condition": condition},))
    if _inference_hashes(loaded) != hashes:
        raise ValueError(f"Pesos ou Adam foram alterados durante a avaliação de {path}")
    return {"episodes": len(seeds) * len(modes), "seconds": perf_counter() - start, "frozen": hashes}


def _summarize(rows):
    results = summarize_episodes(rows)
    results["kiting"] = {str(i): _wave(rows, i) for i in range(1, len(rows[0]["waves"]) + 1)}
    results["avoidable_damage"] = {}
    for wave in (1, 2):
        cases = [case for row in rows for case in row["immediate_damage"] if case["wave"] == wave]
        valid = [case for case in cases if case["valid"]]
        avoidable = [case for case in valid if case["safe_actions"]]
        damage = sum(case["population"] * case["hp_lost"] for case in avoidable)
        results["avoidable_damage"][str(wave)] = {
            "sample": len(cases), "valid": len(valid), "avoidable": len(avoidable),
            "safe_mass_when_avoidable": _stats(case["safe_mass"] for case in avoidable),
            "estimated_avoidable_hp_per_min": _ratio(60 * damage, results["waves"][str(wave)]["exposure_s"])
            if len(valid) == len(cases) else None,
        }
    return results


def plan(conditions, modes):
    return {"conditions": {name: asdict(CONDITIONS[name]) for name in conditions}, "modes": modes,
            "independent_seeds": survival.INDEPENDENT, "reserved_unused": survival.RESERVED,
            "episodes_per_policy": len(conditions) * len(modes) * len(survival.INDEPENDENT)}


def _cohorts(output, condition, names, modes):
    results = {}
    for name in names:
        rows = sorted((row for path in output.glob(f"{condition}.{name}.*.jsonl.gz") for row in _rows(path)),
                      key=itemgetter("seed"))
        results[name] = {mode: [row for row in rows if row["mode"] == mode] for mode in modes}
        if any(tuple(row["seed"] for row in series) != survival.INDEPENDENT for series in results[name].values()):
            raise ValueError(f"Seeds ausentes ou repetidas em {condition}/{name}")
    return results


def run(paths, conditions, modes, output, jobs, root, panel_dir, thermal):
    start = perf_counter()
    with writer_lock(root):
        thermal.poll()
        comparison = _comparison(paths)
        sources = {str(path / file): file_sha256(path / file)
                   for path in paths.values() for file in ("manifest.json", "model.zip")}
        output.mkdir(parents=True, exist_ok=False)
        emit_report(compare_panel(paths, panel_dir=panel_dir, poll=thermal.poll), output / "archived-panel.json")
        tasks = {}
        for condition in conditions:
            for name, path in paths.items():
                for i in range(0, len(survival.INDEPENDENT), 5):
                    key = f"{condition}.{name}.{i // 5}"
                    tasks[key] = (path, condition, survival.INDEPENDENT[i:i + 5], modes, output / f"{key}.jsonl.gz")
        batches = run_jobs(_batch, tasks, jobs, thermal.poll)
        original = _cohorts(output, "original", paths, modes) if "original" in conditions else None
        results, paired, against_original = {}, {}, {}
        for condition in conditions:
            cohorts = original if condition == "original" else _cohorts(output, condition, paths, modes)
            results[condition] = {name: {mode: _summarize(series) for mode, series in record.items()}
                                  for name, record in cohorts.items()}
            paired[condition] = {mode: _paired_episodes(cohorts["control"][mode], cohorts["randomized"][mode], HP_MARKS_S)
                                 for mode in modes}
            if original is not None and condition != "original":
                against_original[condition] = {
                    name: {mode: _paired_episodes(original[name][mode], cohorts[name][mode], HP_MARKS_S)
                           for mode in modes} for name in paths}
        if any(file_sha256(Path(path)) != digest for path, digest in sources.items()):
            raise ValueError("Um checkpoint foi alterado durante a avaliação")
        emit_report({**plan(conditions, modes), **comparison, "versions": runtime_versions(), "source_sha256": sources,
                     "checkpoints": {name: str(path) for name, path in paths.items()}, "batches": batches,
                     "results": results, "randomized_minus_control": paired, "condition_minus_original": against_original,
                     "thermal": thermal.summary(), "wall_seconds": perf_counter() - start}, output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, help="Checkpoint local do braço controle")
    parser.add_argument("--randomized", type=Path, help="Checkpoint local de F com o mesmo orçamento")
    parser.add_argument("--condition", choices=tuple(CONDITIONS), action="append")
    parser.add_argument("--mode", choices=survival.MODES, action="append")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--root", type=Path, default=RUNS, help="Raiz do bloqueio compartilhado da fila")
    parser.add_argument("--archived-panel", type=Path, default=PANEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    conditions = tuple(dict.fromkeys(args.condition or CONDITIONS))
    modes = tuple(dict.fromkeys(args.mode or survival.MODES))
    if args.plan:
        emit_report(plan(conditions, modes), args.output)
        return
    if args.control is None or args.randomized is None or args.output is None:
        parser.error("Informe --control, --randomized e --output")
    run({"control": args.control, "randomized": args.randomized}, conditions, modes,
        args.output, args.jobs, args.root, args.archived_panel, thermal_from_args(args))


if __name__ == "__main__":
    main()
