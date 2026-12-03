"""Execução isolada e estatística pareada dos diagnósticos finais do PPO V4."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import json
import multiprocessing
from pathlib import Path
import signal
from time import perf_counter

import numpy as np

from vs_sim.research.checkpoint import _file_digest, runtime_versions
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.performance import numeric_thread_limits
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, add_thermal_arguments, thermal_from_args

from .diagnose_ppo_behavior import PANEL, set_torch_runtime
from .diagnose_ppo_policy_comparison import EVALUATIONS, RUN


PILOT = Path("reports/ppo-policy-diagnostics/behavioral-pilot-20261203")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 191041


def parser_for(title, default_jobs=4):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--evaluations", type=Path, default=EVALUATIONS)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("../../.."))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4, 6), default=default_jobs)
    add_thermal_arguments(parser)
    return parser


@contextmanager
def guarded(args, parser):
    sources = (args.run, args.evaluations, args.pilot, args.panel)
    if args.no_thermal_monitor or any(args.output.resolve().is_relative_to(path.resolve()) for path in sources):
        parser.error("Use proteção térmica estrita e um destino separado dos artefatos de origem")
    args.require_thermal = True
    args.hwinfo_csv = args.hwinfo_csv or args.project / DEFAULT_HWINFO_CSV
    set_torch_runtime()
    thermal = thermal_from_args(args)
    with writer_lock(args.project / "runs/rl-fresh-training"), writer_lock(args.run):
        thermal.poll()
        yield thermal


def read_json(path):
    return json.loads(path.read_bytes())


def input_hashes(args, steps, extra):
    paths = [args.run / "checkpoints" / f"step-{step}" / name
             for step in steps for name in ("manifest.json", "model.zip")]
    paths.extend(args.evaluations / f"step-{step}.json" for step in steps)
    paths.extend(extra)
    return {str(path): _file_digest(path) for path in paths}


def require_partitions(models, seeds):
    for loaded in models.values():
        plan = loaded.experiment.seeds
        excluded = set(range(plan.train_start, plan.train_start + plan.train_count)) | set(plan.development + plan.evaluation)
        if excluded.intersection(seeds):
            raise ValueError("O diagnóstico conflita com as partições do checkpoint")


def run_workers(tasks, function, initializer, initargs, jobs, poll):
    if not tasks:
        return
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    with numeric_thread_limits(), ProcessPoolExecutor(max_workers=jobs, mp_context=ctx,
                                                     initializer=initializer, initargs=(*initargs, stop)) as pool:
        pending = {pool.submit(function, task) for task in tasks}
        try:
            while pending:
                poll()
                done, pending = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()
        finally:
            stop.set()
            for future in pending:
                future.cancel()


def start_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    set_torch_runtime()


def collect(args, thermal, plan, task_ids, run, summarize, *, reused=()):
    """Publica cada episódio concluído e retoma apenas com o mesmo plano e fontes."""
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    planned = output / "plan.json"
    path = output / "episodes.json"
    report_path = output / "results.json"
    identity = json.loads(json.dumps({"format_version": 1, "runtime": runtime_versions(), **plan}))
    if planned.is_file():
        if read_json(planned) != identity:
            raise ValueError("O diretório contém um plano de diagnóstico diferente")
    elif path.exists() or report_path.exists():
        raise ValueError("Os resultados existentes exigem o plano de origem")
    else:
        atomic_json(planned, identity)
    prior = read_json(path)["episodes"] if path.is_file() else list(reused)
    rows = {row["id"]: row for row in prior}
    ids = set(task_ids)
    if len(rows) != len(prior) or not rows.keys() <= ids or any(rows.get(row["id"]) != row for row in reused if prior):
        raise ValueError("Episódios duplicados ou incompatíveis com o plano de diagnóstico")
    started = perf_counter()
    report = {"status": "running", "planned": len(ids), "present_before": len(rows), "jobs": args.jobs}
    atomic_json(report_path, report)
    try:
        with run(ids - rows.keys()) as results:
            for row in results:
                identity_key = row["id"]
                if identity_key not in ids or identity_key in rows:
                    raise ValueError(f"Resultado inesperado ou duplicado: {identity_key}")
                rows[identity_key] = row
                atomic_json(path, {"episodes": sorted(rows.values(), key=lambda row: row["id"])})
                if len(rows) % 8 == 0:
                    print(f"{output.name} | {len(rows)}/{len(ids)} episódios", flush=True)
        if rows.keys() != ids:
            raise ValueError("A coleta não preencheu o plano")
        report.update(status="completed", summary=summarize(list(rows.values())))
    except (ThermalStop, KeyboardInterrupt) as exc:
        report.update(status="interrupted", reason=str(exc), error=type(exc).__name__)
        raise
    except Exception as exc:
        report.update(status="failed", reason=str(exc), error=type(exc).__name__)
        raise
    finally:
        source = plan["source_sha256"]
        unchanged = all(Path(path).is_file() and _file_digest(Path(path)) == digest for path, digest in source.items())
        report.update(completed=len(rows), wall_seconds=perf_counter() - started,
                      sources_unchanged=unchanged, thermal=thermal.summary())
        atomic_json(report_path, report)
    if not unchanged:
        raise ValueError("Um artefato de origem mudou durante a coleta")


def descriptive(values):
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return {"n": 0}
    q = np.quantile(array, (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95))
    return {"n": len(array), "minimum": float(array.min()), "mean": float(array.mean()), "median": float(q[3]),
            "maximum": float(array.max()), "percentiles": dict(zip(("p05", "p10", "p25", "p50", "p75", "p90", "p95"),
                                                                  q.tolist(), strict=True))}


def interval(values):
    return np.quantile(values, (0.025, 0.975)).tolist()
