"""Inferência congelada e retornos a gemas de C, D e E no painel independente."""

import argparse
import gzip
from itertools import groupby
from pathlib import Path
from random import Random
from time import perf_counter
from contextlib import contextmanager
from math import hypot
from unittest.mock import patch

from vs_sim.research.performance import limit_numeric_threads

if __name__ in ("__main__", "__mp_main__"):
    limit_numeric_threads()

import torch

from . import diagnose_survival as survival
from .benchmark_fidelity import PhysicalCensus, _bearing, _minute
from .benchmark_maneuvers import Frame, SAMPLE_S, detect_maneuvers
from .diagnose_fresh_gamma999 import check_sources, _json, _write
from .diagnose_fresh_kiting import KitingProbe
from .diagnose_geometry_panel import compare_panel
from .diagnose_ppo import file_sha256
from .diagnose_survival_v2 import _inference_hashes, _pack
from .gamma_survival import damage_case, load_frozen, _movement
from .representation_dataset import _check_stop, run_jobs
from .summarize_survival import _rows
from vs_sim.research.defense import HP_MARKS_S
from vs_sim.research.episode import Episode
from vs_sim.research.monitoring import read_status, writer_lock
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args


OUTPUT = Path("reports/rl-human-benchmark-and-arm-e")
RUNS = Path("runs/rl-fresh-training")
NAMES = {"A": "A-v2-xp10", "B": "B-v2g-xp10", "C": "C-v2g-xp050", "D": "D-v2g-xp10-gamma999",
         "E": "E-v2g-xp050-gamma999"}
GAMMA = Path("reports/rl-fresh-gamma999-diagnostics")
C_ARCHIVE = Path("reports/rl-fresh-arm-e/kiting-c")
MILESTONES = (99840, 249856, 499712, 999936, 1999872, 2999808)


def capture_frame(sim):
    player = sim.player
    x, y = player.x, -player.y
    w, h = sim.cfg.viewport.width / 2, sim.cfg.viewport.height / 2
    return Frame(sim.t, (x, y), player.hp, sim.progression.collected_xp, sim.kills, player.radius,
                 (x - w, y - h, x + w, y + h),
                 {e.id: (e.x, -e.y, e.experimental_id, e.radius) for e in sim.enemies},
                 {g.id: (g.x, -g.y, g.xp, g.attracted) for g in sim.progression.gems.entities.values()})


class SimTrajectory:
    def __init__(self):
        self.frames, self.takes = [], []
        self.next_sample = 0.
        self.previous = {}
        self.unattributed_xp = 0

    def before(self, ep, *_):
        sim = ep.sim
        if not self.frames:
            self.frames.append(capture_frame(sim))
            self.next_sample = SAMPLE_S
        self.previous = sim.progression.gems.entities.copy()
        self.sim = sim

    def after(self, ep, row, *_):
        sim = ep.sim
        if row["xp_collected"]:
            removed = self.previous.keys() - sim.progression.gems.entities.keys()
            collected = [self.previous[ident] for ident in sorted(removed)]
            self.unattributed_xp += row["xp_collected"] - sum(g.xp for g in collected)
            self.takes.extend({"id": g.id, "xp": g.xp, "time_s": sim.t, "position": (g.x, -g.y)}
                              for g in collected)
        if sim.t >= self.next_sample - survival.EPS or ep.termination:
            self.frames.append(capture_frame(sim))
            while self.next_sample <= sim.t + survival.EPS:
                self.next_sample += SAMPLE_S

    def result(self):
        deaths = {e.enemy_id: e.time for e in self.sim.combat_events if e.kind == "enemy_died"}
        losses = [(e.time, e.hp_before - e.hp_after) for e in self.sim.combat_events if e.kind == "contact_damage"]
        result = detect_maneuvers(self.frames, self.takes, deaths=deaths, hp_losses=losses)
        result.update(exposure_s=self.frames[-1].time, sampled_frames=len(self.frames),
                      unattributed_xp=self.unattributed_xp, collected_ids=len(self.takes))
        return result


def _counterfactuals(loaded, row, trace, candidates):
    """Um contato sorteado por onda/episódio, com as janelas históricas."""
    result = []
    rng = Random(f"gamma999/general/{row['seed']}/{row['mode']}")
    ep = Episode(loaded.config, loaded.experiment.environment, seed=row["seed"])
    for wave in (1, 2):
        pool = [case for case in candidates.values() if case["hit"]["wave"] == wave]
        if not pool:
            continue
        case = {**_pack(rng.choice(pool)), "long": True, "extended": False}
        for i in range(ep.decisions, case["hit"]["i"]):
            _check_stop()
            survival._transition(ep, trace[i]["action"])
        result.append({"wave": wave, "population": len(pool), "seed": row["seed"], "mode": row["mode"],
                       **damage_case(ep, trace, case, loaded)})
    return result


def _batch(label, path, seeds, archived, destination):
    started = perf_counter()
    loaded, frozen = load_frozen(path)
    with gzip.open(destination, "xt", encoding="utf-8", compresslevel=3) as stream:
        for mode in survival.MODES:
            for seed in seeds:
                _check_stop()
                saved = archived.get((mode, seed))
                trajectory = SimTrajectory()
                if saved and saved.get("trace"):
                    # Ações arquivadas de D-latest, com verificação do estado terminal.
                    ep = Episode(loaded.config, loaded.experiment.environment, seed=seed)
                    for step in saved["trace"]:
                        _check_stop()
                        trajectory.before(ep)
                        actual = survival._transition(ep, step["action"])
                        if any(actual[k] != step[k] for k in ("time_s", "xp_collected", "hp", "kills", "termination")):
                            raise ValueError(f"A trajetória arquivada divergiu em {label} {seed} {mode}")
                        trajectory.after(ep, actual)
                    row = {k: v for k, v in saved.items() if k not in ("trace", "cases")}
                    actual_hash = survival._state_hash(ep)
                else:
                    probe = KitingProbe(seed, mode) if label.startswith("E-") else None

                    def before(ep, observation, enemies):
                        trajectory.before(ep)
                        if probe is not None:
                            probe.before(ep, observation, enemies)

                    def after(ep, decision, *context):
                        trajectory.after(ep, decision)
                        if probe is not None:
                            probe.after(ep, decision, *context)

                    new_cf = label.startswith("E-") or label == "C-latest"
                    fresh, _, trace, cases = survival.collect_episode(loaded, seed, mode,
                        marks=HP_MARKS_S, before_decision=before, on_decision=after, poll=_check_stop,
                        capture_replays=new_cf, after_tick=probe.tick if probe else None)
                    actual_hash = fresh["_state_hash"]
                    row = dict(saved or fresh)
                    durations = [sum(step["active_s"] for step in steps)
                                 for _, steps in groupby(trace, lambda step: step["action"])]
                    row["direction_runs"] = {"count": len(durations), "longest_s": max(durations, default=0.)}
                    if probe is not None:
                        row.update(movement=_movement(trace), kiting=probe.result(row, trace))
                    if new_cf:
                        row["damage_cases"] = _counterfactuals(loaded, fresh, trace, cases)
                if saved and actual_hash != saved["_state_hash"]:
                    raise ValueError(f"O hash terminal difere do arquivo histórico em {label} {seed} {mode}")
                row["xp_per_minute"] = 60 * row["xp_collected"] / row["time_s"]
                row["return_maneuvers"] = trajectory.result()
                row["checkpoint_label"] = label
                row["verified_against_archive"] = saved is not None
                survival._append(stream, (row,))
    if _inference_hashes(loaded) != frozen:
        raise ValueError(f"Pesos ou Adam mudaram em {path}")
    return {"seconds": perf_counter() - started, "episodes": len(seeds) * len(survival.MODES), **frozen}


def _archive(label):
    if label.startswith("C-"):
        return sorted(C_ARCHIVE.glob(f"{label[2:]}.*.jsonl.gz"))
    return sorted((GAMMA / "episodes").glob(f"{label}.*.jsonl.gz"))


def sources():
    """Protocolo e hashes dos braços comparáveis, antes de uso dos modelos."""
    paths, hashes, manifests, monitors = {}, {}, {}, {}
    for arm, name in NAMES.items():
        run = RUNS / name
        status = read_status(run)
        if status["status"] != "completed" or status["latest"]["timesteps"] != MILESTONES[-1]:
            raise ValueError(f"Execução {arm} ainda não completou o orçamento")
        monitors[arm] = status
        for rank in ("best", "latest"):
            label = f"{arm}-{rank}"
            path = paths[label] = run / status[rank]["checkpoint"]
            manifest = manifests[label] = _json(path / "manifest.json")
            exp = manifest["experiment"]
            seeds = exp["seeds"]
            if (manifest["timesteps"] != status[rank]["timesteps"] or
                    tuple(seeds["development"]) != survival.DEVELOPMENT or
                    tuple(seeds["evaluation"]) != survival.RESERVED or
                    any(seeds["train_start"] <= s < seeds["train_start"] + seeds["train_count"]
                        for s in survival.INDEPENDENT)):
                raise ValueError(f"Marco ou seeds divergentes em {path}")
            for f in (path / "model.zip", path / "manifest.json", *_archive(label)):
                hashes[str(f)] = file_sha256(f)
            if hashes[str(path / "model.zip")] != manifest["model_sha256"]:
                raise ValueError(f"Modelo alterado em {path}")
        for f in (run / "monitor.json", run / "development.jsonl"):
            hashes[str(f)] = file_sha256(f)

    b = manifests["B-latest"]
    for label, m in manifests.items():
        arm = label[0]
        expected_ppo = {**b["experiment"]["ppo"], "gamma": .999 if arm in "DE" else .995,
                        "architecture": "deep_sets_contextual" if arm == "A" else "deep_sets_contextual_geometry"}
        if arm == "C":
            # O manifesto de C guarda o orçamento da sessão que partiu de 50.688.
            expected_ppo["transitions"] -= 50_688
        expected_env = {**b["experiment"]["environment"], "reward": {
            **b["experiment"]["environment"]["reward"], "raw_xp": .5 if arm in "CE" else 10.}}
        if (m["experiment"] != {**b["experiment"], "ppo": expected_ppo, "environment": expected_env}
                or any(m[k] != b[k] for k in ("scenario", "scenario_sha256", "actions"))
                or arm != "A" and m["encoder"] != b["encoder"]):
            raise ValueError(f"Condições físicas ou neurais divergentes em {label}")
    return paths, hashes, manifests, monitors


def run(output, jobs, thermal, panel_only=False):
    limit_numeric_threads()
    torch.set_num_threads(1)
    with writer_lock(RUNS):
        start = perf_counter()
        paths, hashes, manifests, monitors = sources()
        output.mkdir(parents=True, exist_ok=True)
        if panel_only:
            results = {}
            for step in MILESTONES:
                if step < 999_936:
                    continue
                fold = {}
                for arm in "BCDE":
                    fold[arm] = paths[f"{arm}-latest"].parent / f"step-{step:08d}"
                results[str(step)] = compare_panel(fold, poll=thermal.poll)
            _write(output / "geometry-panel.json", results)
        else:
            destination = output / "policy-episodes"
            destination.mkdir()
            tasks = {}
            for label in ("E-best", "E-latest", "D-latest", "C-latest"):
                archived = {(r["mode"], r["seed"]): r for file in _archive(label) for r in _rows(file)}
                for i in range(0, len(survival.INDEPENDENT), 5):
                    key = f"{label}.{i // 5}"
                    seeds = survival.INDEPENDENT[i:i + 5]
                    tasks[key] = (label, paths[label], seeds,
                                  {k: r for k, r in archived.items() if k[1] in seeds}, destination / f"{key}.jsonl.gz")
            batches = run_jobs(_batch, tasks, jobs, thermal.poll)
            _write(output / "policy-stage.json", {"seconds": perf_counter() - start, "batches": batches,
                "source_sha256": hashes, "thermal": thermal.summary(), "jobs": jobs,
                "scenario_sha256": manifests["E-latest"]["scenario_sha256"],
                "checkpoints": {label: {"path": str(path), "step": manifests[label]["timesteps"],
                                       "experiment": manifests[label]["experiment"]}
                                for label, path in paths.items()},
                "seeds": survival.INDEPENDENT, "reserved_unused": survival.RESERVED,
                "monitor_E": {k: monitors["E"][k] for k in ("status", "stop_reason", "best", "latest")}})
        check_sources(hashes)


def coverage_replay(output, thermal):
    """Uma partida natural de E que cobriu 315 s, verificada contra a bateria."""
    with writer_lock(RUNS):
        start = perf_counter()
        stages = _json(output / "policy-stage.json")
        path = Path(stages["checkpoints"]["E-latest"]["path"])
        archive = [row for p in (output / "policy-episodes").glob("E-latest.*.jsonl.gz") for row in _rows(p)]
        reference = min((r for r in archive if r["mode"] == "stochastic" and r["time_s"] >= 315. - 1e-7),
                        key=lambda row: row["seed"], default=None)
        if reference is None:
            raise ValueError("A bateria não contém partida natural que atingiu 315 s")
        loaded, frozen = load_frozen(path)
        samples, births, census = {}, {}, PhysicalCensus()
        next_sample = 0.

        @contextmanager
        def scope(ep):
            sim = ep.sim
            add = sim._add_enemy

            def spawn(*args, **kwargs):
                add(*args, **kwargs)
                e = sim.enemies[-1]
                p = (sim.player.x, -sim.player.y)
                point = (e.x, -e.y)
                births[e.id] = {"time_s": sim.t, "type": e.experimental_id, "special": e.special, "xy": point,
                                "relative_to_player_u": hypot(e.x-sim.player.x, e.y-sim.player.y),
                                "bearing": _bearing(p, point), "wave": int(_minute(sim.t))}

            with patch.object(sim, "_add_enemy", spawn):
                yield

        def after(ep, *_):
            nonlocal next_sample
            sim = ep.sim
            if sim.t < next_sample - survival.EPS and not ep.termination:
                return
            next_sample = sim.t + .2
            frame = capture_frame(sim)
            census.sample(frame, {e.id: (e.desired_velocity, e.hp, e.hp_max, e.contact_damage, (2*e.radius, 2*e.radius),
                                         (e.x, -e.y)) for e in sim.enemies})
            for mark in (30, 65, 125, 135, 185, 245, 300, 312):
                if sim.t >= mark and mark not in samples:
                    samples[mark] = {"time_s": sim.t, "player": frame.player, "camera": frame.camera,
                                     "enemies": frame.enemies, "gems": frame.gems}

        limit_numeric_threads()
        torch.set_num_threads(1)
        result, _, _, _ = survival.collect_episode(loaded, reference["seed"], reference["mode"], scope=scope,
                        on_decision=after, poll=thermal.poll, capture_replays=False, marks=HP_MARKS_S)
        if result["_state_hash"] != reference["_state_hash"] or _inference_hashes(loaded) != frozen:
            raise ValueError("Replay de cobertura divergiu da avaliação de E")
        _write(output / "simulated-full-coverage.json", {"source": str(path), "seed": reference["seed"],
               "mode": reference["mode"], "frozen": frozen, "seconds": perf_counter() - start,
               "episode": result, "census": census.report(), "births": births, "frames": samples,
               "conditioning": "Executa uma das partidas já avaliadas de E que chegou a 315 s com HP normal"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--panel-only", action="store_true")
    stage.add_argument("--coverage-replay", action="store_true")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    thermal = thermal_from_args(args)
    if args.coverage_replay:
        coverage_replay(args.output, thermal)
    else:
        run(args.output, args.jobs, thermal, args.panel_only)


if __name__ == "__main__":
    main()
