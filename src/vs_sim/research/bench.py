"""Carga de referência do caminho headless, com medições por etapa."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import platform
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from ..config import SimConfig, load_config
from ..validation import DT, set_controlled_hp
from .architecture import observation_encoder
from .encoder import Encoder
from .episode import Episode, EpisodeSettings
from .evaluate import circular_action
from .experiment import Experiment, emit_report
from .performance import peak_rss_bytes


def _density(count: int) -> str:
    return "0-31" if count < 32 else "32-63" if count < 64 else "64-127" if count < 128 else "128+"


def benchmark(config: SimConfig, settings: EpisodeSettings, seeds: tuple[int, ...], *,
              controlled: bool, mechanics_only: bool, log=None, buffer_steps: int = 512,
              encoder: Encoder | None = None) -> dict:
    episodes = [Episode(config, settings, seed=seed) for seed in seeds]
    if mechanics_only:
        encoder = None
    elif encoder is None:
        encoder = Encoder(settings.observation.common_limit)
    buffer = np.empty((buffer_steps, *encoder.shape), dtype=np.float32) if encoder is not None else None
    if controlled:
        for episode in episodes:
            set_controlled_hp(episode.sim)
    initial_hp = episodes[0].sim.player.hp
    density = {}
    waves = {number: set() for number in seeds}
    peaks = dict.fromkeys(seeds, 0)
    totals = dict.fromkeys(("simulation", "structured", "encoder", "storage_copy", "decision_log"), 0)
    decisions = 0
    started = perf_counter()
    active = episodes.copy()
    while active:
        for episode in active.copy():
            sim = episode.sim
            start_ns = perf_counter_ns()
            _, terminated, truncated, info = episode.step(circular_action(sim.t))
            physics_ns = perf_counter_ns()
            if encoder is not None:
                structured = episode.observe()
                structured_ns = perf_counter_ns()
                vector = encoder.encode(structured)
                encoded_ns = perf_counter_ns()
                np.copyto(buffer[decisions % buffer_steps], vector)
                stored_ns = perf_counter_ns()
            else:
                structured_ns = encoded_ns = stored_ns = physics_ns
            if log is not None:
                log.write(json.dumps({"seed": sim.seed, **info}, separators=(",", ":")) + "\n")
            logged_ns = perf_counter_ns()
            decisions += 1
            stages = (physics_ns - start_ns, structured_ns - physics_ns, encoded_ns - structured_ns,
                      stored_ns - encoded_ns, logged_ns - stored_ns if log is not None else 0)
            for key, elapsed in zip(totals, stages, strict=True):
                totals[key] += elapsed
            count = len(sim.enemies)
            wave = sim.wave_at()
            if wave is not None:
                waves[sim.seed].add(config.waves.index(wave) + 1)
            peaks[sim.seed] = max(peaks[sim.seed], count)
            bucket = density.setdefault(_density(count), [0, 0, 0, 0])
            for i, value in enumerate((1, *stages[:3])):
                bucket[i] += value
            if terminated or truncated:
                active.remove(episode)
    if log is not None:
        log.flush()
    wall = perf_counter() - started
    ticks = sum(episode.ticks for episode in episodes)
    simulated = sum(episode.sim.t for episode in episodes)
    return {
        "seeds": list(seeds), "settings": asdict(settings), "dt": DT, "controlled": controlled,
        "initial_hp": initial_hp,
        "mechanics_only": mechanics_only, "decision_log": log is not None, "wall_seconds": wall,
        "ticks": ticks, "decisions": decisions, "simulated_seconds": simulated,
        "ticks_per_second": ticks / wall, "decisions_per_second": decisions / wall,
        "simulated_per_wall_second": simulated / wall,
        "python": platform.python_version(), "processor": platform.processor(),
        "peak_rss_bytes": peak_rss_bytes(), "observation_buffer_bytes": buffer.nbytes if buffer is not None else 0,
        "stage_seconds": {key: ns * 1e-9 for key, ns in totals.items()},
        "density": {
            label: {"decisions": n, **{key: elapsed / (n * 1000)
                                     for key, elapsed in zip(("simulation_us", "structured_us", "encoder_us"),
                                                             (p, o, e), strict=True)}}
            for label, (n, p, o, e) in density.items()
        },
        "episodes": [{"seed": ep.sim.seed, "time_s": ep.sim.t, "termination": ep.termination,
                      "reached_waves": sorted(waves[ep.sim.seed]), "peak_enemies": peaks[ep.sim.seed],
                      "encounter": ep.sim.encounter.counts() if ep.sim.encounter else None}
                     for ep in episodes],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mede o ambiente headless e sua percepção")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--horizon", type=float)
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--instances", type=int, default=1)
    parser.add_argument("--controlled", action="store_true", help="Eleva HP somente nesta carga")
    parser.add_argument("--mechanics-only", action="store_true")
    parser.add_argument("--decision-log", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.instances < 1:
        parser.error("--instances deve ser positivo")
    experiment = Experiment.read(args.experiment)
    settings = experiment.environment if args.horizon is None else replace(experiment.environment, horizon_s=args.horizon)
    config = load_config(args.config)
    if args.decision_log:
        args.decision_log.parent.mkdir(parents=True, exist_ok=True)
    with args.decision_log.open("x", encoding="utf-8") if args.decision_log else nullcontext() as log:
        report = benchmark(config, settings, tuple(range(args.seed, args.seed + args.instances)),
                           controlled=args.controlled, mechanics_only=args.mechanics_only, log=log,
                           buffer_steps=experiment.ppo.rollout_steps,
                           encoder=observation_encoder(experiment.ppo.architecture, settings.observation.common_limit))
    emit_report(report, args.output)


if __name__ == "__main__":
    main()
