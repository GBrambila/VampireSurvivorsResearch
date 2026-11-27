"""Telemetria determinística e carga headless de validação."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import fsum, hypot
from pathlib import Path
from time import perf_counter

from .benchmark import action_at
from .config import SimConfig, calibrated_config_path, default_config_path, load_config
from .player_stats import StatModifier
from .sim import Simulation
from .progression import choose_automatic_upgrades
from .spatial import experimental_to_world


STEPS_PER_SECOND = 60
DT = 1 / STEPS_PER_SECOND
CONTROLLED_HP = 1_000_000
EXPANDED_CONTROLLED_HP = 1_000_000_000
SEPARATION_POPULATIONS = (15, 50, 100, 200, 300)


def _sample(sim, step):
    sample = {
        "step": step,
        "result": asdict(sim.result()),
        "spawns": sim.next_enemy_id - 1,
        "alive_by_type": dict(Counter(enemy.kind for enemy in sim.enemies)),
    }
    if sim.encounter is not None:
        sample["encounter"] = sim.encounter.counts()
        wave = sim.wave_at()
        sample["wave"] = sim.cfg.waves.index(wave) + 1 if wave is not None else None
    return sample


def _run(config: SimConfig, seed: int, *, controlled: bool, samples=None, sample_interval=STEPS_PER_SECOND):
    sim = Simulation(config, seed=seed)
    if controlled:
        set_controlled_hp(sim)
    steps = 0
    if samples is not None:
        samples.append(_sample(sim, steps))
    while not sim.done:
        result = sim.step(action_at(sim.t), DT)
        if sim.pending_upgrades:
            choose_automatic_upgrades(sim)
            result = sim.result()
        steps += 1
        if samples is not None and (steps % sample_interval == 0 or result.done):
            samples.append(_sample(sim, steps))
    return sim, steps


def _controlled_hp(config: SimConfig) -> int:
    return EXPANDED_CONTROLLED_HP if config.encounter is not None else CONTROLLED_HP


def set_controlled_hp(sim: Simulation) -> None:
    if sim.player_stats is not None:
        sim.progression.set_temporary_modifiers(sim, "validation_hp", (StatModifier("MaxHealth", "set", _controlled_hp(sim.cfg)),))
    sim.player.hp = sim.player.max_hp = _controlled_hp(sim.cfg)


def collect_telemetry(config: SimConfig, seed: int, *, controlled: bool = False) -> dict:
    samples = []
    sim, _ = _run(config, seed, controlled=controlled, samples=samples)
    report = {
        "seed": seed,
        "dt": DT,
        "policy": "circle",
        "workload": "controlled" if controlled else "standard",
        "duration": config.duration,
        "initial_hp": samples[0]["result"]["player_hp"],
        "samples": samples,
        "final_snapshot": sim.snapshot(),
    }
    if config.horizontal_slash is not None or config.contact_timing == "inclusive":
        report["combat_events"] = [asdict(event) for event in sim.combat_events]
    return report


def benchmark_controlled(config: SimConfig, seed: int, episodes: int) -> dict:
    steps = 0
    simulated = 0.0
    details = []
    started = perf_counter()
    for episode in range(episodes):
        samples = [] if config.encounter is not None else None
        sim, episode_steps = _run(
            config, seed + episode, controlled=True, samples=samples, sample_interval=60 * STEPS_PER_SECOND,
        )
        if not sim.victory or sim.t != config.duration:
            raise RuntimeError("A carga controlada terminou antes da duração configurada")
        steps += episode_steps
        simulated += sim.t
        if sim.encounter is not None:
            details.append({
                "seed": seed + episode,
                "population_max": sim.encounter.peak_alive,
                "samples_by_minute": samples,
                "events_executed": [asdict(event) for event in sim.encounter.executed],
            })
            if sim.progression is not None:
                details[-1]["progression"] = sim.progression.report(sim.player.level)
    elapsed = perf_counter() - started
    report = {
        "workload": "controlled",
        "initial_hp": _controlled_hp(config),
        "policy": "circle",
        "seed": seed,
        "episodes": episodes,
        "dt": DT,
        "steps": steps,
        "simulated_seconds": simulated,
        "wall_seconds": elapsed,
        "realtime_factor": simulated / elapsed,
    }
    if details:
        report["ms_per_step"] = elapsed * 1000 / steps
        report["population_max"] = max(episode["population_max"] for episode in details)
        report["episode_details"] = details
    return report


def replay_movement(config: SimConfig, path: str | Path) -> dict:
    isolated = replace(
        config, waves=(), encounter=None, initial_enemy_count=0, weapon_damage=0, weapon_cycle_when_empty=False,
    )
    sim = Simulation(isolated)
    origin_x, origin_y = sim.player.x, sim.player.y
    errors = []
    with Path(path).open(encoding="utf-8", newline="") as trace:
        for row in csv.DictReader(trace):
            dt = float(row["dt_s"])
            if sim.done or dt > config.duration - sim.t:
                raise ValueError("A trajetória excede a duração do perfil")
            action = experimental_to_world(float(row["move_x"]), float(row["move_y"]))
            sim.step(action, dt)

            # A referência é lida apenas para avaliar a posição produzida pelo núcleo.
            expected_x, expected_y = experimental_to_world(
                float(row["expected_x_world"]), float(row["expected_y_world"]),
            )
            errors.append(hypot(sim.player.x - origin_x - expected_x, sim.player.y - origin_y - expected_y))
    if not errors:
        raise ValueError("A trajetória está vazia")
    return {
        "updates": len(errors),
        "simulated_seconds": sim.t,
        "mean_error_world": fsum(errors) / len(errors),
        "max_error_world": max(errors),
        "final_error_world": errors[-1],
    }


def benchmark_separation(config: SimConfig, seed: int, *, population: int, steps: int) -> dict:
    if config.separation is None or not config.waves:
        raise ValueError("A carga requer separação e uma onda inicial")
    if not 0 < population <= config.waves[0].max_alive or steps < 1:
        raise ValueError("A população deve caber no teto da onda e o número de passos deve ser positivo")
    # Um tick extra evita o recorte de dt no fim da medição.
    duration = (steps + 1) * DT
    wave = replace(config.waves[0], end=duration, spawn_rate=0, min_alive=0)
    workload = replace(
        config, duration=duration, waves=(wave,), initial_enemy_count=population,
        player_max_hp=CONTROLLED_HP, weapon_damage=0,
    )
    sim = Simulation(workload, seed=seed)
    started = perf_counter()
    result = sim.advance_ticks((0.0, 0.0), steps)
    elapsed = perf_counter() - started
    if result.done or result.enemies != population or sim.next_enemy_id != population + 1:
        raise RuntimeError("A carga de separação não manteve a população ativa")
    return {
        "population": population,
        "seed": seed,
        "policy": "stationary",
        "dt": DT,
        "steps": steps,
        "simulated_seconds": result.time,
        "wall_seconds": elapsed,
        "ms_per_step": elapsed * 1000 / steps,
        "realtime_factor": result.time / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validação headless dos cenários")
    commands = parser.add_subparsers(dest="command", required=True)
    trace = commands.add_parser("telemetry", help="Amostras a 1 Hz e snapshot final")
    trace.add_argument("--seed", type=int, default=1)
    trace.add_argument("--controlled", action="store_true")
    trace.add_argument("--config", type=Path)
    bench = commands.add_parser("benchmark", help="Carga que percorre toda a duração")
    bench.add_argument("--seed", type=int, default=1)
    bench.add_argument("--episodes", type=int, default=3)
    bench.add_argument("--config", type=Path)
    move = commands.add_parser("movement", help="Reproduz uma trajetória experimental do perfil calibrado")
    move.add_argument("csv", type=Path)
    separation = commands.add_parser("separation", help="Mede a física com populações fixas no perfil calibrado")
    separation.add_argument("--seed", type=int, default=1)
    separation.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()

    if args.command in ("movement", "separation"):
        path = calibrated_config_path()
    else:
        path = args.config or default_config_path()
    config = load_config(path)
    if args.command == "telemetry":
        report = collect_telemetry(config, args.seed, controlled=args.controlled)
    elif args.command == "benchmark":
        if args.episodes < 1:
            parser.error("--episodes deve ser positivo")
        report = benchmark_controlled(config, args.seed, args.episodes)
    elif args.command == "movement":
        report = replay_movement(config, args.csv)
    else:
        if args.steps < 1:
            parser.error("--steps deve ser positivo")
        report = {
            "workload": "separation",
            "runs": [
                benchmark_separation(config, args.seed, population=population, steps=args.steps)
                for population in SEPARATION_POPULATIONS
            ],
        }
    report["config_sha256"] = sha256(path.read_bytes()).hexdigest()
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
