"""Bancada pareada de fidelidade, em um processo e sem treinamento."""

import argparse
from math import ceil, inf
from pathlib import Path
from statistics import mean
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

limit_numeric_threads()

from scripts.profile_rl_performance import calibrated_states, _timed_window
from vs_sim.config import load_config
from vs_sim.research.episode import Episode
from vs_sim.research.evaluate import circular_action
from vs_sim.research.experiment import Experiment, emit_report
from vs_sim.research.monitoring import writer_lock
from vs_sim.research.observation import ObservationV2
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, HWiNFOLog, ThermalMonitor
from vs_sim.validation import DT, set_controlled_hp


PROFILES = {
    "legacy": "forest_rl_487s_v1.json",
    "whip": "forest_rl_487s_whip_v1.json",
    "relocation": "forest_rl_487s_relocation_v1.json",
    "both": "forest_rl_487s_whip_relocation_v1.json",
}
SEEDS = (1101, 1102, 1103)


def trajectory(config, experiment, seed, thermal):
    episode = Episode(config, experiment.environment, seed=seed, defensive_geometry=True)
    set_controlled_hp(episode.sim)
    encoder = experiment.encoder()
    population_sum = 0
    started = perf_counter()
    while episode.termination is None:
        thermal.poll()
        time_s = episode.sim.t
        population_sum += len(episode.sim.enemies)
        # Trechos de deslocamento sustentado intercalados com combate em área.
        action = (1, 3, 5, 7)[int(time_s / 40) % 4] if time_s % 40 < 20 else circular_action(time_s)
        episode.step(action)
        encoder.encode(episode.observe())
    elapsed = perf_counter() - started
    sim = episode.sim
    return {
        "seed": seed, "wall_s": elapsed, "simulated_s": sim.t, "ticks": episode.ticks,
        "decisions": episode.decisions, "decisions_per_s": episode.decisions / elapsed,
        "ticks_per_s": episode.ticks / elapsed, "termination": episode.termination,
        "mean_enemies": population_sum / episode.decisions, "xp": sim.progression.collected_xp,
        "kills": sim.kills, "encounter": sim.encounter.counts(),
    }


def controlled(config, experiment, seed, thermal):
    windows = []
    for label, episode in calibrated_states(config, experiment.environment, seed):
        if label not in ("30", "120", "300"):
            continue
        sim = episode.sim
        set_controlled_hp(sim)
        sim.encounter.next_pulse = inf
        sim.encounter.events = ()
        for enemy in sim.enemies:
            enemy.hp = 1000.0
            enemy.removable_at = config.duration
        episode._observer = ObservationV2(sim, episode.settings.observation, defensive_geometry=True)
        count = len(sim.enemies)
        started = perf_counter()
        timings = _timed_window(episode, experiment.encoder(), 60, poll=thermal.poll)
        elapsed = perf_counter() - started
        assert len(sim.enemies) == count and timings["decisions"] == 60
        windows.append(dict(phase_s=int(label), enemies=count, wall_s=elapsed,
                            decisions_per_s=timings["decisions"] / elapsed, **timings))
    return windows


def removal(config, experiment, seed, thermal):
    episode = next(ep for label, ep in calibrated_states(config, experiment.environment, seed) if label == "240")
    sim = episode.sim
    sim._add_enemy("EliteEnemy01", 0, 0, special=True)
    sim._add_enemy("EliteEnemy02", 0, 0, special=True)
    entities = sim.enemies[:]
    left, right = entities[-2:]
    edge = config.encounter.removal.width / 2 + .01
    elapsed = 0
    repetitions = 4000
    for _ in range(repetitions):
        thermal.poll()
        sim.enemies[:] = entities
        left.x, left.y = -edge, 0
        right.x, right.y = edge, 0
        started = perf_counter()
        sim.encounter._remove_distant(sim)
        elapsed += perf_counter() - started
    return {"enemies": len(entities), "repetitions": repetitions,
            "relocations": sim.encounter.relocated, "microseconds_per_pass": elapsed * 1e6 / repetitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Escolha um caminho de saída novo")
    sensor = HWiNFOLog(args.project / DEFAULT_HWINFO_CSV, ",", "CPU (Tctl/Tdie) [°C]", "%d.%m.%Y %H:%M:%S.%f")
    thermal = ThermalMonitor(None, sensor, required=True)
    experiment = Experiment.read(Path("config/rl_ppo_487s_defensive_xp010_v1.json"))
    cases = [(name, load_config(Path("config") / profile)) for name, profile in PROFILES.items()]
    rows = {name: [] for name in PROFILES}
    with writer_lock(args.project / "runs/rl-fresh-training"):
        thermal.poll()
        for index, seed in enumerate(SEEDS):
            for name, config in cases[index:] + cases[:index]:
                row = trajectory(config, experiment, seed, thermal)
                row["controlled_windows"] = controlled(config, experiment, seed, thermal)
                row["removal_pass"] = removal(config, experiment, seed, thermal)
                rows[name].append(row)
                print(f"{name} | {seed} | {row['decisions_per_s']:.1f} decisões/s | "
                      f"{row['mean_enemies']:.1f} inimigos | {thermal.current_c:.1f} °C", flush=True)
    emit_report({"profiles": PROFILES, "seeds": SEEDS, "dt": DT, "action_ticks": experiment.environment.action_ticks,
                 "horizon_s": experiment.environment.horizon_s, "threads": 1, "controlled_hp": True,
                 "samples": rows, "thermal": thermal.summary()}, args.output)


if __name__ == "__main__":
    main()
