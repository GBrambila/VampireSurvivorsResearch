"""Compara os perfis de 487 s em um processo headless, sem PPO."""

from argparse import ArgumentParser
from dataclasses import replace
from math import inf
from pathlib import Path
from runpy import run_path

from vs_sim.research.performance import limit_numeric_threads

limit_numeric_threads()

from scripts.profile_rl_performance import calibrated_states, _timed_window
from vs_sim.config import load_config
from vs_sim.obstacles import ObstacleMap
from vs_sim.research.experiment import Experiment, emit_report
from vs_sim.research.monitoring import writer_lock
from vs_sim.research.observation import ObservationV2
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, HWiNFOLog, ThermalMonitor
from vs_sim.validation import DT, set_controlled_hp


PROFILES = {
    "base": "forest_rl_487s_whip_relocation_v1.json",
    "whip": "forest_rl_487s_whip_emission_v1.json",
    "obstacles": "forest_rl_487s_obstacles_v1.json",
    "both": "forest_rl_487s_fidelity_v2.json",
}


def fixed_populations(config, experiment, seed, thermal):
    """Mesmos estados iniciais e inimigos, com uma parede próxima no marco de 300 s."""
    for label, episode in calibrated_states(config, experiment.environment, seed):
        if label not in ("30", "120", "300"):
            continue
        sim = episode.sim
        set_controlled_hp(sim)
        sim.encounter.next_pulse = inf
        sim.encounter.events = ()
        for enemy in sim.enemies:
            enemy.hp = 1000
            enemy.removable_at = config.duration
        if label == "300" and sim.obstacles is not None:
            # Desloca o tile para pôr a face da célula [46, 8] a 0,42 u da origem.
            sim.obstacles = ObstacleMap(replace(sim.obstacles.spec, origin=(.42 - 46 * .32, -8.5 * .32)))
        episode._observer = ObservationV2(sim, episode.settings.observation, defensive_geometry=True)
        count = len(sim.enemies)
        elapsed = _timed_window(episode, experiment.encoder(), 120, poll=thermal.poll)
        assert len(sim.enemies) == count
        yield {"phase_s": int(label), "population": count, **elapsed}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed-only", action="store_true", help="Mede apenas as janelas de população fixa")
    parser.add_argument("--profiles", choices=tuple(PROFILES), nargs="+", default=tuple(PROFILES))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Escolha um caminho de saída novo")
    previous = run_path(str(Path(__file__).resolve().parents[1] / "whip-relocation-v1" / "benchmark.py"))
    seeds = previous["SEEDS"]
    profiles = {name: PROFILES[name] for name in args.profiles}
    cases = [(name, load_config(Path("config") / profile)) for name, profile in profiles.items()]
    experiment = Experiment.read(Path("config/rl_ppo_487s_defensive_xp010_v1.json"))
    source = HWiNFOLog(args.project / DEFAULT_HWINFO_CSV, ",", "CPU (Tctl/Tdie) [°C]", "%d.%m.%Y %H:%M:%S.%f")
    thermal = ThermalMonitor(None, source, required=True)
    rows = {name: [] for name in profiles}
    with writer_lock(args.project / "runs/rl-fresh-training"):
        thermal.poll()
        for index, seed in enumerate(seeds):
            index %= len(cases)
            for name, config in cases[index:] + cases[:index]:
                row = {"seed": seed}
                if not args.fixed_only:
                    row.update(previous["trajectory"](config, experiment, seed, thermal))
                row["fixed_populations"] = list(fixed_populations(config, experiment, seed, thermal))
                rows[name].append(row)
                rate = f" | {row['decisions_per_s']:.1f} decisões/s" if "decisions_per_s" in row else ""
                print(f"{name} | {seed}{rate} | {thermal.current_c:.1f} °C", flush=True)
    emit_report({"baseline": "8fd0fe6", "profiles": profiles, "seeds": seeds, "dt": DT,
                 "horizon_s": experiment.environment.horizon_s, "action_ticks": experiment.environment.action_ticks,
                 "threads": 1, "controlled_hp": True, "samples": rows, "thermal": thermal.summary()}, args.output)


if __name__ == "__main__":
    main()
