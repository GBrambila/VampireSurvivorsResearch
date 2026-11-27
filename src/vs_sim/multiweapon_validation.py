"""Comparação headless com o mesmo cenário e a mesma política de movimento."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from math import isclose
from pathlib import Path
from time import perf_counter, process_time

from .benchmark import action_at
from .config import load_config, multiweapon_config_path
from .progression import choose_automatic_upgrades
from .sim import Simulation
from .validation import DT, set_controlled_hp


MODES = ("slash_only", "natural", "controlled_levels")


def run_case(args, *, controlled: bool = True) -> dict:
    path, mode, seed = args
    config = load_config(path)
    if mode == "slash_only":
        spec = config.progression
        equipment = tuple(item for item in spec.equipment if item.category == "passive" or item.behavior == "HorizontalSlash")
        config = replace(config, progression=replace(spec, equipment=equipment, active_limit=1))
    sim = Simulation(config, seed)
    if controlled:
        set_controlled_hp(sim)
    progression = sim.progression
    if mode == "controlled_levels":
        for item in progression.catalog.values():
            if item.category == "active" and item.implemented:
                progression.set_equipment_for_test(sim, item.id, item.max_level)
    initial = {id: item.level for id, item in progression.inventory.items()}

    def sample():
        state = {
            "time": sim.t, "population": len(sim.enemies),
            "population_by_type": dict(Counter(enemy.kind for enemy in sim.enemies)),
            "spawned": sim.next_enemy_id - 1, "spatial_removals": sim.encounter.removed, "kills": sim.kills,
            "level": sim.player.level, "xp_collected": progression.collected_xp,
            "xp_remaining_in_world": progression.gems.available_xp, "xp_into_level": sim.player.xp,
            "weapons": progression.report(sim.player.level)["weapons"],
        }
        if sim.player_stats is not None:
            state["xp_growth_bonus"] = float(progression.growth_xp)
            state["equipment"] = {key: item.level for key, item in progression.inventory.items()}
        return state

    checkpoints = [sample()]
    started, cpu_started = perf_counter(), process_time()
    steps = 0
    while not sim.done:
        sim.step(action_at(sim.t), DT)
        if sim.pending_upgrades:
            choose_automatic_upgrades(sim)
        steps += 1
        if steps % 3600 == 0 or sim.done:
            checkpoints.append(sample())
    elapsed, cpu = perf_counter() - started, process_time() - cpu_started
    totals = progression.report(sim.player.level)
    if (controlled and (not sim.victory or sim.t != config.duration)
            or sum(w["kills"] for w in totals["weapons"].values()) != sim.kills):
        raise RuntimeError("Execução incompleta ou mortes sem atribuição")
    if (totals["xp_granted"] or totals["xp_generated"] != totals["xp_available"] + totals["xp_collected"]
            or not isclose(totals["xp_total"], totals["xp_collected"] + totals.get("xp_growth_bonus", 0))):
        raise RuntimeError("Balanço de XP divergente")
    return {
        "mode": mode, "seed": seed, "initial_equipment": initial, "steps": steps,
        "simulated_seconds": sim.t, "max_population": sim.encounter.peak_alive,
        "victory": sim.victory, "final_hp": sim.player.hp,
        "wall_seconds": elapsed, "cpu_seconds": cpu, "cpu_ms_per_step": cpu * 1000 / steps,
        "wall_realtime_factor": sim.t / elapsed, "cpu_realtime_factor": sim.t / cpu,
        "progression": totals, "minute_samples": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=multiweapon_config_path())
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers deve ser positivo")
    cases = [(args.config, mode, seed) for seed in args.seeds for mode in MODES]
    if args.workers == 1:
        runs = list(map(run_case, cases))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            runs = list(workers.map(run_case, cases))
    report = json.dumps({"dt": DT, "movement": "circle", "hp": "controlled", "workers": args.workers,
                         "runs": runs}, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(report + "\n")


if __name__ == "__main__":
    main()
