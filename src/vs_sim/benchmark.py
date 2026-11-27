from __future__ import annotations
import argparse
import math
import time
from .config import load_config
from .config import SimConfig
from .sim import Simulation
from .progression import choose_automatic_upgrades


def action_at( t: float, ) -> tuple[float, float]:
    angle = (
        t * 0.55
    )
    return (
        math.cos(angle),
        math.sin(angle),
    )

def run_episode(
    seconds: float, dt: float, seed: int, *, config: SimConfig | None = None
) -> tuple[float, int]:
    if not math.isfinite(seconds):
        raise ValueError("seconds deve ser finito")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt deve ser finito e > 0")
    sim = Simulation(
        config if config is not None else load_config(),
        seed=seed,
    )
    target = min(
        seconds,
        sim.cfg.duration,
    )
    steps = 0
    while (
        not sim.done
        and sim.t < target - 1e-12
    ):
        sim.step(
            action_at(
                sim.t
            ),
            min(
                dt,
                target
                - sim.t,
            ),
        )
        if sim.pending_upgrades:
            choose_automatic_upgrades(sim)
        steps += 1
    return (
        sim.t,
        steps,
    )

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark headless"
        )
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=300.0,
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=1 / 60,
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes deve ser > 0")
    if not math.isfinite(args.seconds):
        parser.error("--seconds deve ser finito")
    if not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("--dt deve ser finito e > 0")
    config = load_config(args.config) if args.config else None
    wall_start = (
        time.perf_counter()
    )
    simulated_seconds = 0.0
    total_steps = 0
    for index in range(
        args.episodes
    ):
        seconds_run, steps = (
            run_episode(
                args.seconds,
                args.dt,
                seed=index + 1,
            config=config,
            )
        )
        simulated_seconds += (
            seconds_run
        )
        total_steps += (
            steps
        )
    wall_elapsed = (
        time.perf_counter()
        - wall_start
    )
    if wall_elapsed:
        realtime_factor = (
            simulated_seconds
            / wall_elapsed
        )
    else:
        realtime_factor = float(
            "inf"
        )
    print(
        f"episodios: "
        f"{args.episodes}"
    )
    print(
        f"passos: "
        f"{total_steps}"
    )
    print(
        f"segundos simulados: "
        f"{simulated_seconds:.3f}"
    )
    print(
        f"tempo de parede: "
        f"{wall_elapsed:.3f}s"
    )
    print(
        f"velocidade: "
        f"{realtime_factor:.1f}x "
        f"tempo real"
    )

if __name__ == "__main__":
    main()
