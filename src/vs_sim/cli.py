from __future__ import annotations
import argparse
import json
import math
import random
from dataclasses import asdict
from .config import load_config
from .sim import Simulation
from .progression import choose_automatic_upgrades


def policy( name: str, t: float, rng: random.Random, ) -> tuple[float, float]:
    if name == "stationary":
        return (
            0.0,
            0.0,
        )
    if name == "circle":
        angle = (
            t * 0.55
        )
        return (
            math.cos(angle),
            math.sin(angle),
        )
    if name == "random":
        angle = (
            rng.random()
            * math.tau
        )
        return (
            math.cos(angle),
            math.sin(angle),
        )
    raise ValueError(
        name
    )

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Simulador headless "
            "do MVP 0..5 min"
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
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
    parser.add_argument(
        "--policy",
        choices=[
            "stationary",
            "circle",
            "random",
        ],
        default="circle",
    )
    parser.add_argument(
        "--config",
        default=None,
    )
    parser.add_argument(
        "--json",
        action="store_true",
    )
    args = parser.parse_args()
    if not math.isfinite(args.seconds):
        parser.error("--seconds deve ser finito")
    if not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("--dt deve ser finito e > 0")
    cfg = load_config(
        args.config
    )
    sim = Simulation(
        cfg,
        seed=args.seed,
    )
    rng = random.Random(
        args.seed
        ^ 0xA5A5A5A5
    )
    stop_at = min(
        max(
            0.0,
            args.seconds,
        ),
        cfg.duration,
    )
    while (
        not sim.done
        and sim.t < stop_at - 1e-12
    ):
        dt = min(
            args.dt,
            stop_at - sim.t,
        )
        sim.step(
            policy(
                args.policy,
                sim.t,
                rng,
            ),
            dt,
        )
        if sim.pending_upgrades:
            choose_automatic_upgrades(sim)
    result = asdict(
        sim.result()
    )
    result["requested_seconds"] = (
        args.seconds
    )
    result["seed"] = (
        args.seed
    )
    result["policy"] = (
        args.policy
    )
    if sim.progression is not None:
        result["progression"] = sim.progression.report(sim.player.level)
    if args.json:
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(
            "Resultado headless"
        )
        for (
            key,
            value,
        ) in result.items():
            print(
                f"  {key}: {value}"
            )

if __name__ == "__main__":
    main()
