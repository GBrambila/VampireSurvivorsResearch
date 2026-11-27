"""Avaliação pareada em seeds reservadas, com referências de movimentação."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, replace
from math import floor, pi
from pathlib import Path
from random import Random
from statistics import mean, median, pstdev
from time import perf_counter

import numpy as np

from ..config import SimConfig, load_config
from ..rl import Action
from .env import ResearchEnv
from .episode import EpisodeSettings
from .experiment import Experiment, emit_report


BASELINES = ("idle", "random", "circle")


def circular_action(time_s: float) -> Action:
    # Quantização da política circular da CLI em oito rumos, sem mudar a velocidade.
    return Action(1 + floor(time_s * 0.55 / (pi / 4) + 0.5) % 8)


def baseline(name: str, seed: int) -> Callable[[float], int]:
    if name == "idle":
        return lambda _: Action.IDLE
    if name == "circle":
        return circular_action
    if name == "random":
        rng = Random(seed ^ 0xA5A5A5A5)
        return lambda _: rng.randrange(len(Action))
    raise ValueError(f"Política de referência desconhecida: {name}")


def _summary(rows: list[dict]) -> dict:
    report = {}
    for key in ("time_s", "xp_collected", "kills", "hp_lost", "hp_remaining", "level", "return"):
        values = [row[key] for row in rows]
        report[key] = {"mean": mean(values), "median": median(values), "stddev": pstdev(values),
                       "minimum": min(values), "maximum": max(values)}
    return {
        **report,
        "horizon_rate": mean(row["reached_horizon"] for row in rows),
        "wall_seconds": sum(row["wall_seconds"] for row in rows),
        "terminations": {reason: sum(row["termination"] == reason for row in rows)
                         for reason in ("death", "horizon", "scenario_end")},
    }


def evaluate(config: SimConfig, settings: EpisodeSettings, seeds: tuple[int, ...], *,
             references=BASELINES, agent: Callable[[np.ndarray], int] | None = None) -> dict:
    env = ResearchEnv(config, settings)
    policies = (*references, "ppo") if agent is not None else tuple(references)
    output = {}
    for name in policies:
        episodes = []
        for seed in seeds:
            started = perf_counter()
            observation, _ = env.reset(seed=seed)
            select = baseline(name, seed) if name != "ppo" else None
            action_counts = dict.fromkeys((action.name for action in Action), 0)
            while True:
                action = agent(observation) if select is None else select(env.episode.sim.t)
                action_counts[Action(action).name] += 1
                observation, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            episode = info["episode_metrics"]
            episode["actions"] = action_counts
            episode["wall_seconds"] = perf_counter() - started
            episodes.append(episode)
        output[name] = {"summary": _summary(episodes), "episodes": episodes}
    env.close()
    return {"settings": asdict(settings), "seeds": list(seeds), "policies": output}


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia referências e a política PPO em seeds reservadas")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Cenário explícito para avaliar as referências")
    source.add_argument("--checkpoint", type=Path, help="Diretório de checkpoint local do PPO")
    parser.add_argument("--experiment", type=Path, help="Configuração dos episódios e das seeds junto com --config")
    parser.add_argument("--split", choices=("development", "evaluation"), default="evaluation")
    parser.add_argument("--horizon", type=float, help="Horizonte alternativo comum a todas as políticas")
    parser.add_argument("--only-agent", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    agent = None
    if args.checkpoint is not None:
        if args.experiment is not None:
            parser.error("--checkpoint já contém a configuração do experimento")
        from .checkpoint import load_policy

        loaded = load_policy(args.checkpoint)
        config, experiment, agent = loaded.config, loaded.experiment, loaded.action
    else:
        if args.experiment is None or args.only_agent:
            parser.error("--config exige --experiment e avalia as referências")
        config, experiment = load_config(args.config), Experiment.read(args.experiment)
    settings = experiment.environment
    if args.horizon is not None:
        settings = replace(settings, horizon_s=args.horizon)
    seeds = getattr(experiment.seeds, args.split)
    result = evaluate(config, settings, seeds, references=() if args.only_agent else BASELINES, agent=agent)
    emit_report({"split": args.split, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                 "profile": str(args.config) if args.config else None, **result}, args.output)


if __name__ == "__main__":
    main()
