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
from .encoder import Encoder
from .episode import Episode, EpisodeSettings
from .experiment import Experiment, emit_report


FIXED_DIRECTIONS = {action.name.lower(): action for action in Action if action != Action.IDLE}
BASELINES = ("idle", "random", "circle", *FIXED_DIRECTIONS)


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
    if name in FIXED_DIRECTIONS:
        return lambda _: FIXED_DIRECTIONS[name]
    raise ValueError(f"Política de referência desconhecida: {name}")


def _summary(rows: list[dict]) -> dict:
    report = {}
    for key in ("time_s", "xp_collected", "kills", "hp_lost", "hp_remaining", "level", "return"):
        values = [row[key] for row in rows]
        report[key] = {"mean": mean(values), "median": median(values), "stddev": pstdev(values),
                       "minimum": min(values), "maximum": max(values)}
    counts = {action.name: sum(row["actions"][action.name] for row in rows) for action in Action}
    total = sum(counts.values())
    return {
        **report,
        "actions": counts,
        "action_frequencies": {name: count / total for name, count in counts.items()},
        "horizon_rate": mean(row["reached_horizon"] for row in rows),
        "wall_seconds": sum(row["wall_seconds"] for row in rows),
        "terminations": {reason: sum(row["termination"] == reason for row in rows)
                         for reason in ("death", "horizon", "scenario_end")},
    }


def evaluate(config: SimConfig, settings: EpisodeSettings, seeds: tuple[int, ...], *,
             references=BASELINES, agent: Callable[[np.ndarray], int] | None = None) -> dict:
    episode = Episode(config, settings)
    encoder = Encoder(settings.observation.common_limit) if agent is not None else None
    policies = (*references, "ppo") if agent is not None else tuple(references)
    output = {}
    for name in policies:
        episodes = []
        for seed in seeds:
            started = perf_counter()
            episode.reset(seed)
            select = baseline(name, seed) if name != "ppo" else None
            action_counts = dict.fromkeys((action.name for action in Action), 0)
            while episode.termination is None:
                action = agent(encoder.encode(episode.observe())) if select is None else select(episode.sim.t)
                action_counts[Action(action).name] += 1
                _, _, _, info = episode.step(action)
            row = info["episode_metrics"]
            row["actions"] = action_counts
            row["wall_seconds"] = perf_counter() - started
            episodes.append(row)
        output[name] = {"summary": _summary(episodes), "episodes": episodes}
    return {"settings": asdict(settings), "seeds": list(seeds), "policies": output}


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia referências e a política PPO em seeds reservadas")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Cenário explícito para avaliar as referências")
    source.add_argument("--checkpoint", type=Path, help="Diretório de checkpoint local do PPO")
    source.add_argument("--run", type=Path, help="Diretório de treino acompanhado com melhor checkpoint publicado")
    parser.add_argument("--experiment", type=Path, help="Configuração dos episódios e das seeds junto com --config")
    parser.add_argument("--evaluation-config", type=Path, help="Cenário explícito para reavaliar --checkpoint ou --run")
    parser.add_argument("--split", choices=("development", "evaluation"), default="evaluation")
    parser.add_argument("--horizon", type=float, help="Horizonte alternativo comum a todas as políticas")
    parser.add_argument("--only-agent", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.evaluation_config is not None and args.config is not None:
        parser.error("--evaluation-config exige --checkpoint ou --run")
    agent = None
    if args.run is not None:
        from .monitoring import published_checkpoint, read_status

        try:
            args.checkpoint = published_checkpoint(args.run, read_status(args.run), "best")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Melhor checkpoint indisponível: {exc}")
    if args.checkpoint is not None:
        if args.experiment is not None:
            parser.error("O checkpoint já contém a configuração do experimento")
        from .checkpoint import load_policy

        loaded = load_policy(args.checkpoint)
        config, experiment, agent = loaded.config, loaded.experiment, loaded.action
        if args.evaluation_config is not None:
            config = load_config(args.evaluation_config)
    else:
        if args.experiment is None or args.only_agent:
            parser.error("--config exige --experiment e avalia as referências")
        config, experiment = load_config(args.config), Experiment.read(args.experiment)
    settings = experiment.environment
    if args.horizon is not None:
        settings = replace(settings, horizon_s=args.horizon)
    seeds = getattr(experiment.seeds, args.split)
    result = evaluate(config, settings, seeds, references=() if args.only_agent else BASELINES, agent=agent)
    profile = args.evaluation_config or args.config
    emit_report({"split": args.split, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                 "profile": str(profile) if profile else None, **result}, args.output)


if __name__ == "__main__":
    main()
