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

from ..config import SimConfig, parse_config, read_config_data
from ..rl import Action
from .defense import HP_MARKS_S, TIME_EPS
from .encoder import Encoder
from .episode import HORIZON_MARGIN, Episode, EpisodeSettings, RewardWeights
from .experiment import Experiment, emit_report


FIXED_DIRECTIONS = {action.name.lower(): action for action in Action if action != Action.IDLE}
BASELINES = ("idle", "random", "circle", *FIXED_DIRECTIONS)
MILESTONES_S = (60, 120, 180, 240, 300, 315, 360, 420, 456.07, 487)
EARLY_DEATH_S = (60, 90, 120, 180)
PREVIOUS_REWARD = RewardWeights()
INDEPENDENT_SEEDS = tuple(range(2101, 2121))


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


def _stats(values: list[float]) -> dict:
    return {"mean": mean(values), "median": median(values), "stddev": pstdev(values),
            "minimum": min(values), "maximum": max(values)}


def _defense_summary(rows: list[dict]) -> dict:
    def available(values):
        observed = [value for value in values if value is not None]
        return {"n": len(observed), **(_stats(observed) if observed else {"mean": None, "median": None})}

    defense = [row["defense"] for row in rows]
    marks = {}
    for mark in defense[0]["hp_marks"]:
        samples = [row["hp_marks"][mark] for row in defense]
        marks[mark] = {
            "unconditional": available(sample["unconditional_hp"] for sample in samples),
            "survivors": available(sample["hp"] for sample in samples if sample["status"] == "observed_alive"),
        }
    waves = {}
    numeric_marks = {float(key): value for key, value in marks.items()}
    for wave_rows in zip(*(row["waves"] for row in defense), strict=True):
        exposure = sum(row["exposure_s"] for row in wave_rows)
        damage = sum(row["hp_lost"] for row in wave_rows)
        contacts = sum(row["contacts"] for row in wave_rows)
        waves[str(wave_rows[0]["wave"])] = {
            "reached": sum(row["exposure_s"] > TIME_EPS for row in wave_rows), "exposure_s": exposure,
            "hp_lost": damage, "hp_lost_per_minute": 60 * damage / exposure if exposure else None,
            "contacts": contacts, "contacts_per_minute": 60 * contacts / exposure if exposure else None,
        }
        wave = waves[str(wave_rows[0]["wave"])]
        if "physical_contacts" in wave_rows[0]:
            total = sum(row["physical_contacts"] for row in wave_rows)
            wave.update(physical_contacts=total, physical_contacts_per_minute=60 * total / exposure if exposure else None)
        if (end_mark := wave_rows[0].get("hp_end_mark_s")) in numeric_marks:
            wave["hp_at_end"] = {"time_s": end_mark, **numeric_marks[end_mark]}
    lower_tail = {}
    for key in ("time_s", "xp_collected"):
        p05, p10 = np.quantile([row[key] for row in rows], (0.05, 0.10))
        lower_tail[key] = {"p05": float(p05), "p10": float(p10)}
    damage = sum(row["hp_lost"] for row in rows)
    return {"hp_marks": marks, "waves": waves, "lower_tail": lower_tail,
            "xp_per_hp_lost": available(row["xp_per_hp_lost"] for row in defense),
            "xp_per_hp_lost_pooled": sum(row["xp_collected"] for row in rows) / damage if damage else None,
            **{key: _stats([row[key] for row in defense]) for key in ("contacts", "distance_u", "displacement_u")}}


def _summary(rows: list[dict]) -> dict:
    report = {key: _stats([row[key] for row in rows]) for key in (
        "time_s", "xp_collected", "xp_total", "xp_per_minute", "kills", "hp_lost", "hp_remaining", "level",
        "return", "return_previous", "return_survival", "return_survival_with_death", "action_changes",
    )}
    level_times: dict[str, list[float]] = {}
    for row in rows:
        for level, time_s in row["level_times_s"].items():
            level_times.setdefault(level, []).append(time_s)
    counts = {action.name: sum(row["actions"][action.name] for row in rows) for action in Action}
    total = sum(counts.values())
    change_opportunities = sum(max(row["decisions"] - 1, 0) for row in rows)
    if "defense" in rows[0]:
        report["defense"] = _defense_summary(rows)
    if "reward_components" in rows[0]:
        report["reward_components"] = {name: _stats([row["reward_components"][name] for row in rows])
                                       for name in rows[0]["reward_components"]}
    return {
        **report,
        "actions": counts,
        "action_frequencies": {name: count / total for name, count in counts.items()},
        "action_change_rate": sum(row["action_changes"] for row in rows) / change_opportunities
        if change_opportunities else 0.0,
        "level_times_s": {level: {"reached": len(times), **_stats(times)} for level, times in level_times.items()},
        "milestone_rates": {str(seconds): mean(row["time_s"] >= seconds - HORIZON_MARGIN for row in rows)
                            for seconds in MILESTONES_S},
        "horizon_rate": mean(row["reached_horizon"] for row in rows),
        "early_death_rates": {str(seconds): mean(row["termination"] == "death" and row["time_s"] < seconds - TIME_EPS
                                                for row in rows) for seconds in EARLY_DEATH_S},
        "wall_seconds": sum(row["wall_seconds"] for row in rows),
        "terminations": {reason: sum(row["termination"] == reason for row in rows)
                         for reason in ("death", "horizon", "scenario_end")},
    }


def add_episode_quantiles(result: dict) -> None:
    """Estende o relatório de avaliação com quantis e taxas por episódio."""
    for name in ("time_s", "return", "xp_collected", "xp_total", "hp_remaining"):
        values = np.quantile([row[name] for row in result["episodes"]], (.05, .10, .25, .75, .90, .95))
        result["summary"][name]["quantiles"] = dict(zip(("p05", "p10", "p25", "p75", "p90", "p95"),
                                                       values.tolist(), strict=True))
    for row in result["episodes"]:
        for wave in row.get("defense", {}).get("waves", ()):
            minutes = wave["exposure_s"] / 60
            wave["hp_lost_per_minute"] = wave["hp_lost"] / minutes if minutes else None
            wave["contacts_per_minute"] = wave["contacts"] / minutes if minutes else None
            if "physical_contacts" in wave:
                wave["physical_contacts_per_minute"] = wave["physical_contacts"] / minutes if minutes else None


def evaluate(config: SimConfig, settings: EpisodeSettings, seeds: tuple[int, ...], *,
             references=BASELINES, agent: Callable[[np.ndarray], int] | None = None,
             stochastic_agent: Callable[[int], Callable[[np.ndarray], int]] | None = None,
             encoder: Encoder | None = None, poll: Callable | None = None) -> dict:
    episode = Episode(config, settings, defensive_geometry=encoder is not None and encoder.defensive_geometry,
                      obstacle_clearance=encoder is not None and encoder.obstacle_clearance)
    learned = {}
    if agent is not None:
        learned["ppo"] = lambda _: agent
    if stochastic_agent is not None:
        learned["ppo_stochastic"] = stochastic_agent
    if learned:
        if encoder is None:
            encoder = Encoder(settings.observation.common_limit)
        elif encoder.groups["common"].rows != settings.observation.common_limit:
            raise ValueError("A cota do encoder diverge do cenário de avaliação")
    output = {}
    for name in (*references, *learned):
        policy = learned.get(name)
        episodes = []
        for seed in seeds:
            started = perf_counter()
            episode.reset(seed)
            select = baseline(name, seed) if policy is None else policy(seed)
            action_counts = dict.fromkeys((action.name for action in Action), 0)
            previous_action = None
            changes = 0
            while episode.termination is None:
                if poll is not None:
                    poll()
                action = select(episode.sim.t) if policy is None else select(encoder.encode(episode.observe()))
                if not settings.defense_metrics:
                    action_counts[Action(action).name] += 1
                    changes += previous_action is not None and action != previous_action
                    previous_action = action
                _, _, _, info = episode.step(action)
            row = info["episode_metrics"]
            if settings.defense_metrics:
                action_counts, changes = row["defense"]["actions"], row["defense"]["action_changes"]
            minutes = row["time_s"] / 60
            survival = PREVIOUS_REWARD.survival_per_second * row["time_s"]
            survival_with_death = survival - PREVIOUS_REWARD.death_penalty * (row["termination"] == "death")
            row.update(actions=action_counts, action_changes=changes,
                       xp_per_minute=row["xp_collected"] / minutes if minutes else 0.0,
                       return_previous=survival_with_death + PREVIOUS_REWARD.raw_xp * row["xp_collected"],
                       return_survival=survival, return_survival_with_death=survival_with_death,
                       wall_seconds=perf_counter() - started)
            episodes.append(row)
        output[name] = {"summary": _summary(episodes), "episodes": episodes}
    return {"settings": asdict(settings), "seeds": list(seeds), "policies": output}


def main() -> None:
    from .thermal import ThermalStop, add_thermal_arguments, thermal_from_args

    parser = argparse.ArgumentParser(description="Avalia referências e a política PPO em seeds reservadas")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Cenário explícito para avaliar as referências")
    source.add_argument("--checkpoint", type=Path, help="Diretório de checkpoint local do PPO")
    source.add_argument("--run", type=Path, help="Diretório de treino acompanhado com melhor checkpoint publicado")
    parser.add_argument("--experiment", type=Path, help="Configuração dos episódios e das seeds junto com --config")
    parser.add_argument("--evaluation-config", type=Path, help="Cenário explícito para reavaliar --checkpoint ou --run")
    parser.add_argument("--evaluation-experiment", type=Path,
                        help="Horizonte e recompensa alternativos para --checkpoint ou --run")
    parser.add_argument("--split", choices=("development", "independent", "evaluation"), default="evaluation")
    parser.add_argument("--which", choices=("best", "latest"), default="best", help="Publicação selecionada com --run")
    parser.add_argument("--horizon", type=float, help="Horizonte alternativo comum a todas as políticas")
    parser.add_argument("--inference", choices=("deterministic", "stochastic", "both"), default="deterministic",
                        help="Modo de inferência da política PPO")
    parser.add_argument("--only-agent", action="store_true")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1,
                        help="Processos para avaliar somente o agente")
    parser.add_argument("--output", type=Path)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.jobs > 1 and not args.only_agent:
        parser.error("--jobs exige --only-agent")
    if args.config is not None and (args.evaluation_config is not None or args.evaluation_experiment is not None
                                    or args.inference != "deterministic"):
        parser.error("As substituições de avaliação e a inferência PPO exigem --checkpoint ou --run")
    agent = None
    stochastic_agent = None
    identity = {}
    if args.run is not None:
        from .monitoring import published_checkpoint, read_status

        try:
            args.checkpoint = published_checkpoint(args.run, read_status(args.run), args.which)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Melhor checkpoint indisponível: {exc}")
    if args.checkpoint is not None:
        if args.experiment is not None:
            parser.error("O checkpoint já contém a configuração do experimento")
        from .checkpoint import load_policy

        loaded = load_policy(args.checkpoint)
        config, experiment = loaded.config, loaded.experiment
        if args.inference != "stochastic":
            agent = loaded.action
        if args.inference != "deterministic":
            stochastic_agent = loaded.stochastic_action
        scenario = None
        if args.evaluation_config is not None:
            scenario = read_config_data(args.evaluation_config)
            config = parse_config(scenario)
        if args.jobs > 1:
            from .checkpoint import _file_digest, _scenario_digest

            manifest = loaded.checkpoint.manifest
            identity = {"checkpoint_model_sha256": manifest["model_sha256"],
                        "checkpoint_manifest_sha256": _file_digest(args.checkpoint / "manifest.json"),
                        "scenario_sha256": _scenario_digest(manifest["scenario"] if scenario is None else scenario)}
    else:
        if args.experiment is None or args.only_agent:
            parser.error("--config exige --experiment e avalia as referências")
        scenario = read_config_data(args.config)
        config, experiment = parse_config(scenario), Experiment.read(args.experiment)
    settings = experiment.environment
    if args.evaluation_experiment is not None:
        override = Experiment.read(args.evaluation_experiment).environment
        settings = replace(settings, horizon_s=override.horizon_s, reward=override.reward)
        if override.defense_hp_marks_s != HP_MARKS_S:
            settings = replace(settings, defense_metrics=override.defense_metrics,
                               defense_hp_marks_s=override.defense_hp_marks_s)
    if args.horizon is not None:
        settings = replace(settings, horizon_s=args.horizon)
    if args.split == "independent":
        plan = experiment.seeds
        train_seeds = range(plan.train_start, plan.train_start + plan.train_count)
        if any(seed in train_seeds or seed in (*plan.development, *plan.evaluation) for seed in INDEPENDENT_SEEDS):
            parser.error("O painel independente conflita com as partições do experimento")
        seeds = INDEPENDENT_SEEDS
    else:
        seeds = getattr(experiment.seeds, args.split)
    thermal = (thermal_from_args(args)
               if args.require_thermal or args.hwinfo_csv is not None or args.thermal_sample is not None else None)
    try:
        polling = {}
        if thermal is not None:
            thermal.poll()
            polling["poll"] = thermal.poll
        encoder = experiment.encoder()
        if args.jobs > 1:
            from .development import INFERENCE_KEYS, evaluate_policy_panel

            modes = tuple(INFERENCE_KEYS) if args.inference == "both" else (args.inference,)
            result = evaluate_policy_panel(loaded.model.policy, config, settings, seeds, encoder, args.jobs,
                                           polling.get("poll", lambda: None), modes=modes)
        else:
            result = evaluate(config, settings, seeds, references=() if args.only_agent else BASELINES, agent=agent,
                              stochastic_agent=stochastic_agent, encoder=encoder, **polling)
    except ThermalStop as exc:
        parser.exit(2, f"Avaliação interrompida ({exc}).\n")
    profile = args.evaluation_config or args.config
    if args.jobs > 1 or settings.defense_hp_marks_s != HP_MARKS_S:
        for policy in result["policies"].values():
            add_episode_quantiles(policy)
    emit_report({"split": args.split, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                 **identity, "jobs": args.jobs,
                 "profile": str(profile) if profile else None,
                 "evaluation_experiment": str(args.evaluation_experiment) if args.evaluation_experiment else None,
                 "inference": args.inference if args.checkpoint else None,
                 "stochastic_seed_source": "episode_seed" if stochastic_agent is not None else None,
                 **result}, args.output)


if __name__ == "__main__":
    main()
