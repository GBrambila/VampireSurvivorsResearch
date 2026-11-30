"""Perfil de custo por fase, com carga curta ou estados de um replay controlado."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
import cProfile
from dataclasses import asdict
from hashlib import sha256
import json
from importlib.util import module_from_spec, spec_from_file_location
from math import cos, dist, sin, tau
from pathlib import Path
from pstats import Stats
from random import Random
from statistics import median
import sys
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads, peak_rss_bytes

if __name__ == "__main__":
    limit_numeric_threads()

from vs_sim.config import parse_config, read_config_data
from vs_sim.gems import GemDrop
from vs_sim.research.architecture import observation_encoder
from vs_sim.research.encoder import DEFENSIVE_ENCODER_VERSION, Encoder
from vs_sim.research.episode import Episode
from vs_sim.research.evaluate import circular_action
from vs_sim.research.experiment import Experiment, emit_report
from vs_sim.research.monitoring import METRICS_FILE, read_status
from vs_sim.validation import DT, set_controlled_hp


MARKS = (30, 60, 120, 180, 240, 300)


def development_costs(run: Path, through_step: int | None = None) -> dict:
    """Lê apenas o prefixo publicado, inclusive quando F estiver gravando."""
    status = read_status(run)
    latest = status["latest"]
    if latest is None or (through_step is not None and through_step > latest["timesteps"]):
        raise ValueError("O monitor de F ainda não publicou o passo pedido")
    rows = []
    digest = sha256()
    with (run / METRICS_FILE).open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            rows.append(row)
            digest.update(line)
            if (row["checkpoint"] == latest["checkpoint"] if through_step is None
                    else row["timesteps"] == through_step):
                break
        else:
            raise ValueError("A publicação do passo não consta no histórico")
    if not rows or not (rows[-1]["checkpoint"] == latest["checkpoint"] if through_step is None
                        else rows[-1]["timesteps"] == through_step):
        raise ValueError("A publicação do passo não consta no histórico completo")
    training = rows[-1]["training_seconds"]
    evaluation = sum(row["evaluation_seconds"] for row in rows)
    intervals = []
    for prior, row in zip(rows, rows[1:]):
        seconds = row["training_seconds"] - prior["training_seconds"]
        if seconds > 0:
            transitions = row["timesteps"] - prior["timesteps"]
            intervals.append({"end_step": row["timesteps"], "seconds": seconds, "transitions": transitions,
                              "active_transitions_per_second": transitions / seconds,
                              "evaluation_seconds": row["evaluation_seconds"]})
    return {
        "run": str(run), "status_at_read": status["status"], "through_step": rows[-1]["timesteps"],
        "through_checkpoint": rows[-1]["checkpoint"], "journal_prefix_sha256": digest.hexdigest(),
        "evaluations": len(rows), "training_seconds": training, "evaluation_seconds": evaluation,
        "evaluation_fraction_of_measured_seconds": evaluation / (training + evaluation),
        "active_transitions_per_second_cumulative": rows[-1]["transitions_per_second"],
        "transitions_per_second_including_measured_evaluation": rows[-1]["timesteps"] / (training + evaluation),
        "median_evaluation_seconds": median(row["evaluation_seconds"] for row in rows),
        "intervals": intervals,
    }


def calibrated_states(config, settings, seed: int, stress_populations=()) -> Iterator[tuple[str, Episode]]:
    """Cargas construídas com espécies, corpos, ondas e drops do cenário."""
    cases = [(str(t), t, n, g, spacing, strike) for t, n, g, spacing, strike in zip(
        MARKS, (16, 48, 80, 120, 156, 200), (8, 20, 40, 70, 110, 160),
        (0.35, 0.28, 0.22, 0.24, 0.24, 0.30), (True, False, True, False, True, True), strict=True,
    )]
    cases.extend((
        ("120-sparse", 120, 80, 40, 0.42, True),
        ("120-low-gems", 120, 80, 4, 0.22, True),
        ("120-high-gems", 120, 80, 160, 0.22, True),
        ("120-idle-whip", 120, 80, 40, 0.22, False),
    ))
    cases.extend((f"120-stress-{count}", 120, count, 40, 0.22 * 80 / count, True)
                 for count in stress_populations)
    for label, time_s, count, gems, spacing, strike in cases:
        episode = Episode(config, settings, seed=seed)
        sim = episode.sim
        sim.enemies.clear()
        sim.t = time_s
        weapon, = sim.progression.active_weapons()
        weapon.next_fire_at = time_s if strike else time_s + 1.0
        if strike:
            weapon.advance(sim, time_s)
        wave = sim.wave_at()
        encounter = sim.encounter
        encounter.starting_pending = False
        encounter.executed[:] = [event for event in encounter.events if event.time < time_s]
        encounter.boundary(wave, sim.cfg.duration)
        encounter.advance(sim, wave)  # Inclui os eventos especiais do marco, como o cerco.
        rng = Random(seed)
        kinds = tuple(name for name, weight in wave.mix.items() if weight > 0)
        for index in range(count):
            # Anéis locais deslocados. Os raios são sorteados pelo mesmo caminho de spawn.
            radius = (1 + (index // 16)) * spacing
            angle = (index % 16 + rng.uniform(-0.15, 0.15)) * tau / 16
            sim._add_enemy(kinds[index % len(kinds)], radius * cos(angle), radius * sin(angle))
        for _ in range(gems):
            sim.progression.gems.drop(rng.uniform(-7, 7), rng.uniform(-4, 4), GemDrop(1, "BlueGem"))
        yield label, episode


def trajectory_states(config, settings, seed: int, poll, policy=None) -> Iterator[tuple[str, Episode]]:
    defensive = policy is not None and policy.checkpoint.encoder.defensive_geometry
    episode = Episode(config, settings, seed=seed, defensive_geometry=defensive)
    set_controlled_hp(episode.sim)
    for mark in MARKS:
        while episode.sim.t + 1e-9 < mark and episode.termination is None:
            poll()
            action = circular_action(episode.sim.t) if policy is None else policy.action_from_observation(episode.observe())
            episode.step(action)
        if episode.termination is not None:
            raise RuntimeError(f"O replay controlado encerrou antes de {mark} s")
        yield str(mark), episode


def _state_counts(episode: Episode) -> dict:
    sim = episode.sim
    px, py = sim.player.x, sim.player.y
    return {
        "time_s": sim.t, "enemies": len(sim.enemies),
        "enemies_within_1u": sum(dist((enemy.x, enemy.y), (px, py)) <= 1.0 for enemy in sim.enemies),
        "gems": len(sim.progression.gems.entities), "gems_attracted": len(sim.progression.gems._attracted),
        "active_attacks": sum(len(weapon.attacks) for weapon in sim.progression.active_weapons()),
        # O perfil V2-G só equipa o Whip, que tem retângulos de ataque.
        "projectiles": 0, "player_hp": sim.player.hp, "level": sim.player.level,
    }


def _fingerprint(episode: Episode, observation: dict, vector, transition, digest) -> None:
    sim = episode.sim
    state = (sim.snapshot(), sim.rng.getstate(), sim.next_enemy_id, sim.player.velocity,
             [(enemy.radius, enemy.desired_velocity, enemy.applied_velocity) for enemy in sim.enemies],
             observation, episode.metrics(), sim.combat_events[-16:], transition)
    digest.update(json.dumps(state, default=asdict, sort_keys=True, allow_nan=False).encode("utf-8"))
    digest.update(vector.tobytes())


def _timed_window(episode, encoder, decisions: int, *, digest=None, poll=None) -> dict:
    physics = observation = encoding = 0.0
    start_ticks, time_s, first_decision = episode.ticks, episode.sim.t, episode.decisions
    for _ in range(decisions):
        if episode.termination:
            break
        if poll is not None:
            poll()
        start = perf_counter()
        transition = episode.step(circular_action(episode.sim.t))
        after_step = perf_counter()
        observed = episode.observe()
        after_observation = perf_counter()
        vector = encoder.encode(observed)
        after_encode = perf_counter()
        physics += after_step - start
        observation += after_observation - after_step
        encoding += after_encode - after_observation
        if digest is not None:
            _fingerprint(episode, observed, vector, transition, digest)
    return {"decisions": episode.decisions - first_decision, "ticks": episode.ticks - start_ticks,
            "simulated_seconds": episode.sim.t - time_s, "physics_seconds": physics,
            "observation_seconds": observation, "encoder_seconds": encoding}


_PROFILE_GROUPS = {
    "integration": {"step", "_advance", "advance_ticks", "_normalize_action"},
    "chase": {"_move_enemy"},
    "collisions": {"_process_physical_contact", "resolve_player_contact", "_update_physical_contacts",
                   "_update_enemies", "_segment_touches_circle"},
    "spatial_separation": {"separate_enemies", "_separate_pair", "_separate_candidates", "body_offset", "body_center"},
    "attacks": {"_hit", "_expire", "_schedule", "_emit", "_activate", "intersects_circle", "_damage"},
    "gems": {"_nearby", "_cell", "_crosses_circle", "_unindex", "drop"},
    "spawns": {"_remove_distant", "_spawn_event", "_spawn_regular", "_spawn_peripheral", "_add_enemy", "boundary"},
    "regional_census": {"_enemy_census", "_gem_census", "observe_space", "region_index", "report", "add"},
    "selection": {"pins", "_enemy_pin"},
    "observation_other": {"observe", "_legacy_projection", "_player", "_weapons", "_modifiers"},
    "encoder": {"encode", "_number", "_vector", "_get", "_write", "_enemy", "_region", "values", "view"},
}


def _profile_stats(profiler: cProfile.Profile, separation_counts: list[int] | None) -> dict:
    stats = Stats(profiler)
    own = dict.fromkeys(_PROFILE_GROUPS, 0.0)
    top = []
    for (path, line, name), (_, calls, self_s, cumulative_s, _) in stats.stats.items():
        file = Path(path).stem
        if self_s and ("vs_sim" in Path(path).parts or path.startswith("~")):
            top.append((self_s, cumulative_s, f"{file}:{line}:{name}", calls))
        if file == "gems" and name == "advance":
            own["gems"] += self_s
        elif file == "attacks" and name == "advance":
            own["attacks"] += self_s
        elif "vs_sim" in Path(path).parts:
            for group, names in _PROFILE_GROUPS.items():
                if name in names and (name != "report" or file == "spatial_observation"):
                    own[group] += self_s
                    break
    return {
        "total_seconds": stats.total_tt, "own_seconds": own,
        "top": [{"function": name, "calls": n, "own_s": own_s, "cumulative_s": cum_s}
                for own_s, cum_s, name, n in sorted(top, reverse=True)[:18]],
        "separation_pairs": sum(separation_counts) if separation_counts is not None else sum(
            calls for (_, _, name), (_, calls, _, _, _) in stats.stats.items() if name == "_separate_pair"),
        "integration_substeps": sum(calls for (_, _, name), (_, calls, _, _, _) in stats.stats.items()
                                    if name == "_advance"),
    }


def profile(states, encoder, *, decisions: int, repeats: int, poll=lambda: None) -> list[dict]:
    rows = []
    for label, episode in states:
        source = deepcopy(episode)
        _timed_window(deepcopy(source), encoder, 1, poll=poll)
        digest = sha256()
        _timed_window(deepcopy(source), encoder, decisions, digest=digest, poll=poll)
        samples = []
        for _ in range(repeats):
            poll()
            samples.append(_timed_window(deepcopy(source), encoder, decisions, poll=poll))
        profiler = cProfile.Profile()
        profiled = deepcopy(source)
        profiler.runcall(_timed_window, profiled, encoder, decisions, poll=poll)
        counts = None
        # A contagem de pares depois do agrupamento fica fora dos cronômetros.
        from vs_sim import spatial

        if hasattr(spatial, "_separate_candidates"):
            from unittest.mock import patch

            counts = []
            original = spatial._separate_candidates

            def count_pairs(first, candidates, *args):
                counts.append(len(candidates))
                return original(first, candidates, *args)

            with patch.object(spatial, "_separate_candidates", count_pairs):
                _timed_window(deepcopy(source), encoder, decisions, poll=poll)
        summary = {key: median(row[key] for row in samples) for key in samples[0]}
        decisions_measured, ticks = summary["decisions"], summary["ticks"]
        total = sum(summary[key] for key in ("physics_seconds", "observation_seconds", "encoder_seconds"))
        rows.append({"label": label, **_state_counts(source), **summary,
                     "physical_us_per_tick": summary["physics_seconds"] * 1e6 / ticks,
                     "pipeline_us_per_decision": total * 1e6 / decisions_measured,
                     "samples": samples, "profile": _profile_stats(profiler, counts), "replay_sha256": digest.hexdigest()})
    return rows


@contextmanager
def _baseline_modules(source: Path):
    """Carrega os três módulos alterados a partir do worktree de referência."""
    names = {"spatial": "vs_sim", "spatial_observation": "vs_sim.research", "encoder": "vs_sim.research"}
    aliases = []
    modules = {}
    try:
        for name, package in names.items():
            path = source.joinpath(*package.split("."), f"{name}.py")
            alias = f"{package}._performance_reference_{name}"
            spec = spec_from_file_location(alias, path)
            module = module_from_spec(spec)
            sys.modules[alias] = module
            aliases.append(alias)
            spec.loader.exec_module(module)
            modules[name] = module
        yield modules
    finally:
        for alias in aliases:
            del sys.modules[alias]


def paired_profile(states, encoder, baseline_src: Path, *, decisions: int, repeats: int, poll=lambda: None) -> list[dict]:
    """Intercala A/B no mesmo processo para reduzir efeitos da carga concorrente."""
    from unittest.mock import patch

    from vs_sim import sim
    from vs_sim.research import observation

    rows = []
    with _baseline_modules(baseline_src) as baseline:
        previous_encoder = baseline["encoder"].Encoder(encoder.groups["common"].rows, version=encoder.version)
        if previous_encoder.specification() != encoder.specification():
            raise ValueError("As revisões precisam publicar a mesma especificação do encoder")
        for label, source in states:
            def sample(old, digest=None):
                poll()
                episode = deepcopy(source)
                if old:
                    with patch.object(sim, "separate_enemies", baseline["spatial"].separate_enemies), patch.object(
                            observation, "observe_space", baseline["spatial_observation"].observe_space):
                        return _timed_window(episode, previous_encoder, decisions, digest=digest, poll=poll)
                return _timed_window(episode, encoder, decisions, digest=digest, poll=poll)

            before, after = sha256(), sha256()
            sample(True, before)
            sample(False, after)
            if before.digest() != after.digest():
                raise AssertionError(f"A trajetória ou a observação divergiu na janela {label}")
            samples = [[], []]
            for repeat in range(repeats):
                for index in (0, 1) if repeat % 2 == 0 else (1, 0):
                    samples[index].append(sample(index == 0))
            summaries = [{key: median(row[key] for row in group) for key in group[0]} for group in samples]
            rows.append({"label": label, **_state_counts(source), "replay_sha256": before.hexdigest(),
                         "baseline": summaries[0], "optimized": summaries[1],
                         "baseline_samples": samples[0], "optimized_samples": samples[1]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--source", choices=("calibrated", "trajectory"), default="calibrated")
    parser.add_argument("--replay-checkpoint", type=Path, help="Política congelada para o replay de trajetória")
    parser.add_argument("--stress-population", action="append", type=int, default=[],
                        help="Ensaia uma população sintética adicional aos 120 s")
    parser.add_argument("--decisions", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--defensive", action="store_true", help="Mede a projeção defensiva V3 em separado")
    parser.add_argument("--against-src", type=Path, help="Intercala as medições leves com o src da revisão base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--f-run", type=Path, help="Pasta de F, exigida para o replay prolongado")
    from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args

    add_thermal_arguments(parser)
    args = parser.parse_args()
    if not (1 <= args.decisions <= 64 and 1 <= args.repeats <= 10) or args.output.exists():
        parser.error("Use 1–64 decisões, 1–10 repetições e uma saída nova")
    if args.source == "calibrated" and (args.decisions > 6 or args.repeats > 3):
        parser.error("A carga calibrada leve aceita até seis decisões e três repetições")
    if args.replay_checkpoint is not None and args.source != "trajectory":
        parser.error("--replay-checkpoint exige --source trajectory")
    if args.stress_population and (args.source != "calibrated" or
                                   any(not 200 <= count <= 1200 for count in args.stress_population)
                                   or len(args.stress_population) > 3):
        parser.error("A carga calibrada aceita até três populações de estresse entre 200 e 1200")
    experiment = Experiment.read(args.experiment)
    scenario = read_config_data(args.config)
    config = parse_config(scenario)
    thermal = None
    if args.source == "trajectory" or args.stress_population:
        from .benchmark_rl_performance import require_f_completed, require_sensor
        from vs_sim.research.parallel_bench import BenchmarkStop

        try:
            require_f_completed(args.f_run)
            thermal = thermal_from_args(args)
            poll = require_sensor(thermal)
        except (OSError, ValueError, RuntimeError, BenchmarkStop) as exc:
            parser.error(str(exc))
    else:
        poll = lambda: None
    if args.source == "trajectory":
        if args.replay_checkpoint is not None:
            from vs_sim.research.checkpoint import load_policy

            policy = load_policy(args.replay_checkpoint)
        else:
            policy = None
        states = trajectory_states(config, experiment.environment, args.seed, poll, policy)
    else:
        states = calibrated_states(config, experiment.environment, args.seed, args.stress_population)
    encoder = observation_encoder(experiment.ppo.architecture, experiment.environment.observation.common_limit)
    if args.defensive:
        encoder = Encoder(experiment.environment.observation.common_limit, version=DEFENSIVE_ENCODER_VERSION)
        from vs_sim.research.observation import ObservationV2

        def defensive_states(source):
            for label, episode in source:
                episode = deepcopy(episode)
                episode._observer = ObservationV2(episode.sim, episode.settings.observation, defensive_geometry=True)
                yield label, episode

        states = defensive_states(states)
    import vs_sim

    started = perf_counter()
    if args.against_src is None:
        rows = profile(states, encoder, decisions=args.decisions, repeats=args.repeats, poll=poll)
    else:
        rows = paired_profile(states, encoder, args.against_src, decisions=args.decisions, repeats=args.repeats, poll=poll)
    emit_report({"base": str(Path(vs_sim.__file__).resolve()), "scenario": str(args.config),
                 "experiment": str(args.experiment), "encoder_version": encoder.version, "dt": DT,
                 "seed": args.seed, "source": args.source, "wall_seconds": perf_counter() - started,
                 "replay_checkpoint": str(args.replay_checkpoint) if args.replay_checkpoint else None,
                 "controlled_hp": args.source == "trajectory",
                 "thermal": thermal.summary() if thermal else None,
                 "paired_against_src": str(args.against_src.resolve()) if args.against_src is not None else None,
                 "peak_rss_bytes": peak_rss_bytes(), "states": rows}, args.output)


if __name__ == "__main__":
    main()
