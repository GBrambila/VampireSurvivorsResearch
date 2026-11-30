"""Compara versões da execução PPO e da barreira vetorial após o término de F."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial, wraps
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import signal
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

_COMMAND_STARTED = perf_counter()

from vs_sim.research.performance import limit_numeric_threads, process_resource_sampler

if __name__ == "__main__":
    limit_numeric_threads()

import torch
from stable_baselines3.common import on_policy_algorithm
from stable_baselines3.common.vec_env import VecCheckNan, VecEnvWrapper

import vs_sim
from vs_sim.config import parse_config, read_config_data
from vs_sim.research.checkpoint import _file_digest, _scenario_digest, load_policy, read_checkpoint, runtime_versions
from vs_sim.research.env import ResearchEnv
from vs_sim.research.experiment import emit_report
from vs_sim.research.monitoring import METRICS_FILE, RunJournal, read_status, writer_lock
from vs_sim.research.parallel_bench import BenchmarkLog, BenchmarkStop, MeasuredVecEnv
from vs_sim.research.thermal import ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.research.train import DevelopmentTrainingLog, _RolloutStop, _graceful_stop, _training_model, _weights_sha256
from vs_sim.research.training_env import TrainingSubprocVecEnv, WorkerSeeds, _MeasuredEnv, training_env
from vs_sim.validation import set_controlled_hp

from .diagnose_ppo import optimizer_sha256
from .profile_rl_performance import calibrated_states, MARKS


def require_f_completed(run: Path | None) -> None:
    if run is None:
        raise ValueError("Informe a pasta de F para a verificação somente leitura")
    status = read_status(run)
    if status["status"] != "completed" or status.get("stop_reason") != "transition_budget":
        raise ValueError(f"A execução pesada deve aguardar F, cujo monitor indica {status['status']}")


def require_sensor(thermal):
    """Somente a bancada exige leitura recente. O treinador mantém a regra usual."""
    def poll():
        thermal.poll()
        if thermal.current_c is None:
            raise BenchmarkStop("sensor_unavailable")

    poll()
    return poll


class Costs:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.phase = "collection"

    def add(self, label, started):
        self.seconds[label] += perf_counter() - started
        self.calls[label] += 1

    def time(self, label, fn, *args, **kwargs):
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.add(label, start)

    @contextmanager
    def probe(self, model):
        """Temporizadores locais à medição. Reusa o PPO e o rollout buffer do SB3."""
        def instrument(original, key):
            @wraps(original)
            def call(*args, **kwargs):
                return self.time(key, original, *args, **kwargs)
            return call

        def sampled(original):
            @wraps(original)
            def call(*args, **kwargs):
                iterator = original(*args, **kwargs)
                while True:
                    try:
                        batch = self.time("buffer_sample", next, iterator)
                    except StopIteration:
                        return
                    yield batch
            return call

        @contextmanager
        def extractor_hooks(module, name):
            # Os extratores do ator e do crítico são independentes na V2-G.
            started = 0.0

            def before(*_):
                nonlocal started
                started = perf_counter()

            def after(*_):
                phase = "update" if model.policy.training else self.phase
                self.add(f"{phase}_{name}_extractor", started)

            with module.register_forward_pre_hook(before), module.register_forward_hook(after):
                yield

        buffer, policy = type(model.rollout_buffer), type(model.policy)
        hooks = ((buffer, "add", "buffer_add"), (buffer, "reset", "buffer_reset"),
                 (buffer, "compute_returns_and_advantage", "buffer_gae"),
                 (policy, "forward", "policy_forward"),
                 (policy, "predict_values", "policy_bootstrap"),
                 (policy, "evaluate_actions", "policy_update_forward"),
                 (on_policy_algorithm, "obs_as_tensor", "observation_to_tensor"),
                 (torch.Tensor, "backward", "backward"))
        with ExitStack() as stack:
            for owner, attr, key in hooks:
                stack.enter_context(patch.object(owner, attr, instrument(getattr(owner, attr), key)))
            stack.enter_context(patch.object(buffer, "get", sampled(buffer.get)))
            for name in ("pi", "vf"):
                stack.enter_context(extractor_hooks(getattr(model.policy, f"{name}_features_extractor"), name))
            optimizer_start = []
            before = model.policy.optimizer.register_step_pre_hook(lambda *_: optimizer_start.append(perf_counter()))
            after = model.policy.optimizer.register_step_post_hook(lambda *_: self.add("adam", optimizer_start.pop()))
            stack.callback(before.remove)
            stack.callback(after.remove)
            yield


class WorkerSpread(VecEnvWrapper):
    def __init__(self, vec):
        super().__init__(vec)
        self.batches = 0
        self.worker_seconds = 0.0
        self.slack_seconds = 0.0
        self.slowest_minus_median_seconds = 0.0

    def reset(self):
        result = self.venv.reset()
        self.reset_infos = self.venv.reset_infos
        return result

    def step_wait(self):
        result = self.venv.step_wait()
        self.reset_infos = self.venv.reset_infos
        _, _, done, infos = result
        durations = [info["_step_seconds"] + (self.reset_infos[i]["_reset_seconds"] if done[i] else 0.0)
                     for i, info in enumerate(infos)]
        total, slowest = sum(durations), max(durations)
        self.batches += 1
        self.worker_seconds += total
        self.slack_seconds += slowest * len(durations) - total
        self.slowest_minus_median_seconds += slowest - median(durations)
        return result

    def report(self, measured: MeasuredVecEnv) -> dict:
        return {
            "batches": self.batches, "critical_worker_seconds": measured.critical_worker_seconds,
            "measured_vector_seconds": measured.step_seconds, "aggregate_worker_seconds": self.worker_seconds,
            "vector_residue_seconds": max(0.0, measured.step_seconds - measured.critical_worker_seconds),
            "aggregate_slack_vs_slowest_seconds": self.slack_seconds,
            "slowest_minus_median_seconds": self.slowest_minus_median_seconds,
            "ticks": measured.simulated_ticks, "simulated_seconds": measured.simulated_seconds,
            "max_episode_seconds": measured.longest_episode_simulated_seconds,
        }


class EvaluationLog(DevelopmentTrainingLog):
    def __init__(self, *args, costs: Costs, poll, **kwargs):
        super().__init__(*args, **kwargs)
        self.costs, self.poll, self.evaluations = costs, poll, []

    def _poll_thermal(self):
        self.poll()

    def _on_step(self) -> bool:
        return self.costs.time("step_callback", super()._on_step)

    def _save(self, path, model, **metadata):
        self.costs.time("checkpoint_publication", super()._save, path, model, **metadata)

    def save_evaluated(self, model, phase, seconds):
        checkpoint_before = self.costs.seconds["checkpoint_publication"]
        self.costs.phase = "development"
        start = perf_counter()
        try:
            path = super().save_evaluated(model, phase, seconds)
        finally:
            self.costs.phase = "collection"
        wall = perf_counter() - start
        manifest = json.loads((path / "manifest.json").read_bytes())
        evaluation = manifest["development_evaluation"]
        # Permite comparar episódios inteiros retirando apenas o cronômetro.
        episodes = [{key: value for key, value in row.items() if key != "wall_seconds"}
                    for row in evaluation["episodes"]]
        self.evaluations.append({
            "phase": phase, "timesteps": evaluation["timesteps"], "seeds": evaluation["seeds"],
            "evaluation_seconds": evaluation["evaluation_seconds"],
            "evaluation_workers": evaluation.get("evaluation_workers", 1),
            "evaluation_worker_cpu_seconds": evaluation.get("worker_cpu_seconds"),
            "evaluation_sum_worker_peak_rss_bytes": evaluation.get("sum_worker_peak_rss_bytes"),
            "checkpoint_publication_seconds": self.costs.seconds["checkpoint_publication"] - checkpoint_before,
            "wall_seconds": wall, "episodes_sha256": _scenario_digest(episodes),
            "model_bytes": (path / "model.zip").stat().st_size,
            "mean_survival_seconds": evaluation["summary"]["time_s"]["mean"],
            "mean_return": evaluation["summary"]["return"]["mean"],
        })
        return path


class _PanelEnv(ResearchEnv):
    """Reexecuta janelas idênticas nos vários tamanhos de lote, sem atualizar a política."""
    def __init__(self, cases, decisions, encoder):
        base = cases[0][1]
        super().__init__(base.sim.cfg, base.settings, encoder=encoder)
        self.cases = cases
        self.cursor = 0
        self.window_decisions = decisions

    def reset(self, *, seed=None, options=None):
        self.label, source = self.cases[self.cursor % len(self.cases)]
        self.cursor += 1
        self.episode = deepcopy(source)
        self.left = self.window_decisions
        return self.encoder.encode(self.episode.observe()), {"case": self.label}

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        self.left -= 1
        if done or truncated:
            raise RuntimeError("Janela controlada terminou antes do corte do painel")
        info["case"] = self.label
        return obs, reward, done, self.left == 0, info


def _panel_worker(cases, decisions, encoder):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return _MeasuredEnv(_PanelEnv(cases, decisions, encoder))


def _pipeline_experiment(experiment, n_envs: int, transitions: int, wall: float, initial_step: int,
                         evaluation: str):
    ppo = replace(experiment.ppo, n_envs=n_envs, transitions=transitions, wall_seconds=wall)
    if ppo.scheduled_transitions != transitions:
        raise ValueError("O orçamento deve ser múltiplo do rollout agregado")
    if evaluation == "paired":
        period = wall + 1
        midpoint = initial_step + (transitions // ppo.rollout_steps // 2) * ppo.rollout_steps
        timesteps = (midpoint,) if midpoint > initial_step else ()
    else:
        period, timesteps = experiment.evaluation_interval_seconds, experiment.evaluation_timesteps
        if period is None:
            raise ValueError("O checkpoint não registra frequência histórica de avaliação")
    return replace(experiment, ppo=ppo, evaluation_interval_seconds=period, evaluation_timesteps=timesteps)


def _bench_callback(thermal, sensor, stop, deadline, sample, costs):
    class GuardedLog(BenchmarkLog):
        def poll(self):
            costs.time("thermal", sensor)
            if self.stop_requested():
                raise BenchmarkStop("interrupt")
            now = perf_counter()
            if now >= self.deadline:
                raise BenchmarkStop("wall_limit")
            if self.sample is not None and now >= self.next_poll:
                self.samples.append(costs.time("resource_sampling", self.sample))
                self.next_poll = now + 0.25

    return GuardedLog(thermal, sample, stop, deadline)


def ppo_benchmark(checkpoint, scenario, experiment, temp: Path, thermal, sensor, stop, started) -> dict:
    ppo = experiment.ppo
    steps_before = checkpoint.manifest["timesteps"]
    seeds = WorkerSeeds.restore(ppo.n_envs, checkpoint.manifest)
    previous_domain = checkpoint.manifest.get("training_execution", {}).get("domain_randomization", {})
    costs = Costs()
    clock = {"poll": sensor}
    config = parse_config(scenario)
    vec = training_env(config, experiment, seeds, measure=True, poll=lambda: clock["poll"]())
    reason = "transition_budget"
    model = log = monitor = None
    active = 0.0
    spread = WorkerSpread(vec)
    measured = MeasuredVecEnv(spread)
    try:
        pids = [os.getpid(), *(process.pid for process in getattr(vec, "processes", ()))]
        with process_resource_sampler(pids) as sample:
            monitor = _bench_callback(thermal, sensor, stop, started + ppo.wall_seconds, sample, costs)
            clock["poll"] = monitor.poll
            monitor.poll()
            model = _training_model(VecCheckNan(measured, raise_exception=True, warn_once=False),
                                    experiment, checkpoint, False)
            model.collection_seconds = model.optimization_seconds = 0.0
            log = EvaluationLog(
                temp, scenario, experiment, seeds, steps_before, perf_counter(),
                checkpoint.manifest.get("reward_stage"), None, None, checkpoint.manifest.get("geometry_migration"),
                config=config, journal=RunJournal(temp), resume=checkpoint, stop_requested=stop,
                previous_domain_counts=previous_domain.get("counts"), costs=costs, poll=monitor.poll,
            )
            with costs.probe(model):
                log.save_evaluated(model, "initial", 0.0)
                log.journal.set_status("training")
                log.started = perf_counter()
                hook = model.policy.optimizer.register_step_pre_hook(lambda *_: monitor.poll())
                try:
                    model.learn(total_timesteps=ppo.scheduled_transitions, callback=log, reset_num_timesteps=False)
                    active = log.training_seconds
                finally:
                    hook.remove()
                log.save_evaluated(model, "final", active)
            if sample is not None:
                monitor.samples.append(sample())
    except (ThermalStop, BenchmarkStop, _RolloutStop) as exc:
        reason = str(exc)
    finally:
        if isinstance(vec, TrainingSubprocVecEnv):
            vec.close(abort=reason != "transition_budget")
        else:
            vec.close()
    wall = perf_counter() - started
    transitions = model.num_timesteps - steps_before if model is not None else 0
    complete = reason == "transition_budget"
    evaluations = log.evaluations if log is not None else []
    periodic = sum(row["wall_seconds"] for row in evaluations if row["phase"] == "periodic")
    collection = max(0.0, model.collection_seconds - periodic) if model is not None else None
    rollouts = transitions // ppo.rollout_steps
    return {
        "mode": "ppo", "experiment": asdict(experiment), "stop_reason": reason, "transitions": transitions,
        "wall_seconds": wall, "active_seconds": active if complete else None,
        "total_transitions_per_second": transitions / wall,
        "active_transitions_per_second": transitions / active if active else None,
        "collection_seconds_including_periodic": model.collection_seconds if model is not None else None,
        "collection_seconds_excluding_periodic_estimate": collection,
        "optimization_seconds": model.optimization_seconds if model is not None else None,
        "full_rollouts": rollouts,
        "seconds_per_rollout": {"collection": collection / rollouts,
                                "update": model.optimization_seconds / rollouts} if complete and rollouts else None,
        "vector": spread.report(measured), "timed_parts_seconds": dict(costs.seconds), "timed_parts_calls": dict(costs.calls),
        "evaluation": evaluations, "development_log_bytes": (temp / METRICS_FILE).stat().st_size if evaluations else 0,
        "resources": monitor.resources(wall) if monitor is not None else None, "thermal": thermal.summary(),
        "final_weights_sha256": _weights_sha256(model) if complete else None,
        "final_optimizer_sha256": optimizer_sha256(model) if complete else None,
    }


def panel_benchmark(checkpoint, scenario, n_envs: int, decisions: int, repeats: int,
                    thermal, sensor, stop, started, wall_limit: float) -> dict:
    config = parse_config(scenario)
    settings = checkpoint.experiment.environment
    cases = []
    for seed in range(checkpoint.experiment.seeds.train_start, checkpoint.experiment.seeds.train_start + 4):
        for label, episode in calibrated_states(config, settings, seed):
            sensor()
            if label.isdecimal():
                set_controlled_hp(episode.sim)
                cases.append((f"{seed}/{label}", episode))
    loads = [cases[rank::n_envs] for rank in range(n_envs)]
    factories = [partial(_panel_worker, load, decisions, checkpoint.encoder) for load in loads]
    costs = Costs()
    clock = {"poll": sensor}
    vec = TrainingSubprocVecEnv(factories, poll=lambda: clock["poll"]())
    spread = WorkerSpread(vec)
    measured = MeasuredVecEnv(spread)
    transitions, active = 0, 0.0
    reason = "transition_budget"
    digests = {label: sha256() for label, _ in cases}
    monitor = None
    try:
        pids = [os.getpid(), *(process.pid for process in vec.processes)]
        with process_resource_sampler(pids) as sample:
            monitor = _bench_callback(thermal, sensor, stop, started + wall_limit, sample, costs)
            clock["poll"] = monitor.poll
            monitor.poll()
            policy = load_policy(checkpoint.directory).model.policy
            policy.set_training_mode(False)
            observation = measured.reset()
            begin = perf_counter()
            with torch.inference_mode():
                for _ in range(len(cases) * decisions * repeats // n_envs):
                    monitor.poll()
                    tensor = costs.time("observation_to_tensor", torch.as_tensor, observation)
                    actions, _, _ = costs.time("policy_forward", policy, tensor, deterministic=True)
                    actions = actions.numpy()
                    observation, rewards, done, infos = measured.step(actions)
                    transitions += n_envs
                    # As janelas são pareadas por estado, qualquer que seja a divisão em lotes.
                    start = perf_counter()
                    for i, info in enumerate(infos):
                        vector = info["terminal_observation"] if done[i] else observation[i]
                        digest = digests[info["case"]]
                        digest.update(bytes([actions[i]]))
                        digest.update(rewards[i].tobytes())
                        digest.update(vector.tobytes())
                    costs.add("panel_digest", start)
            active = perf_counter() - begin - costs.seconds["panel_digest"]
            if sample is not None:
                monitor.samples.append(sample())
    except (ThermalStop, BenchmarkStop) as exc:
        reason = str(exc)
    finally:
        vec.close(abort=reason != "transition_budget")
    wall = perf_counter() - started
    return {
        "mode": "panel", "n_envs": n_envs, "decisions_per_window": decisions, "repeats": repeats, "marks_s": MARKS,
        "controlled_hp": True, "policy_mode": "deterministic_actor_and_critic", "stages": len(cases),
        "stop_reason": reason, "transitions": transitions, "active_seconds": active, "wall_seconds": wall,
        "active_transitions_per_second": transitions / active if active else None,
        "total_transitions_per_second": transitions / wall, "vector": spread.report(measured),
        "timed_parts_seconds": dict(costs.seconds), "timed_parts_calls": dict(costs.calls),
        "resources": monitor.resources(wall) if monitor is not None else None, "thermal": thermal.summary(),
        "panel_replay_sha256": {label: digest.hexdigest() for label, digest in digests.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f-run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("ppo", "panel"), required=True)
    parser.add_argument("--n-envs", type=int, choices=(4, 6, 8, 12), required=True)
    parser.add_argument("--allow-12", action="store_true", help="Confirma a margem observada com oito ambientes")
    parser.add_argument("--contact-profile", type=Path, default=Path("config/forest_rl_contact_fidelity_v1.json"))
    parser.add_argument("--historical-scenario", action="store_true", help="Usa a física arquivada no checkpoint")
    parser.add_argument("--evaluation", choices=("paired", "historical"), default="paired")
    parser.add_argument("--eval-workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--transitions", type=int, default=16384)
    parser.add_argument("--window-decisions", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--max-wall-seconds", type=float, default=300.0)
    parser.add_argument("--output", type=Path, required=True)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use um arquivo de saída novo")
    if not (1 <= args.window_decisions <= 64 and 1 <= args.repeats <= 16
            and isfinite(args.max_wall_seconds) and 0 < args.max_wall_seconds <= 900
            and 1 <= args.transitions <= 131072):
        parser.error("Orçamento fora do intervalo da bancada")
    if args.n_envs == 12 and (not args.allow_12 or (os.cpu_count() or 0) < 12):
        parser.error("Doze ambientes exigem 12 CPUs lógicas e confirmação de margem em --allow-12")

    try:
        require_f_completed(args.f_run)
        thermal = thermal_from_args(args)
        sensor = require_sensor(thermal)
        if args.n_envs == 12 and thermal.current_c >= 85:
            raise ValueError("A bancada de doze ambientes deve começar abaixo de 85 °C")
        checkpoint = read_checkpoint(args.checkpoint)
        source = checkpoint.manifest["scenario"]
        scenario = source if args.historical_scenario else read_config_data(args.contact_profile, contact_base=source)
        if checkpoint.experiment.ppo.architecture != "deep_sets_contextual_geometry":
            raise ValueError("Use o checkpoint V2-G do comparativo")
        experiment = None
        if args.mode == "ppo":
            experiment = _pipeline_experiment(checkpoint.experiment, args.n_envs, args.transitions,
                                              args.max_wall_seconds, checkpoint.manifest["timesteps"], args.evaluation)
            if args.eval_workers != 1:
                experiment = replace(experiment, evaluation_workers=args.eval_workers)
    except (OSError, ValueError, ThermalStop, BenchmarkStop) as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest_path = checkpoint.directory / "manifest.json"
    manifest_before = _file_digest(manifest_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with writer_lock(args.f_run.parent), _graceful_stop() as stop, TemporaryDirectory(
        dir=args.output.parent, prefix=".ppo-benchmark-", ignore_cleanup_errors=True,
    ) as tmp:
        sensor()
        started = perf_counter()
        if experiment is not None:
            report = ppo_benchmark(checkpoint, scenario, experiment, Path(tmp), thermal, sensor, stop, started)
        else:
            report = panel_benchmark(checkpoint, scenario, args.n_envs, args.window_decisions, args.repeats,
                                     thermal, sensor, stop, started, args.max_wall_seconds)
    if manifest_before != _file_digest(manifest_path) or checkpoint.manifest["model_sha256"] != _file_digest(checkpoint.model_path):
        raise RuntimeError("Os arquivos do checkpoint fonte divergiram durante a medição")
    report.update(versions=runtime_versions(), source_tree=str(Path(vs_sim.__file__).resolve()),
                  scenario_sha256=_scenario_digest(scenario), checkpoint=str(checkpoint.directory),
                  model_sha256=checkpoint.manifest["model_sha256"], manifest_sha256=manifest_before,
                  encoder_version=checkpoint.encoder.version, evaluation_schedule=args.evaluation,
                  observation_bytes_per_transition=checkpoint.encoder.shape[0] * 4)
    command_elapsed = perf_counter() - _COMMAND_STARTED
    report.update(command_seconds_before_output=command_elapsed,
                  transitions_per_command_second=report["transitions"] / command_elapsed,
                  preparation_and_final_checks_seconds=command_elapsed - report["wall_seconds"])
    emit_report(report, args.output)
    if report["stop_reason"] != "transition_budget":
        parser.exit(2, f"Bancada interrompida ({report['stop_reason']}).\n")


if __name__ == "__main__":
    main()
