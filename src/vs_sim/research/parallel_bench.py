"""Benchmark curto de coleta e otimização PPO, sem avaliações periódicas."""

import argparse
from dataclasses import asdict, replace
import os
from pathlib import Path
from time import perf_counter

from .performance import limit_numeric_threads, process_resource_sampler

if __name__ == "__main__":
    _command_started = perf_counter()
    limit_numeric_threads()

import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecCheckNan, VecEnvWrapper

from ..config import parse_config, read_config_data
from ..validation import DT
from .architecture import ARCHITECTURES
from .checkpoint import Checkpoint, read_checkpoint, runtime_versions, save_checkpoint
from .experiment import Experiment, emit_report
from .thermal import HWiNFOLog, ThermalMonitor, ThermalStop, add_thermal_arguments, thermal_from_args
from .train import _graceful_stop, _resume_stage, _training_model
from .training_env import WorkerSeeds, execution_settings, training_env


RESOURCE_POLL_SECONDS = 0.25


class BenchmarkStop(Exception):
    pass


class MeasuredVecEnv(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)
        self.step_seconds = 0.0
        self.critical_worker_seconds = 0.0
        self.simulated_ticks = 0
        self.simulated_seconds = 0.0
        self.longest_episode_simulated_seconds = 0.0

    def reset(self):
        return self.venv.reset()

    def step_async(self, actions):
        self._step_started = perf_counter()
        self.venv.step_async(actions)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.step_seconds += perf_counter() - self._step_started
        critical = 0.0
        for i, info in enumerate(infos):
            worker_seconds = info.pop("_step_seconds")
            if dones[i]:
                worker_seconds += self.venv.reset_infos[i].pop("_reset_seconds")
            critical = max(critical, worker_seconds)
            self.simulated_ticks += info["ticks"]
            self.simulated_seconds += info["active_s"]
            self.longest_episode_simulated_seconds = max(self.longest_episode_simulated_seconds, info["time_s"])
        self.critical_worker_seconds += critical
        return obs, rewards, dones, infos


class BenchmarkLog(BaseCallback):
    def __init__(self, thermal: ThermalMonitor, sample, stop_requested, deadline: float):
        super().__init__()
        self.thermal = thermal
        self.sample = sample
        self.stop_requested = stop_requested
        self.deadline = deadline
        self.next_poll = 0.0
        self.samples = []
        self.rollouts = 0

    def poll(self) -> None:
        if self.stop_requested():
            raise BenchmarkStop("interrupt")
        now = perf_counter()
        if now >= self.deadline:
            raise BenchmarkStop("wall_limit")
        self.thermal.poll()
        if now >= self.next_poll:
            if self.sample is not None:
                self.samples.append(self.sample())
            self.next_poll = now + RESOURCE_POLL_SECONDS

    def _on_rollout_start(self) -> None:
        self.poll()

    def _on_step(self) -> bool:
        self.poll()
        return True

    def _on_rollout_end(self) -> None:
        self.rollouts += 1

    def resources(self, training_seconds: float) -> dict | None:
        if not self.samples:
            return None
        cores = os.cpu_count() or 1
        cpu_s = self.samples[-1].cpu_seconds - self.samples[0].cpu_seconds
        return {
            "sample_count": len(self.samples),
            "logical_cpus": cores,
            "aggregate_cpu_seconds": cpu_s,
            "mean_cpu_percent_of_machine": 100 * cpu_s / (cores * training_seconds) if training_seconds else None,
            "peak_sampled_sum_working_set_bytes": max(row.working_set_bytes for row in self.samples),
            "peak_sampled_sum_private_commit_bytes": max(row.private_commit_bytes for row in self.samples),
        }


def benchmark(scenario: dict, experiment: Experiment, *, thermal_sample: Path | None = None,
              hwinfo: HWiNFOLog | None = None, checkpoint_output: Path | None = None,
              resume: Checkpoint | None = None, require_thermal: bool = False) -> dict:
    if checkpoint_output is not None and checkpoint_output.exists():
        raise ValueError(f"Use uma pasta nova para o checkpoint: {checkpoint_output}")
    if resume is not None:
        _resume_stage(scenario, experiment, resume, new_reward_stage=False, allow_learning_rate_change=False)
    ppo = experiment.ppo
    thermal = ThermalMonitor(thermal_sample, hwinfo, required=require_thermal)
    thermal.poll()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = parse_config(scenario)
    before = resume.manifest["timesteps"] if resume is not None else 0
    seeds = WorkerSeeds.restore(ppo.n_envs, resume.manifest if resume is not None else None)
    started = perf_counter()
    with _graceful_stop() as stop_requested:
        vec = training_env(config, experiment, seeds, measure=True)
        try:
            measured = MeasuredVecEnv(vec)
            model = _training_model(VecCheckNan(measured, raise_exception=True, warn_once=False), experiment, resume, False)
            model.collection_seconds = 0.0
            model.optimization_seconds = 0.0
            pids = [os.getpid(), *(worker.pid for worker in getattr(vec, "processes", ()))]
            with process_resource_sampler(pids) as sample:
                training_started = perf_counter()
                callback = BenchmarkLog(thermal, sample, stop_requested, training_started + ppo.wall_seconds)
                reason = "transition_budget"
                try:
                    callback.poll()
                    model.learn(total_timesteps=ppo.scheduled_transitions, callback=callback, reset_num_timesteps=resume is None)
                    thermal.poll()
                except (BenchmarkStop, ThermalStop) as exc:
                    reason = str(exc)
                training_seconds = perf_counter() - training_started
                if sample is not None:
                    callback.samples.append(sample())
            execution = execution_settings(experiment, vec, seeds.origin)
            if seeds.history:
                execution["seed_partition_history"] = [list(stage) for stage in seeds.history]
        finally:
            vec.close()
    wall_seconds = perf_counter() - started
    transitions = model.num_timesteps - before
    checkpoint_bytes = None
    if checkpoint_output is not None and reason == "transition_budget":
        seed_cursor = execution["seed_origin_cursor"] + sum(execution["worker_episode_cursors"])
        parent = resume.manifest if resume is not None else {}
        save_checkpoint(checkpoint_output, model, scenario, experiment, seed_cursor, training_execution=execution,
                        geometry_migration=parent.get("geometry_migration"), reward_stage=parent.get("reward_stage"))
        checkpoint_bytes = (checkpoint_output / "model.zip").stat().st_size
    overhead = max(0.0, measured.step_seconds - measured.critical_worker_seconds)
    return {
        "experiment": asdict(experiment), "versions": runtime_versions(), "training_execution": execution,
        "stop_reason": reason, "transitions": transitions, "rollouts_completed": callback.rollouts,
        "timesteps_before": before, "timesteps_after": model.num_timesteps,
        "dt": DT, "simulated_ticks": measured.simulated_ticks, "simulated_seconds": measured.simulated_seconds,
        "longest_episode_simulated_seconds": measured.longest_episode_simulated_seconds,
        "training_seconds": training_seconds, "wall_seconds": wall_seconds,
        "transitions_per_training_second": transitions / training_seconds,
        "transitions_per_wall_second": transitions / wall_seconds,
        "collection_seconds": model.collection_seconds, "optimization_seconds": model.optimization_seconds,
        "vector_step_seconds": measured.step_seconds, "critical_worker_seconds": measured.critical_worker_seconds,
        "vector_overhead_seconds": overhead, "vector_overhead_seconds_per_step": overhead * ppo.n_envs / transitions
        if transitions else None,
        "resources": callback.resources(training_seconds),
        "thermal": thermal.summary(),
        "checkpoint_model_bytes": checkpoint_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mede PPO em CPU com orçamento curto")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--checkpoint", type=Path, help="Mede a partir de um checkpoint confiável de leitura")
    parser.add_argument("--experiment", type=Path, help="Perfil exigido junto com --config")
    parser.add_argument("--n-envs", type=int, choices=(1, 2, 4, 6, 8), required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, help="Arquitetura PPO para a medição")
    parser.add_argument("--transitions", type=int, help="Orçamento. Padrão: 2.016 novos ou quatro rollouts do checkpoint")
    parser.add_argument("--rollout-transitions", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-wall-seconds", type=float, default=30)
    add_thermal_arguments(parser)
    parser.add_argument("--check-thermal", action="store_true", help="Verifica a leitura e sai antes de criar ambientes")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-output", type=Path, help="Pasta nova para salvar o modelo final fora da medição")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Use um arquivo de saída novo: {args.output}")
    try:
        thermal = thermal_from_args(args)
        if args.check_thermal:
            thermal.poll()
            if thermal.current_c is not None:
                print(f"{thermal.sensor} | leitura {thermal.current_c:.1f} °C")
            return
        resume = read_checkpoint(args.checkpoint) if args.checkpoint is not None else None
        if resume is None:
            if args.experiment is None:
                parser.error("--config exige --experiment")
            scenario, experiment = read_config_data(args.config), Experiment.read(args.experiment)
            rollout = 504 if args.rollout_transitions is None else args.rollout_transitions
            batch = 126 if args.batch_size is None else args.batch_size
        else:
            if any(option is not None for option in (args.experiment, args.architecture, args.rollout_transitions, args.batch_size)):
                parser.error("--checkpoint herda o experimento, a arquitetura, o rollout e o minibatch")
            scenario, experiment = resume.manifest["scenario"], resume.experiment
            rollout, batch = experiment.ppo.rollout_steps, experiment.ppo.batch_size
        transitions = args.transitions
        if transitions is None:
            transitions = 2016 if resume is None else 4 * rollout
        experiment = replace(experiment, ppo=replace(
            experiment.ppo, n_envs=args.n_envs, transitions=transitions,
            rollout_steps=rollout, batch_size=batch, wall_seconds=args.max_wall_seconds,
            architecture=args.architecture or experiment.ppo.architecture,
        ))
        if experiment.ppo.scheduled_transitions != transitions:
            raise ValueError("Use um orçamento múltiplo do total por rollout para comparar os mesmos números de transições")
        report = benchmark(scenario, experiment, thermal_sample=thermal.path, hwinfo=thermal.hwinfo,
                           checkpoint_output=args.checkpoint_output, resume=resume, require_thermal=thermal.required)
    except ValueError as exc:
        parser.error(str(exc))
    except ThermalStop as exc:
        detail = f"{exc.current_c:g} °C" if exc.current_c is not None else str(exc)
        parser.exit(2, f"Parada térmica antes do benchmark ({detail}).\n")
    report.update(config=str(args.config) if args.config is not None else None,
                  experiment_file=str(args.experiment) if args.experiment is not None else None,
                  checkpoint=str(args.checkpoint) if args.checkpoint is not None else None)
    if __name__ == "__main__":
        command_seconds = perf_counter() - _command_started
        report.update(command_seconds=command_seconds, transitions_per_command_second=report["transitions"] / command_seconds)
    emit_report(report, args.output)
    if report["stop_reason"] != "transition_budget":
        parser.exit(2, f"Benchmark interrompido ({report['stop_reason']}).\n")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    main()
