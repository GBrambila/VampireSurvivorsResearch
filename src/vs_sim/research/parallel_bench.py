"""Benchmark curto de coleta e otimização PPO, sem avaliações ou checkpoints."""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter, time

from .performance import limit_numeric_threads, process_resource_sampler

if __name__ == "__main__":
    _command_started = perf_counter()
    limit_numeric_threads()

import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecCheckNan, VecEnvWrapper

from ..config import parse_config, read_config_data
from .checkpoint import runtime_versions
from .experiment import Experiment, emit_report
from .train import _graceful_stop, _training_model
from .training_env import WorkerSeeds, execution_settings, training_env


THERMAL_LIMIT_C = 85.0
MAX_SAMPLE_AGE_S = 3.0
POLL_SECONDS = 0.25


class BenchmarkStop(Exception):
    pass


class HWiNFOLog:
    def __init__(self, path: Path, separator: str, column: str, time_format: str):
        if not column.endswith("[°C]"):
            raise ValueError("A coluna de temperatura do HWiNFO deve indicar a unidade [°C]")
        self.path = path
        self.separator = separator
        self.column = column
        self.time_format = time_format
        self.offset = 0
        self.header = None
        self.latest = None
        self.peak = 0.0

    def read(self) -> dict:
        with self.path.open("rb") as stream:
            if stream.seek(0, os.SEEK_END) < self.offset:
                raise ValueError("O CSV do HWiNFO foi truncado")
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # A última linha ainda pode estar sendo escrita.
                try:
                    text = line.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = line.decode("cp1252")
                row = next(csv.reader([text], delimiter=self.separator, strict=True))
                if self.header is None:
                    self.header = [field.strip() for field in row]
                    if self.header.count(self.column) != 1 or self.header.index(self.column) < 2:
                        raise ValueError(f"O CSV precisa conter uma coluna de CPU com o nome {self.column}")
                    self.index = self.header.index(self.column)
                else:
                    self._read_row(row)
                self.offset += len(line)
        if self.latest is None:
            raise ValueError("O CSV ainda não contém uma leitura completa do HWiNFO")
        return self.latest

    def _read_row(self, row: list[str]) -> None:
        if len(row) != len(self.header):
            raise ValueError("Confira o separador do CSV do HWiNFO e o separador decimal")
        date, clock = row[0].strip(), row[1].strip().replace(",", ".")
        measured_at = datetime.strptime(f"{date} {clock}", self.time_format).timestamp()
        temperature = float(row[self.index].strip().replace(",", "."))
        if not isfinite(temperature) or not 0 < temperature <= 150:
            raise ValueError("Valor de temperatura inválido no CSV do HWiNFO")
        self.peak = max(self.peak, temperature)
        self.latest = {"sensor": f"HWiNFO {self.column}", "temperature_c": temperature,
                       "measured_at_unix": measured_at, "peak_c": self.peak}


class ThermalMonitor:
    def __init__(self, path: Path | None, hwinfo: HWiNFOLog | None = None):
        self.path = path
        self.hwinfo = hwinfo
        self.sensor = None
        self.initial_c = None
        self.peak_c = None

    def check(self) -> None:
        if self.path is None and self.hwinfo is None:
            return
        try:
            sample = self.hwinfo.read() if self.hwinfo is not None else json.loads(self.path.read_bytes())
            sensor, current, measured_at = (sample[name] for name in ("sensor", "temperature_c", "measured_at_unix"))
            peak = sample.get("peak_c", current)
            valid = (isinstance(sensor, str) and bool(sensor.strip()) and self.sensor in (None, sensor)
                     and all(type(v) in (int, float) and isfinite(v) for v in (current, peak, measured_at))
                     and 0 < current <= peak <= 150 and 0 <= time() - measured_at <= MAX_SAMPLE_AGE_S)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as exc:
            raise BenchmarkStop("thermal_sensor_unavailable") from exc
        if not valid:
            raise BenchmarkStop("thermal_sensor_unavailable")
        self.sensor = sensor
        if self.initial_c is None:
            self.initial_c = current
        self.peak_c = peak if self.peak_c is None else max(peak, self.peak_c)
        if self.peak_c >= THERMAL_LIMIT_C:
            raise BenchmarkStop("thermal_limit")


class MeasuredVecEnv(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)
        self.step_seconds = 0.0
        self.critical_worker_seconds = 0.0

    def reset(self):
        return self.venv.reset()

    def step_async(self, actions):
        self._step_started = perf_counter()
        self.venv.step_async(actions)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.step_seconds += perf_counter() - self._step_started
        self.critical_worker_seconds += max(
            info.pop("_step_seconds") + (self.venv.reset_infos[i].pop("_reset_seconds") if dones[i] else 0.0)
            for i, info in enumerate(infos)
        )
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
        if now >= self.next_poll:
            self.thermal.check()
            if self.sample is not None:
                self.samples.append(self.sample())
            self.next_poll = now + POLL_SECONDS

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
              hwinfo: HWiNFOLog | None = None) -> dict:
    ppo = experiment.ppo
    if ppo.n_envs > 1 and thermal_sample is None and hwinfo is None:
        raise ValueError("A comparação paralela exige uma amostra atual em --hwinfo-csv ou --thermal-sample")
    thermal = ThermalMonitor(thermal_sample, hwinfo)
    thermal.check()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = parse_config(scenario)
    started = perf_counter()
    with _graceful_stop() as stop_requested:
        vec = training_env(config, experiment, WorkerSeeds.restore(ppo.n_envs), measure=True)
        try:
            measured = MeasuredVecEnv(vec)
            model = _training_model(VecCheckNan(measured, raise_exception=True, warn_once=False), ppo, None, False)
            pids = [os.getpid(), *(worker.pid for worker in getattr(vec, "processes", ()))]
            with process_resource_sampler(pids) as sample:
                training_started = perf_counter()
                callback = BenchmarkLog(thermal, sample, stop_requested, training_started + ppo.wall_seconds)
                reason = "transition_budget"
                try:
                    callback.poll()
                    model.learn(total_timesteps=ppo.scheduled_transitions, callback=callback)
                    thermal.check()
                except BenchmarkStop as exc:
                    reason = str(exc)
                training_seconds = perf_counter() - training_started
                if sample is not None:
                    callback.samples.append(sample())
            execution = execution_settings(experiment, vec, 0)
        finally:
            vec.close()
    wall_seconds = perf_counter() - started
    transitions = model.num_timesteps
    overhead = max(0.0, measured.step_seconds - measured.critical_worker_seconds)
    return {
        "experiment": asdict(experiment), "versions": runtime_versions(), "training_execution": execution,
        "stop_reason": reason, "transitions": transitions, "rollouts_completed": callback.rollouts,
        "training_seconds": training_seconds, "wall_seconds": wall_seconds,
        "transitions_per_training_second": transitions / training_seconds,
        "transitions_per_wall_second": transitions / wall_seconds,
        "collection_seconds": model.collection_seconds, "optimization_seconds": model.optimization_seconds,
        "vector_step_seconds": measured.step_seconds, "critical_worker_seconds": measured.critical_worker_seconds,
        "vector_overhead_seconds": overhead, "vector_overhead_seconds_per_step": overhead * ppo.n_envs / transitions
        if transitions else None,
        "resources": callback.resources(training_seconds),
        "thermal": {"sensor": thermal.sensor, "initial_c": thermal.initial_c, "peak_c": thermal.peak_c,
                    "limit_c": THERMAL_LIMIT_C},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mede PPO em CPU com orçamento curto e sem gravar modelos")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--n-envs", type=int, choices=(1, 2, 4, 6, 8), required=True)
    parser.add_argument("--transitions", type=int, default=2016)
    parser.add_argument("--rollout-transitions", type=int, default=504)
    parser.add_argument("--batch-size", type=int, default=126)
    parser.add_argument("--max-wall-seconds", type=float, default=30)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--thermal-sample", type=Path, help="JSON atualizado pelo leitor do sensor da CPU")
    source.add_argument("--hwinfo-csv", type=Path, help="CSV local com o log de sensores ativo no HWiNFO")
    parser.add_argument("--hwinfo-column", default="CPU (Tctl/Tdie) [°C]", help="Nome exato da coluna da CPU em °C")
    parser.add_argument("--hwinfo-separator", choices=(",", ";"), default=";", help="Separador do CSV do HWiNFO")
    parser.add_argument("--hwinfo-time-format", default="%d.%m.%Y %H:%M:%S.%f",
                        help="Formato strptime das colunas de data e hora do CSV do HWiNFO")
    parser.add_argument("--check-thermal", action="store_true", help="Verifica a leitura e sai antes de criar ambientes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Use um arquivo de saída novo: {args.output}")
    experiment = Experiment.read(args.experiment)
    try:
        hwinfo = (HWiNFOLog(args.hwinfo_csv, args.hwinfo_separator, args.hwinfo_column, args.hwinfo_time_format)
                  if args.hwinfo_csv is not None else None)
        if args.check_thermal:
            if hwinfo is None and args.thermal_sample is None:
                raise ValueError("--check-thermal exige --hwinfo-csv ou --thermal-sample")
            thermal = ThermalMonitor(args.thermal_sample, hwinfo)
            thermal.check()
            print(f"{thermal.sensor} | leitura {thermal.initial_c:.1f} °C | pico {thermal.peak_c:.1f} °C")
            return
        experiment = replace(experiment, ppo=replace(
            experiment.ppo, n_envs=args.n_envs, transitions=args.transitions,
            rollout_steps=args.rollout_transitions, batch_size=args.batch_size, wall_seconds=args.max_wall_seconds,
        ))
        if experiment.ppo.scheduled_transitions != args.transitions:
            raise ValueError("Use um orçamento múltiplo do total por rollout para comparar os mesmos números de transições")
        report = benchmark(read_config_data(args.config), experiment, thermal_sample=args.thermal_sample, hwinfo=hwinfo)
    except ValueError as exc:
        parser.error(str(exc))
    except BenchmarkStop as exc:
        details = f"\n{exc.__cause__}" if exc.__cause__ is not None else ""
        parser.exit(2, f"Benchmark sem início de carga ({exc}). Confira a leitura do sensor da CPU.{details}\n")
    report.update(config=str(args.config), experiment_file=str(args.experiment))
    if __name__ == "__main__":
        command_seconds = perf_counter() - _command_started
        report.update(command_seconds=command_seconds, transitions_per_command_second=report["transitions"] / command_seconds)
    emit_report(report, args.output)
    if report["stop_reason"] != "transition_budget":
        parser.exit(2, f"Benchmark interrompido ({report['stop_reason']}).\n")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    main()
