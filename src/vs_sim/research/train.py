"""Treinamento PPO em CPU com orçamento e checkpoints reproduzíveis."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
import signal
from threading import current_thread, main_thread
from time import perf_counter
from uuid import uuid4

from .performance import limit_numeric_threads, peak_rss_bytes

if __name__ == "__main__":
    limit_numeric_threads()

import torch
from gymnasium.spaces import Box
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import update_learning_rate
from stable_baselines3.common.vec_env import VecCheckNan

from ..config import SimConfig, parse_config, read_config_data
from .architecture import ARCHITECTURES, policy_options, transfer_actor
from .checkpoint import (
    Checkpoint, _file_digest, load_checkpoint_model, load_policy, optimizer_sha256, read_checkpoint,
    runtime_versions, save_checkpoint,
)
from .contact_transfer import (
    TRANSFER_PLAN_FILE, long_horizon_plan, rebind_model, transfer_binding, transfer_plan, verify_transfer_binding,
)
from .development import evaluate_development
from .domain_randomization import DomainRandomization
from .episode import EpisodeSettings
from .evaluate import add_episode_quantiles, evaluate
from .experiment import Experiment, emit_report
from .monitoring import EXPERIMENT_PROGRESS, STATUS_FILE, RunJournal, atomic_json, published_checkpoint, read_status, writer_lock
from .policy_panel import FrozenPolicyPanel, preserve_training_rng
from .stability import adam_steps, effective_ppo, learning_rate_diagnostics, record_update, update_counts
from .thermal import ThermalMonitor, ThermalStop, add_thermal_arguments, thermal_from_args
from .training_env import TrainingSubprocVecEnv, WorkerSeeds, execution_settings, training_env
from .training_windows import TrainingWindows


class CpuRolloutBuffer(RolloutBuffer):
    """Reaproveita em CPU o lote independente que o SB3 já copia ao indexar."""

    def to_torch(self, array, copy=True):
        return super().to_torch(array, copy=False)


class TimedPPO(PPO):
    collection_seconds = 0.0
    optimization_seconds = 0.0
    stability_every = 0
    stability_path = None
    session_rollouts = 0
    update_transfer = None
    effective_ppo = None
    panel_timesteps = ()

    def _setup_model(self):
        if (self.device.type == "cpu" and isinstance(self.observation_space, Box)
                and self.rollout_buffer_class in (None, RolloutBuffer)):
            self.rollout_buffer_class = CpuRolloutBuffer
        super()._setup_model()

    def _excluded_save_params(self):
        excluded = [*super()._excluded_save_params(), "stability_path", "stability_every", "session_rollouts",
                    "update_transfer", "effective_ppo", "panel_timesteps"]
        if self.rollout_buffer_class is CpuRolloutBuffer:
            excluded.append("rollout_buffer_class")
        return excluded

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps) -> bool:
        started = perf_counter()
        try:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        finally:
            self.collection_seconds += perf_counter() - started

    def train(self) -> None:
        started = perf_counter()
        self.session_rollouts += 1
        sampled = self.stability_every and self.session_rollouts % self.stability_every == 0
        if self.update_transfer is not None:
            new = self.num_timesteps - self.update_transfer["parent_timesteps"]
            rollout = new // (self.n_steps * self.n_envs)
            sampled = (rollout <= 2 or self.num_timesteps in self.panel_timesteps
                       or (self.stability_every and rollout % self.stability_every == 0))
        try:
            with record_update(self, self.stability_path) if sampled else nullcontext():
                super().train()
        finally:
            self.optimization_seconds += perf_counter() - started


def _weights_sha256(model: PPO) -> str:
    digest = sha256()
    for key, value in sorted(model.policy.state_dict().items()):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Parâmetro ou buffer não finito: {key}")
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def _graceful_stop():
    requested = False

    def request_stop(signum, frame):
        nonlocal requested
        requested = True

    handlers = {}
    try:
        if current_thread() is main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                if sig := getattr(signal, name, None):
                    handlers[sig] = signal.signal(sig, request_stop)
        yield lambda: requested
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


class _RolloutStop(Exception):
    """Encerra o loop do SB3 entre rollouts, após a última otimização."""


class TrainingLog(BaseCallback):
    def __init__(self, output: Path, scenario: dict, experiment: Experiment, seeds: WorkerSeeds,
                 initial_step: int, started: float, reward_stage: dict | None, thermal: ThermalMonitor | None,
                 parallelism_change: dict | None, geometry_migration: dict | None = None, *,
                 previous_domain_counts: dict | None = None):
        super().__init__()
        self.output = output
        self.scenario = scenario
        self.experiment = experiment
        self.seeds = seeds
        self.initial_step = initial_step
        self.started = started
        self.reward_stage = reward_stage
        self.parallelism_change = parallelism_change
        self.geometry_migration = geometry_migration
        self.contact_transfer = None
        self.experiment_run = None
        self.previous_domain_counts = previous_domain_counts
        self.thermal = thermal
        self.deadline = started + experiment.ppo.wall_seconds
        self.episodes = []
        self.checkpoints = []
        self.checkpoint_step = None
        self.windows = None

    @property
    def origin(self):
        return self.experiment_run or self.contact_transfer

    def _poll_thermal(self) -> None:
        if self.thermal is not None:
            self.thermal.poll()

    def execution(self, model: PPO) -> dict:
        execution = execution_settings(self.experiment, model.get_env(), self.seeds.origin,
                                       previous_domain_counts=self.previous_domain_counts)
        if self.seeds.history:
            execution["seed_partition_history"] = [list(stage) for stage in self.seeds.history]
        execution.update(learning_rate_diagnostics(model))
        if model.update_transfer is not None:
            execution["effective_ppo"] = model.effective_ppo
            execution["updates"] = update_counts(model, model.update_transfer, check_tensors=True)
            _weights_sha256(model)
        return execution

    def _save(self, path: Path, model: PPO, **metadata) -> None:
        self._poll_thermal()
        execution = self.execution(model)
        if "domain_randomization" in execution and "development_evaluation" in metadata:
            metadata["development_evaluation"]["domain_randomization"] = execution["domain_randomization"]
        seed_cursor = self.seeds.origin + sum(execution["worker_episode_cursors"])
        published_experiment = self.experiment
        if self.experiment_run is not None and "initial_checkpoint" not in self.experiment_run:
            if model.num_timesteps != self.experiment_run["parent_timesteps"]:
                raise ValueError("O experimento precisa publicar sua referência inicial antes da primeira atualização")
            self.experiment_run["initial_checkpoint"] = path.relative_to(self.output).as_posix()
        if self.experiment_run is not None:
            published_experiment = replace(self.experiment, ppo=replace(
                self.experiment.ppo, transitions=self.experiment_run["new_transitions_budget"]))
        save_checkpoint(path, model, self.scenario, published_experiment, seed_cursor,
                        reward_stage=self.reward_stage, training_execution=execution,
                        parallelism_change=self.parallelism_change, geometry_migration=self.geometry_migration,
                        contact_transfer=self.contact_transfer, experiment_run=self.experiment_run, **metadata)
        self.checkpoints.append(str(path))
        self.checkpoint_step = model.num_timesteps

    def save(self) -> Path:
        path = self.output / "checkpoints" / f"step-{self.model.num_timesteps:08d}"
        self._save(path, self.model)
        print(f"Checkpoint salvo em {path}", flush=True)
        return path

    def _on_rollout_start(self) -> None:
        self._poll_thermal()
        steps = self.model.num_timesteps - self.initial_step
        ppo = self.experiment.ppo
        if steps and steps % (ppo.rollout_steps * ppo.checkpoint_rollouts) == 0:
            self.save()

    def _on_step(self) -> bool:
        self._poll_thermal()
        infos = self.locals["infos"]
        for rank, info in enumerate(infos):
            if self.windows is not None:
                new_total = self.model.num_timesteps - self.origin["parent_timesteps"]
                self.windows.record(new_total - len(infos) + rank + 1, rank, info)
            if "episode_metrics" in info:
                row = info["episode_metrics"]
                self.episodes.append(row)
                domain = ""
                if sample := row.get("domain_episode"):
                    physics = sample["physics"]
                    condition = "original" if sample["original"] else "variado"
                    domain = (f" | DR {condition} {sample['seed_origin_cursor']}/{sample['worker']}/"
                              f"{sample['episode_cursor']} velocidade x{physics['speed_multiplier']:.4f} "
                              f"raio x{physics['radius_multiplier']:.4f}")
                print(f"Passo {self.model.num_timesteps:>5} | seed {row['seed']} | "
                      f"{row['time_s']:.2f} s | XP {row['xp_collected']} | "
                      f"retorno {row['return']:.3f} | {row['termination']}{domain}", flush=True)
        return self._continue_rollout()

    def _on_rollout_end(self) -> None:
        self._poll_thermal()

    def _continue_rollout(self) -> bool:
        return perf_counter() < self.deadline


class DevelopmentTrainingLog(TrainingLog):
    def __init__(self, *args, config: SimConfig, journal: RunJournal, resume: Checkpoint | None, stop_requested,
                 previous_domain_counts: dict | None = None, session_started=None):
        super().__init__(*args, previous_domain_counts=previous_domain_counts)
        self.config = config
        self.journal = journal
        self.stop_requested = stop_requested
        previous = resume.manifest.get("development_evaluation", {}) if resume is not None else {}
        if resume is not None:
            previous = resume.manifest.get("training_progress", previous)
        self.seconds_before = previous.get("training_seconds", 0.0)
        self.clock_start_step = previous.get("clock_start_step", self.initial_step)
        self.overhead_seconds = 0.0
        self.development_seconds = 0.0
        self.last_eval_seconds = 0.0
        self.last_save_seconds = 0.0
        self.last_eval_step = self.initial_step
        self.encoder = self.experiment.encoder()
        self.previous_progress = previous
        self.session_started = session_started
        self.rollout_callback_seconds = 0.0
        self.panel = None
        track_schedule = resume is not None and (
            self.experiment.training_window_transitions or "experiment_run" in resume.manifest)
        if track_schedule and journal.state["recent"]:
            latest_eval = journal.state["recent"][-1]
            self.last_eval_step = latest_eval["timesteps"]
            self.last_eval_seconds = latest_eval["training_seconds"] - self.seconds_before

    def _save(self, path, model, **metadata):
        if self.windows is not None or self.experiment_run is not None:
            reference = metadata.get("development_evaluation") or metadata["training_progress"]
            progress = {key: reference[key] for key in ("timesteps", "training_seconds", "clock_start_step",
                                                       "target_step", "transitions_per_second", *EXPERIMENT_PROGRESS)}
            latest = self.journal.state["latest"]
            progress["previous_checkpoint"] = latest["checkpoint"] if latest else None
            if self.windows is not None:
                progress["collection_windows"] = self.windows.publication()
            if model.num_timesteps in self.experiment.panel_timesteps:
                if self.panel is None:
                    raise ValueError("O painel congelado é obrigatório no marco configurado")
                progress["policy_panel"] = self.panel.measure(model.policy)
            metadata["training_progress"] = progress
        super()._save(path, model, **metadata)
        if self.windows is not None:
            self.windows.published()
            if self.experiment.panel_timesteps and model.num_timesteps == self.experiment.panel_timesteps[-1]:
                self.panel = None

    def _continue_rollout(self) -> bool:
        # O lote em andamento ainda será usado na otimização após um pedido de parada.
        return True

    @property
    def training_seconds(self) -> float:
        return perf_counter() - self.started - self.overhead_seconds

    def _on_rollout_start(self) -> None:
        self._poll_thermal()
        seconds = self.training_seconds
        if self.stop_requested():
            raise _RolloutStop("interrupt")
        if seconds >= self.experiment.ppo.wall_seconds:
            raise _RolloutStop("wall_limit")
        completed = self.model.num_timesteps
        milestone = self._milestones(completed)
        periodic = seconds - self.last_eval_seconds >= self.experiment.evaluation_interval_seconds
        interval = self.experiment.save_interval_seconds
        save_due = interval is not None and seconds - self.last_save_seconds >= interval
        if self.experiment_run is not None and interval is None:
            ppo = self.experiment.ppo
            save_due = (completed - self.origin["parent_timesteps"]) % (ppo.checkpoint_rollouts * ppo.rollout_steps) == 0
        if completed > self.initial_step and (milestone or periodic):
            started = perf_counter()
            self.save_evaluated(self.model, "periodic", seconds)
            self.journal.set_status("training")
            self._record_rollout_overhead(started)
            if self.stop_requested():
                raise _RolloutStop("interrupt")
        elif completed > self.initial_step and (
                completed in self.experiment.panel_timesteps
                or save_due):
            started = perf_counter()
            progress = self._progress(self.model, seconds)
            directory = self._destination(completed)
            reference = {**progress, "checkpoint": directory.relative_to(self.output).as_posix(),
                         "phase": "checkpoint", "summary": None}
            self._save(directory, self.model, training_progress=progress)
            self.journal.record_checkpoint(reference)
            print(f"Checkpoint publicado em {directory}", flush=True)
            self.last_save_seconds = seconds
            self._record_rollout_overhead(started)

    def _record_rollout_overhead(self, started):
        elapsed = perf_counter() - started
        self.overhead_seconds += elapsed
        self.rollout_callback_seconds += elapsed

    def _milestones(self, completed: int) -> list[int]:
        return [step for step in self.experiment.evaluation_timesteps if self.last_eval_step < step <= completed]

    def _destination(self, timesteps: int) -> Path:
        directory = self.output / "checkpoints" / f"step-{timesteps:08d}"
        if directory.exists():
            directory = directory.with_name(f"{directory.name}-{uuid4().hex[:8]}")
        return directory

    def _progress(self, model: PPO, seconds: float) -> dict:
        timesteps = model.num_timesteps
        total_seconds = self.seconds_before + seconds
        rate = (timesteps - self.clock_start_step) / total_seconds if total_seconds > 0 else 0.0
        target = self.initial_step + self.experiment.ppo.scheduled_transitions
        progress = {"timesteps": timesteps, "training_seconds": total_seconds, "clock_start_step": self.clock_start_step,
                    "target_step": target, "transitions_per_second": rate}
        if self.windows is not None or self.experiment_run is not None:
            parent = self.origin["parent_timesteps"]
            new = timesteps - parent
            wall = self.previous_progress.get("wall_seconds", 0.0) + perf_counter() - self.session_started
            progress.update(
                new_transitions=new, inherited_transitions=parent, percent=100 * new / (target - parent),
                wall_seconds=wall, wall_transitions_per_second=new / wall if wall > 0 else 0.0,
                collection_seconds=self.previous_progress.get("collection_seconds", 0.0)
                + max(0.0, model.collection_seconds - self.rollout_callback_seconds),
                optimization_seconds=self.previous_progress.get("optimization_seconds", 0.0) + model.optimization_seconds,
                development_seconds=self.previous_progress.get("development_seconds", 0.0) + self.development_seconds,
                updates=update_counts(model, self.origin),
                thermal=self.thermal.summary() if self.thermal is not None else None,
            )
        return progress

    def save_evaluated(self, model: PPO, phase: str, seconds: float, *, reuse=None) -> Path:
        latest = self.journal.state["latest"]
        tracked = self.windows is not None or self.experiment_run is not None
        if (tracked and latest and latest["timesteps"] == model.num_timesteps
                and latest["summary"] is not None):
            return published_checkpoint(self.output, self.journal.state, "latest")
        self.journal.set_status("evaluating")
        started = perf_counter()
        if reuse is None:
            evaluation = evaluate_development(model.policy, self.config, self.experiment, self.encoder,
                                              self._poll_thermal, evaluate_serial=evaluate)
            evaluation_seconds = perf_counter() - started
        else:
            evaluation = reuse
            evaluation_seconds = 0.0
        self.development_seconds += evaluation_seconds
        result = evaluation["policies"]["ppo"]
        if tracked:
            add_episode_quantiles(result)
        summary = result["summary"]
        progress = self._progress(model, seconds)
        timesteps, total_seconds, rate = (progress[key] for key in ("timesteps", "training_seconds",
                                                                    "transitions_per_second"))
        directory = self._destination(timesteps)
        selected = self.journal.would_select(summary["return"]["mean"])
        row = {**result, **progress, "split": "development", "seeds": evaluation["seeds"],
               "settings": evaluation["settings"], "phase": phase, "checkpoint": directory.relative_to(self.output).as_posix(),
               "evaluation_seconds": evaluation_seconds, "selected_as_best": selected,
               "evaluation_workers": min(self.experiment.evaluation_workers, len(self.experiment.seeds.development))}
        for metric in ("worker_cpu_seconds", "sum_worker_peak_rss_bytes", "reused_initial_evaluation"):
            if metric in evaluation:
                row[metric] = evaluation[metric]
        if milestones := self._milestones(timesteps):
            row["milestones"] = milestones
        self._save(directory, model, development_evaluation=row)
        self.journal.record(row)
        self.last_eval_seconds = self.last_save_seconds = seconds
        self.last_eval_step = timesteps
        actions = " ".join(f"{name}={share:.0%}" for name, share in summary["action_frequencies"].items())
        label = {"initial": "inicial", "periodic": "periódica", "final": "final"}[phase]
        print(f"Avaliação {label} | {timesteps} transições | treino {total_seconds:.1f} s | {rate:.1f} trans./s\n"
              f"  Retorno {summary['return']['mean']:+.3f} | sobrevida média {summary['time_s']['mean']:.1f} s "
              f"(mediana {summary['time_s']['median']:.1f} s) | horizonte {summary['horizon_rate']:.0%}\n"
              f"  XP {summary['xp_collected']['mean']:.1f} | abates {summary['kills']['mean']:.1f} | "
              f"nível {summary['level']['mean']:.1f} | HP {summary['hp_remaining']['mean']:.1f} | {actions}\n"
              f"  {directory}{' (melhor)' if selected else ''}", flush=True)
        if progress := row.get("domain_randomization"):
            varied, original = (progress["counts"][kind] for kind in ("varied", "original"))
            print(f"  DR variado/original | episódios iniciados {varied['episodes_started']}/{original['episodes_started']} "
                  f"| concluídos {varied['episodes_completed']}/{original['episodes_completed']} "
                  f"| transições {varied['transitions']}/{original['transitions']}", flush=True)
        return directory


def _reuse_initial_evaluation(path, scenario, experiment, model, transfer):
    """Valida os episódios iniciais publicados antes de reutilizar o trabalho."""
    with preserve_training_rng():
        cp = read_checkpoint(path)
        historical = cp.manifest.get("contact_transfer", {})
        row = cp.manifest.get("development_evaluation", {})
        seeds = experiment.seeds.development
        if (row.get("phase") != "initial" or row.get("split") != "development"
                or cp.manifest.get("new_transitions") != 0 or row.get("timesteps") != model.num_timesteps
                or cp.manifest["scenario"] != scenario or cp.encoder.specification() != experiment.encoder().specification()
                or any(historical.get(key) != transfer[key] for key in (
                    "parent_manifest_sha256", "parent_model_sha256", "parent_weights_sha256"))
                or tuple(row.get("seeds", ())) != seeds or tuple(item["seed"] for item in row.get("episodes", ())) != seeds
                or EpisodeSettings.from_dict(row["settings"]) != experiment.environment
                or _weights_sha256(load_checkpoint_model(cp, PPO)) != _weights_sha256(model)):
            raise ValueError("A avaliação inicial arquivada diverge do cenário, da política ou do protocolo")
        return {"settings": row["settings"], "seeds": row["seeds"],
                "policies": {"ppo": {"summary": row["summary"], "episodes": row["episodes"]}},
                "reused_initial_evaluation": {"manifest_sha256": _file_digest(path / "manifest.json"),
                                              "model_sha256": cp.manifest["model_sha256"], "checkpoint": str(path)}}


def _resume_stage(scenario: dict, experiment: Experiment, resume: Checkpoint, new_reward_stage: bool,
                  allow_learning_rate_change: bool) -> dict | None:
    original = resume.experiment
    if experiment.ppo.architecture != original.ppo.architecture:
        raise ValueError("A arquitetura PPO deve coincidir com a do checkpoint")
    # A mudança de taxa mantém os cursores de seeds de cada ambiente.
    n_envs = experiment.ppo.n_envs if allow_learning_rate_change else original.ppo.n_envs
    learning_rate = original.ppo.learning_rate if allow_learning_rate_change else experiment.ppo.learning_rate
    comparable = replace(experiment, evaluation_interval_seconds=original.evaluation_interval_seconds,
                         evaluation_timesteps=original.evaluation_timesteps,
                         evaluation_workers=original.evaluation_workers, save_interval_seconds=original.save_interval_seconds,
                         stability_every_rollouts=original.stability_every_rollouts,
                         ppo=replace(experiment.ppo, transitions=original.ppo.transitions,
                                     wall_seconds=original.ppo.wall_seconds, n_envs=n_envs,
                                     learning_rate=learning_rate))
    if new_reward_stage:
        if experiment.environment.reward == original.environment.reward:
            raise ValueError("Uma nova etapa exige uma configuração de recompensa diferente")
        comparable = replace(comparable, environment=replace(comparable.environment, reward=original.environment.reward))
    if scenario != resume.manifest["scenario"] or comparable != original:
        raise ValueError("A retomada exige cenário, ambiente, seeds e hiperparâmetros compatíveis")
    if not new_reward_stage:
        return resume.manifest.get("reward_stage")
    return {
        "parent_checkpoint": str(resume.directory.resolve()), "parent_timesteps": resume.manifest["timesteps"],
        "parent_model_sha256": resume.manifest["model_sha256"],
        "parent_reward": asdict(original.environment.reward), "reward": asdict(experiment.environment.reward),
        "actor": "transferred", "critic": "reinitialized", "optimizer": "reinitialized",
    }


def train(scenario: dict, experiment: Experiment, output: Path, *, resume: Checkpoint | None = None,
          new_reward_stage: bool = False, allow_learning_rate_change: bool = False,
          thermal: ThermalMonitor | None = None, contact_optimizer: str | None = None,
          policy_panel: Path | None = None, reuse_initial_evaluation: Path | None = None,
          recover_initial_contact: bool = False, continue_long_horizon: bool = False,
          experiment_run: dict | None = None) -> dict:
    transferring = contact_optimizer is not None or continue_long_horizon
    declared = experiment_run is not None
    declared_resume = declared and "initial_checkpoint" in experiment_run
    if declared:
        if (transferring or new_reward_stage or allow_learning_rate_change or reuse_initial_evaluation is not None
                or experiment.evaluation_interval_seconds is None or thermal is None or not thermal.required
                or not output.is_dir()):
            raise ValueError("O experimento declarativo exige plano registrado, avaliação e proteção térmica estrita")
    elif resume is not None and "experiment_run" in resume.manifest:
        raise ValueError("Retome o experimento declarativo com scripts.ppo_experiment resume")
    if recover_initial_contact and (not transferring or not experiment.training_window_transitions
                                    or not output.is_dir() or not (output / STATUS_FILE).is_file()):
        raise ValueError("A recuperação inicial exige uma transferência da bateria em uma pasta existente")
    transfer = None
    if transferring:
        if resume is None or new_reward_stage or allow_learning_rate_change or experiment.evaluation_interval_seconds is None:
            raise ValueError("A transferência de contato exige origem, saída nova e desenvolvimento acompanhado")
        if continue_long_horizon:
            if contact_optimizer is not None or reuse_initial_evaluation is not None:
                raise ValueError("Horizonte longo preserva o Adam e exige avaliação inicial no novo ambiente")
            transfer = long_horizon_plan(scenario, experiment, resume, output, allow_existing=recover_initial_contact)
        else:
            transfer = transfer_plan(scenario, experiment, resume, output, contact_optimizer,
                                     allow_existing=recover_initial_contact)
    if new_reward_stage and (resume is None or output.exists()):
        raise ValueError("Uma nova etapa de recompensa exige um checkpoint e uma pasta de saída nova")
    if allow_learning_rate_change and (resume is None or new_reward_stage or output.exists()):
        raise ValueError("A alteração da taxa exige retomar um checkpoint em uma pasta de saída nova")
    if not declared and experiment.training_window_transitions and (resume is None or thermal is None or not thermal.required
            or not (transfer or (output.exists() and resume.manifest.get("contact_transfer")))):
        raise ValueError("As janelas exigem transferência de contato ou retomada na mesma run e proteção térmica")
    reward_stage = (_resume_stage(scenario, experiment, resume, new_reward_stage, allow_learning_rate_change)
                    if not declared and resume is not None and transfer is None else None)
    if thermal is not None:
        thermal.poll()
    if experiment.evaluation_interval_seconds is None:
        output.mkdir(parents=True, exist_ok=False)
        return _train(scenario, experiment, output, resume,
                      reward_stage=reward_stage, new_reward_stage=new_reward_stage, thermal=thermal)
    continuing = declared_resume if declared else not new_reward_stage and output.exists() and resume is not None
    if not continuing and not declared:
        output.mkdir(parents=True, exist_ok=False)
    elif continuing and not (output / STATUS_FILE).is_file():
        raise FileExistsError(f"Use uma pasta nova ou retome uma pasta de treino acompanhado: {output}")
    with writer_lock(output), _graceful_stop() as stop_requested:
        journal = RunJournal(output)
        if recover_initial_contact:
            verify_transfer_binding(output, transfer)
            if journal.state["latest"] is not None:
                raise ValueError("Use a retomada do checkpoint publicado")
        elif continuing and published_checkpoint(output, journal.state, "latest").resolve() != resume.directory.resolve():
            raise ValueError("Para retomar nesta pasta, use o checkpoint mais recente publicado")
        elif declared and not continuing and journal.state["latest"] is not None:
            raise ValueError("O experimento declarativo já publicou uma referência inicial")
        elif transfer is not None and experiment.training_window_transitions:
            atomic_json(output / TRANSFER_PLAN_FILE, transfer_binding(transfer))
        journal.set_status("starting")
        try:
            report = _train(scenario, experiment, output, resume, journal=journal, stop_requested=stop_requested,
                            reward_stage=reward_stage, new_reward_stage=new_reward_stage, thermal=thermal,
                            new_contact_transfer=transfer, policy_panel=policy_panel,
                            reuse_initial_evaluation=reuse_initial_evaluation, experiment_run=experiment_run,
                            declared_resume=declared_resume)
        except (Exception, KeyboardInterrupt) as exc:
            journal.set_status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
            raise
        reason = report["stop_reason"]
        interrupted = reason in ("interrupt", "thermal_limit", "sensor_unavailable")
        journal.set_status("interrupted" if interrupted else "completed", reason)
        return report


def _training_model(wrapped: VecCheckNan, experiment: Experiment, resume: Checkpoint | None,
                    new_reward_stage: bool, contact_transfer: dict | None = None) -> TimedPPO:
    ppo = experiment.ppo
    if resume is not None and not new_reward_stage:
        options = {}
        if experiment.training_window_transitions:
            options = dict(batch_size=ppo.batch_size, n_epochs=ppo.epochs, gamma=ppo.gamma,
                           gae_lambda=ppo.gae_lambda, ent_coef=ppo.entropy_coefficient)
        model = load_checkpoint_model(resume, TimedPPO, env=wrapped, force_reset=True,
                                      n_steps=ppo.steps_per_env, learning_rate=ppo.learning_rate, **options)
        if contact_transfer is not None:
            contact_transfer["parent_weights_sha256"] = _weights_sha256(model)
            contact_transfer["parent_ppo_updates"] = model._n_updates
            if contact_transfer.get("kind") in ("long_horizon_v1", "long_horizon_xp010_v1"):
                digest = optimizer_sha256(model)
                contact_transfer.update(parent_optimizer_sha256=digest, initial_optimizer_sha256=digest,
                                        parent_adam_steps=adam_steps(model, check_tensors=True))
            else:
                rebind_model(model, experiment, contact_transfer)
            if (_weights_sha256(model) != contact_transfer["parent_weights_sha256"]
                    or model.num_timesteps != contact_transfer["parent_timesteps"]
                    or model._n_updates != contact_transfer["parent_ppo_updates"]):
                raise ValueError("Pesos ou contadores do PPO divergiram na transferência de contato")
        else:
            # O state_dict do Adam restaura o lr salvo depois que o SB3 cria o schedule.
            update_learning_rate(model.policy.optimizer, ppo.learning_rate)
        if experiment.training_window_transitions:
            model.effective_ppo = effective_ppo(model, ppo)
            model.update_transfer = contact_transfer or resume.manifest["contact_transfer"]
            update_counts(model, model.update_transfer, check_tensors=True)
        return model

    source = load_policy(resume.directory) if resume is not None else None
    layout = experiment.encoder().specification()
    policy, kwargs = policy_options(ppo, layout, encoder_version=experiment.encoder_version)
    model = TimedPPO(
        policy, wrapped, device="cpu", seed=ppo.policy_seed, learning_rate=ppo.learning_rate,
        n_steps=ppo.steps_per_env, batch_size=ppo.batch_size, n_epochs=ppo.epochs, gamma=ppo.gamma,
        gae_lambda=ppo.gae_lambda, ent_coef=ppo.entropy_coefficient, policy_kwargs=kwargs,
    )
    if source is not None:
        transfer_actor(ppo.architecture, model.policy, source.model.policy)
        model.num_timesteps = source.model.num_timesteps
    return model


def _declared_model(wrapped, experiment, checkpoint, run, continuing):
    ppo = experiment.ppo
    actor_only = checkpoint is not None and not continuing and run["transfer"] == "actor_only"
    if checkpoint is None or actor_only:
        source = load_checkpoint_model(checkpoint, PPO) if actor_only else None
        model = _training_model(wrapped, experiment, None, False)
    else:
        model = load_checkpoint_model(
            checkpoint, TimedPPO, env=wrapped, force_reset=True, seed=ppo.policy_seed,
            n_steps=ppo.steps_per_env, batch_size=ppo.batch_size, n_epochs=ppo.epochs,
            gamma=ppo.gamma, gae_lambda=ppo.gae_lambda, ent_coef=ppo.entropy_coefficient,
            learning_rate=ppo.learning_rate,
        )
        source = model

    if not continuing:
        run.update(
            parent_weights_sha256=_weights_sha256(source) if source is not None else None,
            parent_optimizer_sha256=optimizer_sha256(source) if source is not None else None,
            parent_optimizer_without_lr_sha256=optimizer_sha256(source, ignore_lr=True) if source is not None else None,
            parent_ppo_updates=source._n_updates if source is not None else 0,
            parent_adam_steps=adam_steps(source, check_tensors=True, allow_empty=True) if source is not None else 0,
        )
        if source is not None and any(
                run[f"parent_{key}"] != run["source_model_state"][key]
                for key in ("weights_sha256", "optimizer_sha256", "ppo_updates", "adam_steps")):
            raise ValueError("O estado do checkpoint de origem diverge da configuração registrada")
        if actor_only:
            transfer_actor(ppo.architecture, model.policy, source.policy)
            model.num_timesteps, model._n_updates = source.num_timesteps, source._n_updates
        elif checkpoint is not None and run["transfer"] == "reset_optimizer":
            policy = model.policy
            policy.optimizer = policy.optimizer_class(policy.parameters(), lr=ppo.learning_rate, **policy.optimizer_kwargs)
        elif checkpoint is not None:
            update_learning_rate(model.policy.optimizer, ppo.learning_rate)
            if optimizer_sha256(model, ignore_lr=True) != run["parent_optimizer_without_lr_sha256"]:
                raise ValueError("A transferência alterou o Adam além do learning rate")

        run.update(initial_weights_sha256=_weights_sha256(model),
                   initial_optimizer_sha256=optimizer_sha256(model),
                   initial_optimizer_without_lr_sha256=optimizer_sha256(model, ignore_lr=True),
                   initial_adam_steps=adam_steps(model, check_tensors=True, allow_empty=True))
        if (model.num_timesteps != run["parent_timesteps"] or model._n_updates != run["parent_ppo_updates"]
                or (source is not None and not actor_only and run["initial_weights_sha256"] != run["parent_weights_sha256"])):
            raise ValueError("Pesos ou contadores divergiram na inicialização declarativa")
    else:
        update_learning_rate(model.policy.optimizer, ppo.learning_rate)
    model.effective_ppo = effective_ppo(model, ppo)
    model.update_transfer = run
    update_counts(model, run, check_tensors=True)
    return model


def _write_training_report(output: Path, report: dict, journal: RunJournal | None) -> dict:
    if journal is None:
        emit_report(report, output / "training.json")
        return report
    session = output / "sessions" / f"{report['timesteps_before']:08d}-{report['timesteps_after']:08d}-{uuid4().hex[:8]}.json"
    session.parent.mkdir(exist_ok=True)
    report["session_report"] = str(session)
    if journal.state["best"] is not None:
        report["best_checkpoint"] = str(published_checkpoint(output, journal.state, "best"))
    atomic_json(session, report)
    atomic_json(output / "training.json", report)
    print(f"Treino encerrado ({report['stop_reason']}) | relatório salvo em {session}", flush=True)
    return report


def _train(scenario: dict, experiment: Experiment, output: Path, resume: Checkpoint | None,
           *, reward_stage: dict | None, new_reward_stage: bool, thermal: ThermalMonitor | None,
           journal: RunJournal | None = None, stop_requested=None, new_contact_transfer: dict | None = None,
           policy_panel: Path | None = None, reuse_initial_evaluation: Path | None = None,
           experiment_run: dict | None = None, declared_resume: bool = False) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = parse_config(scenario)
    ppo = experiment.ppo
    seeds = WorkerSeeds.restore(ppo.n_envs, resume.manifest if resume is not None else None)
    previous_domain_counts = None
    if resume is not None and experiment.domain_randomization is not None and (experiment_run is None or declared_resume):
        previous_domain_counts = resume.manifest["training_execution"]["domain_randomization"]["counts"]
    initial_step = resume.manifest["timesteps"] if resume is not None else 0
    previous = resume.experiment.ppo if resume is not None else ppo
    geometry_migration = resume.manifest.get("geometry_migration") if resume is not None else None
    contact_transfer = None if experiment_run is not None else (
        new_contact_transfer or (resume.manifest.get("contact_transfer") if resume is not None else None))
    parallelism_change = None
    if previous.n_envs != ppo.n_envs:
        parallelism_change = {
            "timesteps": initial_step, "from_n_envs": previous.n_envs, "to_n_envs": ppo.n_envs,
            "from_n_steps": previous.steps_per_env, "to_n_steps": ppo.steps_per_env,
            "rollout_transitions": ppo.rollout_steps,
        }
        print(f"Retomada em {initial_step} transições | ambientes {previous.n_envs} → {ppo.n_envs} | "
              f"{ppo.steps_per_env} passos por ambiente, {ppo.rollout_steps} por rollout", flush=True)
    session_started = perf_counter()
    vec = model = callback = interruption = None
    try:
        vec = training_env(config, experiment, seeds, poll=thermal.poll if thermal is not None else None)
        if thermal is not None:
            thermal.poll()
        wrapped = VecCheckNan(vec, raise_exception=True, warn_once=False)
        if experiment_run is not None:
            model = _declared_model(wrapped, experiment, resume, experiment_run, declared_resume)
        else:
            model = (_training_model(wrapped, experiment, resume, new_reward_stage, new_contact_transfer)
                     if new_contact_transfer is not None else _training_model(wrapped, experiment, resume, new_reward_stage))
        model.collection_seconds = 0.0
        model.optimization_seconds = 0.0
        model.stability_every = experiment.stability_every_rollouts
        model.stability_path = output / "ppo-stability.jsonl"
        model.panel_timesteps = experiment.panel_timesteps
        weights_before = _weights_sha256(model)
        initial_step = model.num_timesteps
        started = perf_counter()
        log_args = (output, scenario, experiment, seeds, initial_step, started, reward_stage, thermal,
                    parallelism_change, geometry_migration)
        if journal is None:
            callback = TrainingLog(*log_args, previous_domain_counts=previous_domain_counts)
        else:
            fresh_stage = new_reward_stage or new_contact_transfer or (experiment_run is not None and not declared_resume)
            callback = DevelopmentTrainingLog(*log_args, config=config, journal=journal,
                                              resume=None if fresh_stage else resume,
                                              stop_requested=stop_requested,
                                              previous_domain_counts=previous_domain_counts, session_started=session_started)
        callback.contact_transfer = contact_transfer
        callback.experiment_run = experiment_run
        if experiment.training_window_transitions:
            parent = callback.origin["parent_timesteps"]
            previous_windows = callback.previous_progress.get("collection_windows")
            callback.windows = TrainingWindows(config.waves, ppo.n_envs, experiment.training_window_transitions,
                                               initial_step - parent, previous_windows)
            first_panel = initial_step + 1 if not fresh_stage else initial_step
            if any(first_panel <= step <= initial_step + ppo.scheduled_transitions for step in experiment.panel_timesteps):
                if policy_panel is None:
                    raise ValueError("Informe o caminho do painel congelado para publicar os marcos")
                with preserve_training_rng():
                    if experiment_run is not None:
                        baseline = model
                        if declared_resume:
                            reference = read_checkpoint(output / experiment_run["initial_checkpoint"])
                            baseline = load_checkpoint_model(reference, PPO)
                        encoder = experiment.encoder()
                        expected = experiment_run["initial_weights_sha256"]
                    else:
                        origin = resume if new_contact_transfer is not None else read_checkpoint(Path(contact_transfer["parent_checkpoint"]))
                        if (origin.manifest["model_sha256"] != contact_transfer["parent_model_sha256"]
                                or _file_digest(origin.directory / "manifest.json") != contact_transfer["parent_manifest_sha256"]):
                            raise ValueError("A origem do painel diverge da transferência")
                        baseline = model if new_contact_transfer is not None else load_checkpoint_model(origin, PPO)
                        encoder = origin.encoder
                        expected = contact_transfer["parent_weights_sha256"]
                    if _weights_sha256(baseline) != expected:
                        raise ValueError("O checkpoint de referência do painel diverge dos pesos de origem")
                    callback.panel = FrozenPolicyPanel(policy_panel, encoder, baseline.policy, callback._poll_thermal)
                    del baseline
        if journal is not None:
            if journal.state["latest"] is None:
                reuse = (_reuse_initial_evaluation(reuse_initial_evaluation, scenario, experiment, model, contact_transfer)
                         if reuse_initial_evaluation is not None else None)
                callback.save_evaluated(model, "initial", 0.0, reuse=reuse)
            journal.set_status("training")
            callback.started = perf_counter()
        stop_reason = "transition_budget"
        ran_learn = journal is None or not stop_requested()
        if ran_learn:
            hook = model.policy.optimizer.register_step_pre_hook(lambda *_: thermal.poll()) if thermal is not None else None
            try:
                model.learn(total_timesteps=ppo.scheduled_transitions, callback=callback,
                            reset_num_timesteps=resume is None)
            except _RolloutStop as exc:
                stop_reason = str(exc)
            finally:
                if hook is not None:
                    hook.remove()
        else:
            stop_reason = "interrupt"
        if thermal is not None:
            thermal.poll()
        training_seconds = callback.training_seconds if journal is not None else perf_counter() - started
        transitions = model.num_timesteps - initial_step
        if journal is None and transitions < ppo.scheduled_transitions:
            stop_reason = "wall_limit"
        logged = model.logger.name_to_value if ran_learn else {}
        last_losses = {name: float(value) for name, value in logged.items() if name.startswith("train/")}
        if model.update_transfer is not None and "train/explained_variance" in last_losses:
            if not isfinite(last_losses["train/explained_variance"]):
                # Variância do alvo igual a zero torna esta estatística indefinida.
                last_losses["train/explained_variance"] = None
        if any(not isfinite(value) for value in last_losses.values() if value is not None):
            raise FloatingPointError("O PPO produziu métricas de otimização não finitas")
        weights_after = _weights_sha256(model)
        final = callback.save_evaluated(model, "final", training_seconds) if journal is not None else callback.save()
        wall = perf_counter() - started if journal is not None else training_seconds
        execution = callback.execution(model)
        report = {
            "experiment": asdict(experiment), "versions": runtime_versions(), "training_execution": execution,
            "resume": str(resume.directory) if resume is not None else None,
            "timesteps_before": initial_step, "timesteps_after": model.num_timesteps,
            "transitions": transitions, "requested_transitions": ppo.transitions,
            "scheduled_transitions": ppo.scheduled_transitions, "stop_reason": stop_reason,
            "ended_by_wall_limit": stop_reason == "wall_limit", "training_seconds": training_seconds,
            "wall_seconds": wall, "optimization_seconds": model.optimization_seconds,
            "collection_seconds_including_callbacks": model.collection_seconds,
            "development_evaluation_seconds": callback.development_seconds if journal is not None else 0.0,
            "session_seconds_before_worker_close": perf_counter() - session_started,
            "transitions_per_second": transitions / training_seconds if training_seconds > 0 else 0.0,
            "peak_rss_bytes": peak_rss_bytes(),
            "policy_sha256_before": weights_before, "policy_sha256_after": weights_after,
            "weights_changed": weights_before != weights_after, "last_training_metrics": last_losses,
            "episodes": callback.episodes, "training_seed_cursor": seeds.origin + sum(execution["worker_episode_cursors"]),
            "checkpoints": callback.checkpoints, "checkpoint": str(final),
        }
        if reward_stage is not None:
            report["reward_stage"] = reward_stage
        if parallelism_change is not None:
            report["parallelism_change"] = parallelism_change
        if geometry_migration is not None:
            report["geometry_migration"] = geometry_migration
        if contact_transfer is not None:
            report["contact_transfer"] = contact_transfer
            report["new_transitions"] = model.num_timesteps - contact_transfer["parent_timesteps"]
        if experiment_run is not None:
            report["experiment_run"] = experiment_run
            report["new_transitions"] = model.num_timesteps - experiment_run["parent_timesteps"]
            report["thermal"] = {**thermal.summary(), "source": str(thermal.source)}
        if model.update_transfer is not None:
            report["progress"] = callback._progress(model, training_seconds)
        return _write_training_report(output, report, journal)
    except ThermalStop as exc:
        interruption = exc
    finally:
        if isinstance(vec, TrainingSubprocVecEnv) and interruption is not None:
            vec.close(abort=True)
        elif vec is not None:
            vec.close()

    # Os processos já foram fechados. Só referenciamos checkpoints completos.
    checkpoint = resume.directory if resume is not None else None
    checkpoint_step = resume.manifest["timesteps"] if resume is not None else None
    checkpoints = callback.checkpoints if callback is not None else []
    if journal is not None and journal.state["latest"] is not None:
        checkpoint = published_checkpoint(output, journal.state, "latest")
        checkpoint_step = journal.state["latest"]["timesteps"]
    elif checkpoints:
        checkpoint = Path(checkpoints[-1])
        checkpoint_step = callback.checkpoint_step
    stopped_at = model.num_timesteps if model is not None else initial_step
    report = {
        "experiment": asdict(experiment), "versions": runtime_versions(), "stop_reason": str(interruption),
        "timesteps_before": initial_step, "timesteps_after": stopped_at, "transitions": stopped_at - initial_step,
        "wall_seconds": perf_counter() - session_started,
        "optimization_seconds": model.optimization_seconds if model is not None else 0.0,
        "resume": str(resume.directory) if resume is not None else None,
        "checkpoint": str(checkpoint) if checkpoint is not None else None, "checkpoint_timesteps": checkpoint_step,
        "uncheckpointed_transitions": stopped_at - (checkpoint_step if checkpoint_step is not None else initial_step),
        "checkpoints": checkpoints, "thermal": {**thermal.summary(), "source": str(thermal.source)},
    }
    if parallelism_change is not None:
        report["parallelism_change"] = parallelism_change
    if geometry_migration is not None:
        report["geometry_migration"] = geometry_migration
    if contact_transfer is not None:
        report["contact_transfer"] = contact_transfer
        report["new_transitions"] = stopped_at - contact_transfer["parent_timesteps"]
    if experiment_run is not None:
        report["experiment_run"] = experiment_run
        report["new_transitions"] = stopped_at - experiment_run["parent_timesteps"]
    return _write_training_report(output, report, journal)


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina PPO headless no perfil explícito")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Cenário explícito para iniciar um treino")
    source.add_argument("--resume", type=Path, help="Checkpoint local para continuar o treinamento")
    source.add_argument("--transfer-contact-from", type=Path, help="Checkpoint V2-G histórico para uma nova run v3")
    source.add_argument("--continue-long-horizon-from", type=Path, help="Checkpoint defensivo para iniciar ou continuar a etapa de 487 s")
    parser.add_argument("--contact-profile", type=Path, help="Calibração de contato aplicada ao cenário de origem")
    parser.add_argument("--contact-optimizer", choices=("preserve", "reset"), help="Política explícita de transferência do Adam")
    parser.add_argument("--policy-panel", type=Path, help="Diretório do painel congelado nos marcos diagnósticos")
    parser.add_argument("--reuse-initial-evaluation", type=Path, help="Checkpoint com avaliação inicial equivalente")
    parser.add_argument("--recover-initial-contact", action="store_true", help="Retoma uma inicialização sem checkpoint")
    parser.add_argument("--experiment", type=Path, help="JSON do experimento junto com --config")
    parser.add_argument("--domain-randomization", type=Path, help="JSON opcional de variação física para treino novo")
    parser.add_argument("--output", type=Path, help="Diretório da execução. Opcional ao retomar um treino acompanhado")
    parser.add_argument("--new-reward-stage", action="store_true",
                        help="Transfere só o ator de --resume para uma saída nova com outra recompensa")
    parser.add_argument("--transitions", type=int, help="Teto adicional de transições, arredondado para rollouts completos")
    parser.add_argument("--architecture", choices=ARCHITECTURES, help="Arquitetura PPO em um treino novo")
    parser.add_argument("--learning-rate", type=float,
                        help="Taxa constante em treino novo ou ao retomar em uma pasta de saída nova")
    parser.add_argument("--n-envs", type=int, choices=(1, 2, 4, 8),
                        help="Ambientes de coleta em treino novo ou na retomada. Mantém o rollout total")
    parser.add_argument("--rollout-transitions", type=int, help="Transições totais por rollout em um treino novo")
    parser.add_argument("--batch-size", type=int, help="Tamanho do minibatch em um treino novo")
    parser.add_argument("--max-wall-seconds", type=float, help="Limite de tempo real desta execução")
    parser.add_argument("--eval-interval-seconds", type=float, help="Tempo de treino entre avaliações de desenvolvimento")
    parser.add_argument("--eval-timesteps", nargs="+", type=int,
                        help="Passos acumulados para avaliar ao completar o rollout, além da avaliação por tempo")
    parser.add_argument("--horizon", type=float, help="Horizonte ativo ao iniciar um treino")
    parser.add_argument("--smoke", action="store_true", help="Executa dois rollouts curtos e verifica atualização")
    add_thermal_arguments(parser)
    args = parser.parse_args()

    long_horizon = args.continue_long_horizon_from is not None
    transferring = args.transfer_contact_from is not None or long_horizon
    if transferring and (args.experiment is None or args.output is None):
        parser.error("A transferência exige --experiment e --output")
    if args.transfer_contact_from is not None and args.contact_optimizer is None:
        parser.error("--transfer-contact-from exige --contact-optimizer")
    if long_horizon and args.contact_optimizer is not None:
        parser.error("--continue-long-horizon-from preserva o Adam")
    if not transferring and (args.contact_profile is not None or args.contact_optimizer is not None):
        parser.error("As opções de transferência exigem --transfer-contact-from")
    if args.new_reward_stage and (args.resume is None or args.experiment is None or args.output is None):
        parser.error("--new-reward-stage exige --resume, --experiment e --output")
    retune = args.resume is not None and args.learning_rate is not None
    if retune and (args.output is None or args.output.exists() or args.new_reward_stage):
        parser.error("--learning-rate exige --resume e --output com pasta nova em uma retomada normal")
    resume = None
    if transferring:
        if args.smoke or args.domain_randomization is not None or args.horizon is not None:
            parser.error("A transferência define o experimento de destino explicitamente no JSON")
        resume = read_checkpoint(args.continue_long_horizon_from if long_horizon else args.transfer_contact_from)
        if args.contact_profile is None:
            if not long_horizon or resume.experiment.environment.horizon_s != 487:
                parser.error("Informe --contact-profile para expandir ou corrigir o cenário de origem")
            scenario = resume.manifest["scenario"]
        else:
            scenario = read_config_data(args.contact_profile, contact_base=resume.manifest["scenario"])
        experiment = Experiment.read(args.experiment)
    elif args.resume is not None:
        if args.smoke or any(value is not None
                             for value in (args.horizon, args.rollout_transitions, args.batch_size, args.architecture,
                                           args.domain_randomization)):
            parser.error("A retomada reutiliza o cenário, horizonte e hiperparâmetros do checkpoint")
        resume_path = args.resume
        if (resume_path / STATUS_FILE).is_file():
            args.output = args.output if args.output is not None else resume_path
            resume_path = published_checkpoint(resume_path, read_status(resume_path), "latest")
        resume = read_checkpoint(resume_path)
        scenario, experiment = resume.manifest["scenario"], resume.experiment
        if args.experiment is not None:
            experiment = Experiment.read(args.experiment)
    else:
        if args.experiment is None:
            parser.error("--config exige --experiment")
        scenario, experiment = read_config_data(args.config), Experiment.read(args.experiment)
        if args.domain_randomization is not None:
            experiment = replace(experiment, domain_randomization=DomainRandomization.read(args.domain_randomization))
        if args.horizon is not None:
            experiment = replace(experiment, environment=replace(experiment.environment, horizon_s=args.horizon))
    if args.output is None:
        parser.error("Informe --output ou retome uma pasta de treino acompanhado")
    ppo = experiment.ppo
    overrides = {}
    if args.smoke:
        overrides.update(transitions=128, rollout_steps=64, batch_size=32, epochs=2,
                         checkpoint_rollouts=1, wall_seconds=min(ppo.wall_seconds, 60))
    if args.transitions is not None:
        overrides["transitions"] = args.transitions
    elif args.resume is not None and not args.new_reward_stage:
        target = resume.manifest.get("training_progress", resume.manifest.get("development_evaluation", {})).get("target_step")
        if target is not None:
            remaining = target - resume.manifest["timesteps"]
            if remaining < ppo.rollout_steps:
                parser.error("O orçamento restante não comporta outro rollout. Use --transitions para ampliá-lo.")
            overrides["transitions"] = remaining
    for name, value in (("n_envs", args.n_envs), ("rollout_steps", args.rollout_transitions),
                        ("batch_size", args.batch_size), ("wall_seconds", args.max_wall_seconds),
                        ("learning_rate", args.learning_rate), ("architecture", args.architecture)):
        if value is not None:
            overrides[name] = value
    if args.resume is not None:
        overrides.setdefault("n_envs", resume.experiment.ppo.n_envs)
    try:
        experiment = replace(
            experiment, ppo=replace(ppo, **overrides),
            evaluation_interval_seconds=(experiment.evaluation_interval_seconds if args.eval_interval_seconds is None
                                         else args.eval_interval_seconds),
            evaluation_timesteps=(experiment.evaluation_timesteps if args.eval_timesteps is None
                                  else tuple(args.eval_timesteps)),
        )
        thermal = thermal_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        report = train(scenario, experiment, args.output, resume=resume, new_reward_stage=args.new_reward_stage,
                       allow_learning_rate_change=retune, contact_optimizer=args.contact_optimizer,
                       thermal=thermal if thermal.source is not None or thermal.required else None,
                       policy_panel=args.policy_panel, reuse_initial_evaluation=args.reuse_initial_evaluation,
                       recover_initial_contact=args.recover_initial_contact, continue_long_horizon=long_horizon)
    except ThermalStop as exc:
        parser.exit(2, f"Parada antes do treino ({exc}).\n")
    if report["stop_reason"] in ("thermal_limit", "sensor_unavailable"):
        checkpoint = report["checkpoint"] or "interrupção antes do primeiro checkpoint"
        parser.exit(2, f"Parada térmica ({report['stop_reason']}) | {checkpoint}\n")
    if args.smoke and not report["weights_changed"]:
        raise SystemExit("O smoke test não executou atualização dos parâmetros")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    main()
