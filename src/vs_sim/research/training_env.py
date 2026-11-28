"""Ambientes de coleta PPO e partições determinísticas das seeds de treino."""

from dataclasses import dataclass
from functools import partial
import signal
from time import perf_counter

import gymnasium as gym
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from ..config import SimConfig
from .env import ResearchEnv
from .experiment import Experiment, SeedPlan
from .performance import numeric_thread_limits


@dataclass(frozen=True)
class WorkerSeeds:
    origin: int
    cursors: tuple[int, ...]

    @property
    def total(self) -> int:
        return self.origin + sum(self.cursors)

    @classmethod
    def restore(cls, n_envs: int, manifest: dict | None = None) -> "WorkerSeeds":
        if manifest is None:
            return cls(0, (0,) * n_envs)
        total = manifest["training_seed_cursor"]
        execution = manifest.get("training_execution")
        if execution is not None:
            origin = execution["seed_origin_cursor"]
            cursors = tuple(execution["worker_episode_cursors"])
            if (type(origin) is not int or origin < 0 or len(cursors) != execution["n_envs"]
                    or any(type(cursor) is not int or cursor < 0 for cursor in cursors)
                    or origin + sum(cursors) != total):
                raise ValueError("Cursores de seeds dos ambientes incompatíveis com o manifesto")
            if len(cursors) == n_envs:
                return cls(origin, cursors)
        # Checkpoint legado ou repartição após uma mudança na quantidade de ambientes.
        return cls(total, (0,) * n_envs)


class TrainingSeeds(gym.Wrapper):
    """A posição de um ambiente na partição independe da duração dos vizinhos."""

    def __init__(self, env: ResearchEnv, plan: SeedPlan, origin: int, rank: int, stride: int, cursor: int):
        super().__init__(env)
        self.plan = plan
        self.start = origin + rank
        self.stride = stride
        self.seed_count = len(range(rank, plan.train_count, stride))
        self.cursor = cursor

    def reset(self, *, seed=None, options=None):
        seed = self.plan.training_seed(self.start + self.stride * (self.cursor % self.seed_count))
        self.cursor += 1
        return self.env.reset(seed=seed, options=options)


class _MeasuredEnv(gym.Wrapper):
    def reset(self, **kwargs):
        started = perf_counter()
        obs, info = self.env.reset(**kwargs)
        info["_reset_seconds"] = perf_counter() - started
        return obs, info

    def step(self, action):
        started = perf_counter()
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["_step_seconds"] = perf_counter() - started
        return obs, reward, terminated, truncated, info


def _make_env(config: SimConfig, experiment: Experiment, seeds: WorkerSeeds, rank: int, measure: bool) -> gym.Env:
    n_envs = experiment.ppo.n_envs
    if n_envs > 1:
        # O pai cuida da parada e da publicação de checkpoints.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, signal.SIG_IGN)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    simulation = ResearchEnv(config, experiment.environment)
    wrapper = Monitor(TrainingSeeds(simulation, experiment.seeds, seeds.origin, rank, n_envs, seeds.cursors[rank]))
    return _MeasuredEnv(wrapper) if measure else wrapper


class TrainingSubprocVecEnv(SubprocVecEnv):
    def __init__(self, factories, *, poll=None):
        self.poll = poll
        try:
            with numeric_thread_limits():
                super().__init__(factories, start_method="spawn")
        except BaseException:
            self.close()
            raise

    def step_wait(self):
        if self.poll is not None:
            for remote in self.remotes:
                while not remote.poll(0.05):
                    self.poll()
        return super().step_wait()

    def close(self, *, abort: bool = False) -> None:
        if getattr(self, "closed", False):
            return
        self.closed = True
        remotes = getattr(self, "remotes", ())
        workers = getattr(self, "processes", ())
        if abort:
            # A carga térmica tem precedência sobre terminar a decisão em curso.
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
        elif not getattr(self, "waiting", False):
            for remote in remotes:
                try:
                    remote.send(("close", None))
                except (OSError, EOFError):
                    pass
        for remote in (*remotes, *getattr(self, "work_remotes", ())):
            remote.close()
        # O EOF libera os filhos sem bloquear em respostas pendentes.
        deadline = perf_counter() + 3.0
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - perf_counter()))
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(timeout=1.0)
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()


def training_env(config: SimConfig, experiment: Experiment, seeds: WorkerSeeds, *,
                 measure: bool = False, poll=None) -> VecEnv:
    factories = [partial(_make_env, config, experiment, seeds, rank, measure)
                 for rank in range(experiment.ppo.n_envs)]
    if len(factories) == 1:
        return DummyVecEnv(factories)
    return TrainingSubprocVecEnv(factories, poll=poll)


def execution_settings(experiment: Experiment, env: VecEnv, origin: int) -> dict:
    ppo = experiment.ppo
    return {
        "device": "cpu", "n_envs": ppo.n_envs, "start_method": "spawn" if ppo.n_envs > 1 else None,
        "rollout_transitions": ppo.rollout_steps, "n_steps": ppo.steps_per_env,
        "batch_size": ppo.batch_size, "epochs": ppo.epochs,
        "torch_intraop_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "worker_numeric_threads": 1 if ppo.n_envs > 1 else None,
        "seed_origin_cursor": origin, "worker_episode_cursors": env.get_attr("cursor"),
    }
