"""Ambientes de coleta PPO e partições determinísticas das seeds de treino."""

from dataclasses import asdict, dataclass
from functools import partial
import signal
from time import perf_counter

import gymnasium as gym
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from ..config import SimConfig
from .domain_randomization import DomainRandomization, EnemyPhysics, domain_progress, empty_counts
from .env import ResearchEnv
from .experiment import Experiment, SeedPlan
from .performance import numeric_thread_limits


@dataclass(frozen=True)
class WorkerSeeds:
    origin: int
    cursors: tuple[int, ...]
    history: tuple[tuple[int, ...], ...] = ()

    @property
    def total(self) -> int:
        return self.origin + sum(self.cursors)

    @classmethod
    def restore(cls, n_envs: int, manifest: dict | None = None) -> "WorkerSeeds":
        if manifest is None:
            return cls(0, (0,) * n_envs)
        total = manifest["training_seed_cursor"]
        execution = manifest.get("training_execution")
        if execution is None:
            # Checkpoints legados registram apenas o avanço serial.
            return cls(total, (0,) * n_envs)
        origin = execution["seed_origin_cursor"]
        cursors = tuple(execution["worker_episode_cursors"])
        history = tuple(tuple(stage) for stage in execution.get("seed_partition_history", ()))
        if (type(origin) is not int or origin < 0 or len(cursors) != execution["n_envs"]
                or any(not stage or any(type(cursor) is not int or cursor < 0 for cursor in stage)
                       for stage in (*history, cursors))
                or sum(map(sum, history)) > origin):
            raise ValueError("Cursores de seeds dos ambientes incompatíveis com o manifesto")
        previous = cls(origin, cursors, history)
        if previous.total != total:
            raise ValueError("Cursores de seeds dos ambientes incompatíveis com o manifesto")
        if len(cursors) == n_envs:
            return previous
        return cls(total, (0,) * n_envs, (*history, cursors))

    def partitions(self, train_count: int) -> tuple[tuple[range, ...], ...]:
        """Reconstrói a ordem das seeds em faixas sem materializar o intervalo de treino."""
        if any(len(stage) > train_count for stage in (*self.history, self.cursors)):
            raise ValueError("Cada ambiente de treino precisa de pelo menos uma seed exclusiva")
        base = self.origin - sum(map(sum, self.history))
        cycles, offset = divmod(base, train_count)
        # Antes do primeiro histórico, a origem representa um prefixo serial legado.
        order = [(range(offset, train_count), cycles)]
        if offset:
            order.append((range(offset), cycles + 1))
        for stage in self.history:
            advanced = []
            partitions = _partition_seed_order(order, len(stage))
            for cursor, partition in zip(stage, partitions, strict=True):
                cycles, remaining = divmod(cursor, sum(len(indices) for indices, _ in partition))
                for indices, visits in partition:
                    # Além das voltas completas, só o prefixo da partição recebeu outro reset.
                    used, pending = indices[:remaining], indices[remaining:]
                    if used:
                        advanced.append((used, visits + cycles + 1))
                    if pending:
                        advanced.append((pending, visits + cycles))
                    remaining -= len(used)
            order = sorted(advanced, key=lambda item: (item[1], item[0].start))
        return tuple(tuple(indices for indices, _ in partition)
                     for partition in _partition_seed_order(order, len(self.cursors)))


def _partition_seed_order(order: list[tuple[range, int]], n_envs: int) -> list[list[tuple[range, int]]]:
    partitions = [[] for _ in range(n_envs)]
    offset = 0
    for indices, visits in order:
        for rank, partition in enumerate(partitions):
            assigned = indices[(rank - offset) % n_envs::n_envs]
            if assigned:
                partition.append((assigned, visits))
        offset += len(indices)
    return partitions


class TrainingSeeds(gym.Wrapper):
    """A posição de um ambiente na partição independe da duração dos vizinhos."""

    def __init__(self, env: ResearchEnv, plan: SeedPlan, partition: tuple[range, ...], cursor: int, *,
                 domain: DomainRandomization | None = None, origin: int = 0, rank: int = 0, track_episodes=False):
        super().__init__(env)
        self.plan = plan
        self.partition = partition
        self.seed_count = sum(map(len, partition))
        self.cursor = cursor
        self.domain = domain
        self.origin = origin
        self.rank = rank
        self.track_episodes = track_episodes
        self.domain_episode = None
        self.domain_counts = empty_counts() if domain is not None else None
        self._episode_counts = None

    def reset(self, *, seed=None, options=None):
        offset = self.cursor % self.seed_count
        for indices in self.partition:
            if offset < len(indices):
                scenario_seed = self.plan.training_seed(indices[offset])
                sampled = self.domain.sample(scenario_seed, self.origin, self.rank, self.cursor) if self.domain else None
                if sampled is not None:
                    options = {**(options or {}), "enemy_physics": sampled.physics}
                observation, info = self.env.reset(seed=scenario_seed, options=options)
                self.cursor += 1
                if sampled is not None:
                    self._episode_counts = self.domain_counts["original" if sampled.original else "varied"]
                    self._episode_counts["episodes_started"] += 1
                    self.domain_episode = asdict(sampled)
                    info["domain_episode"] = self.domain_episode
                return observation, info
            offset -= len(indices)
        raise RuntimeError("Cursor fora da partição de seeds do ambiente")

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.track_episodes:
            info["training_episode"] = (self.cursor - 1, self.domain_episode is None or self.domain_episode["original"])
        if self._episode_counts is not None:
            self._episode_counts["transitions"] += 1
            if terminated or truncated:
                self._episode_counts["episodes_completed"] += 1
                info["episode_metrics"]["domain_episode"] = self.domain_episode
        return observation, reward, terminated, truncated, info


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


def _make_env(config: SimConfig, experiment: Experiment, partition: tuple[range, ...], cursor: int,
              measure: bool, origin: int, rank: int, wrapper=None) -> gym.Env:
    n_envs = experiment.ppo.n_envs
    if n_envs > 1:
        # O pai cuida da parada e da publicação de checkpoints.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, signal.SIG_IGN)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    settings = experiment.environment
    simulation = ResearchEnv(config, settings, encoder=experiment.encoder())
    monitored = Monitor(TrainingSeeds(simulation, experiment.seeds, partition, cursor,
                                   domain=experiment.domain_randomization, origin=origin, rank=rank,
                                   track_episodes=bool(experiment.training_window_transitions)))
    env = _MeasuredEnv(monitored) if measure else monitored
    return env if wrapper is None else wrapper(env)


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
                 measure: bool = False, poll=None, wrapper=None) -> VecEnv:
    if experiment.encoder().defensive_geometry and config.contact_fidelity is None:
        raise ValueError("O encoder defensivo exige um cenário com fidelidade de contato")
    if len(seeds.cursors) != experiment.ppo.n_envs:
        raise ValueError("Quantidade de cursores de seeds incompatível com os ambientes de treino")
    if (domain := experiment.domain_randomization) is not None and domain.original_probability < 1.0:
        EnemyPhysics(domain.speed_range[1], domain.radius_range[1]).apply(config)
    partitions = seeds.partitions(experiment.seeds.train_count)
    factories = [partial(_make_env, config, experiment, partition, cursor, measure, seeds.origin, rank, wrapper)
                 for rank, (partition, cursor) in enumerate(zip(partitions, seeds.cursors, strict=True))]
    if len(factories) == 1:
        return DummyVecEnv(factories)
    return TrainingSubprocVecEnv(factories, poll=poll)


def execution_settings(experiment: Experiment, env: VecEnv, origin: int, *, previous_domain_counts=None) -> dict:
    ppo = experiment.ppo
    result = {
        "device": "cpu", "n_envs": ppo.n_envs, "start_method": "spawn" if ppo.n_envs > 1 else None,
        "rollout_transitions": ppo.rollout_steps, "n_steps": ppo.steps_per_env,
        "batch_size": ppo.batch_size, "epochs": ppo.epochs,
        "torch_intraop_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "worker_numeric_threads": 1 if ppo.n_envs > 1 else None,
        "seed_origin_cursor": origin, "worker_episode_cursors": env.get_attr("cursor"),
    }
    if experiment.domain_randomization is not None:
        totals = empty_counts()
        for counts in (previous_domain_counts or empty_counts(), *env.get_attr("domain_counts")):
            for kind, row in totals.items():
                for key in row:
                    row[key] += counts[kind][key]
        result["domain_randomization"] = domain_progress(totals, env.get_attr("domain_episode"))
    return result
