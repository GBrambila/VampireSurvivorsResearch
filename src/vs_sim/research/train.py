"""Treinamento PPO em CPU com orçamento e checkpoints reproduzíveis."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan

from ..config import parse_config, read_config_data
from .checkpoint import Checkpoint, read_checkpoint, runtime_versions, save_checkpoint
from .env import ResearchEnv
from .experiment import Experiment, SeedPlan, emit_report
from .performance import peak_rss_bytes


class TrainingSeeds(gym.Wrapper):
    """Mantém a sequência de episódios independente do RNG das ações do PPO."""

    def __init__(self, env: ResearchEnv, plan: SeedPlan, cursor: int):
        super().__init__(env)
        self.plan = plan
        self.cursor = cursor

    def reset(self, *, seed=None, options=None):
        seed = self.plan.training_seed(self.cursor)
        self.cursor += 1
        return self.env.reset(seed=seed, options=options)


class TimedPPO(PPO):
    optimization_seconds = 0.0

    def train(self) -> None:
        started = perf_counter()
        super().train()
        self.optimization_seconds += perf_counter() - started


def _weights_sha256(model: PPO) -> str:
    digest = sha256()
    for key, value in sorted(model.policy.state_dict().items()):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Parâmetro ou buffer não finito: {key}")
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class TrainingLog(BaseCallback):
    def __init__(self, output: Path, scenario: dict, experiment: Experiment, seed_env: TrainingSeeds,
                 initial_step: int, started: float):
        super().__init__()
        self.output = output
        self.scenario = scenario
        self.experiment = experiment
        self.seed_env = seed_env
        self.initial_step = initial_step
        self.started = started
        self.deadline = started + experiment.ppo.wall_seconds
        self.episodes = []
        self.checkpoints = []

    def save(self) -> Path:
        path = self.output / "checkpoints" / f"step-{self.model.num_timesteps:08d}"
        save_checkpoint(path, self.model, self.scenario, self.experiment, self.seed_env.cursor)
        self.checkpoints.append(str(path))
        print(f"Checkpoint salvo em {path}", flush=True)
        return path

    def _on_rollout_start(self) -> None:
        steps = self.model.num_timesteps - self.initial_step
        ppo = self.experiment.ppo
        if steps and steps % (ppo.rollout_steps * ppo.checkpoint_rollouts) == 0:
            self.save()

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode_metrics" in info:
                row = info["episode_metrics"]
                self.episodes.append(row)
                print(f"Passo {self.model.num_timesteps:>5} | seed {row['seed']} | "
                      f"{row['time_s']:.2f} s | XP {row['xp_collected']} | "
                      f"retorno {row['return']:.3f} | {row['termination']}", flush=True)
        return perf_counter() < self.deadline


def train(scenario: dict, experiment: Experiment, output: Path, *, resume: Checkpoint | None = None) -> dict:
    if resume is not None:
        original = resume.experiment
        comparable = replace(experiment, ppo=replace(experiment.ppo, transitions=original.ppo.transitions,
                                                     wall_seconds=original.ppo.wall_seconds))
        if scenario != resume.manifest["scenario"] or comparable != original:
            raise ValueError("A retomada só admite alterar os orçamentos de transições e tempo")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = parse_config(scenario)
    ppo = experiment.ppo
    cursor = resume.manifest["training_seed_cursor"] if resume is not None else 0
    simulation = ResearchEnv(config, experiment.environment)
    seed_env = TrainingSeeds(simulation, experiment.seeds, cursor)
    wrapped = VecCheckNan(DummyVecEnv([lambda: Monitor(seed_env)]), raise_exception=True, warn_once=False)
    output.mkdir(parents=True, exist_ok=False)
    try:
        if resume is None:
            model = TimedPPO(
                "MlpPolicy", wrapped, device="cpu", seed=ppo.policy_seed, learning_rate=ppo.learning_rate,
                n_steps=ppo.rollout_steps, batch_size=ppo.batch_size, n_epochs=ppo.epochs, gamma=ppo.gamma,
                gae_lambda=ppo.gae_lambda, ent_coef=ppo.entropy_coefficient,
                policy_kwargs={"net_arch": {"pi": list(ppo.hidden_layers), "vf": list(ppo.hidden_layers)}},
            )
        else:
            model = TimedPPO.load(resume.model_path, env=wrapped, device="cpu", force_reset=True)
            if model.num_timesteps != resume.manifest["timesteps"]:
                raise ValueError("Contador do modelo incompatível com o manifesto")
        model.optimization_seconds = 0.0
        weights_before = _weights_sha256(model)
        initial_step = model.num_timesteps
        started = perf_counter()
        callback = TrainingLog(output, scenario, experiment, seed_env, initial_step, started)
        model.learn(total_timesteps=ppo.transitions, callback=callback, reset_num_timesteps=resume is None)
        wall = perf_counter() - started
        last_losses = {name: float(value) for name, value in model.logger.name_to_value.items()
                       if name.startswith("train/")}
        if any(not isfinite(value) for value in last_losses.values()):
            raise FloatingPointError("O PPO produziu métricas de otimização não finitas")
        weights_after = _weights_sha256(model)
        final = callback.save()
        transitions = model.num_timesteps - initial_step
        report = {
            "experiment": asdict(experiment), "versions": runtime_versions(),
            "resume": str(resume.directory) if resume is not None else None,
            "timesteps_before": initial_step, "timesteps_after": model.num_timesteps,
            "transitions": transitions, "requested_transitions": ppo.transitions,
            "ended_by_wall_limit": transitions < ppo.transitions,
            "wall_seconds": wall, "optimization_seconds": model.optimization_seconds,
            "transitions_per_second": transitions / wall, "peak_rss_bytes": peak_rss_bytes(),
            "policy_sha256_before": weights_before, "policy_sha256_after": weights_after,
            "weights_changed": weights_before != weights_after, "last_training_metrics": last_losses,
            "episodes": callback.episodes, "training_seed_cursor": seed_env.cursor,
            "checkpoints": callback.checkpoints, "checkpoint": str(final),
        }
        emit_report(report, output / "training.json")
        return report
    finally:
        wrapped.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina PPO headless no perfil explícito")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Cenário explícito para iniciar um treino")
    source.add_argument("--resume", type=Path, help="Checkpoint local para continuar o treinamento")
    parser.add_argument("--experiment", type=Path, help="JSON do experimento junto com --config")
    parser.add_argument("--output", type=Path, required=True, help="Diretório novo para relatórios e checkpoints")
    parser.add_argument("--transitions", type=int, help="Orçamento adicional, múltiplo do tamanho do rollout")
    parser.add_argument("--max-wall-seconds", type=float, help="Limite de tempo real desta execução")
    parser.add_argument("--horizon", type=float, help="Horizonte ativo ao iniciar um treino")
    parser.add_argument("--smoke", action="store_true", help="Executa dois rollouts curtos e verifica atualização")
    args = parser.parse_args()

    resume = None
    if args.resume is not None:
        if args.experiment is not None or args.smoke or args.horizon is not None:
            parser.error("A retomada reutiliza o cenário, horizonte e hiperparâmetros do checkpoint")
        resume = read_checkpoint(args.resume)
        scenario, experiment = resume.manifest["scenario"], resume.experiment
    else:
        if args.experiment is None:
            parser.error("--config exige --experiment")
        scenario, experiment = read_config_data(args.config), Experiment.read(args.experiment)
        if args.horizon is not None:
            experiment = replace(experiment, environment=replace(experiment.environment, horizon_s=args.horizon))
    ppo = experiment.ppo
    if args.smoke:
        ppo = replace(ppo, transitions=128, rollout_steps=64, batch_size=32, epochs=2,
                      checkpoint_rollouts=1, wall_seconds=min(ppo.wall_seconds, 60))
    if args.transitions is not None:
        ppo = replace(ppo, transitions=args.transitions)
    if args.max_wall_seconds is not None:
        ppo = replace(ppo, wall_seconds=args.max_wall_seconds)
    report = train(scenario, replace(experiment, ppo=ppo), args.output, resume=resume)
    if args.smoke and not report["weights_changed"]:
        raise SystemExit("O smoke test não executou atualização dos parâmetros")


if __name__ == "__main__":
    main()
