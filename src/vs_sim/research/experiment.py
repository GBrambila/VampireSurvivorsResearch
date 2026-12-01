"""Configuração reproduzível de um experimento e de seus conjuntos de seeds."""

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from .architecture import DEFAULT_ARCHITECTURE, observation_encoder, validate_architecture
from .domain_randomization import DomainRandomization
from .episode import EpisodeSettings


@dataclass(frozen=True)
class SeedPlan:
    train_start: int
    train_count: int
    development: tuple[int, ...]
    evaluation: tuple[int, ...]

    def __post_init__(self) -> None:
        if (type(self.train_start) is not int or type(self.train_count) is not int
                or self.train_start < 0 or self.train_count < 1
                or self.train_start + self.train_count > 2**32):
            raise ValueError("Intervalo de seeds de treino inválido")
        reserved = (*self.development, *self.evaluation)
        training = range(self.train_start, self.train_start + self.train_count)
        if (not self.development or not self.evaluation
                or any(type(seed) is not int or not 0 <= seed < 2**32 or seed in training for seed in reserved)
                or len(set(reserved)) != len(reserved)):
            raise ValueError("Seeds de desenvolvimento, avaliação e treino devem ser distintas")

    def training_seed(self, cursor: int) -> int:
        return self.train_start + cursor % self.train_count


@dataclass(frozen=True)
class PPOSettings:
    policy_seed: int
    transitions: int
    rollout_steps: int
    batch_size: int
    epochs: int
    hidden_layers: tuple[int, ...]
    learning_rate: float
    gamma: float
    gae_lambda: float
    entropy_coefficient: float
    wall_seconds: float
    checkpoint_rollouts: int
    n_envs: int = 1
    architecture: str = DEFAULT_ARCHITECTURE

    def __post_init__(self) -> None:
        validate_architecture(self.architecture)
        counts = (self.transitions, self.rollout_steps, self.batch_size, self.epochs, self.n_envs,
                  self.checkpoint_rollouts, *self.hidden_layers)
        if any(type(count) is not int or count < 1 for count in counts) or not self.hidden_layers:
            raise ValueError("Tamanhos, épocas e camadas do PPO devem ser inteiros positivos")
        if not 2 <= self.batch_size <= self.rollout_steps or self.rollout_steps % self.batch_size:
            raise ValueError("O minibatch deve dividir o rollout e conter ao menos duas transições")
        if self.rollout_steps % self.n_envs:
            raise ValueError("O total de transições por rollout deve ser divisível pelo número de ambientes")
        if self.transitions < self.rollout_steps:
            raise ValueError("O orçamento deve comportar ao menos um rollout")
        if type(self.policy_seed) is not int or not 0 <= self.policy_seed < 2**32:
            raise ValueError("Seed do PPO inválida")
        values = (self.learning_rate, self.gamma, self.gae_lambda, self.entropy_coefficient, self.wall_seconds)
        if (any(type(value) not in (int, float) or not isfinite(value) for value in values)
                or self.learning_rate <= 0 or not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1
                or self.entropy_coefficient < 0 or self.wall_seconds <= 0):
            raise ValueError("Taxa, desconto, entropia ou limite de tempo do PPO inválido")

    @property
    def scheduled_transitions(self) -> int:
        return self.transitions // self.rollout_steps * self.rollout_steps

    @property
    def steps_per_env(self) -> int:
        return self.rollout_steps // self.n_envs


@dataclass(frozen=True)
class Experiment:
    environment: EpisodeSettings
    seeds: SeedPlan
    ppo: PPOSettings
    evaluation_interval_seconds: float | None = None
    evaluation_timesteps: tuple[int, ...] = ()
    domain_randomization: DomainRandomization | None = None
    encoder_version: int | None = None
    evaluation_workers: int = 1
    save_interval_seconds: float | None = None
    stability_every_rollouts: int = 0
    training_window_transitions: int = 0
    panel_timesteps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.ppo.n_envs > self.seeds.train_count:
            raise ValueError("Cada ambiente de treino precisa de pelo menos uma seed exclusiva")
        shaping_gamma = self.environment.reward.hp_potential_v1_gamma
        if shaping_gamma is not None and shaping_gamma != self.ppo.gamma:
            raise ValueError("O potencial de HP precisa usar o mesmo gamma do PPO")
        interval = self.evaluation_interval_seconds
        if interval is not None and (type(interval) not in (float, int) or not isfinite(interval) or interval <= 0):
            raise ValueError("O intervalo de avaliação deve ser positivo e finito")
        steps = self.evaluation_timesteps
        if (any(type(step) is not int or step <= 0 for step in steps)
                or any(left >= right for left, right in zip(steps, steps[1:]))):
            raise ValueError("Os passos de avaliação devem ser inteiros positivos e crescentes")
        if steps and interval is None:
            raise ValueError("Marcos de avaliação exigem um treino acompanhado")
        if self.encoder_version is not None:
            self.encoder()
        if type(self.evaluation_workers) is not int or not 1 <= self.evaluation_workers <= 4:
            raise ValueError("Use entre um e quatro processos na avaliação")
        save = self.save_interval_seconds
        if save is not None and (interval is None or type(save) not in (float, int) or not isfinite(save) or save <= 0):
            raise ValueError("O intervalo de salvamento exige um treino acompanhado e um valor positivo e finito")
        if type(self.stability_every_rollouts) is not int or self.stability_every_rollouts < 0:
            raise ValueError("A cadência de métricas PPO deve ser um inteiro não negativo")
        window = self.training_window_transitions
        if type(window) is not int or window < 0 or window % self.ppo.rollout_steps or (window and interval is None):
            raise ValueError("A janela de coleta exige treino acompanhado e rollouts completos")
        panel = self.panel_timesteps
        if panel and (not window or tuple(sorted(set(panel))) != panel
                      or any(type(step) is not int or step < 0 for step in panel)
                      or any((step - panel[0]) % self.ppo.rollout_steps for step in panel)):
            raise ValueError("Os marcos do painel precisam ser crescentes e coincidir com rollouts completos")

    def encoder(self):
        return observation_encoder(self.ppo.architecture, self.environment.observation.common_limit,
                                   version=self.encoder_version)

    @classmethod
    def from_dict(cls, data: dict) -> "Experiment":
        seeds = dict(data["seeds"])
        for name in ("development", "evaluation"):
            seeds[name] = tuple(seeds[name])
        ppo = dict(data["ppo"])
        ppo["hidden_layers"] = tuple(ppo["hidden_layers"])
        domain = data.get("domain_randomization")
        return cls(EpisodeSettings.from_dict(data["environment"]), SeedPlan(**seeds), PPOSettings(**ppo),
                   data.get("evaluation_interval_seconds"), tuple(data.get("evaluation_timesteps", ())),
                   None if domain is None else DomainRandomization(**domain),
                   data.get("encoder_version"), data.get("evaluation_workers", 1),
                   data.get("save_interval_seconds"), data.get("stability_every_rollouts", 0),
                   data.get("training_window_transitions", 0), tuple(data.get("panel_timesteps", ())))

    @classmethod
    def read(cls, path: Path) -> "Experiment":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def emit_report(data: dict, path: Path | None) -> None:
    serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    if path is None:
        print(serialized)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
        print(f"Relatório salvo em {path}")
