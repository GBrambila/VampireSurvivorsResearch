"""Adaptador Gymnasium para o experimento de movimentação."""

import gymnasium as gym
import numpy as np

from ..config import SimConfig
from ..rl import Action
from .domain_randomization import ORIGINAL_PHYSICS
from .encoder import Encoder
from .episode import Episode, EpisodeSettings


class ResearchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: SimConfig, settings: EpisodeSettings, *, seed: int = 1, encoder: Encoder | None = None):
        super().__init__()
        self.encoder = encoder if encoder is not None else Encoder(settings.observation.common_limit)
        self.episode = Episode(config, settings, seed=seed, defensive_geometry=self.encoder.defensive_geometry,
                               obstacle_clearance=self.encoder.obstacle_clearance)
        if self.encoder.groups["common"].rows != settings.observation.common_limit:
            raise ValueError("A cota do encoder diverge da observação do ambiente")
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=self.encoder.shape, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(Action))

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        actual_seed = seed if seed is not None else int(self.np_random.integers(2**32))
        physics = (options or {}).get("enemy_physics", ORIGINAL_PHYSICS)
        self.episode.reset(actual_seed, physics=physics)
        return self.encoder.encode(self.episode.observe()), {"seed": actual_seed}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        reward, terminated, truncated, info = self.episode.step(action)
        return self.encoder.encode(self.episode.observe()), reward, terminated, truncated, info
