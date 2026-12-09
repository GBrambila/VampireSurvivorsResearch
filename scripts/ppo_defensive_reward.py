"""Recompensa experimental aplicada antes do Monitor do SB3."""

import gymnasium as gym

from .ppo_progressive_training import ContinuationEnv


class DamagePenalty(gym.Wrapper):
    def __init__(self, env, coefficient):
        super().__init__(env)
        self.coefficient = coefficient

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        term = -self.coefficient * info["hp_lost"]
        totals = self.unwrapped.episode.reward_components
        totals["damage_penalty"] = totals.get("damage_penalty", 0.0) + term
        info["reward_components"]["damage_penalty"] = term
        if terminated or truncated:
            metrics = info["episode_metrics"]
            metrics["reward_components"] = totals.copy()
            metrics["return"] = sum(totals.values())
        return obs, reward + term, terminated, truncated, info


class DefensiveWorker(ContinuationEnv):
    def __init__(self, env, *, coefficient):
        super().__init__(env)
        self.coefficient = coefficient
        if coefficient:
            seeded = env.env
            seeded.env = DamagePenalty(seeded.env, coefficient)

    def restore_continuation(self, payload):
        result = super().restore_continuation(payload)
        wrapper = self.env.env.env
        effective = wrapper.coefficient if isinstance(wrapper, DamagePenalty) else 0.0
        if effective != self.coefficient:
            raise ValueError("A recompensa da fronteira diverge do plano DEF-V1")
        return result
