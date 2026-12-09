from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.monitor import Monitor

from scripts.ppo_defensive_reward import DefensiveWorker


class RewardTape(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.encoder = SimpleNamespace(encode=np.asarray)

    def observe(self):
        return np.zeros(1, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.index = 0
        self.episode = SimpleNamespace(reward_components={"xp": 0.0}, observe=self.observe)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        lost, hp = ((12, 95), (0, 110))[self.index]
        self.index += 1
        done = self.index == 2
        totals = self.episode.reward_components
        totals["xp"] += .4
        info = {"hp_lost": lost, "hp": hp, "reward_components": {"xp": .4}}
        if done:
            info["episode_metrics"] = {"return": totals["xp"], "reward_components": totals.copy()}
        return np.zeros(1, dtype=np.float32), .4, done, False, info


def make_monitor():
    # Mesma ordem do treinador, Monitor -> wrapper de seeds -> ResearchEnv.
    seeded = gym.Wrapper(RewardTape())
    for field in ("rank", "origin", "partition", "plan", "domain"):
        setattr(seeded, field, None)
    return Monitor(seeded)


def test_damage_survives_healing_and_enters_monitor_and_terminal_metrics():
    worker = DefensiveWorker(make_monitor(), coefficient=.05)
    worker.reset(seed=7)
    _, first, _, _, info = worker.step(0)
    assert first == pytest.approx(-.2)
    assert info["reward_components"]["damage_penalty"] == pytest.approx(-.6)
    _, second, done, _, info = worker.step(0)
    assert second == .4 and done
    assert info["episode"]["r"] == pytest.approx(.2)
    assert info["episode_metrics"]["return"] == pytest.approx(.2)
    assert info["episode_metrics"]["reward_components"] == pytest.approx({"xp": .8, "damage_penalty": -.6})
    worker.reset(seed=7)
    assert worker.unwrapped.episode.reward_components == {"xp": 0.0}


def test_disabled_reward_preserves_native_monitor_and_step_exactly():
    native, wrapped = make_monitor(), DefensiveWorker(make_monitor(), coefficient=0.)
    for env in (native, wrapped):
        env.reset(seed=7)
    assert type(wrapped.env.env.env) is RewardTape
    for _ in range(2):
        current, base = wrapped.step(0), native.step(0)
        np.testing.assert_array_equal(current[0], base[0])
        if current[2]:
            del current[-1]["episode"]["t"]
            del base[-1]["episode"]["t"]
        assert current[1:] == base[1:]


def test_restored_damage_boundary_preserves_reward_and_checks_coefficient():
    before = DefensiveWorker(make_monitor(), coefficient=.05)
    before.reset(seed=7)
    before.step(0)
    payload = before.continuation_state()
    resumed = DefensiveWorker(make_monitor(), coefficient=.05)
    np.testing.assert_array_equal(resumed.restore_continuation(payload), before.unwrapped.observe())
    _, reward, done, _, info = resumed.step(0)
    assert reward == .4 and done
    assert info["episode"]["r"] == pytest.approx(.2)
    with pytest.raises(ValueError, match="recompensa da fronteira"):
        DefensiveWorker(make_monitor(), coefficient=0.).restore_continuation(payload)
