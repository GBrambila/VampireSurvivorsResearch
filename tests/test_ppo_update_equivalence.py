from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan

from scripts import diagnose_ppo_update_equivalence as pilot
from scripts.diagnose_ppo_update_equivalence import (
    RolloutCapture, compare_updates, copy_rollout, model_state, restore_rng, rng_state, verify_evaluation, verify_rollout,
)
from scripts.ppo_update_trace import UpdateTrace, adam_bias_scale
from vs_sim.config import load_config, read_config_data
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE, policy_options
from vs_sim.research.checkpoint import load_checkpoint_model, read_checkpoint, save_checkpoint
from vs_sim.research.domain_randomization import DomainRandomization
from vs_sim.research.env import ResearchEnv
from vs_sim.research.episode import EpisodeSettings, RewardWeights, hp_potential
from vs_sim.research.experiment import Experiment, PPOSettings, SeedPlan
from vs_sim.research.monitoring import atomic_json, published_checkpoint, read_status
from vs_sim.research.observation import ObservationOptions
from vs_sim.research.obstacle_migration import global_columns, global_input_weights
from vs_sim.research.encoder import Encoder
from vs_sim.research.stability import effective_ppo
from vs_sim.research.train import TimedPPO
from vs_sim.research.training_env import TrainingSeeds, WorkerSeeds, execution_settings


PROFILE = Path(__file__).resolve().parents[1] / "config/forest_rl_487s_fidelity_v2.json"
GAMMA = 0.9998


class ThreeEndings(gym.Env):
    def __init__(self, rank, encoder, settings):
        self.rank, self.encoder, self.settings = rank, encoder, settings
        self.observation_space = gym.spaces.Box(-1.0, 1.0, encoder.shape, np.float32)
        self.action_space = gym.spaces.Discrete(9)
        fields = encoder.groups["global"].fields
        self.hp_col = next(i for i, (name, _) in enumerate(fields) if name == "hp_fraction")
        self.hp_mask = len(fields) + self.hp_col
        self.cursor = -1

    def _obs(self):
        vector = np.zeros(self.encoder.shape, np.float32)
        vector[:2] = (self.rank / 10, self.i / 10)
        vector[self.hp_col] = self.hp
        vector[self.hp_mask] = 1
        return vector

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.cursor += 1
        self.i, self.hp = 0, 1.0
        return self._obs(), {"domain_episode": {"worker": self.rank, "episode_cursor": self.cursor,
                                                 "original": self.rank != 1, "scenario_seed": 1000 + self.rank}}

    def step(self, action):
        old = self.hp
        self.i += 1
        terminated = self.rank == 1 and self.i == 2
        truncated = self.rank == 0 and self.i == 2
        self.hp = 0.0 if terminated else 0.4 if truncated else 0.9
        upgrade = self.rank == 2 and self.i == 1
        ticks = 2 if upgrade else 4
        xp = int(action) % 3
        weights = self.settings.reward
        terms = {"survival": weights.survival_per_second * ticks / 60, "xp": weights.raw_xp * xp,
                 "death": -weights.death_penalty * terminated,
                 "hp_potential": GAMMA * (0.0 if terminated else hp_potential(self.hp)) - hp_potential(old)}
        info = {"action": int(action), "termination": "death" if terminated else "horizon" if truncated else None,
                "training_episode": (self.cursor, self.rank != 1), "reward_components": terms, "ticks": ticks,
                "active_s": ticks / 60, "xp_collected": xp, "upgrades": ["fixture"] if upgrade else []}
        return self._obs(), sum(terms.values()), terminated, truncated, info


def test_capture_reconciles_rewards_gae_resets_and_worker_order(tmp_path):
    torch.set_num_threads(1)
    encoder = Encoder(2, version=4)
    settings = EpisodeSettings(reward=RewardWeights(hp_potential_v1_gamma=GAMMA))
    vec = DummyVecEnv([lambda rank=rank: ThreeEndings(rank, encoder, settings) for rank in range(3)])
    model = TimedPPO("MlpPolicy", VecCheckNan(vec), n_steps=3, batch_size=3, n_epochs=1,
                     gamma=GAMMA, device="cpu", seed=71, policy_kwargs={"net_arch": [8]})
    model.set_logger(configure(str(tmp_path), []))
    tape = RolloutCapture(vec, lambda: None)
    try:
        _, callback = model._setup_learn(9, callback=tape)
        callback.on_training_start({}, {})
        assert model.collect_rollouts(model.env, callback, model.rollout_buffer, model.n_steps)
        callback.on_training_end()
        arrays, report = verify_rollout(model, tape, encoder, settings, lambda: None)
        assert report["transitions_by_domain"] == {"nominal": 6, "varied": 3}
        assert report["terminations"] == {"horizon": 1, "death": 1} and report["terminal_bootstraps"] == 1
        assert report["short_decisions"] == report["upgraded_decisions"] == 1
        np.testing.assert_array_equal(arrays["terminal_indices"], [[1, 0], [1, 1]])
        assert arrays["bootstrap"][1, 1] == 0
        assert not np.array_equal(arrays["terminal_observations"][0], arrays["reset_observations"][0])
        model.rollout_buffer.actions[0, 1, 0] = (model.rollout_buffer.actions[0, 1, 0] + 1) % 9
        with pytest.raises(AssertionError, match="Ações no buffer"):
            verify_rollout(model, tape, encoder, settings, lambda: None)
    finally:
        vec.close()


@pytest.fixture
def models(tmp_path):
    torch.set_num_threads(1)
    saved_rng = rng_state()
    settings = EpisodeSettings(observation=ObservationOptions(common_limit=2))
    ppo = PPOSettings(71, 8, 8, 4, 2, (8,), 2.5e-5, GAMMA, 0.95, 0.01, 60, 8, n_envs=2,
                      architecture=GEOMETRY_ARCHITECTURE)
    exp = Experiment(settings, SeedPlan(1000, 20, (2001,), (3001,)), ppo, encoder_version=4)
    encoder = exp.encoder()
    old_cols, added_cols = global_columns(Encoder(2, version=3), encoder)
    config = load_config(PROFILE)
    partitions = WorkerSeeds.restore(2).partitions(exp.seeds.train_count)
    vec = DummyVecEnv([lambda partition=partition: TrainingSeeds(ResearchEnv(config, settings, encoder=encoder),
                                                               exp.seeds, partition, 0) for partition in partitions])
    policy, kwargs = policy_options(ppo, encoder.specification(), encoder_version=4)
    try:
        local = TimedPPO(policy, vec, device="cpu", seed=ppo.policy_seed, learning_rate=ppo.learning_rate,
                         n_steps=4, batch_size=4, n_epochs=2, gamma=GAMMA, ent_coef=0.01, policy_kwargs=kwargs)
        local.set_logger(configure(str(tmp_path / "local"), []))
        local.effective_ppo = effective_ppo(local, ppo)
        with torch.no_grad():
            global_parameters = {id(p) for p in global_input_weights(local.policy).values()}
            for param in local.policy.parameters():
                state = {"step": torch.tensor(175856.0), "exp_avg": torch.full_like(param, 1e-4),
                         "exp_avg_sq": torch.full_like(param, 1e-6)}
                if id(param) in global_parameters:
                    param[:, list(added_cols)] = 0
                    for key in ("exp_avg", "exp_avg_sq"):
                        state[key][:, list(added_cols)] = 0
                local.policy.optimizer.state[param] = state
        source = save_checkpoint(tmp_path / "original", local, read_config_data(PROFILE), exp, 0)
        checkpoint = read_checkpoint(source)
        reference = load_checkpoint_model(checkpoint, PPO)
        reference.set_logger(configure(str(tmp_path / "stock"), []))
        rng = np.random.default_rng(71)
        with torch.no_grad():
            for i in range(4):
                obs = rng.uniform(-0.8, 0.8, (2, *encoder.shape)).astype(np.float32)
                actions = torch.tensor([i, i + 1])
                values, log_prob, _ = local.policy.evaluate_actions(torch.from_numpy(obs), actions)
                local.rollout_buffer.add(obs, actions.numpy(), np.array([0.1, 0.2]), np.full(2, i == 0), values, log_prob)
            local.rollout_buffer.compute_returns_and_advantage(torch.zeros(2), np.array([True, True]))
        local.num_timesteps = 8
        yield SimpleNamespace(local=local, reference=reference, checkpoint=checkpoint, old_cols=old_cols, added_cols=added_cols)
    finally:
        vec.close()
        restore_rng(saved_rng)


def test_every_minibatch_matches_stock_ppo_and_adam_survives_load(models, tmp_path):
    local, reference, checkpoint = models.local, models.reference, models.checkpoint
    result = compare_updates(local, reference, checkpoint, tmp_path, lambda: None)
    assert result["identical"] and result["first_difference"] is None
    assert result["local_after"]["adam_steps"] == 175860
    assert len(result["local_steps"]) == 4 and result["local_stability"]["optimizer_steps_sampled"] == 4
    first = result["local_steps"][0]
    assert first["global_columns"] and first["max_abs_ratio_minus_one"] < 1e-5
    for metric in first["global_columns"].values():
        assert metric["v4"]["weight_before"]["nonzero"] == 0
        assert metric["bias_correction"]["same_moments_epsilon_negligible_ratio"] == pytest.approx(np.sqrt(10))

    assert verify_evaluation(local, checkpoint, local.env, lambda: None)["passed"]
    saved = save_checkpoint(tmp_path / "published", local, checkpoint.manifest["scenario"], checkpoint.experiment, 0)
    assert model_state(load_checkpoint_model(read_checkpoint(saved), PPO)) == model_state(local)
    with (saved / "model.zip").open("ab") as model_file:
        model_file.write(b"fixture")
    with pytest.raises(ValueError, match="Hash do modelo"):
        read_checkpoint(saved)


def test_temporary_publication_produces_a_readable_monitor(models, tmp_path):
    local, source = models.local, models.checkpoint
    exp = replace(source.experiment, domain_randomization=DomainRandomization(13, 0.5, (0.8, 1.2), (0.8, 1.2)))
    seeds = WorkerSeeds.restore(exp.ppo.n_envs, source.manifest)
    scenario = source.manifest["scenario"]
    vec = DummyVecEnv([
        lambda rank=rank, partition=partition: TrainingSeeds(
            ResearchEnv(source.config, exp.environment, encoder=source.encoder), exp.seeds, partition,
            seeds.cursors[rank], domain=exp.domain_randomization, origin=seeds.origin, rank=rank,
        )
        for rank, partition in enumerate(seeds.partitions(exp.seeds.train_count))
    ])
    scratch = tmp_path / "round-trip"
    scratch.mkdir()
    try:
        initial = save_checkpoint(tmp_path / "source-with-dr", models.reference, scenario, exp, seeds.total,
                                  training_execution=execution_settings(exp, vec, seeds.origin))
        vec.reset()
        for _ in range(exp.ppo.steps_per_env):
            vec.step(np.zeros(exp.ppo.n_envs, dtype=int))
        local.set_env(vec)
        published = pilot.publish_copy(local, read_checkpoint(initial), seeds, scratch, SimpleNamespace(poll=lambda: None))
        monitor = read_status(scratch)
        assert monitor["status"] == "starting"
        assert published_checkpoint(scratch, monitor, "latest") == published.directory
        assert monitor["latest"]["timesteps"] == published.manifest["timesteps"] == local.num_timesteps
        assert published.manifest["training_seed_cursor"] == seeds.total + exp.ppo.n_envs
        assert model_state(load_checkpoint_model(published, PPO)) == model_state(local)
    finally:
        vec.close()


def test_publication_failure_keeps_completed_results(tmp_path, monkeypatch):
    def broken_publication(path, destination, thermal, progress, archive):
        destination.mkdir()
        artifact = destination / "updates.json"
        atomic_json(artifact, {"identical": True})
        progress("evaluation", identical=True, adam_steps_compared=32, artifacts={"updates.json": str(artifact)})
        progress("publication", evaluation={"passed": True})
        raise ValueError("Formato de monitor PPO incompatível")

    monkeypatch.setattr(pilot, "audit_checkpoint", broken_publication)
    report = {"checkpoints": []}
    with pytest.raises(ValueError, match="Formato de monitor PPO incompatível"):
        pilot.audit_with_progress(Path("step-00000000"), tmp_path, None, report)
    saved, = json.loads((tmp_path / "results.json").read_bytes())["checkpoints"]
    assert saved["status"] == "failed" and saved["stage"] == "publication"
    assert saved["identical"] and saved["adam_steps_compared"] == 32 and saved["evaluation"]["passed"]
    assert json.loads(Path(saved["artifacts"]["updates.json"]).read_bytes()) == {"identical": True}


def test_first_divergence_identifies_misaligned_log_prob(models):
    local, reference = models.local, models.reference
    copy_rollout(local.rollout_buffer, reference.rollout_buffer)
    local.rollout_buffer.log_probs[0, 0] += 0.25
    state = rng_state()
    stock = UpdateTrace(reference, models.old_cols, models.added_cols, lambda: None)
    stock.run()
    restore_rng(state)
    actual = UpdateTrace(local, models.old_cols, models.added_cols, lambda: None, reference=stock)
    actual.run()
    first = actual.first_difference
    step = next(row["step"] for row in actual.rows if 0 in row["indices"])
    assert (first["step"], first["stage"], first["tensor"]) == (step, "batch", "old_log_prob")
    assert first["max_abs"] == pytest.approx(0.25)


def test_inherited_adam_bias_for_first_update_with_zero_moments():
    group = (0.9, 0.999)
    ratio = adam_bias_scale(175_857, group) / adam_bias_scale(1, group)
    assert ratio == pytest.approx(np.sqrt(10))
