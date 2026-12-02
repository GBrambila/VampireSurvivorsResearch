from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan
import torch

from scripts.ppo_experiment import _model_state
from vs_sim.config import load_config, read_config_data
from vs_sim.research.architecture import policy_options
from vs_sim.research.checkpoint import _file_digest, load_policy, read_checkpoint, save_checkpoint
from vs_sim.research.env import ResearchEnv
from vs_sim.research.evaluate import evaluate
from vs_sim.research.experiment import Experiment
from vs_sim.research.obstacle_migration import global_columns, global_input_weights, migrate
from vs_sim.research.obstacle_observation import OBSTACLE_RANGE_U
from vs_sim.research.playback import Playback
from vs_sim.research.policy_panel import policy_outputs
from vs_sim.research.train import _declared_model
from vs_sim.research.transfer import MovementPolicy


CONFIG = Path(__file__).resolve().parents[1] / "config"
V2 = CONFIG / "forest_rl_487s_fidelity_v2.json"


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    torch.set_num_threads(1)
    directory = tmp_path_factory.mktemp("obstacle-encoder")
    scenario = CONFIG / "forest_rl_487s_whip_relocation_v1.json"
    experiment = Experiment.read(CONFIG / "rl_ppo_487s_defensive_xp010_v1.json")
    experiment = replace(experiment, encoder_version=3, domain_randomization=None,
                         ppo=replace(experiment.ppo, n_envs=1))
    env = ResearchEnv(load_config(scenario), experiment.environment, encoder=experiment.encoder())
    alias, options = policy_options(experiment.ppo, experiment.encoder().specification(), encoder_version=3)
    try:
        model = PPO(alias, env, device="cpu", seed=17, n_steps=experiment.ppo.steps_per_env,
                    batch_size=experiment.ppo.batch_size, n_epochs=experiment.ppo.epochs,
                    learning_rate=experiment.ppo.learning_rate, gamma=experiment.ppo.gamma,
                    gae_lambda=experiment.ppo.gae_lambda, ent_coef=experiment.ppo.entropy_coefficient,
                    policy_kwargs=options)
        # Materializa momentos não nulos para todos os parâmetros em uma fixture descartável.
        sum(parameter.square().sum() for parameter in model.policy.parameters()).backward()
        model.policy.optimizer.step()
        model.num_timesteps, model._n_updates = 2048, 4
        origin = save_checkpoint(directory / "v3", model, read_config_data(scenario), experiment, 13)
    finally:
        env.close()
    before = tuple(_file_digest(origin / name) for name in ("manifest.json", "model.zip"))
    target = migrate(read_checkpoint(origin), directory / "v4")
    assert before == tuple(_file_digest(origin / name) for name in ("manifest.json", "model.zip"))
    return origin, target


def test_migration_keeps_every_old_weight_and_adam_moment(checkpoints):
    old, new = map(load_policy, checkpoints)
    assert new.experiment == replace(old.experiment, encoder_version=4)
    parent, child = old.checkpoint.manifest, new.checkpoint.manifest
    for key in ("scenario", "actions", "training_seed_cursor", "timesteps"):
        assert child[key] == parent[key]
    assert child["geometry_migration"]["parent_manifest_sha256"] == _file_digest(checkpoints[0] / "manifest.json")
    assert old.model._n_updates == new.model._n_updates == 4
    source, target = old.model.policy, new.model.policy
    legacy, added = global_columns(old.checkpoint.encoder, new.checkpoint.encoder)
    displaced = global_input_weights(source).keys()
    assert len(displaced) == 2
    assert source.optimizer.state_dict()["param_groups"] == target.optimizer.state_dict()["param_groups"]
    b = dict(target.named_parameters())
    for name, a in source.named_parameters():
        migrated = b[name]
        expected, actual = source.optimizer.state[a], target.optimizer.state[migrated]
        pairs = [(a, migrated), *((expected[key], actual[key]) for key in expected)]
        for original, current in pairs:
            if name in displaced and original.ndim == 2:
                torch.testing.assert_close(current[:, legacy], original, rtol=0, atol=0)
                assert not torch.count_nonzero(current[:, added])
            else:
                torch.testing.assert_close(current, original, rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        migrate(old.checkpoint, checkpoints[0])
    with pytest.raises(ValueError, match="encoder v3"):
        migrate(new.checkpoint, checkpoints[1].parent / "unsupported")


def test_expanded_policy_matches_and_the_new_inputs_can_learn(checkpoints):
    old, new = map(load_policy, checkpoints)
    envs = [ResearchEnv(load_config(V2), policy.experiment.environment, encoder=policy.checkpoint.encoder)
            for policy in (old, new)]
    inputs = []
    try:
        for env in envs:
            obs, _ = env.reset(seed=17)
            samples = [obs]
            for step in range(20):
                samples.append(env.step(1 + step % 8)[0])
            inputs.append(np.stack(samples))
    finally:
        for env in envs:
            env.close()
    before, after = [policy_outputs(loaded.model.policy, array, lambda: None)
                     for loaded, array in zip((old, new), inputs, strict=True)]
    for name in before:
        np.testing.assert_allclose(after[name], before[name], atol=2e-6, rtol=2e-6)
    assert (after["probs"].argmax(1) == before["probs"].argmax(1)).all()

    policy = new.model.policy
    policy.optimizer.zero_grad()
    obs = torch.from_numpy(inputs[1])
    actor, critic = policy.extract_features(obs)
    logits = policy.action_net(policy.mlp_extractor.forward_actor(actor))
    values = policy.value_net(policy.mlp_extractor.forward_critic(critic))
    (-logits.log_softmax(1)[:, 0].mean() + (values - 1).square().mean()).backward()
    _, added = global_columns(old.checkpoint.encoder, new.checkpoint.encoder)
    for weight in global_input_weights(policy).values():
        gradient = weight.grad[:, added]
        assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
    policy.optimizer.step()
    for weight in global_input_weights(policy).values():
        assert torch.count_nonzero(weight[:, added])


def test_existing_consumers_load_v4_with_explicit_physics_and_optional_sidecar(checkpoints):
    v4 = load_policy(checkpoints[1])
    checkpoint, experiment = v4.checkpoint, v4.experiment
    corrected = load_config(V2)
    encoder = checkpoint.encoder
    vec = DummyVecEnv([lambda: ResearchEnv(corrected, experiment.environment, encoder=encoder)])
    try:
        run = {"parent_timesteps": checkpoint.manifest["timesteps"], "transfer": "preserve",
               "source_model_state": _model_state(checkpoint)}
        restored = _declared_model(VecCheckNan(vec), experiment, checkpoint, run, False)
        assert restored.num_timesteps == 2048 and restored._n_updates == 4
        assert restored.predict(vec.reset())[0].shape == (1,)
    finally:
        vec.close()
    report = evaluate(corrected, replace(experiment.environment, horizon_s=.2), (2001,), references=(),
                      agent=v4.action, encoder=encoder)
    assert report["policies"]["ppo"]["episodes"][0]["termination"] == "horizon"
    playback = Playback(v4, seed=2001, config=corrected, checkpoint=checkpoints[1])
    playback.advance_frame(67)
    assert playback.last_action is not None and playback.episode.observe()["obstacle_clearance"]

    observation = {"kind": "ai_observation", "schema_version": 2, "base": {}, "perception": None}
    sidecar = {"version": 1, "range_u": OBSTACLE_RANGE_U, "walls": [OBSTACLE_RANGE_U] * 8}
    movement = MovementPolicy.load(checkpoints[1])
    unknown = movement.transform(observation, None)
    known = movement.transform(observation, None, obstacles=sidecar)
    _, added = global_columns(load_policy(checkpoints[0]).checkpoint.encoder, encoder)
    assert not unknown[list(added)].any()
    assert known[list(added[:8])].tolist() == [.5] * 8
    assert known[list(added[16:24])].tolist() == [1.0] * 8
    assert movement.decide(known).action == v4.action(known)
