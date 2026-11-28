from dataclasses import asdict, replace
import json
from math import hypot
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("stable_baselines3")

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor
import torch
from torch import nn

from vs_sim.config import experimental_config_path, load_config, read_config_data
from vs_sim.research.architecture import policy_options, transfer_actor
from vs_sim.research.checkpoint import load_policy
from vs_sim.research.contract import PASSIVE_TYPES, WHIP_TYPE
from vs_sim.research.deep_sets import ContextualDeepSetsExtractor, DeepSetsExtractor
from vs_sim.research.encoder import Encoder
from vs_sim.research.env import ResearchEnv
from vs_sim.research.experiment import Experiment
from vs_sim.research.train import TimedPPO, main, train
from vs_sim.rl import Action


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = Experiment.read(ROOT / "config" / "rl_ppo.json")
SET_ARCHITECTURES = ("deep_sets", "deep_sets_contextual")


@pytest.fixture(scope="module", autouse=True)
def numeric_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _policy(encoder, architecture="deep_sets"):
    settings = replace(EXPERIMENT.ppo, architecture=architecture)
    _, kwargs = policy_options(settings, encoder.specification())
    space = spaces.Box(-1, 1, shape=encoder.shape, dtype=np.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings.policy_seed)
        return ActorCriticPolicy(space, spaces.Discrete(len(Action)), lambda _: settings.learning_rate, **kwargs)


def _enemy(index, *, boss=False, unknown_distance=False):
    x, y = (index + 1) / 100, (-1) ** index / 10
    if unknown_distance:
        x = y = None
    return {"xy_u": [x, y], "distance_u": None if unknown_distance else hypot(x, y),
            "hp": index + 1, "velocity_u_s": [None, -0.5], "boss": boss}


def _synthetic(encoder, common=3, priority=3, gems=4, *, unknown_distance=False):
    return encoder.encode({
        "kind": "ai_observation", "schema_version": 2,
        "base": {"time": {"phase_s": 15}, "player": {"hp": 100}},
        "perception": {
            "population": {"complete": True},
            "enemies": [_enemy(i, unknown_distance=unknown_distance) for i in range(common)],
            "priority_enemies": [_enemy(i + 1, boss=True) for i in range(priority)],
            "resources": {"gems": {"complete": True, "pins": [
                {"xy_u": [i / 20, 0.25], "value_raw": i + 1} for i in range(gems)
            ]}},
            "regions": [{"index": 0, "enemy_count": common}, {"index": 7, "enemy_count": priority, "gem_count": gems}],
            "context": {
                "weapons": [{"type_raw": WHIP_TYPE, "whip_native_remaining_s": 0.5}],
                "whip_geometry_estimate": {"rectangles": [
                    {"center_xy_u": [1, 0], "size_u": [0.8, 0.4]},
                    {"center_xy_u": [-1, 0.2], "size_u": [0.7, 0.4]},
                ]},
                "passives": [{"type_raw": PASSIVE_TYPES["AmountCharm"], "level": 2}],
            },
        },
    })


def _outputs(policy, observations):
    tensor = torch.as_tensor(observations)
    return policy.get_distribution(tensor).distribution.probs, policy.predict_values(tensor)


def _permute(encoder, observations, groups):
    changed = observations.copy()
    rng = np.random.default_rng(7123)
    for group in groups:
        source, target = encoder.view(observations, group), encoder.view(changed, group)
        for row, result in zip(source, target, strict=True):
            result[:] = row[rng.permutation(len(row))]
    return changed


@pytest.mark.parametrize("groups", [("common",), ("priority",), ("gems",), ("common", "priority", "gems")])
@pytest.mark.parametrize("architecture", SET_ARCHITECTURES)
def test_entity_permutations_preserve_outputs_and_parameter_gradients(groups, architecture):
    encoder = Encoder()
    policy = _policy(encoder, architecture)
    observations = np.stack([_synthetic(encoder), _synthetic(encoder, 32, 16, 25), _synthetic(encoder, 0, 0, 0)])
    permuted = _permute(encoder, observations, groups)
    for group in groups:
        original = encoder.view(observations, group)
        result = encoder.view(permuted, group)
        assert np.any(original[0, :, -1] != result[0, :, -1])  # Presença e padding mudam de slot.
        assert not np.array_equal(original[1], result[1])

    def gradients(outputs):
        probabilities, values = outputs
        loss = (probabilities * torch.arange(len(Action))).sum() + values.sum()
        return torch.autograd.grad(loss, tuple(policy.parameters()))

    original_outputs, permuted_outputs = _outputs(policy, observations), _outputs(policy, permuted)
    torch.testing.assert_close(permuted_outputs, original_outputs, rtol=1e-5, atol=1e-6)
    assert torch.equal(permuted_outputs[0].argmax(dim=1), original_outputs[0].argmax(dim=1))
    original_grads, permuted_grads = gradients(original_outputs), gradients(permuted_outputs)
    torch.testing.assert_close(permuted_grads, original_grads, rtol=3e-5, atol=3e-6)
    assert all(grad.isfinite().all() and grad.count_nonzero() for grad in original_grads)


@pytest.mark.parametrize("architecture", SET_ARCHITECTURES)
def test_entity_permutations_on_simulator_observations(architecture):
    env = ResearchEnv(load_config(experimental_config_path()), EXPERIMENT.environment)
    initial, _ = env.reset(seed=2001)
    for _ in range(160):
        later, _, terminated, truncated, _ = env.step(Action.IDLE)
        if env.encoder.view(later, "common")[:, -1].sum() >= 2:
            break
        assert not (terminated or truncated)
    assert env.encoder.view(later, "common")[:, -1].sum() >= 2
    policy = _policy(env.encoder, architecture)
    batch = np.stack([initial, later])
    permuted = _permute(env.encoder, batch, ("common", "priority", "gems"))
    assert not np.array_equal(batch[1], permuted[1])
    with torch.no_grad():
        torch.testing.assert_close(_outputs(policy, batch), _outputs(policy, permuted), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("limit", (1, 16, 32, 64, 128))
@pytest.mark.parametrize("architecture", SET_ARCHITECTURES)
def test_masked_pooling_distances_and_padding(limit, architecture):
    encoder = Encoder(limit)
    policy = _policy(encoder, architecture)
    extractor = policy.pi_features_extractor
    negative = torch.tanh(torch.tensor(-0.5))
    negative_enemy = negative
    with torch.no_grad():
        for network in (extractor.enemy_encoder, extractor.gem_encoder):
            network[2].weight.zero_()
            network[2].bias.fill_(-0.5)
        if architecture == "deep_sets_contextual":
            extractor.contextual_encoder.output_layer.weight.zero_()
            extractor.contextual_encoder.output_layer.bias.fill_(-0.25)
            negative_enemy = negative + torch.tanh(torch.tensor(-0.25))

    spec = encoder.specification()["groups"]
    priority_capacity, gem_capacity = spec["priority"]["shape"][0], spec["gems"]["shape"][0]
    batch = np.stack([_synthetic(encoder, 0, 0, 0), _synthetic(encoder, 1, 1, 1, unknown_distance=True),
                      _synthetic(encoder, limit, priority_capacity, gem_capacity)])
    poisoned = batch.copy()
    for name in ("common", "priority", "gems"):
        rows = encoder.view(poisoned, name)
        rows[..., :-1][rows[..., -1] == 0] = np.nan

    observations = torch.tensor(poisoned, requires_grad=True)
    extracted = extractor(observations)
    assert extracted.shape == (3, 733) and extractor.features_dim == 733
    torch.testing.assert_close(extracted, extractor(torch.from_numpy(batch)), rtol=0, atol=0)
    for sample, result in zip(batch, extracted, strict=True):
        torch.testing.assert_close(extractor(torch.from_numpy(sample[None]))[0], result)

    common, priority, gems = extracted[:, :66], extracted[:, 66:132], extracted[:, 132:165]
    distance_column = next(i for i, field in enumerate(spec["common"]["fields"]) if field["name"] == "distance_u")
    assert extracted[0, 677:725].count_nonzero()  # Contexto não nulo mesmo sem entidades.
    for summary, width, group, capacity in ((common, 32, "common", limit),
                                           (priority, 32, "priority", priority_capacity),
                                           (gems, 16, "gems", gem_capacity)):
        torch.testing.assert_close(summary[0, :2 * width + 1], torch.zeros(2 * width + 1))
        expected = negative if group == "gems" else negative_enemy
        torch.testing.assert_close(summary[1:, :2 * width], expected.expand(2, 2 * width))
        torch.testing.assert_close(summary[1:, 2 * width], torch.tensor([1 / capacity, 1]))
        if group != "gems":
            rows = encoder.view(batch, group)
            distance = torch.from_numpy(rows[1:, 0, distance_column].copy())
            if group == "common":
                distance[0] = -1
            assert summary[0, -1] == -1
            torch.testing.assert_close(summary[1:, -1], distance)

    extracted.sum().backward()
    assert observations.grad.isfinite().all()
    for name in ("common", "priority", "gems"):
        rows = encoder.view(batch, name)
        padded = encoder.view(observations.grad.numpy(), name)[rows[..., -1] == 0]
        assert not padded.any()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in extractor.parameters())


@pytest.mark.parametrize("architecture", SET_ARCHITECTURES)
def test_structure_and_enemy_encoder_sharing(architecture):
    encoder = Encoder()
    policy = _policy(encoder, architecture)
    actor, critic = policy.pi_features_extractor, policy.vf_features_extractor
    contextual = architecture == "deep_sets_contextual"
    extractor_class = ContextualDeepSetsExtractor if contextual else DeepSetsExtractor
    assert type(actor) is type(critic) is extractor_class
    actor_modules = (actor, policy.mlp_extractor.policy_net, policy.action_net)
    critic_modules = (critic, policy.mlp_extractor.value_net, policy.value_net)
    actor_params = {p.data_ptr(): p.numel() for module in actor_modules for p in module.parameters()}
    critic_params = {p.data_ptr(): p.numel() for module in critic_modules for p in module.parameters()}
    assert not actor_params.keys() & critic_params.keys()
    added = 3648 if contextual else 0
    assert sum(actor_params.values()) == 130_961 + added and sum(critic_params.values()) == 129_929 + added
    assert policy.net_arch == {"pi": [128, 128], "vf": [128, 128]}
    assert policy.activation_fn is nn.Tanh and policy.ortho_init and not policy.share_features_extractor

    batch = _synthetic(encoder, 1, 1)[None]
    encoder.view(batch, "priority")[:, 0] = encoder.view(batch, "common")[:, 0]
    modules = (actor.enemy_encoder, actor.global_encoder, actor.weapon_encoder)
    if contextual:
        modules += (actor.contextual_encoder,)
    calls = {module: [] for module in modules}

    def record(module, args, output):
        calls[module].append((args, output))

    hooks = [module.register_forward_hook(record) for module in modules]
    try:
        features = actor(torch.from_numpy(batch))
    finally:
        for hook in hooks:
            hook.remove()
    assert all(len(call) == 1 for call in calls.values())
    ((enemy_rows,), embeddings), = calls[actor.enemy_encoder]
    assert enemy_rows.shape == (1, 48, 53) and embeddings.shape == (1, 48, 32)
    if contextual:
        ((unconditioned, context), conditioned), = calls[actor.contextual_encoder]
        assert unconditioned is embeddings and conditioned.shape == embeddings.shape
        assert context.shape == (1, 48)
        torch.testing.assert_close(context, torch.cat((calls[actor.global_encoder][0][1], calls[actor.weapon_encoder][0][1]), dim=1))
        torch.testing.assert_close(conditioned[:, 0], conditioned[:, 32])
        torch.testing.assert_close(features[:, :32], conditioned[:, 0])
        embeddings = conditioned
    common, priority = actor.enemy_embeddings(torch.from_numpy(batch))
    torch.testing.assert_close(torch.cat((common, priority), dim=1), embeddings)
    torch.testing.assert_close(features[:, :64], features[:, 66:130])
    assert features[0, 64] != features[0, 130]  # Mesma entidade, denominadores distintos.


def test_contextual_enemy_encoder_residual_and_entity_specific_interaction():
    network = _policy(Encoder(), "deep_sets_contextual").pi_features_extractor.contextual_encoder
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.input_layer.weight[0, 0] = network.input_layer.weight[0, 32] = 1
        network.input_layer.bias[0] = 0.25
        network.output_layer.weight[0, 0] = 1

    embeddings = torch.zeros(1, 2, 32)
    embeddings[0, 1, 0] = 1
    embeddings[..., 1] = 0.75
    context = torch.zeros(1, 48)
    stronger = context.clone()
    stronger[0, 0] = 0.5
    base, changed = network(embeddings, context), network(embeddings, stronger)
    delta = changed[0, :, 0] - base[0, :, 0]
    assert delta[0] > delta[1] > 0
    torch.testing.assert_close(changed[..., 1:], embeddings[..., 1:], rtol=0, atol=0)

    altered = embeddings.clone()
    altered[0, 1, 0] += 0.125
    updated = network(altered, stronger)
    torch.testing.assert_close(updated[:, 0], changed[:, 0], rtol=0, atol=0)
    assert updated[0, 1, 0] > changed[0, 1, 0]

    embeddings.requires_grad_()
    stronger.requires_grad_()
    dense_input = torch.cat((embeddings, stronger[:, None, :].expand(-1, embeddings.shape[1], -1)), dim=-1)
    dense = embeddings + network.output_layer(network.input_layer(dense_input).tanh()).tanh()
    split = network(embeddings, stronger)
    torch.testing.assert_close(split, dense)
    differentiable = (embeddings, stronger, *network.parameters())
    torch.testing.assert_close(torch.autograd.grad(split.sum(), differentiable),
                               torch.autograd.grad(dense.sum(), differentiable))


@pytest.mark.parametrize("architecture", SET_ARCHITECTURES)
def test_semantic_order_and_known_empty_regions(architecture):
    encoder = Encoder()
    extractor = _policy(encoder, architecture).pi_features_extractor
    batch = _synthetic(encoder, common=0, priority=0)[None]
    base = extractor(torch.from_numpy(batch))
    region_features = slice(165, 677)
    for group, pair, affected in (("regions", (0, 7), region_features),
                                  ("whip_geometry", (0, 1), slice(709, 725)),
                                  ("passives", (0, 1), slice(725, 733))):
        alternative = batch.copy()
        rows = encoder.view(alternative, group)
        rows[:, pair] = rows[:, pair[::-1]]
        changed = extractor(torch.from_numpy(alternative))
        assert not torch.allclose(changed[:, affected], base[:, affected])
        torch.testing.assert_close(changed[:, :affected.start], base[:, :affected.start])
        torch.testing.assert_close(changed[:, affected.stop:], base[:, affected.stop:])
        if group == "regions":
            expected = base[:, affected].reshape(1, 32, 16).clone()
            expected[:, pair] = expected[:, pair[::-1]]
            torch.testing.assert_close(changed[:, affected], expected.flatten(1))

    unknown = batch.copy()
    specs = encoder.specification()["groups"]
    for group, field, index, affected in (("regions", "enemy_count", 1, region_features),
                                          ("passives", "equipped", 1, slice(725, 733))):
        row = encoder.view(unknown, group)[0, index]
        fields = [entry["name"] for entry in specs[group]["fields"]]
        value = fields.index(field)
        assert row[value] == row[-1] == 0 and row[len(fields) + value] == 1
        row[len(fields) + value] = 0
        assert not torch.allclose(extractor(torch.from_numpy(unknown))[:, affected], base[:, affected])


@pytest.mark.parametrize("architecture", SET_ARCHITECTURES)
def test_training_cli_save_load_new_process_and_adam_resume(tmp_path, monkeypatch, architecture):
    ppo = replace(EXPERIMENT.ppo, transitions=64, rollout_steps=32, batch_size=16, epochs=1, checkpoint_rollouts=1)
    experiment = replace(EXPERIMENT, environment=replace(EXPERIMENT.environment, horizon_s=2.0), ppo=ppo,
                         evaluation_interval_seconds=120)
    profile = tmp_path / "experiment.json"
    profile.write_text(json.dumps(asdict(experiment)), encoding="utf-8")
    scenario = experimental_config_path()
    run = tmp_path / "deep-sets"
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(scenario), "--experiment", str(profile),
                                      "--output", str(run), "--architecture", architecture, "--learning-rate", "0.0001"])
    branches = ("pi_features_extractor", "vf_features_extractor")
    original_update = TimedPPO.train
    active_gradients = set()

    def record_gradient(key, gradient):
        assert gradient.isfinite().all()
        if gradient.count_nonzero():
            active_gradients.add(key)

    def train_with_gradient_checks(model):
        hooks = []
        for branch in branches:
            network = getattr(model.policy, branch).contextual_encoder
            for name, param in network.named_parameters():
                hooks.append(param.register_hook(lambda gradient, key=(branch, name): record_gradient(key, gradient)))
        try:
            original_update(model)
        finally:
            for hook in hooks:
                hook.remove()

    with monkeypatch.context() as patch:
        if architecture == "deep_sets_contextual":
            patch.setattr(TimedPPO, "train", train_with_gradient_checks)
        main()
    parent = load_policy(run / "checkpoints" / "step-00000064")
    initial = load_policy(run / "checkpoints" / "step-00000000")
    assert parent.experiment.ppo.architecture == parent.checkpoint.manifest["architecture"] == architecture
    assert parent.experiment.ppo.learning_rate == parent.model.lr_schedule(0.0) == 0.0001
    assert parent.model.clip_range(0.5) == 0.2
    for branch in branches:
        trained = getattr(parent.model.policy, branch)
        fresh = getattr(initial.model.policy, branch)
        assert any(not torch.equal(p, q) for p, q in zip(trained.parameters(), fresh.parameters(), strict=True))
        if architecture == "deep_sets_contextual":
            before = fresh.contextual_encoder.state_dict()
            for name, param in trained.contextual_encoder.named_parameters():
                assert (branch, name) in active_gradients
                assert not torch.equal(param, before[name])

    encoder = parent.checkpoint.encoder
    vectors = np.stack([_synthetic(encoder), _synthetic(encoder, 0, 0, 0)])
    vectors_path = tmp_path / "input.npy"
    np.save(vectors_path, vectors)
    script = """
import json, sys
from pathlib import Path
import numpy as np
import torch
from vs_sim.research.checkpoint import load_policy
loaded = load_policy(Path(sys.argv[1]))
obs = torch.from_numpy(np.load(sys.argv[2], allow_pickle=False))
with torch.no_grad():
    policy = loaded.model.policy
    print(json.dumps([policy.get_distribution(obs).distribution.probs.tolist(), policy.predict_values(obs).tolist()]))
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(parent.checkpoint.directory), str(vectors_path)],
                            capture_output=True, text=True, check=True, timeout=30)
    child_outputs = tuple(torch.tensor(array) for array in json.loads(result.stdout))
    torch.testing.assert_close(child_outputs, _outputs(parent.model.policy, vectors), rtol=0, atol=0)

    optimizer = parent.model.policy.optimizer.state_dict()
    assert optimizer["state"] and all(state["step"].item() == 4 for state in optimizer["state"].values())
    seen = []

    def first_update(model):
        assert model.num_timesteps == 96 and model._n_updates == parent.model._n_updates
        torch.testing.assert_close(model.policy.optimizer.state_dict(), optimizer, rtol=0, atol=0)
        torch.testing.assert_close(_outputs(model.policy, vectors), child_outputs, rtol=0, atol=0)
        seen.append(model.num_timesteps)
        original_update(model)

    checkpoint = parent.checkpoint
    continuation = replace(parent.experiment, ppo=replace(parent.experiment.ppo, transitions=32))
    for incompatible in {"mlp", *SET_ARCHITECTURES} - {architecture}:
        wrong = replace(continuation, ppo=replace(continuation.ppo, architecture=incompatible))
        with pytest.raises(ValueError, match="arquitetura PPO"):
            train(read_config_data(scenario), wrong, tmp_path / "incompatible", resume=checkpoint)
    observation = replace(continuation.environment.observation, common_limit=16)
    wrong = replace(continuation, environment=replace(continuation.environment, observation=observation))
    with pytest.raises(ValueError, match="compatíveis"):
        train(read_config_data(scenario), wrong, tmp_path / "other-limit", resume=checkpoint)

    monkeypatch.setattr(TimedPPO, "train", first_update)
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(run), "--transitions", "32"])
    main()
    assert seen == [96]
    resumed = load_policy(run / "checkpoints" / "step-00000096")
    assert resumed.checkpoint.manifest["training_seed_cursor"] > checkpoint.manifest["training_seed_cursor"]
    assert all(state["step"].item() == 6 for state in resumed.model.policy.optimizer.state.values())

    manifest_path = resumed.checkpoint.directory / "manifest.json"
    manifest = resumed.checkpoint.manifest
    manifest["architecture"] = manifest["experiment"]["ppo"]["architecture"] = "mlp"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Arquitetura ou opções neurais"):
        load_policy(resumed.checkpoint.directory)


@pytest.mark.parametrize(("architecture", "other"), (SET_ARCHITECTURES, SET_ARCHITECTURES[::-1]))
def test_transfer_rejects_other_architectures_and_observation_limits(architecture, other):
    target = _policy(Encoder(), architecture)
    for source in (_policy(Encoder(), "mlp"), _policy(Encoder(), other), _policy(Encoder(16), architecture)):
        with pytest.raises(ValueError, match="estruturalmente compatíveis"):
            transfer_actor(architecture, target, source)


@pytest.mark.parametrize("step", ("step-06085120", "step-06999040"))
def test_historical_mlp_checkpoint(step):
    directory = ROOT / "runs" / "rl-315s-xp1000-lr0001" / "checkpoints" / step
    if not directory.is_dir():
        pytest.skip("Checkpoint histórico local indisponível")
    loaded = load_policy(directory)
    assert loaded.experiment.ppo.architecture == "mlp"
    assert isinstance(loaded.model.policy.features_extractor, FlattenExtractor)
    env = ResearchEnv(loaded.config, loaded.experiment.environment)
    observations, _ = env.reset(seed=2001)
    assert 0 <= loaded.action(observations) < len(Action)
