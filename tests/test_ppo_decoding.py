from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.diagnose_ppo_decoding import validate_panel
from scripts.ppo_behavior_replay import clone_episode, make_episode, state_signature
from scripts.ppo_decoding_probes import (
    DAMAGE, GAP, HP, WALL, capture_features, choices, metric_groups, paired_metrics, physical_targets, probe_loss,
    standardize,
)
from scripts.ppo_probe_panel import GeometryView, STEPS, Trajectory, record_trajectory, replay_labels, split_indices, trajectory_plan
from scripts.ppo_representation_spatial import nine_actions
from scripts.representation_probes import FrozenProbe, fit
from vs_sim.research.policy_panel import policy_outputs
from vs_sim.rl import Action

from test_ppo_behavior import fixture, poll


def test_partition_fixed_by_trajectory_and_shared_by_all_probes():
    seeds = SimpleNamespace(train_start=1000, train_count=1000, development=(2001,), evaluation=(3001,))
    models = {step: SimpleNamespace(experiment=SimpleNamespace(seeds=seeds)) for step in STEPS}
    tasks = trajectory_plan(models)
    assert {task.seed for task in tasks} == set(range(43101, 43133))
    for step in STEPS:
        count = Counter((task.split, task.mode) for task in tasks if task.checkpoint == step)
        for mode in ("deterministic", "stochastic"):
            assert [count[name, mode] for name in ("train", "validation", "test")] == [2, 1, 1]
    rows = [{**vars(task), "decision": 19 + i} for task in tasks for i in range(2)]
    groups = split_indices(rows)
    assert {name: len(indices) for name, indices in groups.items()} == {"train": 32, "validation": 16, "test": 16}
    with pytest.raises(ValueError, match="Isolamento"):
        split_indices([*rows, {**rows[0], "split": "test", "decision": 22}])
    with pytest.raises(ValueError, match="Isolamento"):
        split_indices([*rows, rows[0]])


def test_stochastic_panel_replays_every_witness_and_rejects_perturbed_tensor(fixture):
    config, settings, encoder, policy = fixture
    task = Trajectory(STEPS[0], 43101, "stochastic", "train")
    source = SimpleNamespace(config=config, checkpoint=SimpleNamespace(encoder=encoder), model=SimpleNamespace(policy=policy))
    settings = replace(settings, horizon_s=1.3)
    actions, selection, metrics, transcript, terminal, _ = record_trajectory(source, task, settings, poll)
    rows, vectors = replay_labels(source, task, settings, actions, selection, transcript, terminal, poll)
    assert metrics["time_s"] == pytest.approx(1.3)
    assert 4 <= len(rows) <= 16 and Counter(row["sample"] for row in rows)["representative"] == 4
    assert vectors.shape == (len(rows), *encoder.shape)
    for row in rows:
        assert row["action"] == actions[row["decision"]]
        assert row["restoration"]["before"]["action_rng"] != row["restoration"]["reproduced"]["action_rng"]
        assert [outcome["action"] for outcome in row["outcomes"]] == list(Action)
        assert all(1 <= outcome["ticks"] <= 4 for outcome in row["outcomes"])
    bad = next(iter(selection.values()))[0]
    bad.row["observation"]["sha256"] = "incorreto"
    with pytest.raises(ValueError, match="Replay pré-ação divergente"):
        replay_labels(source, task, settings, actions, selection, transcript, terminal, poll)


def test_hidden_damage_lock_aliases_v4_while_contact_remains_valid(fixture):
    config, settings, encoder, _ = fixture
    episode = make_episode(replace(config, encounter=None, waves=()), settings, encoder, 43101)
    player = episode.sim.player
    episode.sim._add_enemy("FlyingEnemy03", player.x, player.y)
    immune = clone_episode(episode)
    immune.sim.player_damage_lock_until = immune.sim.t + 1.0
    original, modified = encoder.encode(episode.observe()), encoder.encode(immune.observe())
    np.testing.assert_array_equal(original, modified)
    view = GeometryView(encoder)
    np.testing.assert_array_equal(view.inputs(original[None, :]), view.inputs(modified[None, :]))
    initial = state_signature(episode, None)
    unprotected, protected = nine_actions(episode, poll), nine_actions(immune, poll)
    assert unprotected[0]["contacts"] and protected[0]["contacts"]
    assert unprotected[0]["hp_lost"] > 0 and protected[0]["hp_lost"] == 0
    assert initial == state_signature(episode, None)


def test_capture_matches_native_inference_masks_and_tanh(fixture):
    config, settings, encoder, policy = fixture
    episode = make_episode(config, settings, encoder, 43101)
    empty = encoder.encode(episode.observe())
    episode.sim._add_enemy("FlyingEnemy03", 0.2, -0.12)
    episode.sim._add_enemy("EliteEnemy01", 0.25, 0.14)
    populated = encoder.encode(episode.observe())
    panel = np.stack([empty, populated])
    groups = {"empty": np.array([0]), "present": np.array([1])}
    features, output, saturation = capture_features(policy, encoder, panel, groups, poll)
    for key, values in policy_outputs(policy, panel, poll).items():
        np.testing.assert_array_equal(output[key], values)
    width = policy.pi_features_extractor.enemy_encoder[-2].out_features
    slots = sum(encoder.groups[group].rows for group in ("common", "priority"))
    shared = features["actor_features"].shape[-1] - 4 * width
    for name in ("enemy_tokens", "enemy_first_pre_tanh", "enemy_first_tanh"):
        assert not np.any(features[name][0, :slots * (width + 1)])
        assert np.any(features[name][1, :slots * (width + 1)])
        np.testing.assert_array_equal(features[name][:, -shared:], features["enemy_tokens"][:, -shared:])
    assert saturation["enemy_first_tanh"]["empty"]["units"] == 0
    assert saturation["decision_2"]["present"]["units"] == policy.mlp_extractor.latent_dim_pi
    assert not any(module._forward_hooks for module in policy.modules())


def test_unknown_gaps_and_idle_wall_are_excluded_from_loss():
    label = torch.zeros(2, len(Action), 7)
    label[..., GAP] = torch.nan
    label[0, Action.EAST, DAMAGE] = 1
    label[0, Action.EAST, HP] = 0.3
    label[0, Action.EAST, WALL] = 1
    logits = torch.zeros_like(label, requires_grad=True)
    loss = probe_loss(logits, label)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad.isfinite().all()
    assert not logits.grad[..., GAP].any()
    assert not logits.grad[:, Action.IDLE, WALL].any()
    assert logits.grad[0, Action.EAST, DAMAGE] < 0 and logits.grad[0, Action.EAST, WALL] < 0


def test_normalization_uses_train_only_and_removes_unseen_dimensions():
    features = np.array([[1, 0], [3, 0], [50, 50]], dtype=np.float32)
    result = standardize(features, np.array([0, 1]))
    np.testing.assert_array_equal(result, [[-1, 0], [1, 0], [8, 0]])


def test_metrics_distinguish_wall_moves_from_waiting_and_use_uniform_ties():
    truth = np.zeros((2, len(Action), 7), dtype=np.float32)
    truth[0, 1:3, DAMAGE] = 1
    truth[0, 1:3, HP] = 5
    truth[0, 1:3, WALL] = 1
    truth[..., GAP] = np.nan
    scores = truth.copy()
    scores[1, :, DAMAGE] = 0.2
    groups = {"validation": np.array([0]), "test": np.arange(2)}
    measure = metric_groups(scores, truth, groups, calibrated=True)["test"]
    assert measure["block"]["actions"] == 16
    assert measure["damage"]["auroc"] == 1.0
    assert measure["damage"]["threshold"] == 1.0
    assert measure["choice"]["unblocked_move_mixed"] == pytest.approx(1.0)
    assert measure["choice"]["safe_mixed"] == pytest.approx(1.0)
    np.testing.assert_array_equal(choices(np.zeros((1, len(Action)))), np.full((1, len(Action)), 1 / len(Action)))
    replicated = paired_metrics(scores, truth, [np.arange(2), np.array([1, 1])], poll)
    assert replicated[0, 0] == 1 and np.isnan(replicated[1]).all()


def test_fit_diagnostic_does_not_update_frozen_policy(fixture):
    _, _, encoder, policy = fixture
    torch.set_num_threads(1)
    before = {key: value.detach().clone() for key, value in policy.state_dict().items()}
    freeze = policy_outputs(policy, np.zeros((4, *encoder.shape), np.float32), poll)["raw_logits"]
    model = FrozenProbe(9, True, hidden=8, outputs=7)
    features = torch.from_numpy(np.tile(freeze, (3, 1)))
    values = torch.zeros(12, len(Action), 7)
    values[..., GAP] = torch.nan
    values[:, Action.EAST, DAMAGE] = 1
    result = fit(model, (features,), values, torch.arange(8), torch.arange(8, 10), 11, 2, poll, loss_fn=probe_loss)
    assert result["optimizer_steps"] == 2
    assert all(param.grad is None for param in policy.parameters()) and not policy.optimizer.state
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_targets_keep_true_hp_and_gap_independent():
    outcomes = [{"hp_lost": 0.0, "contacts": 1, "partial_wall_ticks": 1, "full_wall_ticks": 0,
                 "min_gap_u": None, "hits": 1, "xp_collected": 0.0}]
    result = physical_targets([{"outcomes": outcomes}])
    np.testing.assert_array_equal(result[0, 0, :4], [0, 1, 0, 1])
    assert np.isnan(result[0, 0, GAP])


def test_validator_rejects_empty_or_incomplete_panel():
    tasks = [Trajectory(STEPS[0], 43101, "deterministic", "train")]
    with pytest.raises(ValueError, match="Painel incompleto"):
        validate_panel({"rows": [], "trajectories": []}, np.empty((0, 2), np.float32), tasks, (2,))
