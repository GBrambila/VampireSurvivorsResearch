from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("stable_baselines3")

import gymnasium as gym
import numpy as np
import torch

from scripts import diagnose_representation as ablation
from scripts import diagnose_survival as survival
from scripts import representation_dataset as dataset
from scripts import representation_geometry as geom
from scripts import representation_probes as probes
from scripts.diagnose_ppo import Fields
from vs_sim.config import experimental_config_path, load_config
from vs_sim.gems import GemDrop
from vs_sim.research.deep_sets import ContextualDeepSetsExtractor, DeepSetsExtractor
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import Episode, EpisodeSettings
from vs_sim.rl import Action
from vs_sim.validation import DT


@pytest.fixture
def episode():
    return Episode(load_config(experimental_config_path()), EpisodeSettings(), seed=1011)


def _circle(radius, active=True):
    return {"active": active, "shape": "circle", "radius_u": radius, "size_u": [2 * radius] * 2}


def test_geometry_preserves_sign_relative_velocity_and_masks():
    encoder = Encoder()
    body = _circle(0.09)
    pins = [{"xy_u": [0.18, 0], "body": _circle(0.10), "velocity_u_s": [-0.2, 0.1]},
            {"xy_u": [0, 0], "body": _circle(0.10), "velocity_u_s": [0.0, 0.0]},
            {"xy_u": [0.04, 0.2], "body": {"active": True, "shape": "box", "size_u": [0.2, 0.1]}},
            {"xy_u": [0.4, 0], "body": _circle(0.09, False)}]
    observation = {"perception": {"context": {"body": body, "velocity_u_s": [0.3, 0.1]}, "enemies": pins}}
    extra = geom.geometry(observation, encoder)
    assert extra.shape == (48, 8)
    assert extra[0] == pytest.approx([-0.01 / 0.11, -0.5 / 1.5, 0, 0.5 / 1.5, 1, 1, 1, 1])
    assert extra[1, 0] < 0 and extra[1, 4:].tolist() == [1, 1, 1, 0]
    # Círculo contra caixa alinhada, centro projetado sobre a face superior.
    assert extra[2, 0] == pytest.approx(0.06 / 0.16)
    assert extra[2, 4:].tolist() == [1, 0, 0, 0]
    assert np.count_nonzero(extra[3:]) == 0
    assert np.isfinite(extra).all()
    assert not geom.geometry({"perception": None}, encoder).any()


def test_hp_ablation_uses_census_beyond_pins_and_scopes_are_independent(episode):
    encoder = Encoder()
    spec = encoder.specification()["groups"]
    for j in range(40):
        episode.sim._add_enemy("FlyingEnemy01", 0.75 + j * 0.015, 0)
    before = survival._state_hash(episode)
    original = encoder.encode(episode.observe())
    projected = geom.hp_projection(episode, encoder, "standard")
    layout = geom.hp_layout(spec)
    patch = geom.hp_patch(projected, encoder, layout)
    changed = ablation.edit_observations(original, encoder, "hp/standard/regional", patch, layout)
    np.testing.assert_array_equal(encoder.view(changed, "common"), encoder.view(original, "common"))
    fields = Fields(spec["regions"], ("hp.sum", "hp_bin_1"))
    old = fields.raw(encoder.view(original, "regions"))
    new = fields.raw(encoder.view(changed, "regions"))
    assert old[:, 0].sum() == pytest.approx(4)
    assert new[:, 0].sum() == pytest.approx(20)
    assert new[:, 1].sum() == pytest.approx(40)
    both = ablation.edit_observations(original, encoder, "hp/standard/both", patch, layout)
    np.testing.assert_array_equal(both, projected)
    hidden = ablation.edit_observations(original, encoder, "hp/hidden/both")
    assert not fields.valid(encoder.view(hidden, "regions")).any()
    assert not Fields(spec["global"], ("property_valid.hp",)).valid(encoder.view(hidden, "global")).any()
    assert survival._state_hash(episode) == before


def test_identity_unknown_and_standardized_are_distinct(episode):
    encoder = Encoder()
    episode.sim._add_enemy("FlyingEnemy01", 1, 0)
    episode.sim._add_enemy("EliteEnemy01", 2, 0)
    original = episode.observe()
    vector = encoder.encode(original)
    decoded = deepcopy(original)
    for key in geom.ENEMIES.values():
        for pin in decoded["perception"][key]:
            pin["type_raw"] = None
    hidden = ablation.edit_observations(vector, encoder, "identity/hidden")
    np.testing.assert_array_equal(hidden, encoder.encode(decoded))
    standardized = deepcopy(original)
    standardized["perception"]["enemies"][0]["type_raw"] = 2
    np.testing.assert_array_equal(ablation.edit_observations(vector, encoder, "identity/standard"),
                                  encoder.encode(standardized))


def test_immediate_risk_replays_original_and_keeps_action_after_upgrade(episode):
    episode.sim.progression.gems.drop(0, 0, GemDrop(5, "BlueGem"))
    episode.sim._add_enemy("FlyingEnemy01", 0.2, 0)
    snapshot = survival._state_hash(episode)
    control = deepcopy(episode)
    step = survival._transition(control, Action.IDLE)
    assert step["active_s"] == pytest.approx(DT)
    trace = [{"action": Action.IDLE, "level_after": control.sim.player.level, **step}]
    ticket = {"row": {"action": Action.IDLE}, "state_after": survival._state_hash(control),
              "rng_after_action": None}
    outcomes, valid = dataset._measure(episode, None, ticket=ticket, trace=trace)
    assert valid and len(outcomes) == len(Action)
    assert all(row["elapsed_s"] == pytest.approx(4 * DT) or row["death"] for row in outcomes)
    assert all(row["xp_collected"] == 5 and row["levels_gained"] == 1 for row in outcomes)
    assert survival._state_hash(episode) == snapshot


def test_contact_cooldown_can_change_hp_labels_with_identical_observations(episode):
    encoder = Encoder()
    episode.sim._add_enemy("FlyingEnemy01", 0.10, 0)
    original = deepcopy(episode)
    episode.sim.enemies[0].touch_cd = 0.13
    np.testing.assert_array_equal(encoder.encode(episode.observe()), encoder.encode(original.observe()))
    enabled, valid = dataset._measure(original, None)
    immune, verified = dataset._measure(episode, None)
    assert valid and verified
    assert enabled[Action.IDLE]["min_gap_u"] == immune[Action.IDLE]["min_gap_u"]
    assert enabled[Action.IDLE]["min_gap_u"] <= survival.EPS
    assert enabled[Action.IDLE]["hp_lost"] > 0
    assert immune[Action.IDLE]["hp_lost"] == 0


@pytest.mark.parametrize("extractor", (DeepSetsExtractor, ContextualDeepSetsExtractor))
def test_attenuation_preserves_count_minimum_other_groups_and_undoes_hook(episode, extractor):
    encoder = Encoder()
    episode.sim._add_enemy("FlyingEnemy03", 0.8, 0)
    episode.sim._add_enemy("EliteEnemy01", 1.2, 0)
    x = torch.tensor(encoder.encode(episode.observe())[None])
    space = gym.spaces.Box(-1, 1, encoder.shape, dtype=np.float32)
    actor = extractor(space, encoder.specification())
    critic = extractor(space, encoder.specification())
    policy = SimpleNamespace(pi_features_extractor=actor, vf_features_extractor=critic)
    reference = actor(x)
    width = actor.enemy_encoder[2].out_features
    with pytest.raises(RuntimeError), ablation.attenuate(policy, "common", 0):
        observed = actor(x)
        assert not observed[:, :2 * width].any()
        torch.testing.assert_close(observed[:, 2 * width:], reference[:, 2 * width:], atol=0, rtol=0)
        raise RuntimeError("restitui o extrator")
    with ablation.attenuate(policy, "priority", 0.25):
        observed = actor(x)
        first, last = 2 * width + 2, 4 * width + 2
        torch.testing.assert_close(observed[:, first:last], reference[:, first:last] * 0.25)
        torch.testing.assert_close(observed[:, last:], reference[:, last:], atol=0, rtol=0)
    with ablation.attenuate(policy, "regions", 0):
        observed = actor(x)
        width_sum = 2 * (2 * width + 2) + 2 * actor.gem_encoder[2].out_features + 1
        width_regions = actor._groups["regions"].rows * actor.region_encoder[2].out_features
        assert not observed[:, width_sum:width_sum + width_regions].any()
        torch.testing.assert_close(observed[:, :width_sum], reference[:, :width_sum], atol=0, rtol=0)
    torch.testing.assert_close(actor(x), reference, atol=0, rtol=0)


@pytest.mark.parametrize("attention", (False, True))
def test_diagnostic_sets_ignore_padding_and_are_permutation_invariant(episode, attention):
    encoder = Encoder()
    episode.sim._add_enemy("GroundEnemy01", 0.6, -0.25)
    episode.sim._add_enemy("FlyingEnemy03", 0.75, 0.1)
    episode.sim._add_enemy("EliteEnemy01", 1.2, 0)
    observation = episode.observe()
    vectors = np.stack((encoder.encode(observation), np.zeros(encoder.shape, dtype=np.float32)))
    extra = np.stack((geom.geometry(observation, encoder), np.zeros((48, 8), dtype=np.float32)))
    permuted, edited = vectors.copy(), extra.copy()
    offset, rng = 0, np.random.default_rng(6)
    for group in geom.ENEMIES:
        rows = encoder.view(permuted, group)
        available = rows[..., -1:] > 0
        rows[..., :-1] = np.where(available, rows[..., :-1], -0.47)
        count = rows.shape[1]
        geometry = edited[:, offset:offset + count]
        geometry[:] = np.where(available, geometry, 0.42)
        order = rng.permutation(count)
        geometry[:], rows[:] = geometry[:, order], rows[:, order]
        offset += count
    space = gym.spaces.Box(-1, 1, encoder.shape, dtype=np.float32)
    model = probes.GeometryRisk(space, encoder.specification(), expanded=True, attention=attention)
    a = model(torch.from_numpy(vectors), torch.from_numpy(extra))
    b = model(torch.from_numpy(permuted), torch.from_numpy(edited))
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    a.mean().backward()
    assert a.shape == (2, 9, 3)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_partitions_reject_related_states_across_splits_and_reserved_seeds():
    base = {"key": "1010:v1-best:8", "seed": 1010, "split": "test", "source": "v1-best", "mode": "deterministic"}
    panel = [base, {**base, "key": "2101:v1-best:10", "seed": 2101, "split": "external"}]
    assert dataset.check_partitions(panel, [dict(base, variant="radius")])["external"] == [2101]
    with pytest.raises(ValueError, match="Vazamento"):
        dataset.check_partitions([*panel, dict(base, key="another", split="train")], [])
    with pytest.raises(ValueError, match="Vazamento"):
        dataset.check_partitions([dict(base, seed=3001)], [])
    with pytest.raises(ValueError, match="partição"):
        dataset.check_partitions(panel, [dict(base, split="external")])


def test_frozen_head_updates_and_metrics_handle_ties_and_false_negatives(episode):
    encoder = Encoder()
    space = gym.spaces.Box(-1, 1, encoder.shape, dtype=np.float32)
    extractor = ContextualDeepSetsExtractor(space, encoder.specification())
    old = survival._weights_hash(extractor)
    obs = torch.tensor(np.stack([encoder.encode(episode.observe())] * 8))
    features = torch.tensor(probes._features(extractor, obs, lambda: None))
    head = probes.FrozenProbe(features.shape[1], nonlinear=False)
    original = survival._weights_hash(head)
    targets = torch.zeros((len(obs), 9, 3))
    targets[1::2, 4:, :] = 1
    result = probes.fit(head, (features,), targets, torch.arange(4), torch.arange(4, 8), 4, 2, lambda: None)
    assert result["optimizer_steps"] == 2
    assert survival._weights_hash(head) != original
    assert survival._weights_hash(extractor) == old
    assert all(p.grad is None for p in extractor.parameters())

    y = np.array([True, True, False, False])
    p = np.array([0.9, 0.1, 0.7, 0.1])
    assert probes.ranks(y, np.zeros(4)) == {"auroc": 0.5, "auprc": 0.5}
    assert probes.validation_threshold(y, p) == 0.1
    metrics = probes.classification(y, p, 0.8)
    assert metrics["false_negative_rate"] == 0.5
    assert metrics["false_omission_rate"] == pytest.approx(1 / 3)
