from dataclasses import replace
from json import dumps

import numpy as np
import pytest
import torch

from scripts.diagnose_ppo_regional_mix import ARCHIVES, archive_parts, pair_metrics
from scripts.ppo_behavior_replay import clone_episode, make_episode, state_signature
from scripts.ppo_regional_controls import additional_defense, rotated_object
from scripts.ppo_regional_probes import (
    MIXES, angular_retention, best_actions, defense_contrasts, infer, mix_regions, mixing_matrix, physical_response,
)
from vs_sim.gems import GemDrop
from vs_sim.research.policy_panel import policy_outputs
from vs_sim.rl import Action

from test_ppo_behavior import fixture, poll


def test_residual_locality_and_ring_edges():
    angular = mixing_matrix(.25, 0.)
    radial = mixing_matrix(0., .25)
    both = mixing_matrix(.125, .125)
    for matrix in (angular, radial, both):
        torch.testing.assert_close(matrix.sum(1), torch.ones(32), atol=0, rtol=0)
        torch.testing.assert_close(matrix, matrix.T, atol=0, rtol=0)
        torch.testing.assert_close(matrix @ torch.ones(2, 32, 3), torch.ones(2, 32, 3), atol=0, rtol=0)
    cell = torch.eye(32)[:, 0]
    assert (angular @ cell).nonzero().flatten().tolist() == [0, 1, 7]
    assert (radial @ cell).nonzero().flatten().tolist() == [0, 8]
    assert (radial @ cell)[0] == .875
    assert radial[24, 16] == .125 and radial[24, 0] == 0
    torch.testing.assert_close(both, (angular + radial) * .5, atol=0, rtol=0)
    with pytest.raises(ValueError):
        mixing_matrix(.8, .4)


def test_angular_shift_equivariance_and_direction_harmonic():
    azimuths = torch.arange(8) * (torch.pi / 4)
    source = azimuths.cos().repeat(4).reshape(1, 32, 1)
    matrix = mixing_matrix(.25, 0)
    mixed = matrix @ source
    rolled = source.reshape(1, 4, 8, 1).roll(1, dims=2)
    torch.testing.assert_close(matrix @ rolled.reshape(1, 32, 1), mixed.reshape(1, 4, 8, 1).roll(1, dims=2).reshape(1, 32, 1))
    key = "actor/region_encoder"
    retention = angular_retention({key: source.numpy()}, {key: mixed.numpy()}, {"all": np.arange(1)})
    first = retention[key]["first_harmonic"]["all"]
    assert first["norm_ratio"] == pytest.approx(.75 + .25 * np.cos(np.pi / 4))
    assert first["direction_cosine"] == pytest.approx(1.0)


def test_identity_inference_preserves_params_inputs_and_unrelated_features(fixture):
    config, settings, encoder, policy = fixture
    episode = make_episode(config, settings, encoder, 2106)
    episode.sim._add_enemy("FlyingEnemy03", 0.4, 0.2)
    vectors = encoder.encode(episode.observe())[None, :]
    original = vectors.copy()
    mats = {name: None if weights is None else mixing_matrix(*weights) for name, weights in MIXES.items()}
    state = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
    outputs, trace = infer(policy, vectors, encoder, mats, poll)
    for key, array in outputs["original"].items():
        np.testing.assert_array_equal(array, outputs["identity"][key])
        np.testing.assert_array_equal(array, policy_outputs(policy, vectors, poll)[key])
    for branch in ("actor", "critic"):
        features = f"{branch}/features"
        region = f"{branch}/region_encoder"
        a, b = trace["original"][features], trace["angular"][features]
        ia = np.flatnonzero((trace["original"][region][0][0] == a[0]))
        start = next(i for i in ia if np.array_equal(a[:, i:i + 512], trace["original"][region]))
        np.testing.assert_array_equal(a[:, :start], b[:, :start])
        np.testing.assert_array_equal(a[:, start + 512:], b[:, start + 512:])
        assert not np.array_equal(a[:, start:start + 512], b[:, start:start + 512])
    np.testing.assert_array_equal(vectors, original)
    for name, parameter in policy.named_parameters():
        torch.testing.assert_close(parameter, state[name], atol=0, rtol=0)


def test_hooks_leave_on_failure(fixture):
    _, _, encoder, policy = fixture
    vectors = np.zeros((2, *encoder.shape), dtype=np.float32)
    original = policy_outputs(policy, vectors, poll)
    with pytest.raises(RuntimeError, match="interrompida"):
        with mix_regions(policy, mixing_matrix(.25, 0.)):
            raise RuntimeError("bancada interrompida")
    restored = policy_outputs(policy, vectors, poll)
    np.testing.assert_array_equal(original["raw_logits"], restored["raw_logits"])
    assert not any(e.region_encoder._forward_hooks for e in (policy.pi_features_extractor, policy.vf_features_extractor))


def test_archive_rejects_mismatched_panel_before_reading_labels(tmp_path):
    digest = {str(tmp_path / name): name for name in ARCHIVES}
    (tmp_path / "results.json").write_text(dumps({
        "status": "completed", "sources_unchanged": True, "physics": "nominal", "panel_sha256": "wrong",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="painel V4 nominal"):
        archive_parts(tmp_path, digest, {"tensor": {"sha256": "correct"}})


def test_additional_selection_prioritizes_damage_and_keeps_archived_unique(fixture):
    config, settings, encoder, _ = fixture
    episode = make_episode(config, settings, encoder, 2106)
    vectors = np.stack([encoder.encode(episode.observe())] * 4)
    rows = [{"trajectory": "replay", "hp_lost": loss, "time_s": i} for i, loss in enumerate((1, 0, 2, 4))]
    cases = additional_defense(rows, vectors, encoder, [{"index": 0}])
    assert [c["index"] for c in cases] == [2, 3]
    assert all(c["target"] == "observed_damage" for c in cases)


def test_rotation_keeps_gem_index_and_source(fixture):
    config, settings, encoder, _ = fixture
    source = make_episode(replace(config, encounter=None, waves=()), settings, encoder, 2106)
    source.sim.obstacles = None
    gems = source.sim.progression.gems
    player = source.sim.player
    gems.drop(player.x + 0.35, player.y, GemDrop(4, "BlueGem"))
    signature = state_signature(source, None)
    copy = clone_episode(source)
    move = rotated_object(copy, "xp_collected", None, 1)
    copied = copy.sim.progression.gems
    gem = copied.entities[move["entity_id"]]
    assert np.hypot(gem.x - player.x, gem.y - player.y) == pytest.approx(.35)
    assert gem.xp == copied.available_xp == 4
    assert copied._grid == {copied._cell(gem.x, gem.y): {gem.id}}
    assert state_signature(source, None) == signature


def test_clone_preserves_immutable_relocation_encoding(fixture):
    config, settings, encoder, _ = fixture
    source = make_episode(config, settings, encoder, 2106)
    restored = clone_episode(source)
    assert restored.sim.cfg.encounter.relocation_kinds is source.sim.cfg.encounter.relocation_kinds
    assert restored.sim.encounter is not source.sim.encounter
    assert restored.sim.rng is not source.sim.rng
    assert state_signature(restored, None) == state_signature(source, None)


def test_defense_compares_only_informative_cases_and_conditions_on_movement():
    p = np.array([[.6, .1] + [.3 / 7] * 7, [1 / 9] * 9])
    q = np.array([[.2, .6] + [.2 / 7] * 7, [1 / 9] * 9])
    zeros = np.zeros((2, len(Action)))
    hp, wall, xp = (zeros.copy() for _ in range(3))
    hp[0, 1] = 5
    wall[0, 1] = 4
    xp[0, 2:4] = 1
    outcomes = {"hp_lost": hp, "partial_wall_ticks": wall, "full_wall_ticks": zeros, "hits": zeros, "xp_collected": xp}
    table = defense_contrasts(p, q, outcomes, {"all": np.arange(2)})["all"]
    assert table["safe_mass"]["delta_mean"] == pytest.approx(-.5)
    assert table["argmax_safe"]["decreased"] == 1 and table["safe_mass"]["n"] == 1
    assert table["blocked_mass_given_movement"]["original"]["mean"] == pytest.approx(.1 / .4)
    assert table["argmax_idle"]["original"]["mean"] == 1
    assert table["mass_best_safe_xp_collected"]["n"] == 1
    assert table["mass_best_safe_hits"]["n"] == 0


def test_physical_response_measures_recovery_when_original_action_loses_preference():
    outcomes = [{"hp_lost": i % 2, "hits": i == 2} for i in range(9)]
    preferred = best_actions(outcomes, "hits")
    assert np.flatnonzero(preferred).tolist() == [2]
    after_preference = np.roll(preferred, 2)
    before, after = np.eye(9)[[2]], np.eye(9)[[4]]
    response = physical_response(before, after, preferred[None, :], after_preference[None, :], np.array([0]))
    assert response["argmax_needed_change"] == response["argmax_recovered"] == 1
    assert response["mass_gain_in_gained_actions"]["mean"] == 1


def test_pairs_keep_within_crossing_and_fixed_physics_separate():
    raw = np.eye(9)[[1, 1, 2, 3]] * 10
    inputs = {"raw_logits": raw, "value": np.arange(4, dtype=float)}
    table = pair_metrics(inputs, {"actor/region_encoder": raw}, 4,
                         {"within": (0, 1), "crossing": (1, 2), "fixed_physics": (1, 3)}, {"all": np.array([0])})
    assert table["within"]["outputs"]["by_stratum"]["all"]["tv"]["max"] == 0
    for label in ("crossing", "fixed_physics"):
        assert table[label]["outputs"]["by_stratum"]["all"]["argmax_agreement"] == 0
