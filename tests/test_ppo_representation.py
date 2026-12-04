from copy import deepcopy
from dataclasses import replace
from json import dumps
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.diagnose_ppo import Fields
from scripts import diagnose_ppo_representation as diagnostic
from scripts.diagnose_ppo_representation import archived_witness, clipping_addendum, extend_cases, restore_panel, reuse_frozen
from scripts.ppo_behavior_replay import ReplayProof, ReplayState, make_episode, state_signature, step_with_walls
from scripts.ppo_observation_panel import REFERENCE, REGRESSION, WallProbe
from scripts.ppo_representation_probes import exposure, input_eligibility, permutation_check, permute, safety_summary, variants
from scripts.ppo_representation_spatial import BoundarySide, candidate_positions, fixed_physics, matches_boundary, nine_actions
from vs_sim.research.checkpoint import _file_digest
from vs_sim.research.policy_panel import OUTPUTS, policy_outputs
from vs_sim.rl import Action

from test_ppo_behavior import fixture, poll


def test_permutation_moves_full_slots_and_preserves_trained_policy_interface(fixture):
    config, settings, encoder, policy = fixture
    episode = make_episode(config, settings, encoder, 2106)
    sim = episode.sim
    sim.enemies.clear()
    sim._add_enemy("FlyingEnemy03", sim.player.x + 0.3, sim.player.y + 0.2)
    vector = encoder.encode(episode.observe())
    vectors = np.stack([vector] * 9)
    shuffled = permute(vectors, encoder, ("common", "priority", "gems"))
    assert np.any(shuffled != vectors)
    before, after = (policy_outputs(policy, z, poll) for z in (vectors, shuffled))
    assert permutation_check(before, after)["argmax_changes"] == 0
    original = encoder.view(vectors, "common")
    edited = encoder.view(shuffled, "common")
    for a, b in zip(original, edited, strict=True):
        assert {row.tobytes() for row in a} == {row.tobytes() for row in b}


def test_edits_keep_presence_masks_and_independent_regional_resource_fields(fixture):
    config, settings, encoder, _ = fixture
    episode = make_episode(config, settings, encoder, 2106)
    episode.sim._add_enemy("FlyingEnemy03", 0.5, 0.2)
    vector = encoder.encode(episode.observe())
    layout = encoder.specification()["groups"]
    masked = variants(vector, encoder, "common")
    np.testing.assert_array_equal(encoder.view(masked, "common")[..., -1], encoder.view(vector, "common")[..., -1])
    assert not encoder.view(masked, "common")[..., :-1].any()
    np.testing.assert_array_equal(encoder.view(masked, "regions"), encoder.view(vector, "regions"))
    masked = variants(vector, encoder, "enemy_regions")
    regions = encoder.view(masked, "regions")
    fields = Fields(layout["regions"], ("enemy_count", "gem_count"))
    assert not fields.valid(regions)[..., 0].any()
    np.testing.assert_array_equal(fields.valid(regions)[..., 1],
                                  fields.valid(encoder.view(vector, "regions"))[..., 1])
    assert (regions[..., -1] == (fields.raw(regions)[..., 1] > 0)).all()
    walls = variants(vector, encoder, "walls")
    names = tuple(f["name"] for f in layout["global"]["fields"] if f["name"].startswith("obstacles.walls"))
    fields = Fields(layout["global"], names)
    assert fields.valid(encoder.view(vector, "global")).all()
    assert not fields.valid(encoder.view(walls, "global")).any()
    assert not fields.raw(encoder.view(walls, "global")).any()
    groups, census, _, _ = exposure(vector[None, :], encoder, [{
        "wave": 1, "sample": "representative", "trajectory": "test", "situations": [],
    }])
    assert len(groups["all"]) == 1
    assert census["all"]["enemy_census_total"] == len(episode.sim.enemies)


def test_nine_actions_reproduce_verified_contact_and_dont_change_source(fixture):
    config, settings, encoder, _ = fixture
    episode = make_episode(replace(config, encounter=None, waves=()), settings, encoder, 2106)
    sim = episode.sim
    x, y = sim.player.body_center
    sim._add_enemy("FlyingEnemy03", x + 0.02, y)
    source = state_signature(episode, None)
    copy = deepcopy(episode)
    probe = WallProbe(copy.sim)
    info = step_with_walls(copy, Action.IDLE, probe)
    proof = ReplayProof(0)
    proof.record(copy, info, probe, None)
    capture = ReplayState({"index": 0, "row": {"action": int(Action.IDLE)}}, episode, None, source, proof)
    outcomes = nine_actions(episode, poll, capture)
    idle = outcomes[int(Action.IDLE)]
    assert len(outcomes) == 9
    assert idle["hp_lost"] > 0 and idle["min_gap_u"] < 0 and idle["contacts"] > 0
    assert idle["attackers"] == [sim.enemies[0].id]
    assert idle["partial_wall_ticks"] == idle["full_wall_ticks"] == 0
    assert state_signature(episode, None) == source


@pytest.mark.parametrize("kind", ("quota", "sector", "ring", "detail"))
def test_boundary_counterpart_changes_one_observation_mechanism_at_fixed_physics(kind, fixture):
    config, settings, encoder, _ = fixture
    episode = make_episode(replace(config, encounter=None, waves=()), settings, encoder, 2106)
    sim = episode.sim
    if kind == "quota":
        points = [(0.35, 0.2), (0.85, 0), (0, 0.88)]
    elif kind == "sector":
        points = [(0.375, -0.905)]
    elif kind == "ring":
        points = [(0.625, 0)]
    else:
        points = [(episode._observer._window.radii[2] - 0.02, 0)]
    for x, y in points:
        sim._add_enemy("FlyingEnemy03", sim.player.x + x, sim.player.y + y)
    _, key, positions = candidate_positions(episode, kind)[0]
    sides = []
    for point in positions:
        branch = deepcopy(episode)
        enemy = next(e for e in branch.sim.enemies if e.id == key)
        enemy.x, enemy.y = point
        sides.append(BoundarySide(branch, key))
    assert matches_boundary(kind, *sides)
    _, before, after = sides
    signature = state_signature(before.episode, None)
    encoded = fixed_physics(kind, before, after, encoder)
    original = encoder.encode(before.episode.observe())
    changes = {name for name in encoder.groups
               if not np.array_equal(encoder.view(original, name), encoder.view(encoded, name))}
    assert changes == ({"common"} if kind == "quota" else {"common", "regions", "global"} if kind == "detail"
                       else {"regions"})
    assert state_signature(before.episode, None) == signature


def test_selection_keeps_prior_cases_and_counts_labels_by_state():
    panel = [{"trajectory": str(i // 24), "wave": (i % 5) + 1, "time_s": float(i),
              "sample": "representative", "hp_lost": 0., "situations": [], "nearest_enemy_u": None}
             for i in range(96)]
    initial = [{"index": i, "row": row} for i, row in enumerate(panel) if i % 24 < 8]
    cases = extend_cases(panel, initial, np.ones(len(panel)), np.zeros(len(panel)), np.zeros((96, 2)))
    assert cases[:32] == initial
    assert len({case["index"] for case in cases}) == 64
    assert not any(c["matched_target"] for c in cases[32:] if c["target"] == "damage")
    p = np.array([[.6] + [.05] * 8, [1 / 9] * 9])
    hp = np.zeros_like(p)
    hp[0, :3] = 4
    blocks = np.zeros_like(p)
    blocks[0, int(Action.EAST)] = 4
    summary = safety_summary(p, {"hp_lost": hp, "partial_wall_ticks": blocks, "full_wall_ticks": blocks * 0},
                             {"all": np.arange(2)})["all"]
    assert summary["mixed"] == summary["all_safe"] == summary["wall_mixed"] == 1
    assert summary["safe_mass"]["mean"] == pytest.approx(0.3)
    assert summary["safe_argmax"]["mean"] == 0


def test_addendum_rejects_unequal_checkpoint_or_seed_protocol(tmp_path):
    checkpoint = SimpleNamespace(directory=tmp_path, manifest={"model_sha256": "model", "scenario_sha256": "sim"})
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    path = tmp_path / "global-7123.json"
    path.write_text(dumps({
        "checkpoint": str(tmp_path), "checkpoint_model_sha256": "model",
        "checkpoint_manifest_sha256": _file_digest(tmp_path / "manifest.json"),
        "scenario_sha256": "sim", "settings": {}, "inference": "both", "split": "independent",
        "stochastic_seed_source": "episode_seed", "seeds": [3001],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Protocolo da confirmação"):
        clipping_addendum({("global", 7123): path}, {}, {7123: checkpoint}, {})


def test_replay_converts_archived_settings_to_episode_settings(monkeypatch, fixture):
    from dataclasses import asdict
    _, settings, _, policy = fixture
    raw = asdict(settings)
    expected = [object()]

    def spy(panel, cases, models, policies, history, received, callback):
        assert received == settings
        assert policies == {"AA": policy, "BB": policy}
        assert callback is poll
        return expected, []

    monkeypatch.setattr(diagnostic, "capture_sources", spy)
    models = {step: SimpleNamespace(model=SimpleNamespace(policy=policy)) for step in (REFERENCE, REGRESSION)}
    assert restore_panel({}, [], models, {}, raw, poll) == expected


def test_frozen_reuse_checks_hash_and_preserves_eligibility(tmp_path, fixture):
    _, _, encoder, _ = fixture
    vectors = np.zeros((2, *encoder.shape), dtype=np.float32)
    eligible = input_eligibility(vectors, encoder)
    np.savez(tmp_path / "frozen-outputs.npz", **{
        f"test/{group}/{key}": np.zeros(2 if key in ("value", "entropy") else (2, 9))
        for group in ("original", *eligible) for key in OUTPUTS
    })
    metrics = tmp_path / "frozen-inference.json"
    metrics.write_text("{}", encoding="utf-8")
    report = {"format_version": 1, "versions": {}, "panel_sha256": "frozen", "sources": {},
              "encoder": encoder.specification()}
    hashes = {name: _file_digest(tmp_path / name) for name in ("frozen-outputs.npz", metrics.name)}
    (tmp_path / "results.json").write_text(dumps({**report, "artifacts": hashes}), encoding="utf-8")
    outputs, masks, _ = reuse_frozen(tmp_path, report, ["test"], vectors, encoder)
    assert outputs["test"]["original"]["probs"].shape == (2, 9)
    assert masks["test"]["embedding/regions/0"].all()
    assert not masks["test"]["input/geometry"].any()
    metrics.write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Hash incompatível"):
        reuse_frozen(tmp_path, report, ["test"], vectors, encoder)


def test_archived_witness_ignores_only_pickle_serialization_and_rejects_rng_drift():
    before = {"episode_sha256": "old", "defense_sha256": "fixed", "physics_rng_sha256": "same", "action_rng": None}
    archived = {"before": before, "witnesses": [{**before, "decision": 13}], "transcript_sha256": "trace", "decisions": 1}
    actual = deepcopy(archived)
    actual["before"]["episode_sha256"] = "new"
    assert archived_witness(actual, archived) == {
        "transcript_defense_and_rng_match": True, "episode_pickle_hash_match": False,
    }
    actual["witnesses"][0]["physics_rng_sha256"] = "changed"
    with pytest.raises(ValueError, match="RNGs"):
        archived_witness(actual, archived)
