import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from scripts.diagnose_ppo_policy_comparison import (
    activation_drift, compare_outputs, hybrid_policy, inspect_policy, swap_interaction, weight_drift,
)
from scripts.ppo_observation_panel import (
    REFERENCE, SITUATIONS, TARGETS, WallProbe, capture_trajectory, sample_enriched, select_control,
)
from scripts.ppo_update_trace import fingerprint
from vs_sim.config import load_config
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE, policy_options
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import evaluate
from vs_sim.research.observation import ObservationOptions
from vs_sim.research.policy_panel import policy_outputs


@pytest.fixture
def policy_pair():
    torch.set_num_threads(1)
    encoder = Encoder(2, version=4)
    settings = SimpleNamespace(architecture=GEOMETRY_ARCHITECTURE)
    _, kwargs = policy_options(settings, encoder.specification(), encoder_version=4)
    policies = []
    with torch.random.fork_rng(devices=[]):
        for seed in (1, 2):
            torch.manual_seed(seed)
            policies.append(ActorCriticPolicy(gym.spaces.Box(-1.0, 1.0, encoder.shape, np.float32),
                                             gym.spaces.Discrete(9), lambda _: 1e-4, **kwargs))
    vectors = np.zeros((4, *encoder.shape), dtype=np.float32)
    enemy = encoder.view(vectors, "common")
    enemy[1:, 0, -1] = 1
    enemy[1:, 0, 0] = 0.1
    return *policies, encoder, vectors


def test_hooked_outputs_match_sb3_and_padding_is_excluded(policy_pair):
    left, right, encoder, vectors = policy_pair
    before = fingerprint(vectors)
    left.set_training_mode(True)
    result, acts = inspect_policy(left, vectors, encoder, lambda: None)
    with torch.inference_mode():
        dist = left.get_distribution(torch.from_numpy(vectors)).distribution
        np.testing.assert_array_equal(dist.probs.numpy(), result["probs"])
        np.testing.assert_array_equal(left.predict_values(torch.from_numpy(vectors)).numpy().ravel(), result["value"])
    _, other = inspect_policy(right, vectors, encoder, lambda: None)
    delta = activation_drift(acts, other, {"all": np.arange(len(vectors))})
    assert delta["actor/contextual_encoder/common"]["all"]["nonzero_pairs"] == 3
    assert delta["actor/contextual_encoder/priority"]["all"]["cosine"] is None
    assert left.training and fingerprint(vectors) == before

    def stop():
        raise RuntimeError("fixture")

    with pytest.raises(RuntimeError, match="fixture"):
        inspect_policy(left, vectors, encoder, stop)
    assert left.training and all(not module._forward_hooks for module in left.modules())


def test_swaps_isolate_extractor_and_preserve_donors(policy_pair):
    left, right, _, vectors = policy_pair
    states = [{name: fingerprint(param) for name, param in policy.named_parameters()} for policy in (left, right)]
    a = policy_outputs(left, vectors, lambda: None)
    b = policy_outputs(right, vectors, lambda: None)
    hybrid = hybrid_policy(left, right)
    heads = policy_outputs(hybrid, vectors, lambda: None)
    source, donor = dict(left.named_parameters()), dict(right.named_parameters())
    for name, param in hybrid.named_parameters():
        expected = source[name] if "features_extractor." in name else donor[name]
        assert param.data_ptr() != expected.data_ptr()
        torch.testing.assert_close(param, expected, atol=0, rtol=0)
    with torch.inference_mode():
        features, _ = left.extract_features(torch.from_numpy(vectors))
        logits = right.action_net(right.mlp_extractor.forward_actor(features))
    np.testing.assert_array_equal(logits.numpy(), heads["raw_logits"])
    identity = policy_outputs(hybrid_policy(left, left), vectors, lambda: None)
    np.testing.assert_array_equal(identity["probs"], a["probs"])
    assert weight_drift(left, hybrid)["actor/extractor"]["delta_l2"] == 0
    assert weight_drift(left, hybrid)["actor/decision"]["delta_l2"] > 0
    groups = {"all": np.arange(len(vectors))}
    pure_head = swap_interaction(a, b, a, b, groups)
    assert pure_head["probs"]["all"]["extractor_projection_share"] == 0
    assert pure_head["probs"]["all"]["interaction_rms"] == 0
    assert states == [{name: fingerprint(param) for name, param in policy.named_parameters()} for policy in (left, right)]


def test_categorical_metrics_distinguish_identity_direction_and_argmax():
    p = np.array([[0.65, 0.15, *[0.20 / 7] * 7]])
    q = np.array([[0.18, 0.52, *[0.30 / 7] * 7]])
    a, b = ({"raw_logits": np.log(prob), "value": np.array([i], dtype=float)} for i, prob in enumerate((p, q)))
    groups = {"all": np.array([0])}
    same = compare_outputs(a, a, groups)["by_stratum"]["all"]
    result = compare_outputs(a, b, groups)
    metrics = result["by_stratum"]["all"]
    assert same["argmax_agreement"] == 1 and same["js"]["mean"] == pytest.approx(0)
    assert metrics["kl_before_after"]["mean"] == pytest.approx(float((p * np.log(p / q)).sum()))
    assert metrics["kl_before_after"] != metrics["kl_after_before"]
    assert metrics["js"] == compare_outputs(b, a, groups)["by_stratum"]["all"]["js"]
    assert metrics["argmax_agreement"] == 0 and result["action_transitions"][0][1] == 1
    assert metrics["margin_before"]["mean"] == pytest.approx(0.5)
    assert metrics["value_delta"]["mean"] == 1


def test_control_stability_and_enriched_rows_are_deduplicated():
    history = {
        step: {"policies": {mode: {2101: {"time_s": time, "xp_collected": 0}} for mode in ("deterministic", "stochastic")}}
        for step, time in zip((1, 2, 3, 4, *TARGETS), (0, 200, 201, 202, 300, 100, 110), strict=True)
    }
    assert select_control(history) == ((2, 3, 4), 1)
    candidate = ({"decision": 10}, np.zeros(2))
    buckets = {tag: {1: candidate} for tag in SITUATIONS}
    selected = sample_enriched(buckets, 64, 2101)
    assert len(selected) == 1
    assert selected[0][0]["selected_for"] == "wall_block"


def test_capture_matches_archived_metrics_and_keeps_pre_action_vectors():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config/forest_rl_487s_fidelity_v2.json")
    encoder = Encoder(32, version=4)
    settings = EpisodeSettings(horizon_s=0.6, observation=ObservationOptions(common_limit=32), defense_metrics=True)

    def idle(_):
        return 0

    expected = evaluate(cfg, settings, (2101,), references=(), agent=idle, encoder=encoder)
    recorded = expected["policies"]["ppo"]["episodes"][0]
    loaded = SimpleNamespace(config=cfg, experiment=SimpleNamespace(environment=settings),
                             checkpoint=SimpleNamespace(encoder=encoder), action=idle)
    rows, vectors, replay = capture_trajectory(loaded, REFERENCE, "deterministic", recorded,
                                               json.loads(json.dumps(expected["settings"])), [0], lambda: None, quota=6)
    assert replay["matched_archive"] and len(replay["actions"]) == recorded["decisions"]
    assert len(rows) == len(vectors) and rows[0]["decision"] == 0
    assert all(row["observation_sha256"] == fingerprint(vector)["sha256"] for row, vector in zip(rows, vectors))
    assert all(row["full_wall_steps"] == row["partial_wall_steps"] == 0 for row in rows)
    wrong = {**recorded, "xp_collected": 42}
    with pytest.raises(ValueError, match="Replay divergiu"):
        capture_trajectory(loaded, REFERENCE, "deterministic", wrong,
                           json.loads(json.dumps(expected["settings"])), [0], lambda: None, quota=6)


def test_wall_probe_distinguishes_idle_slide_and_full_block():
    sim = SimpleNamespace(player=SimpleNamespace(x=0.0, y=0.0))

    def clip(x, y, movement):
        sim.player.x, sim.player.y = x, y + movement[1]
        sim.wall_blocked_sides = ("right",) if movement[0] else ()
        return 0.0, movement[1]

    sim._clip_player_at_walls = clip
    probe = WallProbe(sim)
    probe(0, 0, (0.0, 0.0))
    probe(0, 0, (0.01, 0.01))
    probe(0, 0, (0.01, 0.0))
    assert (probe.partial, probe.full) == (1, 1)
