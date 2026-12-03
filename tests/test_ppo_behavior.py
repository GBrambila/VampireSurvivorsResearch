from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from scripts.diagnose_ppo_behavior import actor_hybrid, seed_plan, select_cases
from scripts.ppo_behavior_replay import (
    ReplayProof, ReplayState, action_rng, choose_action, make_episode, play_episode, rng_copy, rollout_window,
    state_signature, verify_restore,
)
from scripts.ppo_observation_panel import REFERENCE, REGRESSION
from scripts.ppo_update_trace import fingerprint
from vs_sim.config import load_config
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE, policy_options
from vs_sim.research.checkpoint import stochastic_policy_action
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import EpisodeSettings, RewardWeights
from vs_sim.research.evaluate import evaluate
from vs_sim.research.observation import ObservationOptions
from vs_sim.research.policy_panel import policy_outputs
from vs_sim.rl import Action


def poll():
    pass


@pytest.fixture(scope="module")
def fixture():
    torch.set_num_threads(1)
    config = load_config(Path("config/forest_rl_487s_fidelity_v2.json"))
    settings = EpisodeSettings(horizon_s=12, observation=ObservationOptions(common_limit=2), defense_metrics=True)
    encoder = Encoder(2, version=4)
    ppo = SimpleNamespace(architecture=GEOMETRY_ARCHITECTURE)
    _, kwargs = policy_options(ppo, encoder.specification(), encoder_version=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        policy = ActorCriticPolicy(gym.spaces.Box(-1., 1., encoder.shape, np.float32),
                                   gym.spaces.Discrete(9), lambda _: 1e-4, **kwargs)
    policy.set_training_mode(False)
    return config, settings, encoder, policy


def test_hybrid_copies_only_actor_decision(fixture):
    _, _, encoder, actor = fixture
    other = deepcopy(actor)
    with torch.no_grad():
        other.mlp_extractor.policy_net[0].bias.add_(0.7)
        other.action_net.bias[0] += 3
        other.value_net.bias.add_(9)
    hybrid = actor_hybrid(actor, other)
    vectors = np.zeros((2, *encoder.shape), dtype=np.float32)
    original, out, donor = (policy_outputs(p, vectors, poll) for p in (actor, hybrid, other))
    np.testing.assert_array_equal(donor["raw_logits"], out["raw_logits"])
    np.testing.assert_array_equal(original["value"], out["value"])
    assert not np.array_equal(original["probs"], out["probs"])
    assert hybrid.pi_features_extractor is not actor.pi_features_extractor
    assert hybrid.action_net is not other.action_net


def test_selection_includes_both_signs_controls_and_seeds_are_frozen():
    modes = ("deterministic", "stochastic")
    history = {step: {"policies": {mode: {seed: {"time_s": 90 + extra * (seed - 2108)}
                                         for seed in range(2101, 2121)} for mode in modes}}
               for step, extra in ((REFERENCE, 0), (REGRESSION, 1))}
    plan = seed_plan(history, [{"id": f"{REFERENCE}/{m}/2104"} for m in modes])
    for rows in plan.values():
        assert [r["group"] for r in rows] == ["regression"] * 3 + ["stable"] * 3 + ["improvement"] * 2
        assert [r["seed"] for r in rows] == [2101, 2102, 2104, 2108, 2107, 2109, 2120, 2119]
    panel = [{"trajectory": str(i), "time_s": j * 11, "wave": j % 3 + 1, "situations": ["combat"],
              "sample": "representative"} for i in range(4) for j in range(16)]
    actions = np.array([[0, 1 if j % 2 else 0] for j in range(len(panel))])
    cases = select_cases(panel, actions)
    assert len({r["index"] for r in cases}) == 32
    assert sum(r["actions"][0] == r["actions"][1] for r in cases) == 8
    assert {r["row"]["wave"] for r in cases} == {1, 2, 3}


def test_v4_restore_replays_actual_stochastic_actions_and_rejects_bad_witness(fixture):
    config, settings, encoder, policy = fixture
    seed = 2106
    official = evaluate(config, settings, (seed,), references=(), encoder=encoder,
                        stochastic_agent=lambda s: stochastic_policy_action(policy, s))
    archive = official["policies"]["ppo_stochastic"]["episodes"][0]
    live = make_episode(config, settings, encoder, seed)
    rng = action_rng("stochastic", seed)
    expected_action = stochastic_policy_action(policy, seed)
    tape = []
    while live.termination is None:
        vector = encoder.encode(live.observe())
        if live.decisions == 21:
            row = {"decision": live.decisions, "time_s": live.sim.t, "observation_sha256": fingerprint(vector)["sha256"]}
        action = choose_action(policy, vector, rng)
        assert action == expected_action(vector)
        tape.append(action)
        live.step(action)
    metrics, (capture,) = play_episode(policy, config, settings, encoder, seed, "stochastic", poll,
                                       archive=archive, tape=tape, panel_rows=[row], selected=[{"index": 1, "row": row}])
    assert metrics["reward_components"] == archive["reward_components"]
    proof = verify_restore(capture, policy, encoder, poll)
    assert len(proof["witnesses"]) == 4
    action = tape[row["decision"]]
    a = rollout_window(capture, action, policy, encoder, poll)
    rollout_window(capture, (action + 1) % 9, policy, encoder, poll)
    assert rollout_window(capture, action, policy, encoder, poll) == a
    assert state_signature(capture.episode, rng_copy(capture.before_rng)) == capture.before
    capture.proof.witnesses[-1]["physics_rng_sha256"] = "divergente"
    with pytest.raises(ValueError, match="Restauração divergente"):
        verify_restore(capture, policy, encoder, poll)


def test_physical_windows_distinguish_wall_idle_partial_action_and_truncation(fixture):
    config, settings, encoder, reference = fixture
    policy = deepcopy(reference)
    with torch.no_grad():
        policy.action_net.weight.zero_()
        policy.action_net.bias.zero_()
        policy.action_net.bias[Action.EAST] = 2
    settings = replace(settings, action_ticks=7, horizon_s=4.5, reward=RewardWeights(hp_potential_v1_gamma=.9998))
    episode = make_episode(replace(config, waves=(), encounter=None), settings, encoder, seed=2106)
    player = episode.sim.player
    spec = config.forest_obstacles
    ox, oy = player.body_offset
    player.x = spec.origin[0] + 46 * spec.cell_size - player.radius - ox
    player.y = spec.origin[1] + 8.5 * spec.cell_size - oy
    capture = ReplayState({"index": 0}, episode, None, state_signature(episode, None), ReplayProof(0))
    moving = rollout_window(capture, Action.EAST, policy, encoder, poll)
    idle = rollout_window(capture, Action.IDLE, policy, encoder, poll)
    assert moving["1"]["elapsed_s"] == pytest.approx(1)
    assert moving["1"]["partial_action"] and moving["1"]["complete_decisions"] == 8
    assert moving["1"]["reward_components"]["hp_potential"] == pytest.approx(.5 * (.9998 - 1) * 8)
    assert moving["1"]["reward_components"]["survival"] == pytest.approx(.1)
    assert moving["1"]["full_wall_steps"] == 60
    assert idle["1"]["full_wall_steps"] == 53
    assert moving["3"]["elapsed_s"] == pytest.approx(3)
    assert moving["10"]["status"] == "horizon_before_window"
    assert moving["10"]["survived_to_deadline"] is None
    assert moving["10"]["elapsed_s"] == pytest.approx(4.5)
    assert state_signature(episode, None) == capture.before


def test_death_prevents_later_survival_or_reward(fixture):
    config, settings, encoder, policy = fixture
    episode = make_episode(config, settings, encoder, seed=2106)
    player = episode.sim.player
    player.hp = 0.1
    x, y = player.body_center
    episode.sim._add_enemy("FlyingEnemy03", x, y)
    capture = ReplayState({"index": 0}, episode, None, state_signature(episode, None), ReplayProof(0))
    result = rollout_window(capture, Action.IDLE, policy, encoder, poll)
    assert result["1"] == result["3"] == result["10"]
    assert result["1"]["status"] == "death_before_window"
    assert result["1"]["hp_lost"] == .1
    assert result["1"]["reward_components"]["death"] == -settings.reward.death_penalty
    assert result["1"]["survived_to_deadline"] is False
