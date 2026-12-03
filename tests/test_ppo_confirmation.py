from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.calibrate_ppo_critic import continuation, draw_seed, restore_states, summarize as summarize_critic
from scripts.confirm_ppo_hybrids import add_exposure, episode_id, summarize as summarize_hybrids
from scripts.ppo_behavior_replay import make_episode, state_signature
from scripts.ppo_confirmation_common import collect, read_json
from scripts.ppo_update_trace import fingerprint
from vs_sim.config import load_config
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import EpisodeSettings, RewardWeights
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.rl import Action


@pytest.fixture
def nominal():
    config = load_config(Path("config/forest_rl_487s_fidelity_v2.json"))
    return config, Encoder(32, version=4)


def poll():
    pass


def test_exposure_and_paired_factorial_use_seed_and_directional_commands():
    rows = []
    for seed in INDEPENDENT_SEEDS:
        for offset, cell in zip((0, 1, 2, -1), ("AA", "AB", "BA", "BB"), strict=True):
            row = {"time_s": 100 + seed % 3 + offset * (1 + seed % 2), "xp_collected": 30 + offset,
                   "return": 40 + offset, "kills": 34 + offset, "hp_remaining": 0, "termination": "death",
                   "decisions": 10, "full_wall_steps": 4, "partial_wall_steps": 2, "blocked_decisions": 2}
            actions = {"IDLE": 6 if cell == "BB" else 2, "EAST": 4 if cell == "BB" else 8}
            info = add_exposure(row, actions, [(0, 60), (60, 120)], horizon=120)
            rows.append({**info, "id": episode_id("deterministic", seed, cell)})
    result = summarize_hybrids(rows, {"deterministic": INDEPENDENT_SEEDS[:8]})["modes"]["deterministic"]
    assert len(result["remaining"]["seeds"]) == 12
    assert result["all"]["cells"]["AA"]["pooled_walls"]["blocked_decisions"]["per_100_movement"] == 25
    assert result["all"]["cells"]["BB"]["pooled_walls"]["blocked_decisions"]["per_100_movement"] == 50
    assert result["all"]["cells"]["AA"]["metrics"]["wave_2_reached"]["mean"] == 1
    assert result["all"]["cells"]["AA"]["metrics"]["wave_2_survived"]["mean"] == 0
    interaction = result["all"]["paired"]["interaction"]["time_s"]
    assert interaction["mean"] == pytest.approx(-6)
    assert interaction["mean_ci95"][0] < -6 < interaction["mean_ci95"][1]
    assert interaction["paired_values"][:2] == [-8, -4]


def test_restoration_validates_witness_observation_and_no_reset(nominal):
    config, encoder = nominal
    settings = EpisodeSettings(horizon_s=3, defense_metrics=True)
    seed = 2106
    origin = make_episode(config, settings, encoder, seed)
    tape = [int(Action.SOUTH)] * 8
    cases, proofs = [], {}
    for decision, action in enumerate(tape):
        if decision in (2, 7):
            cases.append({"index": decision, "row": {"decision": decision, "trajectory": f"4/deterministic/{seed}",
                                                      "time_s": origin.sim.t,
                                                      "observation_sha256": fingerprint(encoder.encode(origin.observe()))["sha256"]}})
            proofs[str(decision)] = {"before": state_signature(origin, None)}
        origin.step(action)
    panel = {"trajectories": [{"id": f"4/deterministic/{seed}", "actions": tape}]}
    restored = restore_states(config, settings, encoder, panel, cases, proofs, poll)
    assert set(restored) == {2, 7}
    assert restored[7].decisions == 7
    assert state_signature(restored[7], None) == proofs["7"]["before"]
    independent = restore_states(config, settings, encoder, panel, cases, proofs, poll)
    assert independent[7].sim is independent[7]._observer._sim is independent[7]._adapter.simulation
    assert independent[7].sim is not restored[7].sim
    assert state_signature(independent[7], None) == proofs["7"]["before"]
    proofs["7"]["before"]["physics_rng_sha256"] = "divergente"
    with pytest.raises(ValueError, match="replay físico divergiu"):
        restore_states(config, settings, encoder, panel, cases, proofs, poll)


@pytest.mark.parametrize("death", [False, True])
def test_continuation_bootstraps_terminal_observation_only_on_timeout(nominal, monkeypatch, death):
    config, encoder = nominal
    gamma = .9998
    settings = EpisodeSettings(horizon_s=.135, reward=RewardWeights(raw_xp=.1, hp_potential_v1_gamma=gamma))
    training = replace(settings, reward=RewardWeights(raw_xp=.2, death_penalty=0, hp_potential_v1_gamma=gamma))
    source = make_episode(replace(config, waves=(), encounter=None), settings, encoder, seed=2106)
    if death:
        source.sim.player.hp = .1
        source.sim._add_enemy("FlyingEnemy03", *source.sim.player.body_center)
    observed = []

    def predict(vector):
        observed.append(fingerprint(vector)["sha256"])
        return torch.tensor([10 + len(observed) * 5])

    policy = SimpleNamespace(obs_to_tensor=lambda vector: (vector, False), predict_values=predict)
    loaded = SimpleNamespace(model=SimpleNamespace(policy=policy, gamma=gamma),
                             experiment=SimpleNamespace(environment=training, ppo=SimpleNamespace(gamma=gamma)),
                             checkpoint=SimpleNamespace(encoder=encoder))
    monkeypatch.setattr("scripts.calibrate_ppo_critic.choose_action", lambda *_: Action.EAST)
    original = state_signature(source, None)
    vector_sha = fingerprint(encoder.encode(source.observe()))["sha256"]
    result = continuation(source, loaded, 123, poll, vector_sha)
    assert original == state_signature(source, None)
    assert result["predicted_value"] == 15 and observed[0] == vector_sha
    assert result["gamma_power"] == pytest.approx(gamma ** result["decisions"])
    assert result["discounted_reward_components"]["death"] == 0
    assert result["discounted_observed"] == pytest.approx(sum(result["discounted_reward_components"].values()))
    if death:
        assert result["terminated"] and result["terminal_value"] is None
        assert result["bootstrap_adjustment"] == 0 and len(observed) == 1
    else:
        assert result["truncated"] and result["terminal_value"] == 20
        assert observed[0] != observed[1] == result["terminal_observation_sha256"]
        assert result["bootstrap_adjustment"] == pytest.approx(20 * gamma ** result["decisions"])


def test_critic_summary_separates_value_change_error_and_paired_mc():
    states = [{"index": i, "row": {"seed": 2106 + i // 4, "trajectory": f"source/{i // 2}", "wave": 1 + i % 2,
                                    "decision": 100 + i * 10}} for i in range(8)]
    rows = []
    for step in (1, 2, 3, 4):
        for case in states:
            for replica in range(8):
                state = case["index"]
                target = 12 + state + replica + 2 * step
                rows.append({"checkpoint": step, "state": state, "replica": replica, "action_seed": draw_seed(case, replica),
                             "predicted_value": 12 + state + 3.5 + 3 * step, "discounted_target": target,
                             "discounted_observed": target, "terminated": True, "truncated": False})
    result = summarize_critic(rows, states, (1, 2, 3, 4), {"regression": (1, 2), "stable_control": (3, 4)})
    late = result["paired_contrasts"]["regression"]
    assert late["delta_predicted_mean"] == 3
    assert late["delta_empirical_mean"] == 2 and late["delta_empirical_mc_ci95"] == [2, 2]
    assert late["delta_calibration_error_mean"] == 1
    assert late["by_state"]["0"]["delta_empirical"]["se"] == 0
    assert result["critics"]["1"]["true_terminal"]["n"] == 64
    assert result["critics"]["1"]["truncated_with_bootstrap"]["n"] == 0


def test_interrupted_collection_resumes_without_repeating_completed_rows(tmp_path):
    args = SimpleNamespace(output=tmp_path, jobs=1)
    thermal = SimpleNamespace(summary=lambda: {})
    plan = {"source_sha256": {}, "case": "test"}

    def fail():
        yield {"id": "a"}
        raise RuntimeError("interrupção simulada")

    with pytest.raises(RuntimeError, match="interrupção simulada"):
        collect(args, thermal, plan, ("a", "b"), lambda _: closing(fail()), len)
    assert read_json(tmp_path / "episodes.json")["episodes"] == [{"id": "a"}]

    def resume(ids):
        assert ids == {"b"}
        yield {"id": "b"}

    collect(args, thermal, plan, ("a", "b"), lambda missing: closing(resume(missing)), len)
    assert read_json(tmp_path / "results.json")["summary"] == 2
