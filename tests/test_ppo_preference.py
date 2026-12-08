from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.ppo_preference_data import ACTION_NAMES, preferences
from scripts import ppo_preference_evaluation as evaluation
from scripts.ppo_preference_evaluation import judge, summarize_episodes
from scripts.ppo_preference_protocol import CRITERIA, SAMPLES
from scripts.ppo_preference_update import PreferenceBatch, apply_preference, preference_indices
from scripts.ppo_progressive_evaluation import PANELS, episode_digest, task_id, tasks_for
from vs_sim.research.development import INFERENCE_KEYS


def outcomes():
    return [dict(action=i, ticks=4, hp_lost=3, xp_collected=1, hits=2, kills=1,
                 full_wall_ticks=0, partial_wall_ticks=0) for i in range(9)]


def test_pairs_require_dominance_in_every_measurement():
    data = outcomes()
    for i in (1, 2, 3, 4, 5):
        data[i]["hp_lost"] = 0
    data[2]["hits"] = 1
    data[3]["kills"] = 0
    data[4]["xp_collected"] = 0
    data[5]["partial_wall_ticks"] = 1
    data[1]["xp_collected"] = 4
    safe, pairs = preferences(list(reversed(data)))
    assert safe == [1, 2, 3, 4, 5]
    assert pairs == {str(i): [1] for i in (0, 6, 7, 8)}
    del data[2]["hits"]
    with pytest.raises(ValueError, match="hits"):
        preferences(data)


def batch():
    return PreferenceBatch.from_rows([{"index": 0, "safe": [1], "preferred_by_dominated": {"0": [1]}},
                                      {"index": 1, "safe": [1, 2, 3], "preferred_by_dominated": {"0": [1, 2, 3]}}],
                                     np.eye(2, dtype=np.float32))


def test_logistic_loss_weights_states_equally_and_prefers_all_valid_actions():
    data = batch()
    logits = torch.zeros((2, 9), requires_grad=True)
    assert data.pair_weights.tolist() == pytest.approx([.5, 1/6, 1/6, 1/6])
    assert data.loss(logits).item() == pytest.approx(np.log(2.0))
    data.loss(logits).backward()
    torch.testing.assert_close(logits.grad[:, 0], torch.full((2,), .25))
    torch.testing.assert_close(logits.grad[1, 1:4], torch.full((3,), -1/12))
    assert not logits.grad[1, 4:].any()
    assert data.metrics(logits)["accuracy"] == pytest.approx(.5)
    assert data.metrics(logits)["dominated_mass"] == pytest.approx(1/9)
    extreme = torch.zeros_like(logits)
    extreme[:, 0] = 1e4
    assert data.loss(extreme).item() == pytest.approx(1e4)


def test_preclip_gradient_matches_combined_loss_and_leaves_critic_raw_gradient_unchanged():
    data = batch()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        actor, critic = nn.Linear(2, 9), nn.Linear(2, 1)
    other_actor, other_critic = deepcopy(actor), deepcopy(critic)

    def native(pi, value):
        obs = data.observations
        return pi(obs).square().mean() + value(obs).square().mean()

    logits = actor(data.observations)
    explicit = (F.softplus(logits[0, 0] - logits[0, 1]) + F.softplus(logits[1, 0] - logits[1, 1:4]).mean()) / 2
    torch.testing.assert_close(explicit, data.loss(logits))
    (native(actor, critic) + .07 * explicit).backward()
    native(other_actor, other_critic).backward()
    original_critic = [p.grad.clone() for p in other_critic.parameters()]
    row = apply_preference(other_actor, tuple(other_actor.parameters()), data, .07)
    assert row["auxiliary_actor_l2"] > 0
    for actual, expected in zip(other_actor.parameters(), actor.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-6, atol=1e-7)
    for actual, expected in zip(other_critic.parameters(), original_critic, strict=True):
        assert torch.equal(actual.grad, expected)


def test_lots_use_a_dedicated_restartable_key():
    state = np.random.get_state()
    before = torch.random.get_rng_state().clone()
    selection = preference_indices(68, 7123, 41, 4)
    assert len(set(selection)) == 16
    np.testing.assert_array_equal(selection, preference_indices(68, 7123, 41, 4))
    assert not np.array_equal(selection, preference_indices(68, 7124, 41, 4))
    assert not np.array_equal(selection, preference_indices(68, 7123, 41, 3))
    assert not np.array_equal(selection, preference_indices(68, 7123, 40, 4))
    current = np.random.get_state()
    np.testing.assert_array_equal(state[1], current[1])
    assert state[:1] + state[2:] == current[:1] + current[2:]
    assert torch.equal(before, torch.random.get_rng_state())


def test_evaluation_plan_only_selects_both_final_arms_and_80_main_games(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "checkpoint_hashes", lambda cp: {"model.zip": "digest"})
    monkeypatch.setattr(evaluation, "training_chain", lambda *args, **kwargs: [(SimpleNamespace(directory=tmp_path), {})])
    reused = [{"id": key, **row} for sample in SAMPLES[:3] for key, row in tasks_for("main", sample).items()]
    baseline = {"runtime": {}, "evaluation": {"settings": {}, "main_seeds": PANELS["main"],
                                             "reused_sha256": {row["id"]: episode_digest(row) for row in reused}}}
    plan = evaluation.evaluation_plan(tmp_path, baseline, "plan", reused, lambda: None)
    assert set(plan["selection"]) == {"F1-041", "F2-041"}
    assert len(plan["tasks"]) == 80
    assert {row["seed"] for row in plan["tasks"].values()} == set(range(2101, 2121))
    assert len(plan["reused_sha256"]) == 120
    assert plan["reset"] == "natural" and plan["physics"] == "nominal"


def test_consolidation_respects_stream_mode_and_missing_coverage():
    rows = []
    for sample in SAMPLES:
        for mode in INFERENCE_KEYS:
            for seed in PANELS["main"]:
                task = dict(panel="main", mode=mode, seed=seed, sample=sample)
                hp = 67 if sample.startswith("F") else 60
                rows.append({**task, "id": task_id(**task), "actions": {key: 1 for key in ACTION_NAMES},
                             "decisions": 9, "movement_decisions": 8, "waves": [], "complete_horizon": False,
                             "blocked_decisions": None, "full_wall_steps": None, "partial_wall_steps": None,
                             "early_deaths": {"60": False, "120": False}, "termination": "death",
                             "defense": {"hp_marks": {"120": {"status": "observed_alive", "hp": hp, "unconditional_hp": hp}},
                                         "waves": [{"hp_lost": 12}, {"hp_lost": 8}]},
                             "return": 24, "time_s": 321, "xp_collected": 31, "xp_per_minute": 6,
                             "kills": 16, "hp_remaining": 0, "hp_lost": 120})
    for r in rows:
        r["waves"] = [{"wave": i, "exposure_s": 60, "end_s": 60 * i, "survived": True} for i in (1, 2)]
    result, hp = summarize_episodes(rows, PANELS["main"])
    assert hp["F2"]["ci95"] == [7.0, 7.0]
    for mode in INFERENCE_KEYS:
        assert result[mode]["contrasts"]["F1-041_minus_A1-041"]["hp_60_unconditional"]["n"] == 0
    scores = {sample: {"test": {"dominated_mass": .04 if sample.startswith("F") else .10}} for sample in SAMPLES}
    assert judge(CRITERIA, result, hp, scores)["success"]
    scores["F2-041"]["test"]["dominated_mass"] = .06
    assert not judge(CRITERIA, result, hp, scores)["success"]
    with pytest.raises(ValueError, match="Cobertura"):
        summarize_episodes(rows[:-1], PANELS["main"])
