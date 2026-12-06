from types import SimpleNamespace
from random import Random

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box, Discrete
from torch.distributions import Categorical, kl_divergence

from scripts import ppo_retention_evaluation as retention
from scripts.ppo_retention_protocol import CRITERIA
from scripts.ppo_retention_update import (COEFFICIENT, eligible_observations, kl_terms, log_probabilities,
                                          preserve_reset_infos, reference_cache)
from scripts.validate_ppo_retention import same_episode
from vs_sim.research.train import CpuRolloutBuffer


def test_kl_ref_to_current_and_derivative_over_the_whole_minibatch():
    current = torch.arange(27, dtype=torch.float64).reshape(3, 9).sin().requires_grad_()
    frozen = Categorical(logits=torch.cos(current.detach()))
    mask = np.array([True, False, True])
    terms, derivative = kl_terms(current.detach(), frozen.logits, mask, COEFFICIENT)
    exact = kl_divergence(frozen, Categorical(logits=current))
    assert not torch.allclose(exact, kl_divergence(Categorical(logits=current), frozen))
    torch.testing.assert_close(terms, exact[mask])
    expected, = torch.autograd.grad(COEFFICIENT * exact[mask].sum() / len(mask), current)
    torch.testing.assert_close(derivative, expected, atol=1e-16, rtol=1e-10)
    assert not derivative[1].any()
    assert not frozen.logits.requires_grad


def test_restored_reset_metadata_and_structural_episode_equality():
    previous = ({"seed": 1}, {"seed": 2})
    assert preserve_reset_infos(({}, {"seed": 3}), previous) == ({"seed": 1}, {"seed": 3})
    assert previous == ({"seed": 1}, {"seed": 2})

    def episode():
        sim = SimpleNamespace(t=119.9, rng=Random(10), order={"a": 1, "b": 2})
        return SimpleNamespace(sim=sim, _adapter=SimpleNamespace(simulation=sim), _observer=SimpleNamespace(_sim=sim))

    old, new = episode(), episode()
    assert same_episode(old, new)
    new.sim.order = {"b": 2, "a": 1}
    assert not same_episode(old, new)
    new.sim.order = old.sim.order.copy()
    new.sim.rng.random()
    assert not same_episode(old, new)


def test_identity_and_empty_eligible_rows_have_exact_zero_gradient():
    logits = torch.arange(45, dtype=torch.float32).reshape(5, 9)
    reference = log_probabilities(logits)
    for mask in (np.ones(5, dtype=bool), np.zeros(5, dtype=bool)):
        terms, derivative = kl_terms(logits, reference, mask, COEFFICIENT)
        assert not terms.any() and not derivative.any()


def test_kl_logit_hook_matches_explicit_loss_and_respects_critic_and_entropy():
    x = torch.linspace(-2, 2, 18, dtype=torch.float64).reshape(2, 9)
    fixed = log_probabilities(x.flip(-1))
    mask = np.array([True, False])
    results = {}
    for mode in ("ppo", "hook", "explicit"):
        logits = x.clone().requires_grad_()
        value = torch.tensor([.3, .7], requires_grad=True)
        distribution = Categorical(logits=logits)
        entropy_loss = -distribution.entropy().mean()
        value_loss = (value - torch.tensor([1., 0.])).square().mean()
        actor_loss = -(distribution.log_prob(torch.tensor([0, 1])) * torch.tensor([.35, -.65])).mean()
        objective = actor_loss + .01 * entropy_loss + .5 * value_loss
        if mode == "explicit":
            objective = objective + COEFFICIENT * kl_divergence(Categorical(logits=fixed), distribution)[mask].sum() / 2
        if mode == "hook":
            _, grad = kl_terms(logits.detach(), fixed, mask, COEFFICIENT)
            logits.register_hook(lambda native: native + grad)
        objective.backward()
        results[mode] = (logits.grad, value.grad, entropy_loss.detach(), value_loss.detach())
    for a, b in zip(results["hook"], results["explicit"], strict=True):
        torch.testing.assert_close(a, b, atol=1e-15, rtol=1e-8)
    assert all(torch.equal(a, b) for a, b in zip(results["hook"][1:], results["ppo"][1:], strict=True))
    assert not torch.equal(results["hook"][0][0], results["ppo"][0][0])
    assert torch.equal(results["hook"][0][1], results["ppo"][0][1])


def test_strict_absolute_boundary_and_cache_in_the_sb3_worker_order():
    times = np.array([[np.nextafter(120., 0), 120.], [0., 220.], [300., 119.]])
    eligible = eligible_observations(times)
    np.testing.assert_array_equal(eligible, [[True, False], [True, False], [False, True]])
    with pytest.raises(ValueError):
        eligible_observations([float("nan")])
    buf = CpuRolloutBuffer(3, Box(-100., 100., (1,)), Discrete(9), device="cpu", n_envs=2)
    buf.observations[...] = np.arange(6).reshape(3, 2, 1)
    actor = torch.nn.Linear(1, 9, bias=False).requires_grad_(False)
    with torch.no_grad():
        actor.weight.copy_(torch.arange(9).reshape(9, 1))
    seen = []
    with actor.register_forward_hook(lambda _, inputs, __: seen.extend(inputs[0].ravel().tolist())):
        mask, cache = reference_cache(actor, buf, eligible, 2, lambda: None)
    np.testing.assert_array_equal(mask, [True, True, False, False, False, True])
    assert seen == [0., 2., 5.]
    indices = np.array([5, 3, 1, 0])
    sampled_obs = buf.swap_and_flatten(buf.observations)[indices]
    torch.testing.assert_close(cache[indices][mask[indices]],
                               log_probabilities(actor(torch.from_numpy(sampled_obs)))[mask[indices]])
    assert not cache.requires_grad and not any(p.grad is not None for p in actor.parameters())


def test_evaluations_are_final_natural_and_exclude_reserved_seeds(tmp_path, monkeypatch):
    for name in ("manifest.json", "model.zip"):
        (tmp_path / name).write_bytes(b"sample")
    cp = SimpleNamespace(directory=tmp_path, model_path=tmp_path / "model.zip")
    monkeypatch.setattr(retention, "training_chain", lambda *a, **kw: [(cp, {"rollout": 256})])
    reused = [{"id": f"d{i}"} for i in range(400)]
    train = {"runtime": {}, "evaluation": {"settings": {}, "reserved_unused": list(range(3001, 3011)),
             "reused_sha256": {row["id"]: retention.evaluation.episode_digest(row) for row in reused}}}
    plan = retention.evaluation_plan(tmp_path, train, "a" * 64, reused, lambda: None)
    assert plan["reset"] == "natural" and plan["physics"] == "nominal"
    assert set(plan["selection"]) == {"E1-256", "E2-256"}
    assert len(plan["tasks"]) == 160
    assert set(task["seed"] for task in plan["tasks"].values()) == set(range(2101, 2121)) | set(range(42001, 42021))


def test_retention_consolidation_uses_paired_common_coverage_and_same_128():
    samples = ("origin", "D1-128", "D2-128", "D1-256", "D2-256", "E1-256", "E2-256")
    rows = []
    for panel, seeds in retention.evaluation.PANELS.items():
        for mode in retention.INFERENCE_KEYS:
            for sample in samples:
                for seed in seeds:
                    seconds = 300 if sample == "D2-256" else 320
                    hp = 70 if sample == "D2-256" else 80
                    raw = {"time_s": seconds, "return": .2 * seconds, "kills": seconds, "xp_collected": seconds,
                           "hp_remaining": 20, "hp_lost": 40, "termination": "death", "ticks": seconds * 60,
                           "decisions": seconds * 15, "reward_components": {}, "actions": {"IDLE": 0, "UP": seconds * 15},
                           "full_wall_steps": 10, "partial_wall_steps": 20, "blocked_decisions": 30,
                           "defense": {"waves": [{"hp_lost": 10}] * 3,
                                       "hp_marks": {"60": {"unconditional_hp": hp}, "120": {"unconditional_hp": hp}}}}
                    task = dict(panel=panel, mode=mode, seed=seed, sample=sample)
                    row = retention.evaluation.episode_row(raw, task, [(0, 60), (60, 120), (120, 487)], 487, "fixture", .1)
                    if sample.endswith("256"):
                        row["phase_offense"] = {"early": {"xp": 12, "kills": 20, "exposure_s": 120},
                                                "late": {"xp": 0, "kills": 0, "exposure_s": seconds - 300}}
                    rows.append(row)
    panels, decision, joint = retention.summarize(rows, lambda: None)
    selected = panels["main"]["stochastic"]
    assert selected["trajectory"]["E2"]["curves"]["return"] == [64, 64, 64]
    assert selected["paired_by_stream"]["7124-256"]["survival_p10"]["ci95"] == [20, 20]
    assert selected["paired_by_stream"]["7124-256"]["paired"]["hp_120_unconditional"]["mean"] == 10
    assert selected["trajectory"]["E2"]["contrasts"]["E2-256_minus_E2-128"]["paired"]["early_xp_per_minute"]["n"] == 0
    assert decision["main"]["stochastic"]["streams"]["E2"]["favorable_direction_vs_D256"]
    # Positivo nos desfechos, com guardas históricas de ofensiva por fase sem cobertura.
    assert joint["stochastic"] == "incomplete_coverage"
    result = {"panels": panels, "decision": decision, "joint": joint, "new_episodes": 160, "reused_episodes": 400}
    assert "sinal favorável com guardas em aberto" in retention.markdown(result)


def test_offense_guard_uses_the_relative_mean_on_paired_seeds():
    keys = {key for name in ("retention_floor", "early_death_ceiling", "progress_floor", "offense_relative_floor",
                             "damage_ceiling_hp_per_min") for key in CRITERIA[name]}
    left = dict.fromkeys(keys, np.full(20, 20.))
    left["late_xp_per_minute"] = np.arange(1., 21.)
    contrasts = {"paired": {key: {"n": 20, "mean": 0, "paired_values": [0.] * 20} for key in keys},
                 "survival_p10": {"delta": 0.}}
    contrasts["paired"]["late_xp_per_minute"] = {"n": 10, "mean": -.30, "paired_values": [-.3] * 10 + [None] * 10}
    results = retention.check_guards(contrasts, left, CRITERIA)
    assert results["late_xp_per_minute"]["bound"] == pytest.approx(-.275)
    assert results["late_xp_per_minute"]["passes"] is False
    assert results["xp_per_minute"]["passes"] is True
