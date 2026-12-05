from copy import deepcopy
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
import torch

from scripts import ppo_late_evaluation as evaluation, ppo_late_weighting as weighting, ppo_progressive_training as training
from scripts.diagnose_ppo_late_weighting import DiagnosticEnv, ScalarCapture, compare, frozen_buffer, worker_signature
from scripts.ppo_confirmation_common import read_json
from scripts.ppo_late_weighting import surrogate_terms, temporal_weights, update_digest
from scripts.ppo_selective_updates import training_state
from scripts.run_ppo_late_weighting import train_late_arm
from test_ppo_progressive import example_episode, smoke_plan
from test_ppo_selective_experiment import fixture  # noqa: F401
from vs_sim.research.checkpoint import load_checkpoint_model
from vs_sim.research.monitoring import read_status


@pytest.mark.parametrize("times, expected", [
    ([299., np.nextafter(300., -np.inf)], [1., 1.]),
    ([300., np.nextafter(300., np.inf)], [1., 1.]),
    ([299., 0., 300., 325.], [2/3, 2/3, 4/3, 4/3]),
    ([299., 0., 300.], [.75, .75, 1.5]),
])
def test_temporal_threshold_and_rollout_normalization(times, expected):
    eligible, weight = temporal_weights(times)
    np.testing.assert_array_equal(eligible, np.asarray(times) >= 300.)
    np.testing.assert_allclose(weight, expected)
    assert weight.mean() == pytest.approx(1.)
    assert weight[eligible].sum() / len(times) == pytest.approx(2 * eligible.sum() / (len(times) + eligible.sum()))


def test_clipped_signed_actor_terms_and_gradients():
    advantages = torch.tensor([1., 1., -1., -1., 1., -1.])
    ratio = torch.tensor([1.4, .6, 1.4, .6, 1., 1.], requires_grad=True)
    weights = torch.tensor([.8, 1.6, .8, 1.6, .8, .8])
    raw, weighted = surrogate_terms(advantages, ratio, .2, weights)
    torch.testing.assert_close(raw, torch.tensor([1.2, .6, -1.4, -.8, 1., -1.]))
    torch.testing.assert_close(weighted, raw * weights)
    (-weighted.mean()).backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([0., -1.6, .8, 0., -.8, .8]) / len(ratio))


def test_scalar_capture_truncation_and_frozen_minibatches(fixture, tmp_path):
    origin, _, initial, thermal = fixture
    with training.resumed_workers(origin, thermal.poll, wrapper=DiagnosticEnv) as (_, vec, wrapped):
        model = load_checkpoint_model(origin, training.ProgressivePPO, env=wrapped)
        model.set_logger(configure(None, []))
        waves = tuple(w.end for w in origin.config.waves)
        tape = ScalarCapture(vec, waves, thermal.poll)
        model._setup_learn(model.n_steps, callback=tape, reset_num_timesteps=False)
        assert model.collect_rollouts(wrapped, tape, model.rollout_buffer, model.n_steps)
        rng = training.rng_state()
        payload, = vec.env_method("continuation_state")
        assert worker_signature(payload) == worker_signature(pickle.dumps(pickle.loads(payload), protocol=5))
        result, shape, indices = tape.finish(model, rng)
        assert result["truncations"] == 1 and not result["true_terminals"]
        terminal = next(row for row in result["rows"] if row["truncated"])
        assert terminal["next_value"] == terminal["terminal_value"]
        assert terminal["buffer_reward"] == pytest.approx(terminal["env_reward"] + model.gamma * terminal["next_value"])
        assert training_state(model) == {**initial, "timesteps": initial["timesteps"] + model.n_steps}
        for epoch in range(model.n_epochs):
            assert sorted(sum((item["indices"] for item in result["minibatches"] if item["epoch"] == epoch + 1), [])) == list(
                range(model.n_steps))
        raw = frozen_buffer(model.rollout_buffer)
        # O relógio sintético só testa a associação de amostras à loss, com a fita física intacta.
        times, *rest = shape
        mixed = times.copy()
        mixed[::2] += 300
        proof = compare(origin, raw, (mixed, *rest), rng, indices, tmp_path, thermal.poll, neutral=False)
        assert all(proof["properties"].values())
        for eligible_time in (times, times + 300):
            homogeneous = compare(origin, raw, (eligible_time, *rest), rng, indices, tmp_path, thermal.poll, neutral=True)
            assert all(homogeneous["properties"].values())
        vec.reset_infos = [{}]  # SubprocVecEnv pode perder esse metadado ao restaurar um worker sem reset.
        assert model.collect_rollouts(wrapped, tape, model.rollout_buffer, model.n_steps)
        assert tape.finish(model, training.rng_state())[0]["decisions"] == model.n_steps


@pytest.mark.parametrize(("trial", "control", "mixed"), [("C1", "A1", False), ("C2", "A2", False), ("C2", "A2", True)])
def test_published_trial_resumes_exactly_and_verifies_control(fixture, tmp_path, monkeypatch, trial, control, mixed):
    origin, prior, initial, thermal = fixture
    plan = smoke_plan(origin, initial, prior)
    digest = "c" * 64
    reference = tmp_path / control
    training.train_arm(reference, control, origin, plan, digest, thermal, lambda *_: None)
    checkpoints = training.verified_checkpoints(reference, control, plan, digest, thermal.poll)
    _, one = checkpoints[1]
    first = read_json(reference / "first-minibatch.json")
    log = json.loads((reference / "updates.jsonl").read_bytes().splitlines()[0])
    new_plan = deepcopy(plan)
    new_plan.update(arms={trial: plan["arms"][control]}, controls={trial: {
        "first_rollout": one["first_rollout"], "first_minibatch": first["fingerprints"],
        "unit_update_sha256": [update_digest(log)], "unit_prefix_final": one["state"], "unit_prefix_rollouts": 1,
    }})
    if mixed:
        monkeypatch.setattr(weighting, "LATE_S", .07)
        new_plan["controls"][trial].update(unit_update_sha256=[], unit_prefix_rollouts=0)
    direct, split = tmp_path / "direct", tmp_path / "split"
    train_late_arm(direct, trial, origin, new_plan, digest, thermal, lambda *_: None)

    def stop(*_):
        raise InterruptedError("interrupção sintética")

    with pytest.raises(InterruptedError, match="sintética"):
        train_late_arm(split, trial, origin, new_plan, digest, thermal, stop)
    assert read_status(split)["status"] == "interrupted"
    train_late_arm(split, trial, origin, new_plan, digest, thermal, lambda *_: None)
    assert read_status(split)["status"] == "completed"
    assert (split / "updates.jsonl").read_bytes() == (direct / "updates.jsonl").read_bytes()
    final = training.verified_checkpoints(split, trial, new_plan, digest, thermal.poll)
    assert (final[-1][1]["state"] != checkpoints[-1][1]["state"]) == mixed
    assert training_state(load_checkpoint_model(final[-1][0], PPO)) == final[-1][1]["state"]
    for line in (split / "updates.jsonl").read_bytes().splitlines():
        row = json.loads(line)["temporal"]
        assert bool(row["eligible"]) == mixed
        assert row["empty"] is not mixed
        assert sum(s["weight_sum"] for s in row["strata"].values()) == pytest.approx(plan["rollout_transitions"])
        assert row["transition_totals"]["active_s"] > 0 and row["transition_totals"]["xp_collected"] >= 0
    broken = deepcopy(new_plan)
    broken["controls"][trial]["first_rollout"] = {}
    with pytest.raises(ValueError, match="primeiro rollout"):
        train_late_arm(tmp_path / "broken", trial, origin, broken, digest, thermal, lambda *_: None)
    assert read_status(tmp_path / "broken")["status"] == "failed"


def test_phase_offense_has_explicit_boundaries_and_exposure():
    phases = evaluation.PhaseOffense()
    for start, xp, kills in ((0., 10, 5), (119.99, 4, 2), (120., 5, 3), (300., 3, 2)):
        phases(start, {"xp_collected": xp, "kills": kills})
    assert phases.result({"time_s": 320., "xp_collected": 22, "kills": 12}) == {
        "early": {"xp": 14, "kills": 7, "exposure_s": 120.},
        "middle": {"xp": 5, "kills": 3, "exposure_s": 180.},
        "late": {"xp": 3, "kills": 2, "exposure_s": 20.},
    }


def test_only_c1_c2_are_evaluated_and_final_seeds_stay_reserved(tmp_path, monkeypatch):
    checkpoint = SimpleNamespace(directory=tmp_path)
    monkeypatch.setattr(evaluation, "training_chain", lambda *a, **k: [
        (checkpoint, {"rollout": count}) for count in (0, 41, 128, 256)])
    monkeypatch.setattr(evaluation, "checkpoint_hashes", lambda _: {})
    plan = {"controls": {trial: {"arm": control, "unit_prefix_rollouts": 8} for _, control, trial in evaluation.PAIRS},
            "evaluation": {"settings": {}, "reserved_unused": list(range(3001, 3011))}}
    reused = [{"id": str(i)} for i in range(320)]
    got = evaluation.evaluation_plan(tmp_path, plan, "d" * 64, reused, lambda: None)
    assert len(got["tasks"]) == 240 and len(got["reused_sha256"]) == 320
    assert set(got["selection"]) == {"C1-128", "C1-256", "C2-128", "C2-256"}
    assert sum(row["panel"] == "complementary" for row in got["tasks"].values()) == 80
    assert not {row["seed"] for row in got["tasks"].values()} & set(range(3001, 3011))


def test_short_stage_samples_preserve_missing_offense():
    modes = evaluation.INFERENCE_KEYS
    seeds = (2101, 2102)
    samples = ["origin", *(f"{arm}-{stage}" for _, a, c in evaluation.PAIRS for arm in (a, c) for stage in (128, 256))]
    rows = []
    for sample in samples:
        for mode in modes:
            for seed in seeds:
                row = example_episode(dict(sample=sample, panel="main", mode=mode, seed=seed))
                row["waves"].append({"wave": 2, "start_s": 60, "end_s": 120, "exposure_s": 0, "survived": False})
                row["defense"]["waves"].append({"hp_lost": 0.0})
                rows.append(row)
    panels = {mode: evaluation.evaluation.learning_panel(
        rows, seeds, mode, "main", arm_pairs=evaluation.PAIRS, treatment="late_weighting", vectorize=evaluation.vectors)
              for mode in modes}
    assert not any(mode["concordant_with_recorded_guards"] for mode in evaluation.decision(panels).values())
    assert panels["deterministic"]["paired_by_stream"]["7123-256"]["paired"]["early_xp_per_minute"]["n"] == 0



def test_late_consolidation_documented_output(tmp_path, monkeypatch):
    common = evaluation.evaluation
    monkeypatch.setattr(common, "PANELS", {"main": (2101,), "complementary": (42001,)})
    monkeypatch.setattr(common, "BOOTSTRAP_DRAWS", 10)
    monkeypatch.setattr(evaluation, "BOOTSTRAP_DRAWS", 10)
    monkeypatch.setattr(evaluation, "optimization", lambda *args: {})
    folder = tmp_path / "evaluation"
    (folder / "episodes").mkdir(parents=True)
    tasks, histories = {}, []
    for panel, markers in common.ANCHORS.items():
        histories.extend(common.tasks_for(panel, "origin").values())
        for _, a, c in evaluation.PAIRS:
            for marker in markers:
                histories.extend(common.tasks_for(panel, f"{a}-{marker}").values())
                tasks.update(common.tasks_for(panel, f"{c}-{marker}"))

    def row(task):
        result = example_episode(task)
        result["waves"].append({"wave": 2, "start_s": 60, "end_s": 120, "exposure_s": 0, "survived": False})
        result["defense"]["waves"].append({"hp_lost": 0.0})
        return result

    plan = {"tasks": tasks, "prefix_equivalence": {"C1": {"verified": True}, "C2": {"verified": True}}}
    common.atomic_json(folder / "plan.json", plan)
    digest = common._file_digest(folder / "plan.json")
    for key, task in tasks.items():
        episode = row(task)
        episode["phase_offense"] = {"early": {"xp": 2, "kills": 1, "exposure_s": 10.}}
        common.atomic_json(folder / "episodes" / f"{key}.json",
                           {"plan_sha256": digest, "episode_sha256": common.episode_digest(episode), "episode": episode})
    common.atomic_json(folder / "status.json", {"status": "completed", "plan_sha256": digest})
    evaluation.consolidate(tmp_path, {}, "p" * 64, plan, list(map(row, histories)), SimpleNamespace(poll=lambda: None))
    result = read_json(folder / "summary.json")
    assert result["new_episodes"] == 12 and result["reused_episodes"] == 16
    assert result["panels"]["main"]["stochastic"]["metrics"]["C1-256"]["early_xp_per_minute"]["mean"] == 12
    assert result["panels"]["main"]["stochastic"]["metrics"]["A1-256"]["early_xp_per_minute"]["n"] == 0
    assert evaluation.REFINEMENT_CONTRAST in result["panels"]["main"]["stochastic"]
    assert (folder / "learning-curves.png").read_bytes().startswith(b"\x89PNG")
    assert "Contraste C − A" in (folder / "REPORT.md").read_text(encoding="utf-8")
