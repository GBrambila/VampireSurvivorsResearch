import json
from math import sqrt
from pathlib import Path

import pytest
import torch
from stable_baselines3 import PPO

from scripts import run_ppo_clipping_experiment as experiment
from scripts import run_ppo_selective_experiment as shared
from scripts.diagnose_ppo_update_equivalence import assert_same_rng, rng_state
from scripts.ppo_clipping_updates import ClippingLog, ClippingObserver, ClippingPPO, verify_adam_update
from scripts.ppo_selective_updates import components, training_state
from scripts.ppo_update_trace import array
from test_ppo_selective_experiment import fixture
from vs_sim.research.checkpoint import load_checkpoint_model, read_checkpoint
from vs_sim.research.monitoring import read_status


def train(fixture, tmp_path, mode, seed, *, name, rollout=None, first=None, limits=None):
    checkpoint, plan, initial, thermal = fixture
    plan = {**plan, "arms": {name: {"clip_mode": mode, "collection_action_seed": seed, "freeze": []}}}
    if limits is not None:
        plan["arms"][name]["branch_max_norms"] = limits
    return shared.train_arm(name, tmp_path / name, checkpoint, plan, "a" * 64, initial, thermal, rollout,
                            model_type=ClippingPPO, log_type=ClippingLog, kind=experiment.KIND,
                            make_observer=lambda model, poll, record: ClippingObserver(
                                model, poll, record, mode=mode, collection_seed=seed,
                                first_path=tmp_path / name / "first-minibatch.json", reference=first, branch_max_norms=limits))


@pytest.mark.parametrize("limits, actor_norm", [(None, .5), (experiment.INTERMEDIATE_LIMITS, .15)])
def test_native_independent_clip_allows_higher_joint_norm(fixture, tmp_path, limits, actor_norm):
    checkpoint, _, _, thermal = fixture
    model = load_checkpoint_model(checkpoint, PPO)
    observer = ClippingObserver(model, thermal.poll, lambda row: None, mode="independent",
                                collection_seed=None, first_path=tmp_path / "first.json", branch_max_norms=limits)
    for group in observer.branches.values():
        for p in group.values():
            p.grad = torch.zeros_like(p)
        next(iter(group.values())).grad.view(-1)[0] = 2.0
    before, metadata = observer._apply_clip(torch.nn.utils.clip_grad_norm_, tuple(model.policy.parameters()), .5)
    after = observer._gradient_norms()
    assert float(before) == pytest.approx(2 * sqrt(2))
    assert metadata["clip_factors"] == pytest.approx({"actor": actor_norm / 2, "critic": .25})
    assert after["actor"] == pytest.approx(actor_norm)
    assert after["critic"] == pytest.approx(.5)
    assert after["global"] == pytest.approx(sqrt(actor_norm**2 + .5**2))


def test_paired_updates_rollout_and_optimizer_roundtrip(fixture, tmp_path, monkeypatch):
    checkpoint, plan, initial, thermal = fixture
    save = ClippingLog.save

    def save_without_rng_change(log):
        before = rng_state()
        saved = save(log)
        assert_same_rng(before, rng_state())
        return saved

    monkeypatch.setattr(ClippingLog, "save", save_without_rng_change)
    original = shared.train_arm("A", tmp_path / "A", checkpoint, plan, "a" * 64, initial, thermal, None)
    matching = train(fixture, tmp_path, "global", None, name="native", rollout=original["first_rollout"])
    assert matching["final"] == original["final"]
    assert len(matching["checkpoints"]) == len(original["checkpoints"]) == 3

    seed = experiment.SECOND_STREAM_SEED
    control = train(fixture, tmp_path, "global", seed, name="control")
    first = shared.read_json(tmp_path / "control" / "first-minibatch.json")
    intervention = train(fixture, tmp_path, "independent", seed, name="independent",
                         rollout=control["first_rollout"], first=first)
    varied = shared.read_json(tmp_path / "independent" / "first-minibatch.json")
    comparison = experiment.first_comparison(first, varied)
    assert comparison["batch_and_pre_gradient_bitwise_equal"]
    assert comparison["different_tensors"]["grad_post"] > 0
    assert comparison["different_tensors"]["weights_after"] > 0
    assert comparison["different_tensors"]["adam_after"] > 0
    assert original["first_rollout"]["actions"] != control["first_rollout"]["actions"]
    assert control["first_rollout"] == intervention["first_rollout"]
    assert len(control["checkpoints"]) == len(intervention["checkpoints"]) == 3
    assert not intervention["frozen"]
    for key, count in intervention["final"]["adam_steps_by_component"].items():
        assert count == initial["adam_steps_by_component"][key] + 8
        assert intervention["final_weights_delta"][key]["l2"] > 0
    final = read_checkpoint(Path(intervention["checkpoint"]))
    assert training_state(load_checkpoint_model(final, PPO)) == intervention["final"]
    assert training_state(load_checkpoint_model(checkpoint, PPO)) == initial
    updates = experiment.read_updates(tmp_path / "independent" / "updates.jsonl", checkpoint, plan)
    assert all(sum(batch["situation"]["wave_counts"]) == 4 for row in updates for batch in row["minibatches"])
    assert "action_net" in updates[0]["weights_delta_by_layer"]
    assert experiment.update_summary(updates)["by_majority_wave"]["1"]["minibatches"] == 8

    limits = experiment.INTERMEDIATE_LIMITS
    third = train(fixture, tmp_path, "independent", seed, name="intermediate", rollout=control["first_rollout"],
                  first=first, limits=limits)
    run = tmp_path / "intermediate"
    limited = shared.read_json(run / "first-minibatch.json")
    names = {name for key, group in components(load_checkpoint_model(final, PPO).policy).items() if key.startswith("critic")
             for name in group}
    experiment.verify_first_critic(varied, limited, names)
    assert limited["branch_max_norms"] == limits
    assert limited["after"]["actor"] <= limits["actor"]
    assert experiment.first_comparison(varied, limited)["different_tensors"]["grad_post"] > 0
    plan = {**plan, "arms": {"intermediate": {"clip_mode": "independent", "collection_action_seed": seed,
                                             "freeze": [], "branch_max_norms": limits}}}
    args = (run, third, plan, checkpoint.experiment.ppo, thermal)
    assert experiment.verify_checkpoint_cadence(*args) == [0, 1, 2]
    with pytest.raises(ValueError, match="cadência"):
        experiment.verify_checkpoint_cadence(run, {**third, "checkpoints": third["checkpoints"][::2]}, *args[2:])

    wrong = {**first, "fingerprints": {**first["fingerprints"], "grad_pre": {}}}
    with pytest.raises(ValueError, match="gradiente bruto divergiu"):
        train(fixture, tmp_path, "independent", seed, name="mismatch", rollout=control["first_rollout"], first=wrong)
    assert read_status(tmp_path / "mismatch")["latest"]["new_transitions"] == 0
    assert not (tmp_path / "mismatch" / "first-minibatch.json").exists()


def test_adam_reference_rejects_changed_moment():
    parameter = torch.nn.Parameter(torch.tensor([.8, .4], dtype=torch.float32))
    optimizer = torch.optim.Adam([parameter], lr=.000025)
    parameter.grad = torch.tensor([.3, -.2])
    optimizer.step()
    before = {key: array(value).copy() for key, value in optimizer.state[parameter].items()}
    weight = array(parameter).copy()
    parameter.grad = torch.tensor([-.6, -.1])
    optimizer.step()
    state = optimizer.state[parameter]
    args = (weight, before, array(parameter.grad), array(parameter))
    assert max(verify_adam_update(*args, state, optimizer.param_groups[0]).values()) < 1e-7
    with pytest.raises(ValueError, match="exp_avg"):
        verify_adam_update(*args, {**state, "exp_avg": state["exp_avg"] * 2}, optimizer.param_groups[0])


def test_aggregate_keeps_matched_training_contrasts(monkeypatch):
    fields = {"origin": [1, 2], "s1-global": [10, 20], "s1-independent": [20, 30],
              "s2-global": [10, 20], "s2-independent": [6, 16]}
    rows = [{"id": shared.episode_id(mode, seed, arm), "time_s": times[seed - 1]}
            for arm, times in fields.items() for mode in shared.INFERENCE_KEYS for seed in (1, 2)]
    monkeypatch.setattr(shared, "episode_scalars", lambda row: {"time_s": row["time_s"]})
    result = experiment.evaluation_summary(rows, [1, 2])
    for mode in shared.INFERENCE_KEYS:
        block = result["aggregate"][mode]
        assert block["paired_independent_minus_global"]["time_s"]["mean"] == 3
        assert block["survival_quantile_deltas"]["p10"] == {"delta": pytest.approx(3), "ci95": pytest.approx([3, 3])}
        assert result["streams"]["stream1"]["modes"][mode]["paired"]["s1-independent-s1-global"]["time_s"]["mean"] == 10
    assert result["training_pairs"] == 2
    json.dumps(result, allow_nan=False)


def test_followup_pairs_three_regimes_with_same_seeds(monkeypatch):
    values = {"origin": [1, 2], "s1-global": [10, 20], "s1-independent": [20, 30], "s1-intermediate": [17, 27],
              "s2-global": [10, 20], "s2-independent": [6, 16], "s2-intermediate": [13, 23]}
    rows = [{"id": shared.episode_id(mode, seed, arm), "time_s": times[seed - 1]}
            for arm, times in values.items() for mode in shared.INFERENCE_KEYS for seed in (1, 2)]
    monkeypatch.setattr(shared, "episode_scalars", lambda row: {"time_s": row["time_s"]})
    result = experiment.evaluation_summary(rows, [1, 2], runs=experiment.FOLLOWUP_RUNS)
    for mode in shared.INFERENCE_KEYS:
        for stream in result["streams"].values():
            assert len(stream["modes"][mode]["metrics"]) == 4
            assert len(stream["modes"][mode]["paired"]) == 6
        contrasts = result["aggregate"][mode]["contrasts"]
        for contrast, effect in {"intermediate-global": 5, "intermediate-independent": 2}.items():
            assert contrasts[contrast]["paired"]["time_s"]["paired_values"] == [effect, effect]
            assert contrasts[contrast]["paired"]["time_s"]["mean_ci95"] == [effect, effect]
    json.dumps(result, allow_nan=False)
