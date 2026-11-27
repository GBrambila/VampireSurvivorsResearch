from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from vs_sim.config import experimental_config_path, load_config
from vs_sim.research.experiment import Experiment


EXPERIMENT = Path(__file__).resolve().parents[1] / "config" / "rl_ppo.json"
LONG_EXPERIMENT = EXPERIMENT.with_name("rl_ppo_180s.json")


def test_seed_plan_is_configured_and_reserves_evaluation_and_development():
    plan = Experiment.read(EXPERIMENT).seeds
    assert plan.training_seed(0) == 1000
    assert plan.training_seed(999) == 1999
    assert plan.training_seed(1000) == 1000
    assert set(plan.development).isdisjoint(plan.evaluation)
    with pytest.raises(ValueError, match="distintas"):
        replace(plan, development=(1000,))
    with pytest.raises(ValueError, match="distintas"):
        replace(plan, evaluation=plan.development)


def test_baselines_share_environment_and_have_seeded_replay():
    pytest.importorskip("gymnasium")
    from vs_sim.rl import Action
    from vs_sim.research.evaluate import BASELINES, FIXED_DIRECTIONS, baseline, evaluate

    a, b = baseline("random", 21), baseline("random", 21)
    assert [a(0) for _ in range(20)] == [b(1) for _ in range(20)]
    experiment = Experiment.read(EXPERIMENT)
    settings = replace(experiment.environment, horizon_s=0.3)
    result = evaluate(load_config(experimental_config_path()), settings, experiment.seeds.development[:2])
    assert tuple(result["policies"]) == BASELINES
    for report in result["policies"].values():
        assert report["summary"]["horizon_rate"] == 1
        assert report["summary"]["time_s"]["mean"] == pytest.approx(0.3)
        assert all(row["termination"] == "horizon" and row["ticks"] == 18 for row in report["episodes"])
        assert list(report["summary"]["actions"]) == [action.name for action in Action]
        assert sum(report["summary"]["actions"].values()) == sum(row["decisions"] for row in report["episodes"])
        assert sum(report["summary"]["action_frequencies"].values()) == pytest.approx(1)
    assert set(FIXED_DIRECTIONS.values()) == set(Action) - {Action.IDLE}
    for name, direction in FIXED_DIRECTIONS.items():
        assert result["policies"][name]["summary"]["action_frequencies"][direction.name] == 1


def test_long_experiment_extends_horizon_and_budget_with_same_rules():
    first, second = Experiment.read(EXPERIMENT), Experiment.read(LONG_EXPERIMENT)
    assert second.environment == replace(first.environment, horizon_s=180)
    assert second.seeds == first.seeds
    assert second.ppo == replace(first.ppo, transitions=500000, wall_seconds=7200)
    assert second.ppo.scheduled_transitions == 499712
    assert second.evaluation_interval_seconds == 300


@pytest.mark.parametrize("override", [False, True])
def test_checkpoint_evaluation_uses_explicit_profile_with_original_settings(tmp_path, monkeypatch, override):
    pytest.importorskip("stable_baselines3")
    from vs_sim.research import checkpoint, evaluate

    profile = experimental_config_path()
    corrected = load_config(profile)
    frozen = replace(corrected, player_max_hp=100)
    experiment = Experiment.read(LONG_EXPERIMENT)
    saved = SimpleNamespace(config=frozen, experiment=experiment, action=lambda _: 0)
    monkeypatch.setattr(checkpoint, "load_policy", lambda _: saved)

    def check_evaluation(config, settings, seeds, *, references, agent):
        assert config == (corrected if override else frozen)
        assert settings == experiment.environment
        assert seeds == experiment.seeds.development
        assert references == () and agent is saved.action
        return {"seeds": list(seeds)}

    monkeypatch.setattr(evaluate, "evaluate", check_evaluation)
    output = tmp_path / "result.json"
    args = ["evaluate", "--checkpoint", str(tmp_path), "--split", "development", "--only-agent",
            "--output", str(output)]
    if override:
        args += ["--evaluation-config", str(profile)]
    monkeypatch.setattr(sys, "argv", args)
    evaluate.main()
    report = json.loads(output.read_bytes())
    assert report["checkpoint"] == str(tmp_path)
    assert report["profile"] == (str(profile) if override else None)
    assert saved.config is frozen


def test_audit_validates_a_complete_recorded_observation():
    pytest.importorskip("numpy")
    from vs_sim.research.audit import read_observations

    fixtures = Path(__file__).parent / "fixtures" / "observation_contract"
    report = read_observations(fixtures / "live-0280.json", fixtures)
    assert report["schema_validated"]
    assert report["lines"] == report["active_with_perception"] == 1
    assert report["states"] == {"playing": 1}
