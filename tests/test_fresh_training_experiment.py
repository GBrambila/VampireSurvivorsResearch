from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from vs_sim.config import experimental_config_path, load_config
from vs_sim.research.defense import HP_MARKS_S
from vs_sim.research.episode import Episode, EpisodeSettings


def test_defense_metrics_preserve_trajectory_and_hp_samples():
    pytest.importorskip("torch")
    from scripts.diagnose_survival import CombatProbe, _mark
    from vs_sim.research.evaluate import circular_action

    config = load_config(experimental_config_path())
    settings = EpisodeSettings(horizon_s=65, action_ticks=7)
    plain = Episode(config, settings, seed=42)
    measured = Episode(config, replace(settings, defense_metrics=True), seed=42)
    probe = CombatProbe(plain.sim, HP_MARKS_S)
    with patch.object(plain.sim, "_advance", probe.advance):
        while plain.termination is None:
            action = circular_action(plain.sim.t)
            assert plain.step(action)[:3] == measured.step(action)[:3]
    assert plain.sim.snapshot() == measured.sim.snapshot()
    metrics = measured.metrics()
    defense = metrics.pop("defense")
    assert metrics == plain.metrics()
    for mark in HP_MARKS_S:
        actual = defense["hp_marks"][str(mark)]
        expected = _mark(plain, probe, mark)
        assert actual["status"] == expected["status"]
        assert actual["hp"] == expected["hp"]
        assert actual["unconditional_hp"] == expected["unconditional_hp"]
        if actual["time_s"] is not None:
            assert actual["time_s"] == pytest.approx(expected["time_s"], abs=1e-8)
    assert defense["hp_marks"]["15"]["status"] == "observed_alive"
    assert sum(w["hp_lost"] for w in defense["waves"]) == pytest.approx(metrics["hp_lost"])
    assert sum(defense["actions"].values()) == metrics["decisions"]
    assert defense["direction_runs"]["count"] == defense["action_changes"] + 1
    assert defense["distance_u"] > defense["displacement_u"]
    measured.reset(seed=42)
    assert measured.metrics()["defense"]["distance_u"] == 0
    assert measured.metrics()["defense"]["hp_marks"]["15"]["status"] == "missing"


def test_fresh_profiles_differ_only_in_the_requested_factors():
    pytest.importorskip("stable_baselines3")
    from scripts.fresh_training_queue import ARMS
    from vs_sim.research.experiment import Experiment

    a, b, c = (Experiment.read(path) for _, path in ARMS.values())
    assert replace(a, ppo=replace(a.ppo, architecture="deep_sets_contextual_geometry")) == b
    assert a.ppo.architecture == "deep_sets_contextual"
    assert c == replace(b, environment=replace(b.environment, reward=replace(b.environment.reward, raw_xp=0.5)))
    assert (a.environment.reward.raw_xp, b.environment.reward.raw_xp, c.environment.reward.raw_xp) == (10, 10, 0.5)
    assert (a.environment.horizon_s, a.environment.action_ticks, a.environment.upgrades) == (315, 4, "prefer_slash")
    assert a.environment.defense_metrics
    assert (a.environment.reward.survival_per_second, a.environment.reward.death_penalty) == (0.1, 2)
    assert (a.seeds.train_start, a.seeds.train_count) == (1000, 1000)
    assert a.seeds.development == tuple(range(2001, 2006)) and a.seeds.evaluation == tuple(range(3001, 3011))
    ppo = a.ppo
    assert (ppo.n_envs, ppo.rollout_steps, ppo.steps_per_env, ppo.batch_size, ppo.epochs) == (8, 512, 64, 128, 4)
    assert (ppo.policy_seed, ppo.learning_rate, ppo.gamma, ppo.gae_lambda, ppo.entropy_coefficient) == (
        7123, 0.0001, 0.995, 0.95, 0.01)
    assert ppo.wall_seconds == 21600
    assert a.evaluation_timesteps == tuple(t // 512 * 512 for t in (100000, 250000, 500000, 1000000, 2000000, 3000000))


@pytest.mark.parametrize("outcome", ["transition_budget", "thermal_limit", "wall_limit", "invalid"])
def test_queue_uses_only_remaining_budget_and_stops_on_failure(tmp_path, monkeypatch, outcome):
    pytest.importorskip("stable_baselines3")
    from scripts import fresh_training_queue as queue

    target, halfway = 999936, 499712
    names = [spec[0] for spec in queue.ARMS.values()]
    states = {names[0]: queue.Progress(target),
              names[1]: queue.Progress(halfway, tmp_path / "checkpoint", "interrupted", "interrupt")}
    launches = []

    def inspect(run, _settings, _scenario):
        if states.get(run.name) == "invalid":
            raise ValueError("Checkpoint inválido")
        return states.get(run.name, queue.Progress())

    def execute(args, log):
        run = Path(args[args.index("--output") + 1])
        steps = int(args[args.index("--transitions") + 1])
        assert args[args.index("--n-envs") + 1] == "8"
        assert log.parent.name == run.name
        launches.append((run.name, steps, "--resume" in args))
        run.mkdir()
        if outcome == "invalid":
            states[run.name] = "invalid"
            return 0
        if outcome == "thermal_limit":
            (run / "monitor.json").write_text(json.dumps({"format_version": 1, "status": "interrupted",
                "stop_reason": outcome, "best": None, "latest": None, "recent": []}), encoding="utf-8")
            return 2
        step = target if outcome == "transition_budget" else target - 512
        checkpoint = run / "validated"
        states[run.name] = queue.Progress(step, checkpoint, "completed", outcome)
        (run / "training.json").write_text(json.dumps({"stop_reason": outcome, "checkpoint": str(checkpoint),
            "timesteps_before": target - steps, "timesteps_after": step}), encoding="utf-8")
        return 0

    monkeypatch.setattr(queue, "inspect_run", inspect)
    monkeypatch.setattr(queue, "_execute", execute)
    if outcome == "transition_budget":
        queue.run_queue(tmp_path / "runs", queue.ARMS, 1000000)
        assert launches == [(names[1], target - halfway, True), (names[2], target, False)]
    else:
        with pytest.raises((RuntimeError, ValueError), match=outcome if outcome != "invalid" else "inválido"):
            queue.run_queue(tmp_path / "runs", queue.ARMS, 1000000)
        assert launches == [(names[1], target - halfway, True)]
