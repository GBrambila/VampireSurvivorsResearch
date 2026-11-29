from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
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
    from scripts.fresh_training_queue import ARMS, DEFAULT_ARMS
    from vs_sim.research.experiment import Experiment

    a, b, c = (Experiment.read(ARMS[arm][1]) for arm in DEFAULT_ARMS)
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


def test_gamma999_profile_differs_from_b_only_in_gamma():
    pytest.importorskip("stable_baselines3")
    from scripts.fresh_training_queue import ARMS
    from vs_sim.research.experiment import Experiment

    base = json.loads(ARMS["B"][1].read_bytes())
    variant = json.loads(ARMS["D"][1].read_bytes())
    assert base["ppo"]["gamma"] == 0.995
    assert variant == {**base, "ppo": {**base["ppo"], "gamma": 0.999}}
    assert Experiment.from_dict(variant).ppo.gamma == 0.999


def test_arm_e_completes_factorial_without_changing_other_settings():
    pytest.importorskip("stable_baselines3")
    from scripts.fresh_training_queue import ARMS

    c, d, e = (json.loads(ARMS[arm][1].read_bytes()) for arm in ("C", "D", "E"))
    assert ARMS["E"][0] == "E-v2g-xp050-gamma999"
    assert c["ppo"]["gamma"] == 0.995 and d["environment"]["reward"]["raw_xp"] == 10
    assert e == {**c, "ppo": {**c["ppo"], "gamma": 0.999}}
    assert e == {**d, "environment": {**d["environment"], "reward": {**d["environment"]["reward"], "raw_xp": 0.5}}}


def test_gamma999_reaches_ppo_with_equal_initial_weights():
    pytest.importorskip("stable_baselines3")
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan

    from scripts.fresh_training_queue import ARMS, SCENARIO
    from vs_sim.research.architecture import observation_encoder
    from vs_sim.research.env import ResearchEnv
    from vs_sim.research.experiment import Experiment
    from vs_sim.research.train import _training_model, _weights_sha256

    b, c, d, e = (Experiment.read(ARMS[arm][1]) for arm in ("B", "C", "D", "E"))
    config = load_config(SCENARIO)
    encoder = observation_encoder(b.ppo.architecture, b.environment.observation.common_limit)

    def make_env():
        return ResearchEnv(config, b.environment, encoder=encoder)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    wrapped = VecCheckNan(DummyVecEnv([make_env] * b.ppo.n_envs), raise_exception=True)
    try:
        weights = []
        for experiment in (b, c, d, e):
            model = _training_model(wrapped, experiment, resume=None, new_reward_stage=False)
            assert model.gamma == model.rollout_buffer.gamma == experiment.ppo.gamma
            assert model.gae_lambda == model.rollout_buffer.gae_lambda == 0.95
            assert model.n_envs == 8 and model.n_steps == 64 and model.clip_range(1.0) == 0.2
            assert model.num_timesteps == 0 and not model.policy.optimizer.state
            assert all(env.episode.decisions == 0 for env in wrapped.venv.envs)
            weights.append(_weights_sha256(model))
        assert len(set(weights)) == 1
    finally:
        wrapped.close()
        torch.set_num_threads(threads)


@pytest.mark.parametrize(("options", "expected"), [
    ((), ("A", "B", "C")), (("--arm", "D"), ("D",)), (("--arm", "E"), ("E",)),
])
def test_gamma999_is_opt_in(options, expected, monkeypatch):
    pytest.importorskip("stable_baselines3")
    from scripts import fresh_training_queue as queue

    with patch.object(queue, "run_queue") as run:
        monkeypatch.setattr(sys, "argv", ["queue", "--plan", *options])
        queue.main()
    run.assert_called_once_with(queue.RUNS, expected, 3000000, plan_only=True, recover_failed=False)


def test_failed_recovery_uses_only_the_published_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("stable_baselines3")
    from scripts import fresh_training_queue as queue
    from vs_sim.config import read_config_data
    from vs_sim.research.experiment import Experiment

    name, profile = queue.ARMS["C"]
    run = tmp_path / name
    run.mkdir()
    published = run / "checkpoints" / "step-00050688"
    monitor = run / "monitor.json"
    reference = {"checkpoint": "checkpoints/step-00050688", "timesteps": 50688}
    monitor.write_text(json.dumps({"format_version": 1, "status": "failed", "stop_reason": None,
                                   "latest": reference, "best": reference, "recent": []}), encoding="utf-8")
    before = monitor.read_bytes()
    settings, scenario = Experiment.read(profile), read_config_data(queue.SCENARIO)
    manifest = {"scenario": scenario, "timesteps": 50688, "training_seed_cursor": 8,
                "training_execution": {"n_envs": 8, "seed_origin_cursor": 0, "worker_episode_cursors": [1] * 8},
                "development_evaluation": {"clock_start_step": 0, "timesteps": 50688,
                                           "seeds": settings.seeds.development}}
    optimizer = SimpleNamespace(state={0: {"step": 1}})
    model = SimpleNamespace(clip_range=lambda _: 0.2, policy=SimpleNamespace(optimizer=optimizer))

    def load(path):
        assert path == published
        return SimpleNamespace(model=model, checkpoint=SimpleNamespace(directory=path, experiment=settings,
                                                                    manifest=manifest))

    monkeypatch.setattr(queue, "load_policy", load)
    with pytest.raises(ValueError, match="failed"):
        queue.inspect_run(run, settings, scenario)
    with pytest.raises(ValueError, match="um único braço"):
        queue.run_queue(tmp_path, queue.DEFAULT_ARMS, 3000000, recover_failed=True)
    restored = queue.inspect_run(run, settings, scenario, recover_failed=True)
    assert restored == queue.Progress(50688, published, "failed")
    queue.run_queue(tmp_path, ("C",), 3000000, plan_only=True, recover_failed=True)
    assert monitor.read_bytes() == before and not (tmp_path / "logs").exists()

    optimizer.state.clear()
    with pytest.raises(ValueError, match="otimizador"):
        queue.inspect_run(run, settings, scenario, recover_failed=True)
    manifest["training_seed_cursor"] = 9
    with pytest.raises(ValueError, match="seeds"):
        queue.inspect_run(run, settings, scenario, recover_failed=True)
    with pytest.raises(ValueError, match="treino existente"):
        queue.inspect_run(tmp_path / "other", settings, scenario, recover_failed=True)
    assert monitor.read_bytes() == before


@pytest.mark.parametrize("outcome", ["transition_budget", "thermal_limit", "wall_limit", "invalid"])
def test_queue_uses_only_remaining_budget_and_stops_on_failure(tmp_path, monkeypatch, outcome):
    pytest.importorskip("stable_baselines3")
    from scripts import fresh_training_queue as queue

    target, halfway = 999936, 499712
    names = [queue.ARMS[arm][0] for arm in queue.DEFAULT_ARMS]
    states = {names[0]: queue.Progress(target),
              names[1]: queue.Progress(halfway, tmp_path / "checkpoint", "interrupted", "interrupt")}
    launches = []

    def inspect(run, _settings, _scenario, *, recover_failed=False):
        assert not recover_failed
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
        queue.run_queue(tmp_path / "runs", queue.DEFAULT_ARMS, 1000000)
        assert launches == [(names[1], target - halfway, True), (names[2], target, False)]
    else:
        with pytest.raises((RuntimeError, ValueError), match=outcome if outcome != "invalid" else "inválido"):
            queue.run_queue(tmp_path / "runs", queue.DEFAULT_ARMS, 1000000)
        assert launches == [(names[1], target - halfway, True)]
