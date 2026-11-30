from dataclasses import replace
import json
from pathlib import Path
import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan

from scripts.evaluate_battery_g import _cached, paired
from scripts.run_contact_training import BATTERY_G_PLAN, DEFAULT_PLAN, PROFILE, _experiment, _latest
from scripts.summarize_battery_g import _collection, curve
from vs_sim.config import parse_config, read_config_data
from vs_sim.research.checkpoint import load_checkpoint_model, optimizer_sha256, read_checkpoint, save_checkpoint, stochastic_policy_action
from vs_sim.research.contact_transfer import TRANSFER_PLAN_FILE, transfer_binding, transfer_plan
from vs_sim.research.development import evaluate_policy_panel
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.experiment import Experiment
from vs_sim.research.monitoring import RunJournal, atomic_json
from vs_sim.research.policy_panel import _categorical, _drift, preserve_training_rng
from vs_sim.research.stability import adam_steps, update_counts
from vs_sim.research.train import TimedPPO, _training_model, _weights_sha256
from vs_sim.research.thermal import ThermalMonitor
from vs_sim.research.training_env import WorkerSeeds
from vs_sim.research.training_windows import TrainingWindows


SOURCE = 2_789_888
PLAN = json.loads(BATTERY_G_PLAN.read_bytes())
MATRIX = (
    ("G1-lr005-b512", .00005, 2048, 512, 4, .95, 16),
    ("G2-lr001-b512", .00001, 2048, 512, 4, .95, 16),
    ("G3-lr010-b512", .00010, 2048, 512, 4, .95, 16),
    ("G4-lr001-b128", .00001, 2048, 128, 4, .95, 64),
    ("G5-lr005-b256", .00005, 2048, 256, 4, .95, 32),
    ("G6-lr005-b512-e2", .00005, 2048, 512, 2, .95, 8),
    ("G7-lr005-b512-r8192", .00005, 8192, 512, 4, .95, 64),
    ("G8-lr005-b512-gae098", .00005, 2048, 512, 4, .98, 16),
)


class TinyEnv(gym.Env):
    def __init__(self, shape, ending=None):
        self.observation_space = gym.spaces.Box(-1, 1, shape=shape, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.ending = ending

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        self.steps += 1
        observation = np.full(self.observation_space.shape, min(self.steps, 2) / 2, np.float32)
        ended = self.steps == 2
        return observation, 1., ended and self.ending == "terminated", ended and self.ending == "truncated", {}


@pytest.fixture(scope="module")
def historical_checkpoint(tmp_path_factory):
    torch.set_num_threads(1)
    original = Experiment.read(Path("config/rl_ppo_fresh_v2g_xp050_gamma999.json"))
    original = replace(original, ppo=replace(original.ppo, rollout_steps=64, batch_size=8, epochs=1, transitions=64))
    scenario = read_config_data(Path("config/forest_rl_315s.json"))
    env = DummyVecEnv([lambda: TinyEnv(original.encoder().shape) for _ in range(8)])
    try:
        model = _training_model(VecCheckNan(env), original, None, False)
        model.learn(total_timesteps=64)
        model.num_timesteps = SOURCE
        path = tmp_path_factory.mktemp("historical") / "checkpoint"
        save_checkpoint(path, model, scenario, original, 1619)
    finally:
        env.close()
    return read_checkpoint(path)


@pytest.mark.parametrize(("name", "rate", "rollout", "batch", "epochs", "gae", "steps"), MATRIX,
                         ids=[entry[0].split("-")[0] for entry in MATRIX])
def test_battery_config_transfer_real_update_and_checkpoint(
        historical_checkpoint, tmp_path, name, rate, rollout, batch, epochs, gae, steps):
    source = historical_checkpoint
    spec = {**PLAN, **PLAN["arms"][name]}
    exp = _experiment(source, spec, PLAN["new_transitions"])
    assert (exp.ppo.learning_rate, exp.ppo.rollout_steps, exp.ppo.batch_size, exp.ppo.epochs,
            exp.ppo.gae_lambda) == (rate, rollout, batch, epochs, gae)
    assert exp.ppo.scheduled_transitions == 1_007_616
    assert exp.evaluation_timesteps == (2_888_192, 3_035_648, 3_289_600, 3_543_552, 3_797_504)
    assert exp.panel_timesteps == (SOURCE, 2_798_080, 2_822_656, 2_888_192)
    assert exp.ppo.gamma == .999 and exp.ppo.entropy_coefficient == .01 and exp.ppo.n_envs == 8
    assert exp.environment == source.experiment.environment and exp.seeds == source.experiment.seeds
    scenario = read_config_data(PROFILE, contact_base=source.manifest["scenario"])
    plan = transfer_plan(scenario, exp, source, tmp_path / "run", "preserve")
    env = DummyVecEnv([lambda: TinyEnv(exp.encoder().shape) for _ in range(8)])
    wrapped = VecCheckNan(env)
    try:
        origin = load_checkpoint_model(source, TimedPPO)
        model = _training_model(wrapped, exp, source, False, plan)
        before = _weights_sha256(model)
        assert _weights_sha256(origin) == before
        assert optimizer_sha256(origin, ignore_lr=True) == optimizer_sha256(model, ignore_lr=True)
        vector = env.reset()[0]
        assert model.predict(vector, deterministic=True)[0] == origin.predict(vector, deterministic=True)[0]
        a, b = (stochastic_policy_action(policy, 2101) for policy in (origin.policy, model.policy))
        assert [a(vector) for _ in range(32)] == [b(vector) for _ in range(32)]
        assert model.effective_ppo["buffer_observation_shape"] == (rollout // 8, 8, 6200)
        model.stability_path = tmp_path / "ppo-stability.jsonl"
        model.stability_every = exp.stability_every_rollouts
        used_rates = []
        with model.policy.optimizer.register_step_pre_hook(
                lambda *_: used_rates.append(tuple(g["lr"] for g in model.policy.optimizer.param_groups))):
            model.learn(total_timesteps=rollout, reset_num_timesteps=False)
        assert used_rates == [(rate,)] * steps
        counters = update_counts(model, plan, check_tensors=True)
        assert (counters["rollouts"], counters["epochs"], counters["minibatches"], counters["adam_steps"]) == (
            1, epochs, steps, steps)
        assert adam_steps(model) == adam_steps(origin) + steps
        assert _weights_sha256(model) != before
        diagnostic = json.loads(model.stability_path.read_bytes())
        assert diagnostic["updates"] == counters
        assert diagnostic["sb3"]["train/learning_rate"] == rate
        assert diagnostic["gradient_norm_post_clip"]["p95"] <= .500001
        path = tmp_path / "updated"
        save_checkpoint(path, model, scenario, exp, 1619, contact_transfer=plan)
        resumed = _training_model(wrapped, exp, read_checkpoint(path), False)
        assert resumed.effective_ppo == model.effective_ppo and resumed.num_timesteps == SOURCE + rollout
        assert optimizer_sha256(resumed) == optimizer_sha256(model)
        assert update_counts(resumed, plan) == counters
        if name.startswith("G8-"):
            resumed.stability_path = model.stability_path
            resumed.stability_every = exp.stability_every_rollouts
            resumed.learn(total_timesteps=rollout, reset_num_timesteps=False)
            sample = json.loads(resumed.stability_path.read_bytes().splitlines()[-1])
            assert sample["updates"]["adam_steps"] == steps * 2
            assert sample["effective_ppo"]["gae_lambda"] == .98
    finally:
        env.close()


def test_exact_matrix_and_reserved_seed_partitions(historical_checkpoint):
    assert tuple(PLAN["arms"]) == tuple(name for name, *_ in MATRIX)
    spec = json.loads(DEFAULT_PLAN.read_bytes())
    old = [_experiment(historical_checkpoint, {**spec, **spec["arms"][name]}, PLAN["new_transitions"]).ppo
           for name in spec["arms"]]
    assert all(_experiment(historical_checkpoint, {**PLAN, **arm}, PLAN["new_transitions"]).ppo not in old
               for arm in PLAN["arms"].values())
    seeds = historical_checkpoint.experiment.seeds
    workers = WorkerSeeds(0, (193, 199, 209, 199, 207, 201, 200, 211))
    observed = [seeds.training_seed(index) for partition in workers.partitions(seeds.train_count)
                for indices in partition for index in indices]
    assert len(set(observed)) == len(observed) == 1000
    assert not set(observed).intersection((*seeds.development, *INDEPENDENT_SEEDS, *seeds.evaluation))
    assert all(seeds.training_seed(cursor) in observed for cursor in range(100_000, 105_000))


def test_queue_recovers_interrupted_initialization_only_with_published_plan(historical_checkpoint, tmp_path, monkeypatch):
    from vs_sim.research import train as trainer

    source = historical_checkpoint
    exp = _experiment(source, {**PLAN, **PLAN["arms"][MATRIX[0][0]]}, 2048)
    scenario = read_config_data(PROFILE, contact_base=source.manifest["scenario"])
    run = tmp_path / "failed-initialization"
    transfer = transfer_plan(scenario, exp, source, run, "preserve")
    run.mkdir()
    RunJournal(run).set_status("starting")
    with pytest.raises(ValueError, match="encerramento inesperado"):
        _latest(run, source, scenario, exp, transfer, recover_failed=False)
    with pytest.raises(FileNotFoundError):
        _latest(run, source, scenario, exp, transfer, recover_failed=True)
    atomic_json(run / TRANSFER_PLAN_FILE, transfer_binding(transfer))
    assert _latest(run, source, scenario, exp, transfer, recover_failed=True) == (None, 0, ("starting", None))
    thermal = ThermalMonitor(None, required=True)
    monkeypatch.setattr(thermal, "poll", lambda: None)
    monkeypatch.setattr(trainer, "_train", lambda *args, **kwargs: {"stop_reason": "interrupt"})
    assert trainer.train(scenario, exp, run, resume=source, contact_optimizer="preserve", thermal=thermal,
                         recover_initial_contact=True)["stop_reason"] == "interrupt"
    assert _latest(run, source, scenario, exp, transfer, recover_failed=False) == (None, 0, ("interrupted", "interrupt"))


def test_actual_sb3_gae_bootstraps_truncation_and_rollout_boundary_only():
    env = DummyVecEnv([lambda ending=ending: TinyEnv((1,), ending) for ending in ("terminated", "truncated", None)])
    model = TimedPPO("MlpPolicy", env, n_steps=2, batch_size=3, n_epochs=1, gamma=.999, gae_lambda=.98)
    with torch.no_grad():
        model.policy.value_net.weight.zero_()
        model.policy.value_net.bias.fill_(2)
    observed = {}

    class Capture(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            for key in ("advantages", "returns", "rewards"):
                observed[key] = getattr(self.model.rollout_buffer, key).copy()

    try:
        model.learn(total_timesteps=6, callback=Capture())
    finally:
        env.close()
    last = np.array([-1., .998, .998])
    expected = np.stack([.998 + .999 * .98 * last, last])
    np.testing.assert_allclose(observed["advantages"], expected, atol=1e-6)
    np.testing.assert_allclose(observed["returns"], expected + 2, atol=1e-6)
    np.testing.assert_allclose(observed["rewards"][-1], [1., 2.998, 1.], atol=1e-6)


def test_panel_divergence_and_rng_restore():
    a = _categorical({"raw_logits": np.log([[.7, .3], [.5, .5]]), "value": np.zeros(2)})
    b = _categorical({"raw_logits": np.log([[.4, .6], [.5, .5]]), "value": np.ones(2)})
    safe = np.array([[True, False], [True, True]])
    row = _drift(a, b, safe, {"one": np.array([0])})["one"]
    assert row["kl_initial_to_current"]["mean"] == pytest.approx(.7 * np.log(.7 / .4) + .3 * np.log(.3 / .6))
    assert row["total_variation"]["mean"] == pytest.approx(.3)
    assert row["argmax_changes"] == 1 and row["value_delta"]["mean"] == 1
    assert row["safe_mass_delta_on_mixed_states"]["mean"] == pytest.approx(-.3)
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    with preserve_training_rng():
        random.random()
        np.random.rand()
        torch.rand(1)
    assert random.getstate() == python and torch.equal(torch.random.get_rng_state(), cpu)
    np.testing.assert_equal(np.random.get_state(), numpy)


def test_collection_windows_reconcile_crossings_and_abandoned_episodes():
    waves = tuple(SimpleNamespace(start=i / 2, end=(i + 1) / 2) for i in range(2))
    tracker = TrainingWindows(waves, 1, 4, 0)

    def step(number, time_s, dt, cursor=0, terminate=False):
        info = {"training_episode": (cursor, not cursor), "xp_collected": 3, "hp": 20, "time_s": time_s, "active_s": dt}
        if terminate:
            info["episode_metrics"] = {"termination": "death", "time_s": time_s, "return": 1, "xp_collected": 15}
        tracker.record(number, 0, info)

    chain = []
    for number in (1, 2, 3, 4, 5):
        if number == 5:
            step(number, .9, .1, terminate=True)
        else:
            step(number, number / 5, .2)
        if number in (2, 5):
            publication = tracker.publication()
            chain.append((str(number), {"new_transitions": number, "training_progress": {"collection_windows": publication}}))
            tracker.published()
    step(6, .2, .2, cursor=1)
    publication = tracker.publication()
    chain.append(("6", {"new_transitions": 6, "training_progress": {"collection_windows": publication}}))
    restarted = TrainingWindows(waves, 1, 4, 6, publication)
    chain.append(("resume", {"new_transitions": 6, "training_progress": {"collection_windows": restarted.publication()}}))
    result = _collection(chain)
    first, second = result["windows"]
    assert first["complete_window"] and first["incomplete_at_window_end"]["nominal"] == 1
    wave1, wave2 = first["domains"]["nominal"]["waves"].values()
    assert (wave1["transitions"], wave2["transitions"]) == (3, 1)
    assert (wave1["exposure_s"], wave2["exposure_s"]) == pytest.approx((.5, .3))
    assert (wave1["episodes_reaching_wave"], wave2["episodes_reaching_wave"]) == (1, 1)
    nominal = second["domains"]["nominal"]
    assert nominal["episodes_carried_in"] == nominal["completed_crossing_left"] == 1
    assert result["discards_recorded_after_resume"][0]["domains"]["randomized"] == 1


def test_curve_keeps_missing_results_distinct_from_zero_and_requires_adjacent_pairs():
    def row(value):
        return {"checkpoint": "step", "summary": {"time_s": {"mean": value, "minimum": value, "median": value,
                                                           "maximum": value, "stddev": 0}}}
    data = {0: row(10), 10: row(0), 30: row(10), 40: row(20)}
    report = curve(data, [0, 10, 20, 30, 40, 50], "time_s")
    assert report["missing_new_transitions"] == [20, 50] and report["final"] is None
    assert report["points"][1]["mean"] == 0
    assert report["auc_covered_transitions"] == 20 and report["normalized_trapezoid_auc"] == 10
    assert report["maximum_drawdown"] == 10 and report["regression_rate"] == .5
    assert report["first_recovery_after_drop"]["new_transitions"] == 30


def test_independent_modes_parallel_identity_cache_and_paired_intervals(historical_checkpoint, tmp_path):
    source = historical_checkpoint
    model = load_checkpoint_model(source, TimedPPO)
    scenario = read_config_data(PROFILE, contact_base=source.manifest["scenario"])
    exp = _experiment(source, {**PLAN, **PLAN["arms"][MATRIX[0][0]]}, PLAN["new_transitions"])
    settings = replace(exp.environment, horizon_s=.2, defense_metrics=True)
    config = parse_config(scenario)
    options = dict(config=config, settings=settings, seeds=INDEPENDENT_SEEDS[:2], encoder=exp.encoder(),
                   poll=lambda: None, modes=("deterministic", "stochastic"))
    serial = evaluate_policy_panel(model.policy, workers=1, **options)["policies"]
    parallel = evaluate_policy_panel(model.policy, workers=2, **options)["policies"]
    for mode in serial:
        assert [{k: v for k, v in row.items() if k != "wall_seconds"} for row in serial[mode]["episodes"]] == [
            {k: v for k, v in row.items() if k != "wall_seconds"} for row in parallel[mode]["episodes"]]
    left = [{**serial["ppo"]["episodes"][0], "seed": seed} for seed in INDEPENDENT_SEEDS]
    right = [{**row, "time_s": row["time_s"] + .5} for row in left]
    resamples = np.random.default_rng(9).integers(20, size=(20, 20))
    deltas = paired(left, right, resamples)
    assert deltas["summary"]["time_s"]["fraction_positive"] == 1
    assert deltas["summary"]["time_s"]["ci95_mean"] == pytest.approx([.5, .5])
    panel = {mode: {"episodes": left} for mode in ("deterministic", "stochastic")}
    _, _, reused = _cached(source, {"version": 1}, tmp_path, lambda: panel)
    assert not reused
    _, _, reused = _cached(source, {"version": 1}, tmp_path, lambda: pytest.fail("cache ignorado"))
    assert reused
