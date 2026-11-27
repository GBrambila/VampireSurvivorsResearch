from dataclasses import replace
from datetime import datetime
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys

import pytest

pytest.importorskip("stable_baselines3")

import gymnasium as gym
import numpy as np
import torch

from vs_sim.config import experimental_config_path, load_config, read_config_data
from vs_sim.gems import GemDrop
from vs_sim.research import parallel_bench, training_env
from vs_sim.research.checkpoint import load_policy, read_checkpoint
from vs_sim.research.env import ResearchEnv
from vs_sim.research.experiment import Experiment
from vs_sim.research.monitoring import published_checkpoint, read_status
from vs_sim.research.playback import Playback
from vs_sim.research.train import TimedPPO, train


@pytest.fixture
def experiment():
    source = Path(__file__).resolve().parents[1] / "config" / "rl_ppo_315s_xp050.json"
    experiment = Experiment.read(source)
    return replace(experiment, environment=replace(experiment.environment, horizon_s=0.22),
                   ppo=replace(experiment.ppo, n_envs=2, transitions=16, rollout_steps=8, batch_size=4, epochs=1))


def test_layouts_keep_experiment_rollouts_and_reject_incompatible_counts(experiment):
    for n_envs in (1, 2, 4, 6, 8):
        ppo = replace(experiment.ppo, rollout_steps=504, batch_size=126, transitions=2016, n_envs=n_envs)
        assert ppo.n_envs * ppo.steps_per_env == 504
        assert ppo.scheduled_transitions == 2016
    with pytest.raises(ValueError, match="divisível"):
        replace(experiment.ppo, rollout_steps=512, n_envs=6)
    with pytest.raises(ValueError, match="seed exclusiva"):
        replace(experiment, seeds=replace(experiment.seeds, train_count=1))
    assert training_env.WorkerSeeds.restore(2, {"training_seed_cursor": 3}).cursors == (0, 0)


class _ControlledReset(gym.Wrapper):
    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        base = self.env.unwrapped
        episode = base.episode
        if info["seed"] % 2:
            episode.sim.player.hp = 3
            episode.sim._add_enemy("FlyingEnemy03", 0, 0)
        else:
            episode.sim.progression.gems.drop(0, 0, GemDrop(22, "RedGem"))
        return base.encoder.encode(episode.observe()), info

    @property
    def worker_limits(self):
        return os.getpid(), os.environ["OPENBLAS_NUM_THREADS"], torch.get_num_threads(), torch.get_num_interop_threads()


def test_spawn_matches_individual_simulators_with_xp_death_and_truncation(experiment, monkeypatch):
    original = training_env._make_env

    def make_controlled(*args):
        return _ControlledReset(original(*args))

    monkeypatch.setattr(training_env, "_make_env", make_controlled)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    experiment = replace(experiment, seeds=replace(experiment.seeds, train_count=5))
    config = load_config(experimental_config_path())
    vec = training_env.training_env(config, experiment, training_env.WorkerSeeds(3, (0, 0)))
    peers = [_ControlledReset(ResearchEnv(config, experiment.environment)) for _ in range(2)]
    partitions = ((1003, 1000, 1002), (1004, 1001))
    cursor = [0, 0]
    reasons = set()
    xp = 0
    pids = {worker.pid for worker in vec.processes}

    def reset(rank):
        choices = partitions[rank]
        seed = choices[cursor[rank] % len(choices)]
        cursor[rank] += 1
        return peers[rank].reset(seed=seed)

    try:
        settings = vec.get_attr("worker_limits")
        assert {item[0] for item in settings} == pids and os.getpid() not in pids
        assert all(item[1:] == ("1", 1, 1) for item in settings)
        obs = vec.reset()
        assert obs.shape == (2, 5816) and np.isfinite(obs).all()
        for rank in range(2):
            np.testing.assert_array_equal(obs[rank], reset(rank)[0])
        for step in range(15):
            actions = np.array([step % 9, (step + 4) % 9])
            obs, rewards, dones, infos = vec.step(actions)
            for rank, peer in enumerate(peers):
                expected, reward, terminated, truncated, info = peer.step(actions[rank])
                assert rewards[rank] == pytest.approx(reward)
                assert bool(dones[rank]) == (terminated or truncated)
                assert infos[rank]["TimeLimit.truncated"] == truncated
                assert info == {key: infos[rank][key] for key in info}
                xp += info["xp_collected"]
                if dones[rank]:
                    reasons.add(info["termination"])
                    np.testing.assert_array_equal(infos[rank]["terminal_observation"], expected)
                    expected, reset_info = reset(rank)
                    assert vec.reset_infos[rank] == reset_info
                np.testing.assert_array_equal(obs[rank], expected)
        assert xp > 0 and reasons == {"death", "horizon"}
        assert tuple(vec.get_attr("cursor")) == tuple(cursor)
        assert os.environ["OPENBLAS_NUM_THREADS"] == "3"
    finally:
        vec.close()
    assert pids.isdisjoint(p.pid for p in mp.active_children())


def test_parallel_interrupt_checkpoint_playback_and_resume(experiment, tmp_path, monkeypatch):
    experiment = replace(experiment, evaluation_interval_seconds=120)
    scenario = read_config_data(experimental_config_path())
    run = tmp_path / "parallel"
    original = TimedPPO.train
    before_pids = {worker.pid for worker in mp.active_children()}

    def interrupt_after_update(model):
        original(model)
        signal.raise_signal(signal.SIGINT)

    with monkeypatch.context() as patches:
        patches.setattr(TimedPPO, "train", interrupt_after_update)
        interrupted = train(scenario, experiment, run)
    assert {worker.pid for worker in mp.active_children()} == before_pids
    status = read_status(run)
    assert status["status"] == "interrupted" and interrupted["transitions"] == 8
    path = published_checkpoint(run, status, "latest")
    one = load_policy(path)
    manifest = one.checkpoint.manifest
    layout = manifest["training_execution"]
    assert (layout["n_envs"], layout["n_steps"], layout["rollout_transitions"]) == (2, 4, 8)
    assert manifest["training_seed_cursor"] == sum(layout["worker_episode_cursors"]) == 4
    assert one.model.get_env() is None
    assert one.model.policy.optimizer.state
    playback = Playback(one, seed=2001)
    playback.advance_frame(150)
    assert playback.episode.sim.t > 0

    second = train(scenario, experiment, run, resume=one.checkpoint)
    assert second["timesteps_after"] == 24 and second["weights_changed"]
    assert second["policy_sha256_before"] == interrupted["policy_sha256_after"]
    seeds = {episode["seed"] for episode in second["episodes"]}
    assert min(seeds) == 1004 and 1005 in seeds
    checkpoint = read_checkpoint(Path(second["checkpoint"]))
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1, transitions=8))
    third = train(scenario, serial, tmp_path / "serial", resume=checkpoint)
    assert third["timesteps_after"] == 32 and third["weights_changed"]
    assert third["policy_sha256_before"] == second["policy_sha256_after"]
    assert third["episodes"][0]["seed"] == 1000 + second["training_seed_cursor"]
    assert third["training_execution"]["n_steps"] == 8
    assert {worker.pid for worker in mp.active_children()} == before_pids


def test_benchmark_requires_fresh_temperature_before_spawning(experiment, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("O benchmark iniciou carga sem um sensor válido")

    monkeypatch.setattr(parallel_bench, "training_env", forbidden)
    monkeypatch.setattr(parallel_bench, "time", lambda: 50)
    with pytest.raises(ValueError, match="thermal-sample"):
        parallel_bench.benchmark({}, experiment)
    path = tmp_path / "sensor.json"
    for measured_at, temperature, peak, error in ((46, 40, 40, "thermal_sensor_unavailable"),
                                                 (49, 85, 85, "thermal_limit"),
                                                 (49, 65, 85, "thermal_limit")):
        path.write_text(json.dumps({"sensor": "CPU (Tctl/Tdie)", "temperature_c": temperature,
                                    "peak_c": peak, "measured_at_unix": measured_at}))
        with pytest.raises(parallel_bench.BenchmarkStop, match=error):
            parallel_bench.benchmark({}, experiment, thermal_sample=path)


def test_serial_benchmark_measures_collection_and_optimization(experiment):
    scenario = read_config_data(experimental_config_path())
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1))
    report = parallel_bench.benchmark(scenario, serial)
    assert report["stop_reason"] == "transition_budget" and report["transitions"] == 16
    assert report["rollouts_completed"] == 2
    assert 0 < report["vector_step_seconds"] <= report["collection_seconds"] < report["wall_seconds"]
    assert 0 < report["optimization_seconds"] < report["wall_seconds"]
    assert report["thermal"]["peak_c"] is None
    if sys.platform == "win32":
        assert report["resources"]["peak_sampled_sum_working_set_bytes"] > 0
        assert report["resources"]["sample_count"] >= 2


def test_benchmark_stops_collection_at_85_degrees(experiment, tmp_path, monkeypatch):
    sample = tmp_path / "sensor.json"
    monkeypatch.setattr(parallel_bench, "time", lambda: 50)
    monkeypatch.setattr(parallel_bench, "POLL_SECONDS", 0)
    sample.write_text(json.dumps({"sensor": "CPU (Tctl/Tdie)", "temperature_c": 65, "measured_at_unix": 49}))
    original = parallel_bench.MeasuredVecEnv.step_wait

    def step_and_heat_up(vec):
        result = original(vec)
        sample.write_text(json.dumps({"sensor": "CPU (Tctl/Tdie)", "temperature_c": 85, "measured_at_unix": 50}))
        return result

    monkeypatch.setattr(parallel_bench.MeasuredVecEnv, "step_wait", step_and_heat_up)
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1))
    report = parallel_bench.benchmark(read_config_data(experimental_config_path()), serial, thermal_sample=sample)
    assert (report["stop_reason"], report["transitions"], report["rollouts_completed"]) == ("thermal_limit", 1, 0)
    assert report["optimization_seconds"] == 0
    assert report["thermal"]["peak_c"] == 85


def test_hwinfo_requires_live_celsius_rows_and_preserves_peak(tmp_path, monkeypatch):
    path = tmp_path / "hwinfo.csv"
    column = "CPU (Tctl/Tdie) [°C]"
    date = datetime(2026, 11, 27, 18)
    monkeypatch.setattr(parallel_bench, "time", lambda: date.timestamp() + 2.5)
    path.write_bytes(f"Date;Time;{column};Other\r\n27.11.2026;18:00:01.000;54,0;0\r\n"
                     "27.11.2026;18:00:02.000;85,2;0".encode("cp1252"))
    reader = parallel_bench.HWiNFOLog(path, ";", column, "%d.%m.%Y %H:%M:%S.%f")
    monitor = parallel_bench.ThermalMonitor(None, reader)
    monitor.check()
    assert monitor.initial_c == monitor.peak_c == 54
    with path.open("ab") as log:
        log.write(b"\r\n27.11.2026;18:00:02.400;60,0;0\r\n")
    with pytest.raises(parallel_bench.BenchmarkStop, match="thermal_limit"):
        monitor.check()
    assert monitor.peak_c == 85.2
    monkeypatch.setattr(parallel_bench, "time", lambda: date.timestamp() + 7)
    with pytest.raises(parallel_bench.BenchmarkStop, match="thermal_sensor_unavailable"):
        monitor.check()


def test_hwinfo_rejects_unidentifiable_sensor_and_malformed_csv(tmp_path):
    path = tmp_path / "hwinfo.csv"
    column = "CPU (Tctl/Tdie) [°C]"
    time_format = "%d.%m.%Y %H:%M:%S.%f"
    for header, row in ((f'Date,Time,"{column}","{column}"', "27.11.2026,18:00:01.000,50,60"),
                        (f'Date,Time,"{column}"', "27.11.2026,18:00:01.000,63,8")):
        path.write_text(f"{header}\n{row}\n", encoding="utf-8")
        monitor = parallel_bench.ThermalMonitor(None, parallel_bench.HWiNFOLog(path, ",", column, time_format))
        with pytest.raises(parallel_bench.BenchmarkStop, match="thermal_sensor_unavailable"):
            monitor.check()
