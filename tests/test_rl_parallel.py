import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
from itertools import chain, cycle, islice, zip_longest
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
from time import sleep

import pytest

pytest.importorskip("stable_baselines3")

import gymnasium as gym
import numpy as np
import torch

from vs_sim.config import experimental_config_path, load_config, read_config_data
from vs_sim.gems import GemDrop
from vs_sim.research import parallel_bench, thermal, train as trainer, training_env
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
    for n_envs in (1, 2, 4, 8):
        ppo = replace(experiment.ppo, rollout_steps=512, batch_size=128, transitions=512, n_envs=n_envs)
        assert ppo.n_envs * ppo.steps_per_env == ppo.scheduled_transitions == 512
    for n_envs in (1, 2, 4, 6, 8):
        ppo = replace(experiment.ppo, rollout_steps=504, batch_size=126, transitions=2016, n_envs=n_envs)
        assert ppo.n_envs * ppo.steps_per_env == 504
        assert ppo.scheduled_transitions == 2016
    with pytest.raises(ValueError, match="divisível"):
        replace(experiment.ppo, rollout_steps=512, n_envs=6)
    with pytest.raises(ValueError, match="seed exclusiva"):
        replace(experiment, seeds=replace(experiment.seeds, train_count=1))
    assert training_env.WorkerSeeds.restore(2, {"training_seed_cursor": 3}).cursors == (0, 0)


def _seed_manifest(seeds):
    return {"training_seed_cursor": seeds.total, "training_execution": {
        "n_envs": len(seeds.cursors), "seed_origin_cursor": seeds.origin,
        "worker_episode_cursors": list(seeds.cursors), "seed_partition_history": [list(row) for row in seeds.history],
    }}


def test_seed_repartition_preserves_usage_across_uneven_wraps_and_multiple_resumes():
    count = 23
    previous = training_env.WorkerSeeds(0, (8, 2, 1, 14))
    visits = Counter()
    for rank, cursor in enumerate(previous.cursors):
        visits.update(islice(cycle(range(rank, count, 4)), cursor))

    for cursors in ((2, 1, 2, 0, 1, 1, 2, 1), (0, 3, 1, 7), (1, 1, 1, 1, 1, 1, 1, 1)):
        n_envs = len(cursors)
        restored = training_env.WorkerSeeds.restore(n_envs, _seed_manifest(previous))
        assert restored.total == previous.total
        assert restored.cursors == (0,) * n_envs and restored.history == (*previous.history, previous.cursors)
        partitions = [tuple(chain.from_iterable(partition)) for partition in restored.partitions(count)]
        assert sorted(chain.from_iterable(partitions)) == list(range(count))
        ordered_visits = [visits[index] for row in zip_longest(*partitions) for index in row if index is not None]
        assert ordered_visits == sorted(ordered_visits)
        for partition, cursor in zip(partitions, cursors, strict=True):
            visits.update(islice(cycle(partition), cursor))
        previous = replace(restored, cursors=cursors)
        assert training_env.WorkerSeeds.restore(n_envs, _seed_manifest(previous)) == previous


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


def test_deep_sets_cli_resumes_in_place_with_eight_then_four_and_preserves_adam(experiment, tmp_path, monkeypatch):
    experiment = replace(experiment, evaluation_interval_seconds=120, ppo=replace(
        experiment.ppo, n_envs=4, architecture="deep_sets", transitions=512, rollout_steps=512,
        batch_size=128, epochs=4, learning_rate=0.0001,
    ))
    scenario = read_config_data(experimental_config_path())
    run = tmp_path / "run"
    before_pids = {worker.pid for worker in mp.active_children()}
    report = train(scenario, experiment, run)
    original_collect = TimedPPO.collect_rollouts
    original_train = TimedPPO.train

    for n_envs, override in ((8, True), (4, True), (4, False)):
        parent = load_policy(Path(report["checkpoint"]))
        checkpoint = parent.checkpoint
        manifest_path = checkpoint.directory / "manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        initial = checkpoint.manifest["timesteps"]
        optimizer = parent.model.policy.optimizer.state_dict()
        assert optimizer["state"]
        restored = training_env.WorkerSeeds.restore(n_envs, checkpoint.manifest)
        plan = experiment.seeds
        expected_seeds = []
        for partition, cursor in zip(restored.partitions(plan.train_count), restored.cursors, strict=True):
            indices = tuple(chain.from_iterable(partition))
            expected_seeds.append(plan.training_seed(indices[cursor % len(indices)]))
        assert len(set(expected_seeds)) == n_envs
        updates = []

        def check_collection(model, env, callback, rollout_buffer, n_rollout_steps):
            assert model.num_timesteps == initial
            assert n_rollout_steps == rollout_buffer.buffer_size == 512 // n_envs
            assert model.n_envs == rollout_buffer.n_envs == n_envs
            assert [info["seed"] for info in env.venv.reset_infos] == expected_seeds
            assert env.get_attr("cursor") == [cursor + 1 for cursor in restored.cursors]
            return original_collect(model, env, callback, rollout_buffer, n_rollout_steps)

        def check_optimizer(model):
            assert model.num_timesteps == initial + 512 and model._n_updates == parent.model._n_updates
            torch.testing.assert_close(model.policy.state_dict(), parent.model.policy.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(model.policy.optimizer.state_dict(), optimizer, rtol=0, atol=0)
            assert model.learning_rate == model.lr_schedule(0.5) == 0.0001
            updates.append(model.num_timesteps)
            original_train(model)

        argv = ["train", "--resume", str(run), "--transitions", "512", "--no-thermal-monitor"]
        if override:
            argv.extend(("--n-envs", str(n_envs)))
        else:
            profile = tmp_path / "profile.json"
            profile.write_text(json.dumps(asdict(replace(experiment, ppo=replace(experiment.ppo, n_envs=8)))),
                               encoding="utf-8")
            argv.extend(("--experiment", str(profile)))
        with monkeypatch.context() as patches:
            patches.setattr(sys, "argv", argv)
            patches.setattr(TimedPPO, "collect_rollouts", check_collection)
            patches.setattr(TimedPPO, "train", check_optimizer)
            trainer.main()

        final = load_policy(published_checkpoint(run, read_status(run), "latest"))
        report = json.loads((run / "training.json").read_bytes())
        assert json.loads(Path(report["session_report"]).read_bytes()) == report
        assert updates == [initial + 512] and report["timesteps_after"] == initial + 512
        assert report["training_execution"] == final.checkpoint.manifest["training_execution"]
        assert final.checkpoint.experiment == replace(experiment, ppo=replace(experiment.ppo, n_envs=n_envs))
        assert final.model._n_updates == parent.model._n_updates + 4 and report["weights_changed"]
        assert all(state["step"] == optimizer["state"][key]["step"] + 16
                   for key, state in final.model.policy.optimizer.state_dict()["state"].items())
        if override:
            change = {"timesteps": initial, "from_n_envs": checkpoint.experiment.ppo.n_envs, "to_n_envs": n_envs,
                      "from_n_steps": checkpoint.experiment.ppo.steps_per_env, "to_n_steps": 512 // n_envs,
                      "rollout_transitions": 512}
            assert report["parallelism_change"] == final.checkpoint.manifest["parallelism_change"] == change
        else:
            assert "parallelism_change" not in report and "parallelism_change" not in final.checkpoint.manifest
        assert (report["training_execution"]["seed_partition_history"] ==
                [list(stage) for stage in restored.history])
        assert report["training_seed_cursor"] > checkpoint.manifest["training_seed_cursor"]
        assert manifest_path.read_bytes() == manifest_bytes
        assert read_checkpoint(checkpoint.directory).manifest == checkpoint.manifest
        assert {worker.pid for worker in mp.active_children()} == before_pids


def test_serial_benchmark_measures_collection_and_optimization_without_a_sensor(experiment, tmp_path, capsys):
    scenario = read_config_data(experimental_config_path())
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1))
    destination = tmp_path / "benchmark-checkpoint"
    report = parallel_bench.benchmark(scenario, serial, thermal_sample=tmp_path / "missing.json",
                                      checkpoint_output=destination)
    checkpoint = read_checkpoint(destination)
    assert checkpoint.manifest["timesteps"] == report["transitions"]
    assert training_env.WorkerSeeds.restore(1, checkpoint.manifest).total > 0
    assert report["checkpoint_model_bytes"] == checkpoint.model_path.stat().st_size
    with pytest.raises(ValueError, match="pasta nova"):
        parallel_bench.benchmark(scenario, serial, checkpoint_output=destination)
    assert report["stop_reason"] == "transition_budget" and report["transitions"] == 16
    assert report["rollouts_completed"] == 2
    assert 0 < report["simulated_ticks"] <= report["transitions"] * serial.environment.action_ticks
    assert 0 < report["simulated_seconds"] <= report["simulated_ticks"] * report["dt"] + 1e-9
    assert report["longest_episode_simulated_seconds"] == pytest.approx(serial.environment.horizon_s)
    assert 0 < report["vector_step_seconds"] <= report["collection_seconds"] < report["wall_seconds"]
    assert 0 < report["optimization_seconds"] < report["wall_seconds"]
    assert report["thermal"]["peak_c"] is None
    assert capsys.readouterr().err.count("A execução continua.") == 1
    if sys.platform == "win32":
        assert report["resources"]["peak_sampled_sum_working_set_bytes"] > 0
        assert report["resources"]["sample_count"] >= 2


def test_benchmark_stops_collection_at_current_90_degrees(experiment, tmp_path, monkeypatch):
    sample = tmp_path / "sensor.json"
    clock = [50]
    monkeypatch.setattr(thermal, "time", lambda: clock[0])
    monkeypatch.setattr(thermal, "perf_counter", lambda: clock[0])
    sample.write_text(json.dumps({"sensor": "CPU (Tctl/Tdie)", "temperature_c": 65, "measured_at_unix": 50,
                                  "peak_c": 95}))
    original = parallel_bench.MeasuredVecEnv.step_wait

    def step_and_heat_up(vec):
        result = original(vec)
        clock[0] += 5
        sample.write_text(json.dumps({"sensor": "CPU (Tctl/Tdie)", "temperature_c": 90, "measured_at_unix": clock[0]}))
        return result

    monkeypatch.setattr(parallel_bench.MeasuredVecEnv, "step_wait", step_and_heat_up)
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1))
    report = parallel_bench.benchmark(read_config_data(experimental_config_path()), serial, thermal_sample=sample)
    assert (report["stop_reason"], report["transitions"], report["rollouts_completed"]) == ("thermal_limit", 1, 0)
    assert report["optimization_seconds"] == 0
    assert report["thermal"]["current_c"] == 90


def test_hwinfo_reads_current_complete_row_and_checks_only_new_data_every_five_seconds(tmp_path, monkeypatch):
    path = tmp_path / "hwinfo.csv"
    column = "CPU (Tctl/Tdie) [°C]"
    date = datetime(2026, 11, 27, 18)
    clock = [date.timestamp() + 2]
    monkeypatch.setattr(thermal, "time", lambda: clock[0])
    monkeypatch.setattr(thermal, "perf_counter", lambda: clock[0])
    path.write_bytes(f"Date;Time;{column};Other\r\n".encode("cp1252") + b"old row\n" * 15000 +
                     b"27.11.2026;18:00:00.000;93,0;0\r\n27.11.2026;18:00:01.000;54,0;0\r\n"
                     b"27.11.2026;18:00:02.000;91,2;0")
    reader = thermal.HWiNFOLog(path, ";", column, "%d.%m.%Y %H:%M:%S.%f")
    monitor = thermal.ThermalMonitor(None, reader)
    parsed = []
    read_row = reader._read_row

    def track_parsed_rows(row):
        parsed.append(row[2])
        return read_row(row)

    monkeypatch.setattr(reader, "_read_row", track_parsed_rows)
    monitor.poll()
    assert monitor.current_c == monitor.peak_c == 54
    assert parsed == ["54,0"]
    with path.open("ab") as log:
        log.write(b"\r\n27.11.2026;18:00:06.500;60,0;0\r\n")
    for _ in range(4):
        clock[0] += 1
        monitor.poll()
    assert parsed == ["54,0"]
    clock[0] += 1
    monitor.poll()
    assert monitor.current_c == monitor.peak_c == 60
    assert parsed == ["54,0", "91,2", "60,0"]
    clock[0] += 5
    monitor.poll()
    assert len(parsed) == 3


def test_hwinfo_warns_about_unidentifiable_sensor_and_malformed_csv(tmp_path, capsys):
    path = tmp_path / "hwinfo.csv"
    column = "CPU (Tctl/Tdie) [°C]"
    time_format = "%d.%m.%Y %H:%M:%S.%f"
    for header, row in ((f'Date,Time,"{column}","{column}"', "27.11.2026,18:00:01.000,50,60"),
                        (f'Date,Time,"{column}"', "27.11.2026,18:00:01.000,63,8")):
        path.write_text(f"{header}\n{row}\n", encoding="utf-8")
        monitor = thermal.ThermalMonitor(None, thermal.HWiNFOLog(path, ",", column, time_format))
        monitor.poll()
        assert monitor.current_c is None
        assert capsys.readouterr().err.count("A execução continua.") == 1


@pytest.fixture
def hwinfo_source(tmp_path, monkeypatch):
    clock = [datetime(2026, 11, 27, 21).timestamp()]
    monkeypatch.setattr(thermal, "time", lambda: clock[0])
    monkeypatch.setattr(thermal, "perf_counter", lambda: clock[0])
    path = tmp_path / "hwinfo-live.csv"
    path.write_text("Date,Time,CPU (Tctl/Tdie) [°C]\n", encoding="utf-8")

    def record(temperature, seconds=0):
        clock[0] += seconds
        timestamp = datetime.fromtimestamp(clock[0]).strftime("%d.%m.%Y,%H:%M:%S.%f")
        with path.open("a", encoding="utf-8") as stream:
            stream.write(f"{timestamp},{temperature}\n")

    record(54)
    parser = argparse.ArgumentParser()
    thermal.add_thermal_arguments(parser)
    monkeypatch.setattr(thermal, "DEFAULT_HWINFO_CSV", path)
    return thermal.thermal_from_args(parser.parse_args([])), record, clock


def test_85_degrees_requires_30_consecutive_seconds_and_checks_intervening_cool_rows(hwinfo_source):
    monitor, record, _ = hwinfo_source
    monitor.poll()
    for _ in range(5):
        record(85, 5)
        monitor.poll()
    record(84.9, 2)
    record(85, 3)
    monitor.poll()
    for _ in range(5):
        record(85, 5)
        monitor.poll()
    record(85, 5)
    with pytest.raises(thermal.ThermalStop, match="thermal_limit"):
        monitor.poll()


def test_missing_reading_resets_hot_interval_and_warns_once(hwinfo_source, capsys):
    monitor, record, clock = hwinfo_source
    for _ in range(5):
        record(85, 5)
        monitor.poll()
    clock[0] += 15
    monitor.poll()
    assert monitor.current_c is None
    clock[0] += 5
    monitor.poll()
    for _ in range(6):
        record(85, 5)
        monitor.poll()
    record(85, 5)
    with pytest.raises(thermal.ThermalStop, match="thermal_limit"):
        monitor.poll()
    assert capsys.readouterr().err.count("A execução continua.") == 1


def test_restarted_hwinfo_log_restarts_hot_interval(hwinfo_source):
    monitor, record, clock = hwinfo_source
    record(85)
    monitor.poll()
    for _ in range(5):
        record(85, 5)
        monitor.poll()
    monitor.source.write_text("Date,Time,CPU (Tctl/Tdie) [°C]\n", encoding="utf-8")
    record(85, 5)
    monitor.poll()
    assert monitor.current_c == 85
    assert monitor.hot_since == clock[0]


def test_monitor_can_be_disabled():
    parser = argparse.ArgumentParser()
    thermal.add_thermal_arguments(parser)
    assert thermal.thermal_from_args(parser.parse_args(["--no-thermal-monitor"])).source is None


def test_benchmark_cli_reports_90_degrees_at_start(hwinfo_source, capsys, monkeypatch):
    _, record, _ = hwinfo_source
    record(90)
    source = Path(__file__).resolve().parents[1] / "config" / "rl_ppo_315s_xp050.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--config", str(experimental_config_path()),
                                      "--experiment", str(source), "--n-envs", "1"])
    with pytest.raises(SystemExit) as stopped:
        parallel_bench.main()
    assert stopped.value.code == 2
    assert "Parada térmica antes do benchmark (90 °C)" in capsys.readouterr().err


@pytest.mark.parametrize("while_waiting", (False, True))
def test_thermal_stop_preserves_serial_checkpoint_during_parallel_resume(
    experiment, tmp_path, monkeypatch, hwinfo_source, while_waiting
):
    monitor, record, _ = hwinfo_source
    scenario = read_config_data(experimental_config_path())
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1), evaluation_interval_seconds=120)
    run = tmp_path / "run"
    first = train(scenario, serial, run)
    previous_status = read_status(run)
    previous_history = (run / "development.jsonl").read_bytes()
    directory = Path(first["checkpoint"])
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    del manifest["training_execution"]
    del manifest["experiment"]["ppo"]["n_envs"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    previous_manifest = manifest_path.read_bytes()
    legacy = read_checkpoint(directory)
    continuation = replace(serial, ppo=replace(serial.ppo, n_envs=4))
    original_wait = training_env.TrainingSubprocVecEnv.step_wait
    processes_before = {worker.pid for worker in mp.active_children()}

    if while_waiting:
        original_make_env = training_env._make_env

        class SlowDecision(gym.Wrapper):
            def step(self, action):
                sleep(2)
                return self.env.step(action)

        def make_slow_env(*args):
            return SlowDecision(original_make_env(*args))

        monkeypatch.setattr(training_env, "_make_env", make_slow_env)

    def step_and_cut(vec):
        if while_waiting:
            record(90, 5)
            return original_wait(vec)
        batch = original_wait(vec)
        record(90, 5)
        return batch

    def check_closed_before_writing(*args, **kwargs):
        assert {worker.pid for worker in mp.active_children()} == processes_before
        return write_report(*args, **kwargs)

    write_report = trainer._write_training_report
    monkeypatch.setattr(training_env.TrainingSubprocVecEnv, "step_wait", step_and_cut)
    monkeypatch.setattr(trainer, "_write_training_report", check_closed_before_writing)
    report = train(scenario, continuation, run, resume=legacy, thermal=monitor)
    processed = 0 if while_waiting else 4
    assert report["stop_reason"] == "thermal_limit"
    assert report["transitions"] == processed < continuation.ppo.rollout_steps
    assert report["optimization_seconds"] == 0
    assert report["checkpoint"] == str(directory)
    assert report["checkpoint_timesteps"] == first["timesteps_after"]
    assert report["uncheckpointed_transitions"] == processed and report["checkpoints"] == []
    state = read_status(run)
    assert state["status"] == "interrupted" and state["stop_reason"] == "thermal_limit"
    for field in ("latest", "best", "recent"):
        assert state[field] == previous_status[field]
    assert (run / "development.jsonl").read_bytes() == previous_history
    assert manifest_path.read_bytes() == previous_manifest
    assert read_checkpoint(directory).manifest["model_sha256"] == manifest["model_sha256"]


@pytest.mark.parametrize("loss", ("at_start", "mid_train"))
def test_missing_thermal_sample_warns_and_training_still_publishes_checkpoint(
    experiment, tmp_path, monkeypatch, hwinfo_source, capsys, loss
):
    monitor, _, clock = hwinfo_source
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1), evaluation_interval_seconds=120)
    if loss == "at_start":
        clock[0] += 15
    else:
        on_step = trainer.TrainingLog._on_step

        def step_after_reading_is_lost(callback):
            clock[0] += 15
            return on_step(callback)

        monkeypatch.setattr(trainer.TrainingLog, "_on_step", step_after_reading_is_lost)

    output = tmp_path / "continued"
    report = train(read_config_data(experimental_config_path()), serial, output, thermal=monitor)
    assert report["stop_reason"] == "transition_budget"
    checkpoint = read_checkpoint(Path(report["checkpoint"]))
    assert checkpoint.manifest["timesteps"] == serial.ppo.scheduled_transitions
    assert "thermal" not in checkpoint.manifest["training_execution"]
    assert "thermal" not in report and "thermal" not in report["training_execution"]
    assert read_status(output)["status"] == "completed"
    assert capsys.readouterr().err.count("A execução continua.") == 1


def test_thermal_cut_during_first_development_evaluation(experiment, tmp_path, monkeypatch, hwinfo_source):
    monitor, record, _ = hwinfo_source
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1), evaluation_interval_seconds=120)
    run = tmp_path / "interrupted_evaluation"

    def hot_evaluation(*args, agent, **kwargs):
        record(90, 5)
        agent(np.zeros(5816, dtype=np.float32))
        pytest.fail("A avaliação continuou depois do limite térmico")

    monkeypatch.setattr(trainer, "evaluate", hot_evaluation)
    report = train(read_config_data(experimental_config_path()), serial, run, thermal=monitor)
    assert report["stop_reason"] == "thermal_limit"
    assert report["checkpoint"] is None and report["transitions"] == 0
    assert read_status(run)["status"] == "interrupted"
    assert read_status(run)["latest"] is None


def test_thermal_cut_stops_minibatch_optimization_without_publishing(experiment, tmp_path, monkeypatch, hwinfo_source):
    monitor, record, _ = hwinfo_source
    serial = replace(experiment, ppo=replace(experiment.ppo, n_envs=1), evaluation_interval_seconds=120)
    run = tmp_path / "interrupted_optimization"
    optimize = TimedPPO.train
    updates = []

    def heat_after_update(model):
        def heat(*args):
            updates.append(1)
            record(90, 5)

        hook = model.policy.optimizer.register_step_post_hook(heat)
        try:
            optimize(model)
        finally:
            hook.remove()

    monkeypatch.setattr(TimedPPO, "train", heat_after_update)
    report = train(read_config_data(experimental_config_path()), serial, run, thermal=monitor)
    assert updates == [1]
    assert report["stop_reason"] == "thermal_limit"
    assert report["transitions"] == serial.ppo.rollout_steps
    assert report["checkpoint_timesteps"] == 0
    assert len(report["checkpoints"]) == 1 and read_status(run)["latest"]["timesteps"] == 0
