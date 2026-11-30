from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import getstate

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import VecCheckNan

from vs_sim.config import parse_config, read_config_data
from vs_sim.research import train as trainer
from vs_sim.research import thermal as temperature
from vs_sim.research.checkpoint import load_policy, optimizer_sha256, read_checkpoint
from vs_sim.research.development import evaluate_development
from vs_sim.research.domain_randomization import DomainRandomization
from vs_sim.research.experiment import Experiment
from vs_sim.research.monitoring import CHECKPOINT_FILE, checkpoint_history, published_checkpoint, read_status
from vs_sim.research.thermal import ThermalMonitor, ThermalStop
from vs_sim.research.training_env import WorkerSeeds, training_env


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "config/forest_rl_315s.json"
CORRECTED = ROOT / "config/forest_rl_contact_fidelity_v1.json"
REFERENCE = ROOT / "config/rl_ppo_fresh_v2g_xp050_gamma999.json"


def _experiment(**changes):
    exp = Experiment.read(REFERENCE)
    return replace(exp, environment=replace(exp.environment, horizon_s=.5),
                   ppo=replace(exp.ppo, n_envs=1, transitions=16, rollout_steps=8, batch_size=4, epochs=1),
                   seeds=replace(exp.seeds, development=(2001, 2002)), evaluation_timesteps=(),
                   evaluation_interval_seconds=300, **changes)


def _without_wall(result):
    series = result["policies"]["ppo"]
    return [{key: value for key, value in row.items() if key != "wall_seconds"} for row in series["episodes"]]


def _paths_hashes(directory):
    return [sha256((directory / name).read_bytes()).hexdigest() for name in ("manifest.json", "model.zip")]


def test_parallel_development_keeps_weights_rng_and_episodes():
    exp = _experiment(encoder_version=3)
    config = parse_config(read_config_data(CORRECTED))
    vec = training_env(config, exp, WorkerSeeds.restore(1))
    try:
        model = trainer._training_model(VecCheckNan(vec), exp, None, False)
        weights = trainer._weights_sha256(model)
        adam = optimizer_sha256(model)
        state = torch.random.get_rng_state()
        python_rng = getstate()
        numpy_rng = np.random.get_state()
        mode = model.policy.training
        initial = deepcopy(vec.get_attr("cursor"))
        serial = evaluate_development(model.policy, config, exp, exp.encoder(), lambda: None)
        parallel = evaluate_development(model.policy, config, replace(exp, evaluation_workers=2), exp.encoder(),
                                        lambda: None)
        assert _without_wall(serial) == _without_wall(parallel)
        assert parallel["seeds"] == list(exp.seeds.development)
        assert weights == trainer._weights_sha256(model) and adam == optimizer_sha256(model)
        assert model.policy.training == mode and vec.get_attr("cursor") == initial
        assert torch.equal(torch.random.get_rng_state(), state) and python_rng == getstate()
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
    finally:
        vec.close()


@pytest.mark.parametrize("optimizer", ("preserve", "reset"))
def test_contact_transfer_with_dr_starts_and_resumes_without_changing_origin(tmp_path, optimizer):
    legacy = read_config_data(LEGACY)
    original = _experiment(domain_randomization=DomainRandomization(42, .5, (.8, 1.2), (.8, 1.2)))
    source = trainer.train(legacy, original, tmp_path / "origin")
    source_checkpoint = load_policy(Path(source["checkpoint"]))
    source_path = source_checkpoint.checkpoint.directory
    hashes = _paths_hashes(source_path)
    corrected = read_config_data(CORRECTED, contact_base=legacy)
    experiment = replace(original, encoder_version=3, stability_every_rollouts=1)
    with pytest.raises(ValueError, match="compatíveis"):
        trainer.train(corrected, experiment, tmp_path / "bad", resume=source_checkpoint.checkpoint)
    run = tmp_path / "corrected"
    result = trainer.train(corrected, experiment, run, resume=source_checkpoint.checkpoint,
                           contact_optimizer=optimizer)
    status = read_status(run)
    initial = load_policy(run / "checkpoints/step-00000016")
    latest = read_checkpoint(published_checkpoint(run, status, "latest"))
    assert latest.encoder.version == 3 and latest.config.contact_fidelity is not None
    plan = latest.manifest["contact_transfer"]
    assert plan["parent_timesteps"] == 16 and result["new_transitions"] == 16
    assert plan["parent_weights_sha256"] == trainer._weights_sha256(initial.model)
    assert plan["parent_optimizer_sha256"] == optimizer_sha256(source_checkpoint.model)
    assert initial.checkpoint.manifest["training_seed_cursor"] == source_checkpoint.checkpoint.manifest["training_seed_cursor"]
    assert bool(initial.model.policy.optimizer.state) is (optimizer == "preserve")
    if optimizer == "preserve":
        assert optimizer_sha256(initial.model) == optimizer_sha256(source_checkpoint.model)
    resumed = trainer.train(corrected, experiment, run, resume=latest)
    assert resumed["timesteps_before"] == 32 and resumed["timesteps_after"] == 48
    assert resumed["new_transitions"] == 32 and resumed["policy_sha256_before"] == result["policy_sha256_after"]
    assert _paths_hashes(source_path) == hashes
    rows = [json.loads(line) for line in (run / "ppo-stability.jsonl").read_bytes().splitlines()]
    assert [row["timesteps"] for row in rows] == [24, 32, 40, 48]
    assert all(row["gradient_norm_post_clip"]["p95"] <= .500001 for row in rows)


def test_publication_between_evaluations_supports_resume_and_history(tmp_path, monkeypatch):
    exp = _experiment(save_interval_seconds=1e-9)
    run = tmp_path / "run"
    original = trainer.DevelopmentTrainingLog._on_step

    def stop_after_first_save(callback):
        if callback.journal.state["latest"]["phase"] == "checkpoint":
            raise ThermalStop(None)
        return original(callback)

    with monkeypatch.context() as patches:
        patches.setattr(trainer.DevelopmentTrainingLog, "_on_step", stop_after_first_save)
        result = trainer.train(read_config_data(LEGACY), exp, run, thermal=ThermalMonitor(None))
    status = read_status(run)
    assert status["status"] == "interrupted" and result["stop_reason"] == "sensor_unavailable"
    assert status["latest"]["timesteps"] == 8 and status["best"]["timesteps"] == 0
    assert status["latest"]["summary"] is None and len((run / CHECKPOINT_FILE).read_bytes().splitlines()) == 1
    latest = read_checkpoint(published_checkpoint(run, status, "latest"))
    assert latest.manifest["training_progress"]["target_step"] == 16
    assert [row["timesteps"] for _, row in checkpoint_history(run, status)] == [0, 8]
    result = trainer.train(read_config_data(LEGACY), replace(exp, ppo=replace(exp.ppo, transitions=8)), run,
                           resume=latest)
    assert result["timesteps_after"] == 16


def test_strict_thermal_interrupts_before_work_when_sample_absent(tmp_path):
    with pytest.raises(ThermalStop, match="sensor_unavailable"):
        ThermalMonitor(tmp_path / "missing.json", required=True).poll()


def test_thermal_emergency_between_csv_polls_is_detected(monkeypatch, tmp_path):
    source = tmp_path / "live.csv"
    source.write_text("Date,Time,CPU (Tctl/Tdie) [°C]\n01.01.2026,03:00:00.000,71\n", encoding="utf-8")
    real_read = temperature.HWiNFOLog(source, ",", "CPU (Tctl/Tdie) [°C]", "%d.%m.%Y %H:%M:%S.%f")
    first = real_read.read()[0][0]["measured_at_unix"]
    clock = [first + 1.]
    monkeypatch.setattr(temperature, "time", lambda: clock[0])
    monkeypatch.setattr(temperature, "perf_counter", lambda: clock[0] - first)
    monitor = ThermalMonitor(None, real_read, required=True)
    monitor.poll()
    with source.open("a", encoding="utf-8") as stream:
        stream.write("01.01.2026,03:00:02.000,90\n01.01.2026,03:00:04.000,74\n")
    clock[0] += 5
    with pytest.raises(ThermalStop, match="thermal_limit") as exc:
        monitor.poll()
    assert exc.value.current_c == 90 and monitor.current_c == 74
