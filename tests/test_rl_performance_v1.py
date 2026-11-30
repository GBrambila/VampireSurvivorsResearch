from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pytest
import torch

from scripts.benchmark_rl_performance import (
    _PanelEnv, _panel_worker, _pipeline_experiment, ppo_benchmark, require_f_completed, require_sensor,
)
from scripts.profile_rl_performance import _timed_window, calibrated_states, development_costs
from vs_sim.config import load_config, parse_config, read_config_data
from vs_sim.research.architecture import observation_encoder
from vs_sim.research.checkpoint import read_checkpoint, save_checkpoint
from vs_sim.research.domain_randomization import DomainRandomization
from vs_sim.research.encoder import DEFENSIVE_ENCODER_VERSION, Encoder
from vs_sim.research.experiment import Experiment
from vs_sim.research.observation import ObservationV2
from vs_sim.research.parallel_bench import BenchmarkStop
from vs_sim.research.thermal import ThermalMonitor
from vs_sim.research.train import _training_model
from vs_sim.research.training_env import WorkerSeeds, execution_settings, training_env


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "config/forest_rl_315s.json"
CORRECTED = ROOT / "config/forest_rl_contact_fidelity_v1.json"
EXPERIMENT = ROOT / "config/rl_ppo_fresh_v2g_xp050_gamma999.json"

# Calculados no worktree f6a4e55 em Python 3.12, a cada decisão da janela.
FINGERPRINTS = [
    (CORRECTED, 2, 1000, 6, "30", "c57578c50e6548d2c4a5b2bd916c1786a6f48a795fbdb09e6da0591e22231934"),
    (CORRECTED, 2, 1000, 6, "120", "8534ed63db22242c7e8cf60c87a84d06fd95f25d6e1e30a5210775ec6f5d2009"),
    (CORRECTED, 2, 1000, 6, "300", "f7b7a4491fb421206fa4f72916ee33f844dc51990519f6da8acad0820f7609cd"),
    (CORRECTED, 3, 1001, 3, "60", "a3537af2dea94b03ca3f82cc28c77ef006ba9ffc3b93be58efdba8800ed8ff80"),
    (CORRECTED, 3, 1001, 3, "300", "3ecdcd914feece1cdb9ced6849d4782cf29a105349957a6ac469296cb809d465"),
    (LEGACY, 2, 1002, 3, "180", "644c6eb7a3a1b63fa530f2e9300f81c292594d84075833c4fdae5011753cf5f8"),
]


@pytest.mark.skipif(sys.platform != "win32" or sys.version_info[:2] != (3, 12),
                    reason="Os hashes de referência foram medidos com a libm e o Python 3.12 no Windows")
@pytest.mark.parametrize("path,version,seed,steps,case,expected", FINGERPRINTS)
def test_replays_preserve_physics_rng_reward_and_encoder_bits(path, version, seed, steps, case, expected):
    config = load_config(path)
    experiment = Experiment.read(EXPERIMENT)
    episode = next(ep for label, ep in calibrated_states(config, experiment.environment, seed) if label == case)
    encoder = Encoder(version=version)
    if version == DEFENSIVE_ENCODER_VERSION:
        episode._observer = ObservationV2(episode.sim, episode.settings.observation, defensive_geometry=True)
    digest = sha256()
    result = _timed_window(episode, encoder, steps, digest=digest)
    assert result["decisions"] == steps
    assert digest.hexdigest() == expected


def test_numeric_masks_reject_non_finite_and_unknown_types_but_keep_zero():
    encoder = Encoder()
    observed = {"kind": "ai_observation", "schema_version": 2, "perception": {
        "enemies": [{"xy_u": [-0.0, 0.0], "type_raw": True, "hp": 10**400, "attack_power_raw": float("nan"),
                     "velocity_u_s": [float("inf"), -1.0]},
                    {"type_raw": 5462}],
    }}
    common = encoder.view(encoder.encode(observed), "common")
    fields = {field["name"]: i for i, field in enumerate(encoder.specification()["groups"]["common"]["fields"])}
    n = len(fields)
    assert np.signbit(common[0, fields["x"]])
    assert common[0, n + fields["y"]] == 1
    for name in ("hp", "attack_power_raw", "vx", "type_other"):
        assert common[0, n + fields[name]] == 0
    assert common[1, fields["type_other"]] == common[1, n + fields["type_other"]] == 1
    assert np.isfinite(common).all()


def test_read_only_f_and_thermal_gates(tmp_path):
    manifest = tmp_path / "monitor.json"
    status = {"format_version": 1, "status": "training", "latest": None, "best": None, "recent": []}
    manifest.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="deve aguardar F"):
        require_f_completed(tmp_path)
    status.update(status="completed", stop_reason="wall_limit")
    manifest.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="deve aguardar F"):
        require_f_completed(tmp_path)
    status["stop_reason"] = "transition_budget"
    manifest.write_text(json.dumps(status))
    unchanged = manifest.read_bytes()
    require_f_completed(tmp_path)
    assert manifest.read_bytes() == unchanged
    with pytest.raises(BenchmarkStop, match="sensor_unavailable"):
        require_sensor(ThermalMonitor(None))


def test_development_costs_reads_only_published_evaluations(tmp_path):
    rows = [
        {"checkpoint": "checkpoints/step-00000000", "timesteps": 0, "training_seconds": 0.0,
         "transitions_per_second": 0.0, "evaluation_seconds": 1.0},
        {"checkpoint": "checkpoints/step-00000512", "timesteps": 512, "training_seconds": 4.0,
         "transitions_per_second": 128.0, "evaluation_seconds": 1.0},
    ]
    status = {"format_version": 1, "status": "evaluating", "latest": rows[-1], "best": None, "recent": []}
    (tmp_path / "monitor.json").write_text(json.dumps(status))
    log = (tmp_path / "development.jsonl")
    log.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows) + b'{"draft":')
    report = development_costs(tmp_path)
    assert report["through_step"] == 512 and report["evaluation_fraction_of_measured_seconds"] == 1 / 3
    assert report["intervals"][0]["active_transitions_per_second"] == 128.0
    assert development_costs(tmp_path, 0)["evaluations"] == 1
    with pytest.raises(ValueError, match="não consta"):
        development_costs(tmp_path, 256)


def test_rollout_sizes_and_equal_evaluation_steps():
    exp = Experiment.read(EXPERIMENT)
    for n_envs in (4, 8):
        measured = _pipeline_experiment(exp, n_envs, 1536, 300, 999936, "paired")
        assert measured.ppo.steps_per_env * n_envs == measured.ppo.rollout_steps == 512
        assert measured.ppo.batch_size == 128 and measured.ppo.epochs == 4
        assert measured.evaluation_timesteps == (1000448,)
        assert measured.environment == exp.environment and measured.seeds == exp.seeds
    with pytest.raises(ValueError, match="divisível"):
        _pipeline_experiment(exp, 6, 1536, 300, 0, "paired")
    assert _pipeline_experiment(exp, 8, 512, 300, 0, "historical").evaluation_timesteps == exp.evaluation_timesteps


def test_frozen_panel_reset_reuses_exact_state_without_contamination():
    from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper

    exp = Experiment.read(EXPERIMENT)
    case, source = next(calibrated_states(load_config(CORRECTED), exp.environment, 1000))
    encoder = observation_encoder(exp.ppo.architecture, exp.environment.observation.common_limit)
    env = _PanelEnv([(case, source)], 2, encoder)
    initial, info = env.reset()
    assert info["case"] == case and env.episode is not source
    assert not env.step(1)[3]
    _, _, terminated, truncated, info = env.step(1)
    assert not terminated and truncated and info["case"] == case
    assert np.array_equal(env.reset()[0], initial)
    wrapped = CloudpickleWrapper(partial(_panel_worker, [(case, source)], 2, encoder))
    transported = CloudpickleWrapper(None)
    transported.__setstate__(wrapped.__getstate__())
    assert transported.var.args[0][0][0] == case
    assert np.array_equal(encoder.encode(transported.var.args[0][0][1].observe()), initial)


def test_serial_pipeline_instrumentation_reuses_checkpoint_evaluation_and_adam(tmp_path):
    torch.set_num_threads(1)
    source = Experiment.read(EXPERIMENT)
    exp = replace(source, environment=replace(source.environment, horizon_s=0.2),
                  ppo=replace(source.ppo, n_envs=1, rollout_steps=8, batch_size=8, transitions=16, epochs=1),
                  evaluation_timesteps=(), domain_randomization=DomainRandomization(41280927, 0.5, (.8, 1.2), (.8, 1.2)))
    legacy = read_config_data(LEGACY)
    vec = training_env(parse_config(legacy), exp, WorkerSeeds.restore(1))
    try:
        model = _training_model(vec, exp, None, False)
        original = tmp_path / "source"
        save_checkpoint(original, model, legacy, exp, 0, training_execution=execution_settings(exp, vec, 0))
    finally:
        vec.close()
    cp = read_checkpoint(original)
    original_bytes = [path.read_bytes() for path in (original / "manifest.json", cp.model_path)]
    config = read_config_data(CORRECTED, contact_base=legacy)
    settings = _pipeline_experiment(exp, 1, 16, 30.0, 0, "paired")
    destination = tmp_path / "benchmark"
    destination.mkdir()
    report = ppo_benchmark(cp, config, settings, destination, ThermalMonitor(None), lambda: None,
                           lambda: False, perf_counter())
    assert report["stop_reason"] == "transition_budget" and report["transitions"] == 16
    assert report["full_rollouts"] == 2 and report["vector"]["batches"] == 16
    assert [row["timesteps"] for row in report["evaluation"]] == [0, 8, 16]
    assert all(row["seeds"] == list(exp.seeds.development) for row in report["evaluation"])
    for key in ("policy_forward", "backward", "buffer_add", "buffer_sample", "buffer_gae",
                "adam", "collection_pi_extractor", "collection_vf_extractor", "checkpoint_publication", "thermal"):
        assert report["timed_parts_seconds"][key] > 0
    assert report["final_weights_sha256"] and report["final_optimizer_sha256"]
    final = read_checkpoint(destination / "checkpoints/step-00000016")
    domain = final.manifest["training_execution"]["domain_randomization"]
    assert sum(row["transitions"] for row in domain["counts"].values()) == 16
    assert original_bytes == [path.read_bytes() for path in (original / "manifest.json", cp.model_path)]
