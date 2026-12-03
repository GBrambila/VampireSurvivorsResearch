from dataclasses import asdict
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from stable_baselines3 import PPO

from scripts import run_ppo_selective_experiment as selective
from scripts.diagnose_ppo_update_equivalence import workers
from scripts.ppo_selective_updates import HEAD, components, training_state
from scripts.ppo_update_trace import fingerprint
from vs_sim.config import load_config, read_config_data
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE, policy_options
from vs_sim.research.checkpoint import load_checkpoint_model, read_checkpoint, save_checkpoint
from vs_sim.research.domain_randomization import DomainRandomization
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.experiment import Experiment, PPOSettings, SeedPlan
from vs_sim.research.monitoring import atomic_json, published_checkpoint, read_status
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.train import TimedPPO
from vs_sim.research.training_env import WorkerSeeds, execution_settings, training_env


PROFILE = Path(__file__).resolve().parents[1] / "config/forest_rl_487s_fidelity_v2.json"


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(selective, "ROLLOUTS", 2)
    monkeypatch.setattr(selective, "TRANSITIONS", 16)
    ppo = PPOSettings(71, 8, 8, 4, 2, (8,), 2.5e-5, .9998, .95, .01, 60, 1, architecture=GEOMETRY_ARCHITECTURE)
    settings = EpisodeSettings(horizon_s=.3, defense_metrics=True)
    exp = Experiment(settings, SeedPlan(1000, 20, (2001,), (3001,)), ppo, evaluation_interval_seconds=600,
                     encoder_version=4, domain_randomization=DomainRandomization(31, .5, (.8, 1.2), (.8, 1.2)),
                     training_window_transitions=8)
    encoder = exp.encoder()
    plan = WorkerSeeds.restore(1)
    thermal = SimpleNamespace(poll=lambda: None, summary=dict)
    policy, kwargs = policy_options(ppo, encoder.specification(), encoder_version=4)
    with preserve_training_rng():
        vec = training_env(load_config(PROFILE), exp, plan)
        try:
            model = TimedPPO(policy, vec, device="cpu", seed=ppo.policy_seed, learning_rate=ppo.learning_rate,
                             n_steps=8, batch_size=4, n_epochs=2, gamma=ppo.gamma, ent_coef=.01, policy_kwargs=kwargs)
            model.learn(8)
            model.collection_seconds, model.optimization_seconds = 1_000.0, 500.0
            execution = execution_settings(exp, vec, plan.origin)
            path = save_checkpoint(tmp_path / "origin", model, read_config_data(PROFILE), exp,
                                   sum(execution["worker_episode_cursors"]), training_execution=execution)
            checkpoint = read_checkpoint(path)
        finally:
            vec.close()
        archive = tmp_path / "archive.json"
        atomic_json(archive, {"seeds": INDEPENDENT_SEEDS, "scenario_sha256": checkpoint.manifest["scenario_sha256"],
                              "checkpoint_model_sha256": checkpoint.manifest["model_sha256"],
                              "checkpoint_manifest_sha256": selective._file_digest(path / "manifest.json"),
                              "split": "independent", "inference": "both", "stochastic_seed_source": "episode_seed",
                              "settings": asdict(settings)})
        defined, _ = selective.define(checkpoint, archive)
        yield checkpoint, defined, training_state(model), thermal


def test_control_matches_native_and_frozen_arm_preserves_adam(fixture, tmp_path, monkeypatch):
    checkpoint, plan, initial, thermal = fixture
    with workers(checkpoint, thermal.poll) as (_, _, wrapped):
        native = load_checkpoint_model(checkpoint, TimedPPO, env=wrapped, force_reset=True)
        native.learn(16, reset_num_timesteps=False)
        expected = training_state(native)

    control = selective.train_arm("A", tmp_path / "A", checkpoint, plan, "a" * 64, initial, thermal, None)
    frozen = selective.train_arm("B", tmp_path / "B", checkpoint, plan, "a" * 64, initial, thermal, control["first_rollout"])
    assert control["final"] == expected
    assert control["first_rollout"] == frozen["first_rollout"]
    for name, report in (("A", control), ("B", frozen)):
        path = published_checkpoint(tmp_path / name, read_status(tmp_path / name), "latest")
        saved = read_checkpoint(path)
        assert training_state(load_checkpoint_model(saved, PPO)) == report["final"]
        assert saved.manifest["timesteps"] == 24 and saved.manifest["new_transitions"] == 16
        assert len(report["checkpoints"]) == 3
        assert 0 < report["collection_seconds"] + report["optimization_seconds"] <= report["training_seconds"]
        for key, count in report["final"]["adam_steps_by_component"].items():
            fixed = name == "B" and key in HEAD
            assert count == initial["adam_steps_by_component"][key] + (0 if fixed else 8)
            assert (report["final_weights_delta"][key]["l2"] == 0) is fixed

    saved_b = load_checkpoint_model(read_checkpoint(Path(frozen["checkpoint"])), PPO)
    for key, group in components(saved_b.policy).items():
        if key in HEAD:
            for name, p in group.items():
                assert fingerprint(p) == frozen["frozen"][name]["weight"]
                assert {k: fingerprint(v) for k, v in saved_b.policy.optimizer.state[p].items()} == frozen["frozen"][name]["adam"]
    assert training_state(load_checkpoint_model(checkpoint, PPO)) == initial
    assert all(selective._file_digest(Path(file)) == digest for file, digest in plan["source_sha256"].items())

    measures = []
    paths = {"origin": checkpoint.directory, "A": Path(control["checkpoint"]), "B": Path(frozen["checkpoint"])}
    monkeypatch.setattr(selective, "start_worker", lambda: None)
    selective.init_evaluation(paths, checkpoint.experiment.environment, Event())
    try:
        for mode in selective.INFERENCE_KEYS:
            for sample in selective.SAMPLES:
                task = selective.episode_id(mode, 42001, sample)
                measures.append(selective.measure(task))
        report = selective.summarize(measures, [42001])
        assert report["modes"]["stochastic"]["paired"]["B-A"]["time_s"]["mean"] == 0
        assert report["modes"]["stochastic"]["survival_quantile_deltas"]["B-A"]["p10"] == {"delta": 0, "ci95": [0, 0]}
        assert report["modes"]["deterministic"]["metrics"]["origin"]["return"]["n"] == 1
    finally:
        selective._evaluation = None


def test_first_rollout_mismatch_stops_before_first_update(fixture, tmp_path):
    checkpoint, plan, initial, thermal = fixture
    path = tmp_path / "mismatch"
    with pytest.raises(ValueError, match="primeiro rollout divergiu"):
        selective.train_arm("B", path, checkpoint, plan, "b" * 64, initial, thermal, {"wrong": True})
    status = read_status(path)
    assert status["status"] == "failed" and status["latest"]["new_transitions"] == 0
    assert not (path / "updates.jsonl").read_text()
    latest = read_checkpoint(published_checkpoint(path, status, "latest"))
    assert training_state(load_checkpoint_model(latest, PPO)) == initial
