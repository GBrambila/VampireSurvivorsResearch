from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("stable_baselines3")

import numpy as np
import torch

from scripts.representation_geometry import geometry
from scripts.verify_geometry_migration import expand_vectors, policy_outputs, verify_parameters
from vs_sim.config import experimental_config_path, read_config_data
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE
from vs_sim.research.checkpoint import load_policy, read_checkpoint, save_checkpoint
from vs_sim.research.encoder import GEOMETRY_ENCODER_VERSION, Encoder
from vs_sim.research.evaluate import evaluate
from vs_sim.research.experiment import Experiment
from vs_sim.research.geometry_migration import ENEMY_GROUPS, enemy_columns, enemy_input_weights, migrate
from vs_sim.research.monitoring import METRICS_FILE
from vs_sim.research.parallel_bench import benchmark
from vs_sim.research import train as trainer
from vs_sim.research.train import train


FIXTURES = Path(__file__).parent / "fixtures" / "observation_contract"


@pytest.mark.parametrize("name", ["live-0001.json", "live-0280.json"])
def test_expanded_encoder_matches_contract_and_diagnostic_observations(name):
    old, new = Encoder(), Encoder(version=GEOMETRY_ENCODER_VERSION)
    raw = json.loads((FIXTURES / name).read_bytes())
    spec = new.specification()
    assert old.shape == (5816,) and new.shape == (6200,)
    assert spec["observation_contract"] == old.specification()["observation_contract"] and spec["version"] == 2
    for name, rows in zip(ENEMY_GROUPS, (32, 16), strict=True):
        assert spec["groups"][name]["shape"] == [rows, 61]
    archived = geometry(raw, old)
    equivalent = expand_vectors(old.encode(raw)[None], archived[None], old, new)
    np.testing.assert_array_equal(equivalent[0], new.encode(raw))
    legacy, added = enemy_columns(old, new)
    assert legacy[-1] == 60
    for group in ENEMY_GROUPS:
        x, y = old.view(old.encode(raw), group), new.view(equivalent[0], group)
        np.testing.assert_array_equal(x, y[:, legacy])
        assert not y[y[:, -1] == 0][..., added].any()


def test_geometry_validity_and_missing_fields_are_independent():
    encoder = Encoder(version=GEOMETRY_ENCODER_VERSION)
    circle = {"shape": "circle", "radius_u": 0.09, "active": True}
    original = {"kind": "ai_observation", "schema_version": 2, "base": {},
                "perception": {"context": {"body": circle, "velocity_u_s": [0.3, 0.1]},
                               "enemies": [{"body": circle, "xy_u": [0.15, 0], "velocity_u_s": [-0.1, 0.1]},
                                           {"body": None, "xy_u": [0, 0], "velocity_u_s": [0.3, 0.1]},
                                           {"body": circle, "xy_u": [0.3, 0], "velocity_u_s": None}],
                               "priority_enemies": [{"body": circle, "xy_u": [0, 0.3], "velocity_u_s": [0.3, 0.5]}]}}
    before = deepcopy(original)
    _, added = enemy_columns(Encoder(), encoder)
    vector = encoder.encode(original)
    first, second, third = encoder.view(vector, "common")[:3, added]
    assert first == pytest.approx([-0.03 / 0.13, -0.4 / 1.4, 0, 0.4 / 1.4, 1, 1, 1, 1])
    assert second.tolist() == [0, 0, 0, 0, 0, 1, 1, 0]
    assert third[4:].tolist() == [1, 0, 0, 0]
    priority = encoder.view(vector, "priority")[0, added]
    assert priority[3] == pytest.approx(-0.4 / 1.4)
    assert np.isfinite(vector).all() and original == before


def test_semantic_columns_follow_the_field_names_for_values_and_masks():
    old, new = Encoder(), Encoder(version=GEOMETRY_ENCODER_VERSION)
    for name in ENEMY_GROUPS:
        layout = new.groups[name]
        new.groups[name] = replace(layout, fields=layout.fields[::-1])
    columns, derived = enemy_columns(old, new)
    assert columns[:2] == (29, 28) and columns[26:28] == (59, 58) and columns[-1] == 60
    assert derived == (3, 2, 1, 0, 33, 32, 31, 30)
    layout = new.groups["common"]
    new.groups["common"] = replace(layout, fields=(("renamed", 1.0), *layout.fields[1:]))
    with pytest.raises(ValueError, match="mesmas colunas"):
        enemy_columns(old, new)


@pytest.fixture
def checkpoints(tmp_path):
    raw = read_config_data(experimental_config_path())
    experiment = Experiment.read(Path("config/rl_ppo.json"))
    experiment = replace(experiment, ppo=replace(experiment.ppo, architecture="deep_sets_contextual",
                                                 transitions=16, rollout_steps=8, batch_size=4, epochs=1),
                         environment=replace(experiment.environment, horizon_s=0.75),
                         seeds=replace(experiment.seeds, development=(2001,)))
    start = train(raw, experiment, tmp_path / "parent")
    source = Path(start["checkpoint"])
    original_manifest = (source / "manifest.json").read_bytes()
    migrated = migrate(read_checkpoint(source), tmp_path / "g")
    assert (source / "manifest.json").read_bytes() == original_manifest
    return source, migrated


def test_migration_copies_all_adam_tensors_and_rejects_ordinary_cross_resume(tmp_path, checkpoints):
    source, migrated = map(load_policy, checkpoints)
    state = verify_parameters(source, migrated)
    assert state["timesteps"] == 16 and state["ppo_updates"] == 2
    assert state["optimizer"]["adam_steps"] == [4]
    assert state["optimizer"]["parameters_with_state"] == 68
    assert sum(p.numel() for p in migrated.model.policy.parameters()) - sum(
        p.numel() for p in source.model.policy.parameters()) == 512
    with pytest.raises(ValueError, match="arquitetura PPO deve coincidir"):
        train(source.checkpoint.manifest["scenario"], migrated.experiment, tmp_path / "cross", resume=source.checkpoint)
    assert not (tmp_path / "cross").exists()
    with pytest.raises(ValueError, match="exige um checkpoint Deep Sets V2"):
        migrate(migrated.checkpoint, tmp_path / "invalid")
    with pytest.raises(FileExistsError):
        migrate(source.checkpoint, source.checkpoint.directory)
    with pytest.raises(ValueError, match="fora da execução"):
        migrate(source.checkpoint, source.checkpoint.directory.parent / "new")
    manifest = migrated.checkpoint.directory / "manifest.json"
    damaged = json.loads(manifest.read_bytes())
    damaged["encoder"] = source.checkpoint.manifest["encoder"]
    manifest.write_text(json.dumps(damaged), encoding="utf-8")
    with pytest.raises(ValueError, match="Layout do encoder"):
        read_checkpoint(migrated.checkpoint.directory)


def test_expanded_policy_is_invariant_under_entity_and_padding_permutations(checkpoints):
    source, migrated = map(load_policy, checkpoints)
    raw = json.loads((FIXTURES / "live-0280.json").read_bytes())
    old, new = source.checkpoint.encoder, migrated.checkpoint.encoder
    vector = new.encode(raw)
    # Estado com conjuntos vazios e contexto conhecido, além de uma observação do jogo.
    empty = vector.copy()
    for group in ENEMY_GROUPS:
        new.view(empty, group).fill(0)
    matrix = np.stack((vector, empty))
    permuted = matrix.copy()
    rng = np.random.default_rng(20)
    for group in (*ENEMY_GROUPS, "gems"):
        rows = new.view(permuted, group)
        rows[:] = rows[:, rng.permutation(rows.shape[1])]
    before = policy_outputs(source.model.policy, old.encode(raw)[None], lambda: None)
    after = policy_outputs(migrated.model.policy, matrix, lambda: None)
    other = policy_outputs(migrated.model.policy, permuted, lambda: None)
    for key, output in after.items():
        np.testing.assert_allclose(output[:1], before[key], atol=1e-5)
        np.testing.assert_allclose(output, other[key], atol=1e-5)
    assert np.array_equal(after["probs"].argmax(1), other["probs"].argmax(1))


def test_geometry_resume_and_phase_checks_at_completed_rollouts(tmp_path, checkpoints):
    migrated = load_policy(checkpoints[1])
    cp = migrated.checkpoint
    run = tmp_path / "run"
    experiment = replace(cp.experiment, evaluation_interval_seconds=1000, evaluation_timesteps=(21, 32, 40))
    report = train(cp.manifest["scenario"], experiment, run, resume=cp)
    rows = [json.loads(line) for line in (run / METRICS_FILE).read_bytes().splitlines()]
    assert [(r["timesteps"], r["phase"], r.get("milestones")) for r in rows] == [
        (16, "initial", None), (24, "periodic", [21]), (32, "final", [32])]
    learned = load_policy(Path(report["checkpoint"]))
    assert learned.experiment == experiment and learned.model._n_updates == migrated.model._n_updates + 2
    _, added = enemy_columns(Encoder(), learned.checkpoint.encoder)
    assert all(torch.count_nonzero(weight[:, added]).item() > 0
               for weight in enemy_input_weights(learned.model.policy).values())
    seed = experiment.seeds.development[0]
    score = evaluate(learned.config, experiment.environment, (seed,), references=(), agent=learned.action,
                     stochastic_agent=learned.stochastic_action, encoder=learned.checkpoint.encoder)
    assert set(score["policies"]) == {"ppo", "ppo_stochastic"}
    continuation = replace(experiment, ppo=replace(experiment.ppo, transitions=8))
    after = train(cp.manifest["scenario"], continuation, run, resume=learned.checkpoint)
    assert after["policy_sha256_before"] == report["policy_sha256_after"] and after["timesteps_after"] == 40
    assert read_checkpoint(Path(after["checkpoint"])).manifest["geometry_migration"] == cp.manifest["geometry_migration"]


def test_cli_prepares_milestones_without_altering_hyperparameters(tmp_path, checkpoints, monkeypatch):
    cp = read_checkpoint(checkpoints[1])
    output = tmp_path / "ready"
    milestones = (24, 32, 40)

    def capture(scenario, experiment, actual_output, **options):
        assert scenario == cp.manifest["scenario"] and actual_output == output
        assert options["resume"].manifest == cp.manifest and options["resume"].directory == cp.directory
        assert options["thermal"] is None
        assert experiment == replace(cp.experiment, evaluation_timesteps=milestones, evaluation_interval_seconds=120)
        return {"stop_reason": "transition_budget"}

    monkeypatch.setattr(trainer, "train", capture)
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(cp.directory), "--output", str(output),
                                      "--transitions", "16", "--eval-interval-seconds", "120", "--no-thermal-monitor",
                                      "--eval-timesteps", *(str(step) for step in milestones)])
    trainer.main()


def test_checkpoint_benchmark_counts_only_local_transitions_and_times(tmp_path, checkpoints):
    previous = load_policy(checkpoints[1])
    ppo, cp = previous.model, previous.checkpoint
    ppo.collection_seconds = ppo.optimization_seconds = 1000.0
    scenario = cp.manifest["scenario"]
    imported = save_checkpoint(tmp_path / "bench-start", ppo, scenario, cp.experiment, cp.manifest["training_seed_cursor"])
    result = benchmark(scenario, cp.experiment, resume=read_checkpoint(imported))
    assert result["stop_reason"] == "transition_budget"
    assert result["timesteps_before"] == 16 and result["timesteps_after"] == 32 and result["transitions"] == 16
    assert 0 < result["collection_seconds"] + result["optimization_seconds"] <= result["training_seconds"]
