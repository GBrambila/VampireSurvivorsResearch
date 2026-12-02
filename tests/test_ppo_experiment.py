from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

pytest.importorskip("stable_baselines3")

import torch

from scripts import ppo_experiment as runner
from vs_sim.config import read_config_data
from vs_sim.research import thermal as thermal_module
from vs_sim.research import train as trainer
from vs_sim.research.checkpoint import (
    _file_digest, _scenario_digest, load_policy, optimizer_sha256, read_checkpoint, save_checkpoint,
)
from vs_sim.research.experiment import Experiment
from vs_sim.research.experiment_plan import CURRENT_FILE, DEFINITION_FILE, FROZEN_FILE, resolve_plan
from vs_sim.research.monitoring import published_checkpoint, read_status, writer_lock
from vs_sim.research.training_env import WorkerSeeds


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_git", lambda *_: "fixture")
    now = datetime.now()
    monkeypatch.setattr(thermal_module, "time", lambda: now.timestamp())
    sensor = tmp_path / thermal_module.DEFAULT_HWINFO_CSV
    sensor.parent.mkdir(parents=True)
    sensor.write_text(f"Date,Time,CPU (Tctl/Tdie) [°C]\n{now:%d.%m.%Y},{now:%H:%M:%S.%f},45\n", encoding="utf-8")
    return tmp_path


def _settings(*, geometry=False):
    name = "rl_ppo_487s_defensive_xp010_v1.json" if geometry else "rl_ppo_315s_xp050.json"
    experiment = Experiment.read(Path("config") / name)
    return replace(
        experiment,
        environment=replace(experiment.environment, horizon_s=.16),
        seeds=replace(experiment.seeds, train_count=32, development=(2001,), evaluation=(3001,)),
        ppo=replace(experiment.ppo, n_envs=1, transitions=16, rollout_steps=8, batch_size=4, epochs=1),
        domain_randomization=None, evaluation_interval_seconds=60, evaluation_workers=1, evaluation_timesteps=(),
        panel_timesteps=(), training_window_transitions=0,
    )


def _fresh(project, *, geometry=False):
    profile = "forest_rl_487s_v1.json" if geometry else "forest_rl_315s.json"
    _json(project / "scenario.json", read_config_data(Path("config") / profile))
    return {
        "format_version": 1, "name": "fresh", "scenario": "scenario.json",
        "experiment": asdict(_settings(geometry=geometry)), "output": "runs/fresh",
    }


def _legacy(project):
    source = trainer.train(read_config_data(Path("config/forest_rl_315s.json")),
                           replace(_settings(), evaluation_interval_seconds=None), project / "runs/origin")
    path = Path(source["checkpoint"])
    assert "experiment_run" not in read_checkpoint(path).manifest
    return path


def _branch(source, mode="preserve"):
    return {
        "format_version": 1, "name": "ramificacao", "output": "runs/branch", "source_checkpoint": str(source),
        "transfer": mode, "overrides": {"evaluation_interval_seconds": 60,
                                        "ppo": {"learning_rate": .00001, "transitions": 8}},
    }


def _start(project, definition):
    return runner.execute("start", project, project, config=_json(project / DEFINITION_FILE, definition))


@pytest.mark.parametrize("source_name,target_name,keys", [
    ("v1", "whip_v1", ("whip_fidelity",)),
    ("whip_relocation_v1", "fidelity_v2", ("forest_obstacles", "whip_emission_contact")),
])
def test_checkpoint_branch_only_adds_versioned_fidelity(project, source_name, target_name, keys):
    scenario = read_config_data(f"config/forest_rl_487s_{source_name}.json")
    experiment = _settings(geometry=True)
    encoder = experiment.encoder()
    model = SimpleNamespace(observation_space=SimpleNamespace(shape=encoder.shape), num_timesteps=8,
                            policy_kwargs={"features_extractor_kwargs": {"encoder_spec": encoder.specification()}},
                            save=lambda path: path.write_bytes(b"model fixture"))
    source = save_checkpoint(project / "runs/origin/checkpoints/step-00000008", model, scenario, experiment, 1)
    manifest_digest = _file_digest(source / "manifest.json")
    definition = {**_branch(source), "scenario": "corrected.json", "overrides": {"ppo": {"transitions": 8}}}
    target = read_config_data(f"config/forest_rl_487s_{target_name}.json")
    _json(project / "corrected.json", target)
    plan, _ = resolve_plan(definition, project, project)
    assert plan["encoder"] == encoder.specification()
    assert plan["scenario_transfer"] == {"parent_sha256": _scenario_digest(scenario),
                                         "added_fidelity": {name: target[name] for name in keys}}
    assert plan["critic_target_changes"] == [f"scenario.{name}" for name in keys]
    run = runner._run_metadata(plan, _scenario_digest(plan))
    run["initial_checkpoint"] = "checkpoints/step-00000008"
    published = save_checkpoint(project / "runs/branch" / run["initial_checkpoint"], model, target,
                                experiment, 1, experiment_run=run)
    assert read_checkpoint(published).manifest["experiment_run"]["scenario_transfer"] == plan["scenario_transfer"]
    manifest_path = published / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["experiment_run"]["scenario_transfer"]["parent_sha256"] = "0" * 64
    _json(manifest_path, manifest)
    with pytest.raises(ValueError, match="correções de fidelidade"):
        read_checkpoint(published)
    target["player"]["max_hp"] += 1
    _json(project / "corrected.json", target)
    with pytest.raises(ValueError, match="cenário arquivado"):
        resolve_plan(definition | {"output": "runs/incompatible"}, project, project)
    assert _file_digest(source / "manifest.json") == manifest_digest


@pytest.mark.parametrize("mode", ("preserve", "reset_optimizer", "actor_only"))
def test_branch_adam_and_weights_from_historical_checkpoint(project, mode):
    source = _legacy(project)
    files = [source / "model.zip", source / "manifest.json"]
    hashes = list(map(_file_digest, files))
    original = load_policy(source).model
    result = _start(project, _branch(source, mode))
    final = load_policy(Path(result["checkpoint"]))
    provenance = final.checkpoint.manifest["experiment_run"]
    reference = project / "runs/branch" / provenance["initial_checkpoint"]
    initial = load_policy(reference).model
    assert initial.num_timesteps == 16 and final.model.num_timesteps == 24
    assert initial._n_updates == original._n_updates and final.model._n_updates == original._n_updates + 1
    assert result["new_transitions"] == 8 and result["weights_changed"]
    assert provenance["parent_adam_steps"] == 4
    assert initial.lr_schedule(1) == final.model.lr_schedule(0) == .00001
    assert initial.policy.optimizer.param_groups[0]["lr"] == final.model.policy.optimizer.param_groups[0]["lr"] == .00001
    assert provenance["parent_optimizer_sha256"] == optimizer_sha256(original)
    assert provenance["initial_optimizer_sha256"] == optimizer_sha256(initial)
    assert provenance["parent_seed_cursor"] == read_checkpoint(source).manifest["training_seed_cursor"]
    if mode == "actor_only":
        previous, current = (m.policy.state_dict() for m in (original, initial))
        actor = [key for key in previous if key.startswith(("mlp_extractor.policy_net.", "action_net."))]
        assert actor and all(torch.equal(previous[key], current[key]) for key in actor)
        assert not torch.equal(previous["value_net.weight"], current["value_net.weight"])
    else:
        torch.testing.assert_close(initial.policy.state_dict(), original.policy.state_dict(), rtol=0, atol=0)
    if mode == "preserve":
        assert optimizer_sha256(initial, ignore_lr=True) == optimizer_sha256(original, ignore_lr=True)
        assert provenance["initial_adam_steps"] == 4
    else:
        assert not initial.policy.optimizer.state and provenance["initial_adam_steps"] == 0
    assert result["training_execution"]["updates"]["adam_steps"] == 2
    assert list(map(_file_digest, files)) == hashes


def test_configure_discount_reward_rollout_parallelism_and_domain(project):
    source = _legacy(project)
    definition = _branch(source)
    definition["overrides"] = {
        "environment": {"horizon_s": .20, "reward": {"raw_xp": .10, "hp_potential_v1_gamma": .9998}},
        "ppo": {"gamma": .9998, "gae_lambda": .92, "entropy_coefficient": .02,
                "transitions": 24, "rollout_steps": 12, "batch_size": 3, "epochs": 2, "n_envs": 2},
        "evaluation_interval_seconds": 60, "evaluation_timesteps": [28],
        "stability_every_rollouts": 1, "training_window_transitions": 12,
        "domain_randomization": {"seed": 11, "original_probability": 0, "speed_range": [.8, 1.2],
                                 "radius_range": [.8, 1.2]},
    }
    result = _start(project, definition)
    run = project / definition["output"]
    manifest = read_checkpoint(Path(result["checkpoint"])).manifest
    cp0 = read_checkpoint(run / manifest["experiment_run"]["initial_checkpoint"])
    parent = read_checkpoint(source)
    assert cp0.manifest["training_seed_cursor"] == parent.manifest["training_seed_cursor"]
    assert cp0.manifest["development_evaluation"]["phase"] == "initial"
    assert cp0.experiment.environment.reward.raw_xp == .10
    effective = result["training_execution"]["effective_ppo"]
    assert effective["gamma"] == effective["buffer_gamma"] == .9998
    assert effective["n_envs"] == 2 and effective["n_steps"] == 6
    assert effective["batch_size"] == 3 and effective["gae_lambda"] == .92 and effective["ent_coef"] == .02
    assert result["training_execution"]["updates"]["adam_steps"] == 16
    assert result["timesteps_after"] == 40
    assert read_status(run)["recent"][1]["timesteps"] == 28
    publication = manifest["training_progress"]["collection_windows"]
    assert publication["segments"][0]["after_new"] == 12 and publication["segments"][-1]["until_new"] == 24
    domain = manifest["training_execution"]["domain_randomization"]["counts"]
    assert domain["varied"]["transitions"] == 24 and domain["original"]["transitions"] == 0
    seeds = WorkerSeeds.restore(2, cp0.manifest)
    assert seeds.history and seeds.total == parent.manifest["training_seed_cursor"]
    indices = [[index for segment in partition for index in segment] for partition in seeds.partitions(32)]
    assert sorted(indices[0] + indices[1]) == list(range(32))


def test_resume_uses_frozen_plan_and_v2g_panel_reference(project, monkeypatch):
    definition = _fresh(project, geometry=True)
    definition["overrides"] = {"training_window_transitions": 8, "panel_timesteps": [0, 16]}
    directory = project / "panel"
    directory.mkdir()
    datasets = ("dataset.npz", "dataset-transfer.npz")
    for name in datasets:
        (directory / name).write_bytes(name.encode())
    _json(directory / "dataset-metadata.json", {"files": {name: {"sha256": _file_digest(directory / name)}
                                                         for name in datasets}})
    definition["operation"] = {"policy_panel": "panel"}
    reference = []

    class PanelProbe:
        def __init__(self, path, encoder, policy, poll):
            assert path == directory and encoder.version == 3
            reference.append({key: value.detach().clone() for key, value in policy.state_dict().items()})

        def measure(self, _policy):
            return {"reference_validated": True}

    monkeypatch.setattr(trainer, "FrozenPolicyPanel", PanelProbe)
    old_callback = trainer.DevelopmentTrainingLog._on_rollout_start

    def interrupt_once(self):
        if self.model.num_timesteps >= 8:
            raise trainer._RolloutStop("interrupt")
        old_callback(self)

    monkeypatch.setattr(trainer.DevelopmentTrainingLog, "_on_rollout_start", interrupt_once)
    first = _start(project, definition)
    run = project / definition["output"]
    machine = run / FROZEN_FILE
    frozen_hash = _file_digest(machine)
    assert first["timesteps_after"] == 8 and read_status(run)["status"] == "interrupted"
    assert _file_digest(project / CURRENT_FILE)
    (project / DEFINITION_FILE).write_text("JSON editado depois de iniciar", encoding="utf-8")
    monkeypatch.setattr(trainer.DevelopmentTrainingLog, "_on_rollout_start", old_callback)
    second = runner.execute("resume", project, project)
    assert second["timesteps_before"] == 8 and second["timesteps_after"] == 16
    assert second["policy_sha256_before"] == first["policy_sha256_after"]
    assert second["training_execution"]["updates"]["adam_steps"] == 4
    assert _file_digest(machine) == frozen_hash
    assert len(reference) == 2
    torch.testing.assert_close(*reference, rtol=0, atol=0)
    final = read_checkpoint(published_checkpoint(run, read_status(run), "latest"))
    assert final.manifest["training_progress"]["policy_panel"] == {"reference_validated": True}
    assert final.experiment.ppo.transitions == 16
    with pytest.raises(ValueError, match="scripts.ppo_experiment resume"):
        trainer.train(final.manifest["scenario"], final.experiment, run, resume=final)
    assert runner.execute("resume", project, project, output=run) is None


@pytest.mark.parametrize(("overrides", "message"), (
    ({"ppo": {"learning_rtae": .001}}, "Campos desconhecidos em ppo"),
    ({"environment": {"reward": {"hp_potential_v1_gamma": .9998}}}, "mesmo gamma"),
    ({"ppo": {"n_envs": 3}}, "divisível"),
    ({"ppo": {"transitions": 17}}, "múltiplo exato"),
    ({"ppo": {"architecture": "deep_sets"}}, "contrato do encoder"),
    ({"seeds": {"train_start": 999}}, "intervalo de seeds"),
    ({"seeds": {"development": [3001], "evaluation": [3002]}}, "continuar reservadas"),
    ({"environment": {"horizon_s": 500}}, "excede a duração"),
    ({"evaluation_timesteps": "24"}, "deve ser um array"),
))
def test_incompatible_changes_rejected(project, overrides, message):
    definition = _branch(_legacy(project))
    definition["overrides"].update(overrides)
    with pytest.raises(ValueError, match=message):
        resolve_plan(definition, project, project)
    assert not (project / definition["output"]).exists()


def test_dry_run_and_global_thermal_guards_do_not_publish(project, capsys):
    definition = _fresh(project)
    path = _json(project / DEFINITION_FILE, definition)
    queue = project / "runs/rl-fresh-training"
    queue.mkdir(parents=True)
    with writer_lock(queue):
        runner.execute("validate", project, project, config=path)
        assert json.loads(capsys.readouterr().out)["thermal"]["ready"]
        with pytest.raises(ValueError, match="já tem um escritor"):
            runner.execute("start", project, project, config=path)
    sensor = project / thermal_module.DEFAULT_HWINFO_CSV
    sensor.write_text(sensor.read_text(encoding="utf-8").replace(",45", ",92"), encoding="utf-8")
    with pytest.raises(ValueError, match="thermal_limit"):
        runner.execute("start", project, project, config=path)
    sensor.unlink()
    with pytest.raises(ValueError, match="sensor_unavailable"):
        runner.execute("start", project, project, config=path)
    assert not (project / definition["output"]).exists()
    assert not (project / CURRENT_FILE).exists()


def test_pycharm_uses_the_same_entry_point_and_default_input():
    for name, action in (("Validar próximo experimento", "validate"), ("Treinar próximo experimento", "start"),
                         ("Retomar treinamento", "resume")):
        root = ElementTree.parse(Path(".run") / f"{name}.run.xml").getroot()
        launcher = root.find("configuration")
        options = {node.attrib["name"]: node.attrib["value"] for node in launcher.findall("option")}
        assert launcher.attrib["name"] == name
        assert options["SCRIPT_NAME"] == "$PROJECT_DIR$/scripts/ppo_experiment.py"
        assert options["WORKING_DIRECTORY"] == "$PROJECT_DIR$"
        assert options["PARAMETERS"] == action and options["MODULE_MODE"] == "false"
        assert Path(options["SCRIPT_NAME"].replace("$PROJECT_DIR$/", "")).is_file()
    assert Path(DEFINITION_FILE).is_file()
