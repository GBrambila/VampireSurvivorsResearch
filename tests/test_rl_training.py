from dataclasses import replace
import json
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from vs_sim.config import experimental_config_path, read_config_data
from vs_sim.research.checkpoint import load_policy, read_checkpoint
from vs_sim.research.evaluate import evaluate
from vs_sim.research.experiment import Experiment
from vs_sim.research.train import train


def test_ppo_updates_saves_evaluates_and_resumes(tmp_path):
    source = Path(__file__).resolve().parents[1] / "config" / "rl_ppo.json"
    experiment = Experiment.read(source)
    experiment = replace(experiment, environment=replace(experiment.environment, horizon_s=0.16),
                         ppo=replace(experiment.ppo, transitions=16, rollout_steps=8, batch_size=4,
                                     epochs=1, checkpoint_rollouts=1))
    raw = read_config_data(experimental_config_path())
    first = train(raw, experiment, tmp_path / "new")
    assert first["timesteps_before"] == 0 and first["transitions"] == 16
    assert first["weights_changed"]
    assert first["last_training_metrics"]
    assert len(first["checkpoints"]) == 2
    assert first["episodes"][0]["seed"] == 1000

    policy = load_policy(Path(first["checkpoint"]))
    loaded = policy.checkpoint
    assert loaded.manifest["encoder"] == loaded.encoder.specification()
    assert loaded.manifest["actions"][7]["keys"] == ["W"]
    assert policy.experiment == experiment
    report = evaluate(policy.config, experiment.environment, experiment.seeds.development[:2],
                      references=(), agent=policy.action)
    assert report["policies"]["ppo"]["summary"]["horizon_rate"] == 1

    continuation = replace(experiment, ppo=replace(experiment.ppo, transitions=8))
    second = train(raw, continuation, tmp_path / "resume", resume=loaded)
    assert second["timesteps_before"] == 16 and second["timesteps_after"] == 24
    assert second["weights_changed"]
    assert second["policy_sha256_before"] == first["policy_sha256_after"]
    assert second["episodes"][0]["seed"] == experiment.seeds.training_seed(first["training_seed_cursor"])
    assert load_policy(Path(second["checkpoint"])).model.num_timesteps == 24

    manifest = loaded.directory / "manifest.json"
    corrupted = json.loads(manifest.read_bytes())
    corrupted["encoder"]["version"] = -1
    manifest.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="encoder"):
        read_checkpoint(loaded.directory)
