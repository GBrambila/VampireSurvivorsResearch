from dataclasses import asdict, replace
import json
from pathlib import Path
import signal
import sys

import pytest

pytest.importorskip("stable_baselines3")

import numpy as np
import torch

from vs_sim.config import experimental_config_path, read_config_data
from vs_sim.research.checkpoint import load_policy, read_checkpoint
from vs_sim.research.evaluate import evaluate
from vs_sim.research.experiment import Experiment
from vs_sim.research.monitoring import METRICS_FILE, published_checkpoint, read_status
from vs_sim.research.train import TimedPPO, main, train


SOURCE = Path(__file__).resolve().parents[1] / "config" / "rl_ppo.json"


def small_experiment(**ppo_overrides):
    experiment = Experiment.read(SOURCE)
    ppo = replace(experiment.ppo, transitions=16, rollout_steps=8, batch_size=4, epochs=1, checkpoint_rollouts=1)
    return replace(experiment, environment=replace(experiment.environment, horizon_s=0.16),
                   ppo=replace(ppo, **ppo_overrides))


def test_ppo_updates_saves_evaluates_and_resumes(tmp_path):
    experiment = small_experiment(architecture="mlp", hidden_layers=(24, 12))
    raw = read_config_data(experimental_config_path())
    first = train(raw, experiment, tmp_path / "new")
    assert first["timesteps_before"] == 0 and first["transitions"] == 16
    assert first["weights_changed"]
    assert first["last_training_metrics"]
    assert len(first["checkpoints"]) == 2
    assert first["episodes"][0]["seed"] == 1000

    policy = load_policy(Path(first["checkpoint"]))
    loaded = policy.checkpoint
    assert loaded.manifest["architecture"] == loaded.manifest["experiment"]["ppo"]["architecture"] == "mlp"
    assert policy.model.policy.net_arch == {"pi": [24, 12], "vf": [24, 12]}
    assert policy.model.policy.activation_fn is torch.nn.Tanh and policy.model.policy.ortho_init
    assert loaded.manifest["encoder"] == loaded.encoder.specification()
    assert loaded.manifest["actions"][7]["keys"] == ["W"]
    assert policy.experiment == experiment
    observation = np.zeros(loaded.encoder.shape, dtype=np.float32)
    before_sampling = torch.random.get_rng_state()
    sample = policy.stochastic_action(2001)
    actions = [sample(observation) for _ in range(20)]
    assert all(0 <= action < 9 for action in actions) and len(set(actions)) > 1
    repeat = policy.stochastic_action(2001)
    assert actions == [repeat(observation) for _ in range(20)]
    assert torch.equal(torch.random.get_rng_state(), before_sampling)
    report = evaluate(policy.config, experiment.environment, experiment.seeds.development[:2],
                      references=(), agent=policy.action)
    assert report["policies"]["ppo"]["summary"]["horizon_rate"] == 1

    manifest = loaded.directory / "manifest.json"
    legacy = json.loads(manifest.read_bytes())
    legacy["architecture"] = "incompatível"
    manifest.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="Arquitetura PPO incompatível"):
        read_checkpoint(loaded.directory)
    del legacy["architecture"], legacy["experiment"]["ppo"]["architecture"]
    manifest.write_text(json.dumps(legacy), encoding="utf-8")
    restored = load_policy(loaded.directory)
    assert restored.experiment == experiment
    torch.testing.assert_close(restored.model.policy.state_dict(), policy.model.policy.state_dict(), rtol=0, atol=0)
    original_optimizer = policy.model.policy.optimizer.state_dict()
    restored_optimizer = restored.model.policy.optimizer.state_dict()
    torch.testing.assert_close(restored_optimizer["state"], original_optimizer["state"], rtol=0, atol=0)
    assert restored_optimizer["param_groups"] == original_optimizer["param_groups"]

    continuation = replace(experiment, ppo=replace(experiment.ppo, transitions=8))
    second = train(raw, continuation, tmp_path / "resume", resume=restored.checkpoint)
    assert second["timesteps_before"] == 16 and second["timesteps_after"] == 24
    assert second["weights_changed"]
    assert second["policy_sha256_before"] == first["policy_sha256_after"]
    assert second["episodes"][0]["seed"] == experiment.seeds.training_seed(first["training_seed_cursor"])
    assert load_policy(Path(second["checkpoint"])).model.num_timesteps == 24

    corrupted = json.loads(manifest.read_bytes())
    corrupted["encoder"]["version"] = -1
    manifest.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="encoder"):
        read_checkpoint(loaded.directory)


def test_periodic_evaluations_publish_complete_checkpoints_without_changing_training(tmp_path, monkeypatch):
    raw = read_config_data(experimental_config_path())
    experiment = small_experiment(transitions=25)
    control = train(raw, experiment, tmp_path / "control")
    output = tmp_path / "monitored"
    original_save = TimedPPO.save
    seen = []

    def save(model, path):
        path.write_bytes(b"checkpoint ainda em gravacao")
        state = read_status(output)
        assert state["status"] == "evaluating"
        assert not (output / "checkpoints" / path.parent.name).exists()
        if state["latest"] is not None:
            latest = read_checkpoint(published_checkpoint(output, state, "latest"))
            seen.append(latest.manifest["timesteps"])
        original_save(model, path)

    monkeypatch.setattr(TimedPPO, "save", save)
    monitored = replace(experiment, evaluation_interval_seconds=1e-6)
    report = train(raw, monitored, output)
    rows = [json.loads(line) for line in (output / METRICS_FILE).read_bytes().splitlines()]
    assert [row["phase"] for row in rows] == ["initial", "periodic", "periodic", "final"]
    assert [row["timesteps"] for row in rows] == [0, 8, 16, 24]
    assert seen == [0, 8, 16]
    assert report["transitions"] == 24 and report["requested_transitions"] == 25
    assert report["policy_sha256_after"] == control["policy_sha256_after"]
    assert report["episodes"] == control["episodes"]
    assert report["training_seed_cursor"] == control["training_seed_cursor"]
    assert read_status(output)["status"] == "completed"
    for row in rows:
        assert row["seeds"] == list(experiment.seeds.development)
        assert row["settings"]["horizon_s"] == experiment.environment.horizon_s
        assert len(row["summary"]["actions"]) == 9
        assert row["summary"]["horizon_rate"] == 1
        checkpoint = read_checkpoint(output / row["checkpoint"])
        assert checkpoint.manifest["development_evaluation"] == row
    assert read_status(output)["best"]["timesteps"] == 0  # Retorno igual em todos os episódios curtos.


def test_interrupt_writes_final_checkpoint_and_continuation_keeps_history(tmp_path, monkeypatch):
    experiment = replace(small_experiment(transitions=32), evaluation_interval_seconds=1e-6)
    raw = read_config_data(experimental_config_path())
    original_train = TimedPPO.train
    previous_handler = signal.getsignal(signal.SIGINT)

    def interrupt_after_first_rollout(model):
        original_train(model)
        signal.raise_signal(signal.SIGINT)

    with monkeypatch.context() as patches:
        patches.setattr(TimedPPO, "train", interrupt_after_first_rollout)
        first = train(raw, experiment, tmp_path / "run")
    run = tmp_path / "run"
    status = read_status(run)
    assert first["stop_reason"] == status["stop_reason"] == "interrupt"
    assert status["status"] == "interrupted"
    assert first["transitions"] == 8 and first["weights_changed"]
    assert signal.getsignal(signal.SIGINT) == previous_handler
    initial_log = (run / METRICS_FILE).read_bytes()
    latest = read_checkpoint(published_checkpoint(run, status, "latest"))
    best = read_checkpoint(published_checkpoint(run, status, "best"))
    with pytest.raises(ValueError, match="mais recente"):
        train(raw, experiment, run, resume=best)
    assert latest.manifest["development_evaluation"]["target_step"] == 32
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(run)])
    main()
    second = json.loads((run / "training.json").read_bytes())
    finished = read_status(run)
    assert finished["status"] == "completed"
    assert finished["latest"]["timesteps"] == 32
    assert finished["latest"]["training_seconds"] > status["latest"]["training_seconds"]
    assert finished["best"] == status["best"]
    assert second["policy_sha256_before"] == first["policy_sha256_after"]
    assert second["timesteps_before"] == 8
    assert second["requested_transitions"] == 24
    assert (run / METRICS_FILE).read_bytes().startswith(initial_log)
    assert len(list((run / "sessions").glob("*.json"))) == 2
    with pytest.raises(SystemExit) as exhausted:
        main()
    assert exhausted.value.code == 2


def test_learning_rate_override_keeps_resume_state_and_reaches_the_first_optimizer_step(tmp_path, monkeypatch, capsys):
    raw = read_config_data(experimental_config_path())
    experiment = replace(small_experiment(), evaluation_interval_seconds=120)
    parent_run = tmp_path / "parent"
    first = train(raw, experiment, parent_run)
    parent = load_policy(Path(first["checkpoint"]))
    source = parent.checkpoint
    history = (parent_run / METRICS_FILE).read_bytes()
    rate = 0.0001
    resumed = replace(experiment, ppo=replace(experiment.ppo, transitions=8, learning_rate=rate))
    target = tmp_path / "new-rate"

    with pytest.raises(ValueError, match="compatíveis"):
        train(raw, resumed, target, resume=source)
    with pytest.raises(ValueError, match="pasta de saída nova"):
        train(raw, resumed, parent_run, resume=source, allow_learning_rate_change=True)
    for ppo in (replace(resumed.ppo, gamma=0.9), replace(resumed.ppo, n_envs=2)):
        with pytest.raises(ValueError, match="compatíveis"):
            train(raw, replace(resumed, ppo=ppo), target, resume=source, allow_learning_rate_change=True)
    assert not target.exists()

    parent_optimizer = parent.model.policy.optimizer.state_dict()
    assert parent_optimizer["state"]
    rates_used = []
    original_update = TimedPPO.train

    def observe_first_update(model):
        torch.testing.assert_close(model.policy.state_dict(), parent.model.policy.state_dict(), rtol=0, atol=0)
        assert model._n_updates == parent.model._n_updates
        assert model.learning_rate == rate
        assert [model.lr_schedule(progress) for progress in (1.0, 0.5, 0.0)] == [rate] * 3
        optimizer = model.policy.optimizer
        assert optimizer.defaults["lr"] == rate
        state = optimizer.state_dict()
        torch.testing.assert_close(state["state"], parent_optimizer["state"], rtol=0, atol=0)
        assert state["param_groups"] == [{**group, "lr": rate} for group in parent_optimizer["param_groups"]]
        hook = optimizer.register_step_pre_hook(
            lambda *_: rates_used.append(tuple(group["lr"] for group in optimizer.param_groups))
        )
        try:
            original_update(model)
        finally:
            hook.remove()

    monkeypatch.setattr(TimedPPO, "train", observe_first_update)
    args = ["train", "--resume", str(source.directory), "--output", str(target), "--transitions", "8",
            "--no-thermal-monitor", "--learning-rate"]
    monkeypatch.setattr(sys, "argv", [*args, "0"])
    with pytest.raises(SystemExit) as invalid_rate:
        main()
    assert invalid_rate.value.code == 2
    assert "Taxa" in capsys.readouterr().err
    assert not target.exists()
    monkeypatch.setattr(sys, "argv", [*args, str(rate)])
    main()

    report = json.loads((target / "training.json").read_bytes())
    initial = read_checkpoint(target / "checkpoints" / "step-00000016")
    final = load_policy(Path(report["checkpoint"]))
    assert rates_used == [(rate,), (rate,)]
    assert report["last_training_metrics"]["train/learning_rate"] == rate
    assert report["training_execution"]["optimizer_learning_rates"] == [rate]
    assert report["timesteps_before"] == 16 and report["timesteps_after"] == 24
    assert report["policy_sha256_before"] == first["policy_sha256_after"] and report["weights_changed"]
    assert (report["episodes"][0]["seed"] ==
            experiment.seeds.training_seed(source.manifest["training_seed_cursor"]))
    assert initial.manifest["training_seed_cursor"] == source.manifest["training_seed_cursor"]
    for checkpoint in (initial, final.checkpoint):
        assert checkpoint.experiment == resumed
        assert checkpoint.manifest["training_execution"]["optimizer_learning_rates"] == [rate]
    assert final.model.learning_rate == final.model.lr_schedule(0.0) == rate
    assert all(group["lr"] == rate for group in final.model.policy.optimizer.param_groups)
    assert read_checkpoint(source.directory).manifest == source.manifest
    assert (parent_run / METRICS_FILE).read_bytes() == history


@pytest.mark.parametrize("architecture", ("mlp", "deep_sets", "deep_sets_contextual"))
def test_new_reward_stage_transfers_actor_and_resets_critic_and_optimizer(tmp_path, monkeypatch, architecture):
    raw = read_config_data(experimental_config_path())
    experiment = replace(small_experiment(architecture=architecture), evaluation_interval_seconds=120)
    if architecture == "deep_sets_contextual":
        # O cenário publica seus primeiros inimigos após um segundo.
        experiment = replace(experiment, environment=replace(experiment.environment, horizon_s=2),
                             ppo=replace(experiment.ppo, transitions=32))
    parent_step = experiment.ppo.transitions
    run = tmp_path / "parent"
    first = train(raw, experiment, run)
    parent_path = Path(first["checkpoint"])
    parent = load_policy(parent_path)
    fresh = load_policy(run / "checkpoints" / "step-00000000")
    parent_manifest = (parent_path / "manifest.json").read_bytes()
    reward = replace(experiment.environment.reward, raw_xp=0.05)
    changed = replace(experiment, environment=replace(experiment.environment, reward=reward),
                      ppo=replace(experiment.ppo, transitions=8))
    stage = tmp_path / "stage"
    with pytest.raises(ValueError, match="compatíveis"):
        train(raw, changed, stage, resume=parent.checkpoint)
    with pytest.raises(ValueError, match="pasta de saída nova"):
        train(raw, changed, run, resume=parent.checkpoint, new_reward_stage=True)
    with pytest.raises(ValueError, match="recompensa diferente"):
        train(raw, experiment, stage, resume=parent.checkpoint, new_reward_stage=True)
    if architecture == "deep_sets_contextual":
        other = replace(changed, ppo=replace(changed.ppo, architecture="deep_sets"))
        with pytest.raises(ValueError, match="arquitetura PPO"):
            train(raw, other, stage, resume=parent.checkpoint, new_reward_stage=True)
    assert not stage.exists()

    stage_config = tmp_path / "stage.json"
    stage_config.write_text(json.dumps(asdict(changed)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(parent_path), "--output", str(stage),
                                      "--experiment", str(stage_config), "--new-reward-stage"])
    main()
    transferred = load_policy(stage / "checkpoints" / f"step-{parent_step:08d}")
    state = transferred.model.policy.state_dict()
    parent_state = parent.model.policy.state_dict()
    fresh_state = fresh.model.policy.state_dict()
    actor = ("mlp_extractor.policy_net.", "action_net.", "pi_features_extractor.", "features_extractor.")
    critic = ("mlp_extractor.value_net.", "value_net.", "vf_features_extractor.")
    for key in state:
        expected = parent_state if key.startswith(actor) else fresh_state
        assert torch.equal(state[key], expected[key]), key
    assert parent.model.policy.optimizer.state and not transferred.model.policy.optimizer.state
    assert any(not torch.equal(value, fresh_state[key]) for key, value in parent_state.items()
               if key.startswith(critic))
    assert any(not torch.equal(value, fresh_state[key]) for key, value in parent_state.items()
               if key.startswith("mlp_extractor.policy_net."))
    if architecture != "mlp":
        for prefix in ("pi_features_extractor.", "vf_features_extractor."):
            assert any(not torch.equal(value, fresh_state[key]) for key, value in parent_state.items()
                       if key.startswith(prefix))
            if architecture == "deep_sets_contextual":
                contextual_keys = [key for key in parent_state if key.startswith(prefix + "contextual_encoder.")]
                assert len(contextual_keys) == 4
                assert all(not torch.equal(parent_state[key], fresh_state[key]) for key in contextual_keys)
    provenance = transferred.checkpoint.manifest["reward_stage"]
    assert provenance["parent_model_sha256"] == parent.checkpoint.manifest["model_sha256"]
    assert provenance["parent_reward"]["raw_xp"] == 0.2 and provenance["reward"]["raw_xp"] == 0.05
    assert provenance["parent_timesteps"] == parent_step and transferred.experiment == changed
    assert transferred.checkpoint.manifest["training_seed_cursor"] == first["training_seed_cursor"]
    assert transferred.checkpoint.manifest["development_evaluation"]["training_seconds"] == 0
    status = read_status(stage)
    assert status["latest"]["timesteps"] == parent_step + 8
    latest = read_checkpoint(published_checkpoint(stage, status, "latest"))
    continued = train(raw, changed, stage, resume=latest)
    assert continued["timesteps_after"] == parent_step + 16 and continued["weights_changed"]
    assert continued["reward_stage"] == provenance
    assert read_checkpoint(Path(continued["checkpoint"])).manifest["reward_stage"] == provenance
    assert (parent_path / "manifest.json").read_bytes() == parent_manifest
