from errno import EACCES
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("stable_baselines3")

from vs_sim.config import experimental_config_path, read_config_data
from vs_sim.research import checkpoint
from vs_sim.research.architecture import observation_encoder
from vs_sim.research.experiment import Experiment


@pytest.fixture
def prepared():
    profile = Path(__file__).resolve().parents[1] / "config" / "rl_ppo_fresh_v2g_xp050.json"
    experiment = Experiment.read(profile)
    encoder = observation_encoder(experiment.ppo.architecture, experiment.environment.observation.common_limit)
    writes = []

    def save(path):
        writes.append(path)
        path.write_bytes(b"serialized model")

    model = SimpleNamespace(observation_space=SimpleNamespace(shape=encoder.shape), num_timesteps=512, save=save)
    return (model, read_config_data(experimental_config_path()), experiment, 0), writes


def denied(winerror):
    error = PermissionError(EACCES, "renomeação bloqueada")
    if winerror is not None:
        error.winerror = winerror
    return error


def test_retry_keeps_checkpoint_invisible_until_rename_succeeds(tmp_path, monkeypatch, prepared):
    args, writes = prepared
    destination = tmp_path / "step-00000512"
    original_rename = Path.rename
    blocked = iter((5, 32, 33))
    waits = []

    def rename(staged, target):
        assert target == destination and not destination.exists()
        assert (staged / "model.zip").read_bytes() == b"serialized model"
        assert (staged / "manifest.json").is_file()
        winerror = next(blocked, None)
        if winerror is not None:
            raise denied(winerror)
        return original_rename(staged, target)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(checkpoint, "sleep", waits.append)
    checkpoint.save_checkpoint(destination, *args)
    assert waits == [0.05, 0.10, 0.20] and len(writes) == 1
    assert checkpoint.read_checkpoint(destination).manifest["timesteps"] == 512
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(("winerror", "wait_count"), [(5, 6), (None, 0)])
def test_failed_rename_leaves_old_checkpoint_intact(tmp_path, monkeypatch, prepared, winerror, wait_count):
    args, writes = prepared
    previous = tmp_path / "step-00000000"
    args[0].num_timesteps = 0
    checkpoint.save_checkpoint(previous, *args)
    before = (previous / "manifest.json").read_bytes(), (previous / "model.zip").read_bytes()
    destination = tmp_path / "step-00000512"
    args[0].num_timesteps = 512
    waits = []
    attempts = []
    error = denied(winerror)

    def rename(staged, target):
        attempts.append(staged)
        assert target == destination and not destination.exists()
        raise error

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(checkpoint, "sleep", waits.append)
    with pytest.raises(PermissionError) as raised:
        checkpoint.save_checkpoint(destination, *args)
    assert raised.value is error and len(waits) == wait_count
    assert len(attempts) == wait_count + 1 and len(set(attempts)) == 1
    assert len(writes) == 2 and list(tmp_path.iterdir()) == [previous]
    assert before == ((previous / "manifest.json").read_bytes(), (previous / "model.zip").read_bytes())


def test_checkpoint_destination_created_during_retry_is_preserved(tmp_path, monkeypatch, prepared):
    args, _ = prepared
    destination = tmp_path / "step-00000512"

    def competing_publish(_):
        destination.mkdir()
        (destination / "model.zip").write_bytes(b"other writer")

    def denied_first_rename(staged, target):
        assert target == destination and not destination.exists()
        raise denied(5)

    monkeypatch.setattr(Path, "rename", denied_first_rename)
    monkeypatch.setattr(checkpoint, "sleep", competing_publish)
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint(destination, *args)
    assert (destination / "model.zip").read_bytes() == b"other writer"
    assert not (destination / "manifest.json").exists()
