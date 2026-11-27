import pytest

from vs_sim.research.monitoring import RunJournal, published_checkpoint, read_status, writer_lock


def test_monitor_tracks_latest_and_best_by_mean_return_and_keeps_first_tie(tmp_path):
    journal = RunJournal(tmp_path)
    journal.set_status("starting")
    assert read_status(tmp_path)["best"] is None
    for step, score in enumerate((2.0, 6.0, 6.0, 5.0)):
        candidate = f"checkpoints/step-{step:08d}"
        (tmp_path / candidate).mkdir(parents=True)
        journal.record({"checkpoint": candidate, "timesteps": step, "training_seconds": float(step),
                        "transitions_per_second": 1.0, "phase": "periodic", "summary": {"return": {"mean": score}},
                        "selected_as_best": journal.would_select(score)})
    state = read_status(tmp_path)
    assert state["latest"]["timesteps"] == 3
    assert state["best"]["timesteps"] == 1
    assert len(state["recent"]) == 3
    assert published_checkpoint(tmp_path, state, "best").name == "step-00000001"


def test_run_has_one_writer_and_lock_is_reusable(tmp_path):
    with writer_lock(tmp_path):
        with pytest.raises(ValueError, match="escritor"):
            with writer_lock(tmp_path):
                pytest.fail("Segundo escritor no mesmo treino")
    with writer_lock(tmp_path):
        pass
