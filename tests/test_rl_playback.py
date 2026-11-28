from concurrent.futures import Future
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from vs_sim.config import experimental_config_path, load_config
from vs_sim.encounter import SwarmFormation
from vs_sim.rl import Action
from vs_sim.research import playback as player
from vs_sim.research.episode import EpisodeSettings, RewardWeights
from vs_sim.research.monitoring import METRICS_FILE, RunJournal
from vs_sim.research.playback import CheckpointFollower, FollowMode, Playback


class ImmediateLoader:
    def __init__(self, max_workers):
        pass

    def submit(self, load, path):
        future = Future()
        future.set_result(load(path))
        return future

    def shutdown(self, **kwargs):
        pass


def test_playback_cadence_speed_pause_and_restart_share_the_episode():
    policy = SimpleNamespace(
        config=load_config(experimental_config_path()),
        experiment=SimpleNamespace(environment=EpisodeSettings(horizon_s=1.15)),
        action_from_observation=lambda obs: obs["base"]["input"]["seq"] % 9,
    )
    regular = Playback(policy, seed=19)
    fast = Playback(policy, seed=19)
    fast.change_speed(1)
    assert fast.speed == 2
    for _ in range(30):
        regular.advance_frame(20)
    for _ in range(30):
        fast.advance_frame(10)
    assert regular.episode.sim.snapshot() == fast.episode.sim.snapshot()
    assert regular.last_action == fast.last_action

    snapshot = fast.episode.sim.snapshot()
    fast.toggle_pause()
    fast.advance_frame(10_000)
    assert fast.episode.sim.snapshot() == snapshot
    fast.toggle_pause()
    fast.advance_frame(500)
    regular.advance_frame(1000)
    assert regular.episode.sim.snapshot() == fast.episode.sim.snapshot()
    assert regular.episode.termination == fast.episode.termination == "horizon"
    assert regular.total_reward == fast.total_reward
    fast.restart()
    assert fast.episode.sim.t == 0 and fast.total_reward == 0 and fast.last_action is None
    assert fast.speed == 2 and not fast.paused


def test_playback_can_evaluate_a_frozen_policy_in_the_calibrated_scenario():
    new = load_config(experimental_config_path())
    previous = replace(new, encounter=replace(new.encounter, swarm=SwarmFormation(5, 0.96, 2.34, 5, 0.5)))
    policy = SimpleNamespace(config=previous, experiment=SimpleNamespace(environment=EpisodeSettings(180)),
                             action_from_observation=lambda _: Action.EAST)
    playback = Playback(policy, seed=2001, config=new)
    playback.advance_frame(100)
    assert playback.policy is policy and playback.policy.config == previous
    assert playback.episode.sim.cfg == new and playback.episode.settings.horizon_s == 180
    assert playback.episode.sim.seed == 2001 and playback.last_action == Action.EAST
    assert Playback(policy, seed=2001).episode.sim.cfg == previous


def test_hud_shows_identity_horizon_seed_and_reward_schedule():
    settings = EpisodeSettings(horizon_s=315, reward=RewardWeights(raw_xp=0.5, xp_by_level=((3, 0.3),)))
    policy = SimpleNamespace(config=load_config(experimental_config_path()),
                             experiment=SimpleNamespace(environment=settings), action_from_observation=lambda _: Action.IDLE)
    playback = Playback(policy, seed=2005, checkpoint=Path("runs/rl-315s-xp050/checkpoints/step-00000512"))
    hud = "\n".join(playback.hud())
    for field in ("Run rl-315s-xp050", "step-00000512", "horizonte 315 s", "seed 2005", "tempo +0.1/s",
                  "XP +0.5/XP", "morte −2", "nível 3+ → 0.3/XP"):
        assert field in hud


def publish(journal, step, score, *, xp=0, suffix="", complete=True):
    checkpoint = f"checkpoints/step-{step:08d}{suffix}"
    folder = journal.run / checkpoint
    folder.mkdir(parents=True)
    (folder / "model.zip").write_bytes(b"arquivo de teste")
    if complete:
        (folder / "manifest.json").write_text("{}", encoding="utf-8")
    summary = {"return": {"mean": score}, "time_s": {"mean": 0.3}, "xp_collected": {"mean": xp},
               "action_frequencies": {action.name: float(action == Action.IDLE) for action in Action}}
    journal.record({"checkpoint": checkpoint, "timesteps": step, "training_seconds": float(step),
                    "transitions_per_second": 1.0, "phase": "periodic", "summary": summary,
                    "selected_as_best": journal.would_select(score)})
    return Path(checkpoint).name


def test_follow_modes_wait_for_boundaries_preserving_seed_speed_and_active_policy(tmp_path, monkeypatch):
    now = [10.0]
    monkeypatch.setattr(player, "perf_counter", lambda: now[0])
    monkeypatch.setattr(player, "ThreadPoolExecutor", ImmediateLoader)
    loaded = []
    policy = SimpleNamespace(config=load_config(experimental_config_path()),
                             experiment=SimpleNamespace(environment=EpisodeSettings(horizon_s=0.3)),
                             action_from_observation=lambda _: Action.EAST)

    def load(follower, path):
        loaded.append(path.name)
        return policy

    monkeypatch.setattr(CheckpointFollower, "_load", load)
    follower = CheckpointFollower(tmp_path, seed=2003)
    assert follower.mode == FollowMode.LATEST
    follower.poll()
    assert follower.playback is None and "Aguardando" in follower.status()
    journal = RunJournal(tmp_path)
    journal.set_status("evaluating")
    now[0] += 1
    follower.poll()
    assert follower.playback is None and "primeiro checkpoint" in follower.status()
    first = publish(journal, 0, 0.0)
    now[0] += 1
    follower.poll()
    playing = follower.playback
    playing.change_speed(1)
    playing.advance_frame(40)
    assert playing.last_action == Action.EAST

    second = publish(journal, 512, 1.0)
    now[0] += 1
    follower.poll()
    assert follower.playback is playing
    assert loaded == [first]
    assert any(first in line for line in playing.hud())
    assert "próxima partida" in follower.status()
    playing.advance_frame(200)
    follower.poll()
    assert follower.playback is not playing
    assert loaded == [first, second]
    assert follower.playback.episode.sim.seed == 2003 and follower.playback.speed == 2

    follower.playback.advance_frame(40)
    third = publish(journal, 1024, 2.0)
    journal.set_status("interrupted", "interrupt")
    follower.restart()
    assert loaded == [first, second, third]
    assert follower.playback.episode.sim.t == 0
    assert "interrompido" in follower.status()
    follower.show_progress = True
    assert any("Ações (última)" in line for line in follower.hud())

    active = follower.playback
    fourth = publish(journal, 1536, 1.0, xp=5.5)
    follower.follow(FollowMode.BEST)
    follower.restart()
    assert follower.playback is active and loaded == [first, second, third]
    follower.follow(FollowMode.LATEST)
    active.advance_frame(40)
    assert follower.playback is active
    follower.restart()
    assert loaded[-1] == fourth
    assert follower.playback.episode.sim.t == 0
    assert any("retorno médio +1.00 | XP médio 5.5" in line for line in follower.hud())


@pytest.fixture
def playback_policy():
    return SimpleNamespace(config=load_config(experimental_config_path()),
                           experiment=SimpleNamespace(environment=EpisodeSettings(horizon_s=0.3)),
                           action_from_observation=lambda _: Action.IDLE)


def test_history_uses_full_evaluation_log_and_holds_manually_selected_checkpoint(
    tmp_path, monkeypatch, playback_policy
):
    now = [10.0]
    monkeypatch.setattr(player, "perf_counter", lambda: now[0])
    monkeypatch.setattr(player, "ThreadPoolExecutor", ImmediateLoader)
    journal = RunJournal(tmp_path)
    journal.set_status("training")
    first = publish(journal, 0, 1.0, xp=3)
    second = publish(journal, 512, 2.0)
    retry = publish(journal, 512, 2.0, suffix="-resumed")
    fourth = publish(journal, 1024, 3.0)
    latest = publish(journal, 1536, 1.0)
    follower = CheckpointFollower(tmp_path, seed=2005, speed=2)
    monkeypatch.setattr(follower, "_load", lambda _: playback_policy)
    follower.poll()
    assert follower.playback.checkpoint.name == latest
    for expected in (fourth, retry, second, first):
        follower.playback.advance_frame(50)
        follower.navigate(-1)
        assert follower.mode == FollowMode.HISTORICAL
        assert follower.playback.checkpoint.name == expected
        assert follower.playback.episode.sim.t == 0
        assert follower.playback.episode.sim.seed == 2005 and follower.playback.speed == 2
    assert "HISTORICAL" in follower.hud()[0]
    assert any("retorno médio +1.00 | XP médio 3.0" in line for line in follower.hud())

    manual = follower.playback
    follower.navigate(-1)
    assert follower.playback is manual
    newest = publish(journal, 2048, 4.0)
    manual.advance_frame(200)
    now[0] += 1
    follower.poll()
    assert follower.playback is manual and manual.episode.termination == "horizon"
    follower.restart()
    assert follower.playback is manual and manual.episode.sim.t == 0
    follower.navigate(1)
    assert follower.playback.checkpoint.name == second
    follower.follow(FollowMode.LATEST)
    assert follower.playback.checkpoint.name == second
    follower.restart()
    assert follower.playback.checkpoint.name == newest


def test_follower_skips_incomplete_files_and_unfinished_history_line(tmp_path, monkeypatch, playback_policy):
    monkeypatch.setattr(player, "ThreadPoolExecutor", ImmediateLoader)
    journal = RunJournal(tmp_path)
    journal.set_status("evaluating")
    first = publish(journal, 0, 1.0)
    follower = CheckpointFollower(tmp_path, seed=2001)
    loaded = []

    def load(path):
        loaded.append(path.name)
        return playback_policy

    monkeypatch.setattr(follower, "_load", load)
    follower.poll()
    incomplete = publish(journal, 512, 2.0, complete=False)
    path = tmp_path / "checkpoints" / incomplete
    follower.restart()
    assert loaded == [first]
    assert "Aguardando arquivos" in follower.status()

    unpublished = tmp_path / "checkpoints" / "step-00001024"
    unpublished.mkdir()
    (unpublished / "manifest.json").write_text("{}", encoding="utf-8")
    (unpublished / "model.zip").touch()
    with (tmp_path / METRICS_FILE).open("ab") as log:
        entry = {**journal.state["latest"], "checkpoint": "checkpoints/step-00001024", "timesteps": 1024}
        log.write(json.dumps(entry).encode("utf-8"))
    follower.navigate(1)
    assert follower.mode == FollowMode.HISTORICAL
    assert loaded == [first]
    (path / "manifest.json").write_text("{}", encoding="utf-8")
    follower.navigate(1)
    assert loaded == [first, incomplete]
    assert follower.playback.checkpoint.name == incomplete


def test_completing_an_obsolete_async_load_keeps_the_requested_target(tmp_path, monkeypatch, playback_policy):
    loads = []

    class DeferredLoader(ImmediateLoader):
        def submit(self, load, path):
            future = Future()
            loads.append((path.name, future))
            return future

    monkeypatch.setattr(player, "ThreadPoolExecutor", DeferredLoader)
    journal = RunJournal(tmp_path)
    journal.set_status("training")
    first = publish(journal, 0, 1.0)
    publish(journal, 512, 2.0)
    latest = publish(journal, 1024, 3.0)
    follower = CheckpointFollower(tmp_path, seed=19)
    follower.poll()
    follower.navigate(-1)
    follower.navigate(-1)
    assert loads[0][0] == latest and len(loads) == 1
    loads[0][1].set_result(playback_policy)
    follower.poll()
    assert follower.playback is None
    assert loads[1][0] == first
    loads[1][1].set_result(playback_policy)
    follower.poll()
    assert follower.playback.checkpoint.name == first
    assert follower.playback.episode.sim.seed == 19


def test_viewer_starts_without_a_published_checkpoint(tmp_path, monkeypatch):
    pygame = pytest.importorskip("pygame")
    from vs_sim import viewer

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(sys, "argv", ["viewer", "--follow-best", str(tmp_path), "--seed", "2001"])
    monkeypatch.setattr(pygame.event, "get", lambda: [pygame.event.Event(pygame.QUIT)])
    viewer.main()


def test_viewer_run_replays_best_from_launch_even_after_restart(tmp_path, monkeypatch):
    pygame = pytest.importorskip("pygame")
    pytest.importorskip("stable_baselines3")
    from vs_sim import viewer
    from vs_sim.research import checkpoint

    journal = RunJournal(tmp_path)
    journal.set_status("training")
    best = publish(journal, 0, 2.0)
    publish(journal, 512, 1.0)
    loaded = []
    policy = SimpleNamespace(config=load_config(experimental_config_path()),
                             experiment=SimpleNamespace(environment=EpisodeSettings(horizon_s=0.3)),
                             action_from_observation=lambda _: Action.IDLE)

    def load(directory):
        loaded.append(directory)
        return policy

    def frame_events():
        publish(journal, 1024, 3.0)
        return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r), pygame.event.Event(pygame.QUIT)]

    monkeypatch.setattr(checkpoint, "load_policy", load)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(sys, "argv", ["viewer", "--run", str(tmp_path), "--seed", "2001"])
    monkeypatch.setattr(pygame.event, "get", frame_events)
    viewer.main()
    assert loaded == [tmp_path / "checkpoints" / best]


def test_existing_follow_launcher_opens_latest_and_starts_with_time_zero(tmp_path, monkeypatch):
    pygame = pytest.importorskip("pygame")
    from vs_sim import viewer

    journal = RunJournal(tmp_path)
    journal.set_status("training")
    publish(journal, 0, 2.0)
    latest = publish(journal, 512, 1.0)
    follower = CheckpointFollower(tmp_path, seed=2001, speed=4)
    policy = SimpleNamespace(config=load_config(experimental_config_path()),
                             experiment=SimpleNamespace(environment=EpisodeSettings(horizon_s=0.3)),
                             action_from_observation=lambda _: pytest.fail("A primeira imagem deve ter tempo zero"))
    monkeypatch.setattr(player, "ThreadPoolExecutor", ImmediateLoader)
    monkeypatch.setattr(follower, "_load", lambda _: policy)
    monkeypatch.setattr(viewer, "CheckpointFollower", lambda *args, **kwargs: follower)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(sys, "argv", ["viewer", "--follow-best", str(tmp_path)])
    monkeypatch.setattr(pygame.event, "get", lambda: [pygame.event.Event(pygame.QUIT)])
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 4000))
    viewer.main()
    assert follower.playback.episode.sim.t == 0
    assert follower.playback.checkpoint.name == latest


def test_viewer_follow_keys_select_mode_and_checkpoint(tmp_path, monkeypatch, playback_policy):
    pygame = pytest.importorskip("pygame")
    from vs_sim import viewer

    journal = RunJournal(tmp_path)
    journal.set_status("training")
    first = publish(journal, 0, 1.0)
    best = publish(journal, 512, 4.0)
    latest = publish(journal, 1024, 2.0)
    follower = CheckpointFollower(tmp_path, seed=2005)
    monkeypatch.setattr(player, "ThreadPoolExecutor", ImmediateLoader)
    monkeypatch.setattr(follower, "_load", lambda _: playback_policy)
    monkeypatch.setattr(viewer, "CheckpointFollower", lambda *args, **kwargs: follower)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(sys, "argv", ["viewer", "--follow", str(tmp_path), "--seed", "2005"])
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 20))

    def events():
        for mode, active, keys in (
            (FollowMode.LATEST, latest, (pygame.K_b,)),
            (FollowMode.BEST, latest, (pygame.K_r,)),
            (FollowMode.BEST, best, (pygame.K_LEFTBRACKET,)),
            (FollowMode.HISTORICAL, first, (pygame.K_RIGHTBRACKET,)),
            (FollowMode.HISTORICAL, best, (pygame.K_l, pygame.K_r)),
        ):
            assert follower.mode == mode and follower.playback.checkpoint.name == active
            yield [pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys]
        assert follower.mode == FollowMode.LATEST and follower.playback.checkpoint.name == latest
        assert follower.playback.episode.sim.seed == 2005
        yield [pygame.event.Event(pygame.QUIT)]

    frames = events()
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    viewer.main()
