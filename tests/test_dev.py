import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from vs_sim import Simulation, load_config, viewer
from vs_sim.config import calibrated_315s_config_path, calibrated_config_path, reference_config_path
from vs_sim.dev import DevelopmentSession, XP_GRANT, enemy_overlap_distribution
from vs_sim.sim import Enemy, Orb
from vs_sim.validation import DT


def development(*, expanded=False):
    path = calibrated_315s_config_path() if expanded else calibrated_config_path()
    config = load_config(path)
    if not expanded:
        config = replace(config, initial_enemy_count=0, waves=())
    return DevelopmentSession(Simulation(config, seed=13), path)


def test_speed_cycles_and_acceleration_replays_identical_fixed_ticks(monkeypatch):
    fast, normal = development(), development()
    fast.toggle_automatic()
    normal.toggle_automatic()
    assert fast.speed == 1
    for speed in (2, 5, 10, 1, 2, 5, 10):
        fast.cycle_speed()
        assert fast.speed == speed
    dts = []
    step = fast.sim.step

    def record(action, dt):
        dts.append(dt)
        return step(action, dt)

    monkeypatch.setattr(fast.sim, "step", record)
    fast.advance_frame(200, (0, 1))
    assert dts == [DT] * 60
    fast.advance_frame(0, (0, 1))
    for _ in range(20):
        normal.advance_frame(100, (0, -1))
    assert dts == [DT] * 120
    assert fast.sim.snapshot() == normal.sim.snapshot()
    assert fast.sim.rng.getstate() == normal.sim.rng.getstate()
    assert fast.sim.combat_events == normal.sim.combat_events


def test_pause_single_tick_resume_and_restart():
    dev = development()
    dev.single_step((1, 0))
    assert dev.steps == 0
    dev.toggle_pause()
    dev.advance_frame(1000, (1, 0))
    dev.single_step((1, 0))
    assert dev.steps == 1 and dev.sim.t == DT
    dev.advance_frame(1000, (1, 0))
    assert dev.steps == 1
    dev.toggle_pause()
    dev.advance_frame(1000, (1, 0))
    dev.advance_frame(100, (1, 0))
    assert dev.steps == 7
    dev.restart()
    assert dev.sim.t == 0 and dev.steps == 0
    assert dev.report()["mode"] == "full_episode"


@pytest.mark.parametrize("path", [calibrated_config_path(), reference_config_path()])
def test_damage_and_xp_counters_include_legacy_and_temporary_attacks(path):
    config = replace(load_config(path), initial_enemy_count=0, waves=())
    dev = DevelopmentSession(Simulation(config), path)
    x = 0.8 if config.horizontal_slash is not None else 40
    dev.sim.enemies.append(Enemy(1, "target", x, -0.16, 0.5, 0, 0, 0.06, 1))
    dev.sim.orbs.append(Orb(0, 0, 2))
    dev.advance_frame(17, (0, 0))
    dev.add_xp()
    sample = dev.report()["samples"][-1]
    assert sample["damage_dealt"] == 0.5 and sample["deaths"] == 1
    assert sample["xp_collected"] == 2 and sample["xp_injected"] == XP_GRANT


def test_invulnerability_blocks_hp_loss_and_restart_keeps_toggle():
    dev = development()
    dev.toggle_invulnerability()
    dev.sim.enemies.append(Enemy(1, "contact", -0.15, 0, 2, 0, 5, 0.06, 1))
    dev.advance_frame(17, (0, 0))
    assert dev.sim.player.hp == 120 and dev.metrics.damage_received == 0
    dev.toggle_invulnerability()
    dev.advance_frame(134, (0, 0))
    assert dev.sim.player.hp == 116 and dev.metrics.damage_received == 4
    dev.toggle_invulnerability()
    dev.restart()
    assert dev.metrics.invulnerable and dev.metrics.damage_received == 0


def test_direct_wave_has_local_episode_and_manual_events_separate_from_schedule():
    dev = development(expanded=True)
    dev.start_wave()
    dev.start_wave()
    assert dev.sim.t == 60 and dev.sim.cfg.duration == 120
    assert dev.sim.enemies == [] and dev.sim.encounter.events == ()
    dev.trigger_event()
    dev.trigger_event()
    assert dev.sim.encounter.special_spawned == 51 and dev.sim.encounter.executed == []
    report = dev.report()
    assert (report["mode"], report["wave"], report["start_time"]) == ("isolated_wave", 2, 60)
    sample, = report["samples"]
    assert sample["spawned"] == 51 and sample["population"] == 51
    assert [(e["source"], e["time"], e["scheduled_time"]) for e in sample["special_events"]] == [
        ("manual", 60, 60), ("manual", 60, 125),
    ]
    dev.restart()
    assert dev.sim.t == 0 and dev.report()["mode"] == "full_episode"


def test_manual_event_does_not_consume_scheduled_occurrence():
    dev = development(expanded=True)
    encounter = replace(dev.config.encounter, events=(replace(dev.events[0], time=0.1),))
    dev = DevelopmentSession(Simulation(replace(dev.config, encounter=encounter)), dev.profile)
    dev.trigger_event()
    assert dev.sim.encounter.next_event.time == 0.1
    dev.advance_frame(100, (0, 0))
    special = dev.report()["samples"][-1]["special_events"]
    assert [(event["time"], event["source"]) for event in special] == [(0, "manual"), (0.1, "scheduled")]


def test_report_separates_spatial_removal_from_death():
    dev = development(expanded=True)
    dev.sim._add_enemy("FlyingEnemy03", 20, 0)
    dev.advance_frame(17, (0, 0))
    sample = dev.report()["samples"][-1]
    assert (sample["population"], sample["spawned"], sample["deaths"], sample["spatial_removals"]) == (0, 1, 0, 1)


def test_overlap_report_covers_all_pairs_and_known_penetration():
    enemies = [
        Enemy(i, "teste", x, 0, 1, 0, 0, 0.1, 0)
        for i, x in enumerate((0, 0.192, 1))
    ]
    distribution = enemy_overlap_distribution(enemies)
    assert distribution["max_fraction"] == pytest.approx(0.04)
    assert distribution["pair_counts"]["over_2_to_5_percent"] == 1
    assert distribution["pair_counts"]["none"] == 2


def test_report_samples_minutes_and_exports_current_partial_sample(tmp_path, monkeypatch):
    dev = development()
    cfg = replace(dev.config, duration=62)
    dev = DevelopmentSession(Simulation(cfg), dev.profile)
    clock = iter(range(8000))
    monkeypatch.setattr("vs_sim.dev.perf_counter", lambda: next(clock) / 1000)
    for _ in range(60):
        dev.advance_frame(1000, (0, 0))
    dev.advance_frame(100, (0, 0))
    dev.add_xp()
    path = dev.export(tmp_path)
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = report["samples"]
    assert [r["steps"] for r in rows] == [0, 3600, 3606]
    assert rows[1]["headless"]["ms_per_step"] == pytest.approx(1)
    assert rows[2]["headless"]["steps"] == 6
    assert rows[2]["headless"]["realtime_factor"] == pytest.approx(1 / (60 * 0.001))
    assert rows[2]["xp_injected"] == 5 and rows[1]["xp_injected"] == 0
    assert dev.export(tmp_path) != path


@pytest.mark.parametrize("enabled", [False, True])
def test_viewer_routes_function_keys_only_in_dev_mode(enabled, monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    args = ["vs-view", "--config", str(calibrated_315s_config_path()), "--dev-report-dir", str(tmp_path)]
    if enabled:
        args.append("--dev")
    monkeypatch.setattr(sys, "argv", args)
    keys = (pygame.K_F1, pygame.K_F2, pygame.K_F3, pygame.K_F4, pygame.K_F7,
            pygame.K_F7, pygame.K_F8, pygame.K_F5, pygame.K_F9, pygame.K_F10)
    batch = [pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys]
    monkeypatch.setattr(pygame.event, "get", lambda: [*batch, pygame.event.Event(pygame.QUIT)])
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 100))
    try:
        viewer.main()
    finally:
        pygame.quit()
    files = list(tmp_path.glob("*.json"))
    if not enabled:
        assert not files
        return
    exported, = files
    report = json.loads(exported.read_text(encoding="utf-8"))
    assert report["mode"] == "isolated_wave" and report["wave"] == 2
    assert report["end_time"] == pytest.approx(60 + DT)
    assert report["controls"] == {
        "invulnerable": True, "automatic": True, "speed": 2, "paused": True, "controlled_hp": False,
    }
    assert report["samples"][-1]["xp_injected"] == 5
    assert report["samples"][-1]["special_events"][0]["source"] == "manual"
