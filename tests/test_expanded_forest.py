from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
from math import atan2, cos, degrees, hypot, sin, tau
import sys
from types import SimpleNamespace

import pytest

from vs_sim import Simulation, load_config, viewer
from vs_sim.config import (attributes_config_path, calibrated_300s_config_path, calibrated_315s_config_path,
                           calibrated_config_path, experimental_config_path, parse_config, read_config_data)
from vs_sim.encounter import SpawnEvent, SwarmArc
from vs_sim.sim import Enemy
from vs_sim.validation import DT, EXPANDED_CONTROLLED_HP, benchmark_controlled


@pytest.fixture(scope="module")
def expanded():
    return load_config(calibrated_315s_config_path())


def quiet_scenario(config, *, duration=4, wave=None, events=(), periodic=0):
    wave = replace(config.waves[0], start=0, end=duration, min_alive=0) if wave is None else wave
    encounter = replace(config.encounter, starting_spawns=0, periodic_per_type=periodic, events=events)
    return replace(config, duration=duration, waves=(wave,), weapon_damage=0,
                   player_max_hp=EXPANDED_CONTROLLED_HP, encounter=encounter)


def test_expansion_keeps_calibrated_physics_combat_and_enemy_attributes(expanded):
    first_minute = asdict(load_config(calibrated_config_path()))
    added_fields = {"duration", "encounter", "waves", "enemy_types", "spawn_min_radius", "spawn_max_radius",
                    "initial_enemy_count", "initial_spawn_radius"}
    for path in (calibrated_300s_config_path(), calibrated_315s_config_path()):
        cfg = asdict(load_config(path))
        assert {k: v for k, v in cfg.items() if k not in added_fields} == {
            k: v for k, v in first_minute.items() if k not in added_fields
        }
        assert all(cfg["enemy_types"][kind] == spec for kind, spec in first_minute["enemy_types"].items())

    expected = {
        "EliteEnemy01": (3, 15, 45, 10, 0.35574, 0.084, 0.092),
        "SwarmEnemy01": (6, 0.1, None, 1, 1.77870, 0.060, 0.120),
        "FastEnemy01": (13, 1, None, 5, 0.50820, 0.116, None),
        "EncirclementEnemy01": (16, 42, None, 1, 0.05082, 0.100, 0.128),
        "HeavyEnemy01": (18, 15, None, 10, 0.25410, 0.136, 0.148),
        "EliteEnemy02": (53, 50, None, 20, 0.20328, 0.192, None),
    }
    for kind, values in expected.items():
        spec = expanded.enemy_types[kind]
        assert (spec.experimental_id, spec.hp, spec.hp_max, spec.contact_damage,
                spec.speed, spec.radius, spec.radius_max) == values


def test_starting_quota_is_delayed_and_spawns_entire_bodies_offscreen(expanded):
    sim = Simulation(expanded, seed=41)
    assert sim.enemies == []
    assert expanded.encounter.starting_spawns == 10
    sim.step(dt=0.24)
    assert sim.enemies == []
    sim.step(dt=0.01)
    inner, outer = expanded.encounter.inner, expanded.encounter.outer
    assert len(sim.enemies) == sim.encounter.regular_spawned == 10
    for enemy in sim.enemies:
        x, y = abs(enemy.x - sim.player.x), abs(enemy.y - sim.player.y)
        assert x <= outer.width / 2 and y <= outer.height / 2
        assert x >= inner.width / 2 or y >= inner.height / 2
        assert x >= expanded.viewport.width / 2 + enemy.radius or y >= expanded.viewport.height / 2 + enemy.radius


@pytest.mark.parametrize(
    "wave_index, population, additions",
    [
        (0, 2, {"FlyingEnemy03": 14}),
        (0, 16, {"FlyingEnemy03": 1}),
        (1, 17, {"FlyingEnemy01": 8, "GroundEnemy01": 8}),
        (1, 31, {"FlyingEnemy01": 1, "GroundEnemy01": 1}),
        (2, 32, {"FlyingEnemy01": 7, "FlyingEnemy02": 7, "FlyingEnemy03": 7}),
    ],
)
def test_periodic_spawns_combine_per_type_quota_and_refill(expanded, wave_index, population, additions):
    wave = replace(expanded.waves[wave_index], start=0, end=4)
    sim = Simulation(quiet_scenario(expanded, wave=wave, periodic=1))
    for i in range(population):
        sim._add_enemy("FlyingEnemy03", (i % 8 - 4) * 0.3, 1 + (i // 8) * 0.3)
    sim.step(dt=wave.refill_interval)
    assert Counter(e.kind for e in sim.enemies if e.id > population) == additions


def test_transition_keeps_previous_enemies_and_changes_composition(expanded):
    first = replace(expanded.waves[0], start=0, end=2, min_alive=0)
    second = replace(expanded.waves[1], start=2, end=4, min_alive=0)
    sim = Simulation(replace(quiet_scenario(expanded, periodic=1), waves=(first, second)))
    sim.step(dt=1.9)
    previous, = sim.enemies
    assert previous.kind == "FlyingEnemy03"
    sim.step(dt=0.2)
    assert sim.wave_at() == second
    assert sim.enemies == [previous]
    sim.step(dt=0.9)
    assert Counter(e.kind for e in sim.enemies) == {"FlyingEnemy03": 1, "FlyingEnemy01": 1, "GroundEnemy01": 1}


def test_roundoff_at_a_wave_end_does_not_add_a_final_pulse(expanded):
    first = replace(expanded.waves[0], end=0.9, min_alive=0, refill_interval=0.3)
    second = replace(expanded.waves[1], start=0.9, end=4, min_alive=0)
    sim = Simulation(replace(quiet_scenario(expanded, periodic=1), waves=(first, second)))
    sim.step(dt=0.9)
    assert sim.wave_at() == second
    assert sim.encounter.regular_spawned == 2


def test_regular_cap_allows_independent_specials(expanded):
    wave = replace(expanded.waves[1], start=0, end=4, min_alive=3, max_alive=4)
    event = SpawnEvent(1, "EliteEnemy01", 3)
    sim = Simulation(quiet_scenario(expanded, wave=wave, events=(event,), periodic=1))
    sim.step(dt=1)
    assert sum(not e.special for e in sim.enemies) == 4
    assert sum(e.special for e in sim.enemies) == 3
    assert sim.encounter.peak_alive == 7
    sim.step(dt=1)
    assert sim.encounter.regular_spawned == 4
    assert sim.encounter.special_spawned == 3


def test_deadlines_around_boundaries_fire_exactly_once(expanded):
    events = (
        SpawnEvent(0, "EliteEnemy01", 1),
        SpawnEvent(1, "EliteEnemy01", 1),
        SpawnEvent(1, "EliteEnemy02", 1),
        SpawnEvent(1.25, "EliteEnemy01", 1),
        SpawnEvent(4, "EliteEnemy02", 1),
    )
    sim = Simulation(quiet_scenario(expanded, events=events), seed=5)
    assert sim.encounter.executed == list(events[:1])
    sim.step(dt=1.4)
    assert sim.encounter.executed == list(events[:-1])
    sim.step(dt=20)
    sim.step()
    assert sim.victory and sim.t == 4
    assert sim.encounter.special_spawned == 4
    assert sim.encounter.next_event is None
    assert sim.encounter.executed == list(events[:-1])


def test_spatial_removal_counts_separately_and_respects_grace(expanded):
    sim = Simulation(quiet_scenario(expanded))
    edge = expanded.encounter.removal.width / 2
    sim.enemies.extend([
        Enemy(1, "edge", edge, 0, 1, 0, 0, 0.08, 1, behavior="stationary"),
        Enemy(2, "out", edge + 0.001, 1, 1, 0, 0, 0.08, 1, behavior="stationary"),
        Enemy(3, "grace", edge + 0.2, 2, 1, 0, 0, 0.08, 1, behavior="stationary",
              special=True, removable_at=0.2),
    ])
    sim.step(dt=0.1)
    assert [e.id for e in sim.enemies] == [1, 3]
    assert sim.encounter.removed == 1
    sim.step(dt=0.1)
    assert [e.id for e in sim.enemies] == [1]
    assert sim.encounter.removed == 2
    assert sim.kills == 0 and sim.orbs == []


def test_swarm_uses_common_lateral_heading_and_nominal_speed(expanded):
    event = SpawnEvent(0.5, "SwarmEnemy01", 50, "swarm")
    sim = Simulation(quiet_scenario(expanded, events=(event,)), seed=19)
    sim.step(dt=0.5)
    assert len(sim.enemies) == 50
    before = [e.x for e in sim.enemies]
    center = sum(before) / len(before)
    direction = -1 if center > 0 else 1
    assert abs(center) == pytest.approx(5)
    assert max(before) - min(before) == pytest.approx(0.96)
    assert max(e.y for e in sim.enemies) - min(e.y for e in sim.enemies) == pytest.approx(2.34)
    sim.step((0, 1), dt=0.2)
    assert len(sim.enemies) == 50
    for enemy, x in zip(sim.enemies, before):
        assert enemy.desired_velocity == pytest.approx((direction * 1.77870, 0), abs=1e-12)
        assert enemy.x - x == pytest.approx(direction * 1.77870 * 0.2)


def test_swarm_calibration_is_shared_by_default_viewer_and_rl():
    attributes = load_config(attributes_config_path()).encounter
    research = load_config(experimental_config_path()).encounter
    assert attributes == research
    assert isinstance(attributes.swarm, SwarmArc)
    assert [(event.time, event.count) for event in attributes.events if event.formation == "swarm"] == [
        (125, 50), (130, 50), (135, 50), (245, 50),
    ]


@pytest.mark.parametrize("field, value", [
    ("arc_degrees", 0), ("arc_degrees", 361), ("centers_degrees", []),
    ("centers_degrees", [181]), ("lifetime_s", 0),
])
def test_swarm_arc_config_rejects_invalid_values(field, value):
    raw = read_config_data(attributes_config_path())
    raw["encounter"]["swarm"][field] = value
    with pytest.raises(ValueError, match=field):
        parse_config(raw)


def isolated_swarm(config, angle, times):
    arc = replace(load_config(attributes_config_path()).encounter.swarm, centers_degrees=(angle,))
    config = replace(config, separation=None, encounter=replace(config.encounter, swarm=arc))
    events = tuple(SpawnEvent(time, "SwarmEnemy01", 50, "swarm") for time in times)
    return quiet_scenario(config, duration=times[-1] + arc.lifetime_s + 1, events=events)


def test_swarm_arc_uses_individual_fixed_bearings_toward_player_at_spawn(expanded):
    sim = Simulation(isolated_swarm(expanded, -74.3, (0.5,)), seed=19)
    sim.advance_ticks((1, -1), 30)
    assert sim.t == 0.5 and len(sim.enemies) == 50
    px, py = sim.player.x, sim.player.y
    arc = sim.cfg.encounter.swarm
    angles = []
    original = [(enemy.x, enemy.y) for enemy in sim.enemies]
    for enemy in sim.enemies:
        x, y = enemy.x - px, enemy.y - py
        assert (x / (arc.width / 2)) ** 2 + (y / (arc.height / 2)) ** 2 == pytest.approx(1)
        angles.append(degrees(atan2(y / (arc.height / 2), x / (arc.width / 2))))
        assert enemy.heading_degrees == pytest.approx(degrees(atan2(-y, -x)))
    assert angles[-1] - angles[0] == pytest.approx(17.64)
    assert (angles[-1] + angles[0]) / 2 == pytest.approx(-74.3)

    sim.advance_ticks((-1, 0), 24)
    for enemy, (x, y) in zip(sim.enemies, original, strict=True):
        distance = hypot(x - px, y - py)
        reach = 24 * DT * 1.7787
        assert (enemy.x, enemy.y) == pytest.approx((x + reach * (px - x) / distance, y + reach * (py - y) / distance))


@pytest.mark.parametrize("action, angle, overlaps", [
    ((0, 0), 65.5, False), ((1, 0), 5.7, False), ((-1, 0), 5.7, True), ((0, -1), 65.5, True),
])
def test_swarm_visibility_depends_on_motion_and_waves_follow_schedule(expanded, action, angle, overlaps):
    starts = 0.5, 5.5, 10.5
    config = isolated_swarm(expanded, angle, starts)

    def replay(seed):
        sim = Simulation(config, seed=seed)
        widths = sim.cfg.viewport.width / 2, sim.cfg.viewport.height / 2
        windows = [[] for _ in starts]
        max_visible_groups = 0
        timed_counts = {}
        while not sim.done:
            sim.step(action, DT)
            visible = {(enemy.id - 1) // 50 for enemy in sim.enemies
                       if abs(enemy.x - sim.player.x) <= widths[0] and abs(enemy.y - sim.player.y) <= widths[1]}
            for group in visible:
                windows[group].append(sim.t)
            max_visible_groups = max(max_visible_groups, len(visible))
            if sim.t in (*starts, 15.5, 20.5):
                timed_counts[sim.t] = len(sim.enemies)
        return windows, max_visible_groups, timed_counts, sim.encounter.counts(), sim.rng.getstate()

    expected = replay(6)
    assert expected == replay(6)
    windows, max_visible_groups, counts, removal, _ = expected
    assert counts == {0.5: 50, 5.5: 100, 10.5: 100, 15.5: 50, 20.5: 0}
    assert (max_visible_groups == 2) is overlaps
    for window, start in zip(windows, starts, strict=True):
        assert start <= window[0] < window[-1] < start + 10
    assert removal["special_spawned"] == removal["removed"] == 150


def test_swarm_outside_regular_despawn_rectangle_expires_at_step_boundary(expanded):
    config = isolated_swarm(expanded, 5.7, (0.25,))
    config = replace(config, waves=(replace(config.waves[0], refill_interval=12),))
    sim = Simulation(config, seed=7)
    sim.step(dt=8)
    assert len(sim.enemies) == 50
    assert all(abs(enemy.x) > config.encounter.removal.width / 2 for enemy in sim.enemies)
    assert sim.encounter.boundary(sim.wave_at(), sim.t + 3) == 10.25
    sim.step(dt=3)
    assert sim.t == 11 and sim.enemies == []
    assert sim.encounter.removed == 50 and sim.kills == 0 and sim.orbs == []
    sim.reset(7)
    assert sim.encounter.boundary(sim.wave_at(), 11) == 0.25


def test_encirclement_has_closed_extent_and_moves_inward(expanded):
    event = SpawnEvent(0.5, "EncirclementEnemy01", 100, "encirclement")
    sim = Simulation(quiet_scenario(expanded, events=(event,)), seed=19)
    sim.step(dt=0.5)
    assert len(sim.enemies) == 100
    x_span = max(e.x for e in sim.enemies) - min(e.x for e in sim.enemies)
    y_span = max(e.y for e in sim.enemies) - min(e.y for e in sim.enemies)
    assert (x_span, y_span) == pytest.approx((10.5, 6.6), abs=0.01)
    initial = sum(hypot(e.x, e.y) for e in sim.enemies)
    sim.step((1, 0), dt=0.5)
    assert len(sim.enemies) == 100
    assert sum(hypot(e.x, e.y) for e in sim.enemies) < initial
    for enemy in sim.enemies:
        vx, vy = enemy.desired_velocity
        assert hypot(vx, vy) == pytest.approx(0.05082)
        assert vx * enemy.x + vy * enemy.y < 0


def test_elite_sampling_and_scenario_replay_are_deterministic(expanded):
    events = (SpawnEvent(0.5, "EliteEnemy01", 3), SpawnEvent(1.0, "SwarmEnemy01", 50, "swarm"))
    config = quiet_scenario(expanded, events=events, periodic=1)
    a, b = Simulation(config, seed=5), Simulation(config, seed=5)
    for action, dt in [((1, 0), 0.6), ((0, 1), 0.03), ((0, 0), 0.55), ((-1, -1), 1.2)]:
        assert a.step(action, dt) == b.step(action, dt)
        assert a.snapshot() == b.snapshot()
        assert a.enemies == b.enemies and a.combat_events == b.combat_events
    assert a.rng.getstate() == b.rng.getstate()
    hp = [e.hp for e in a.enemies if e.kind == "EliteEnemy01"]
    assert len(hp) > 1 and len(set(hp)) == len(hp)
    assert all(15 <= value <= 45 for value in hp)
    a.reset(5)
    assert a.encounter.next_event == events[0] and not a.encounter.executed


def test_separation_stays_active_for_300_enemies(expanded):
    sim = Simulation(quiet_scenario(expanded), seed=20)
    for _ in range(300):
        angle = sim.rng.random() * tau
        radius = sim.rng.uniform(0.7, 1.6)
        sim._add_enemy("FlyingEnemy03", radius * cos(angle), radius * sin(angle))
    sim.step()
    assert any(hypot(*e.applied_velocity) > e.speed for e in sim.enemies)
    sim.advance_ticks((0, 0), 119)
    assert len(sim.enemies) == 300
    largest_overlap = max(
        1 - hypot(a.x - b.x, a.y - b.y) / (a.radius + b.radius) for a, b in combinations(sim.enemies, 2)
    )
    assert largest_overlap < 0.35


@pytest.mark.parametrize("duration, special_count", [(300, 202), (315, 303)])
def test_complete_controlled_scenario_exercises_every_wave(duration, special_count):
    path = calibrated_300s_config_path() if duration == 300 else calibrated_315s_config_path()
    config = load_config(path)
    sim = Simulation(replace(config, player_max_hp=EXPANDED_CONTROLLED_HP), seed=1)
    seen = set()
    for _ in range(duration):
        sim.step(dt=1)
        seen.update(e.kind for e in sim.enemies if not e.special)
    assert sim.victory and sim.t == duration
    assert seen == {kind for wave in config.waves for kind in wave.mix}
    assert sim.encounter.executed == [e for e in config.encounter.events if e.time < duration]
    assert sim.encounter.special_spawned == special_count
    assert len(sim.enemies) == sim.encounter.regular_spawned + special_count - sim.kills - sim.encounter.removed


def test_controlled_report_tracks_peak_and_minute_samples(expanded):
    config = quiet_scenario(expanded, duration=0.25, events=(SpawnEvent(0.05, "EliteEnemy01", 2),))
    report = benchmark_controlled(config, seed=2, episodes=1)
    assert report["steps"] == 15 and report["initial_hp"] == EXPANDED_CONTROLLED_HP
    assert report["population_max"] == 2 and report["ms_per_step"] > 0
    detail, = report["episode_details"]
    assert [row["result"]["time"] for row in detail["samples_by_minute"]] == [0, 0.25]
    assert detail["samples_by_minute"][-1]["encounter"]["special_spawned"] == 2


def test_viewer_draws_encounter_diagnostics_without_changing_viewport(expanded, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    sim = Simulation(expanded)
    monkeypatch.setattr(viewer, "Simulation", lambda *args, **kwargs: sim)
    monkeypatch.setattr(sys, "argv", ["vs-view", "--config", str(calibrated_315s_config_path()),
                                     "--hitboxes", "--spawn-bounds", "--controlled"])
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 250))
    monkeypatch.setattr(pygame.event, "get", lambda: [
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r), pygame.event.Event(pygame.QUIT),
    ])
    labels = []
    original_font = pygame.font.SysFont

    def record_font(*args):
        font = original_font(*args)

        def render(text, *options):
            labels.append(text)
            return font.render(text, *options)

        return SimpleNamespace(render=render)

    monkeypatch.setattr(pygame.font, "SysFont", record_font)
    monkeypatch.setattr(pygame.display, "flip", lambda: (
        None if pygame.display.get_surface().get_size() == (810, 456) else pytest.fail("viewport alterado")
    ))
    try:
        viewer.main()
    finally:
        pygame.quit()
    assert {"Rem", "Ext", "Int", "Cam", "Minuto 1 | Onda 1 | Ativos 10", "FlyingEnemy03  10"} <= set(labels)
    assert "Teste de sobrevivencia" in labels
    assert sim.player.max_hp == EXPANDED_CONTROLLED_HP and sim.cfg.player_max_hp == 120
    assert any("60s EliteEnemy01" in label for label in labels)
    assert any("Gerados 10" in label for label in labels)
