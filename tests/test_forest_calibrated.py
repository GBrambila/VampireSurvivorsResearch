from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from math import hypot
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from vs_sim import Simulation, load_config, viewer
from vs_sim.config import calibrated_config_path
from vs_sim.landmark import MerchantMarker
from vs_sim.rl import Action, SimulationEnv
from vs_sim.sim import Enemy, Orb
from vs_sim.validation import DT, SEPARATION_POPULATIONS, benchmark_separation, replay_movement


@pytest.fixture(scope="module")
def config():
    return load_config(calibrated_config_path())


@pytest.fixture(scope="module")
def isolated_config(config):
    return replace(config, waves=(), initial_enemy_count=0, weapon_damage=0, weapon_cycle_when_empty=False)


def test_calibrated_population_and_distinct_player_bodies(config):
    sim = Simulation(replace(config, weapon_damage=0), seed=11)
    assert config.player_name == "Character01"
    assert (config.duration, sim.player.max_hp, config.player_armor) == (60, 120, 1)
    assert (sim.player.radius, sim.player.magnetic_radius, sim.player.visual_radius) == (0.09, 0.30, 0.13)
    assert sim.player.collect_radius == 0.28
    wave, = config.waves
    assert (wave.min_alive, wave.max_alive, wave.refill_interval) == (15, 300, 1)
    assert len(sim.enemies) == 10
    assert all(0.70 <= hypot(enemy.x, enemy.y) <= 1.60 for enemy in sim.enemies)
    sim.advance_ticks((0, 0), 59)
    assert len(sim.enemies) == 10
    sim.advance_ticks((0, 0), 1)
    assert len(sim.enemies) == 15
    assert {enemy.kind for enemy in sim.enemies} == {"FlyingEnemy03"}


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("viewport", "height", 0),
        ("separation", "iterations", 0),
        ("separation", "relaxation", 1.1),
        ("separation", "allowed_overlap", 1),
        ("merchant_marker", "offset_y", float("nan")),
    ],
)
def test_invalid_spatial_settings_are_rejected(config, section, key, value):
    invalid = replace(config, **{section: replace(getattr(config, section), **{key: value})})
    with pytest.raises(ValueError, match=section):
        Simulation(invalid)


@pytest.mark.parametrize(
    "action, velocity",
    [
        (Action.IDLE, (0, 0)),
        (Action.EAST, (0.9075, 0)),
        (Action.SOUTHEAST, (0.641699, 0.641699)),
        (Action.SOUTH, (0, 0.9075)),
        (Action.SOUTHWEST, (-0.641699, 0.641699)),
        (Action.WEST, (-0.9075, 0)),
        (Action.NORTHWEST, (-0.641699, -0.641699)),
        (Action.NORTH, (0, -0.9075)),
        (Action.NORTHEAST, (0.641699, -0.641699)),
    ],
)
def test_calibrated_movement_in_eight_directions_and_idle(isolated_config, action, velocity):
    env = SimulationEnv(isolated_config)
    x, y = env.step(action).player_xy
    assert (x / DT, y / DT) == pytest.approx(velocity, abs=1e-6)
    assert hypot(x, y) / DT == pytest.approx(0.9075 if action else 0)


def test_movement_reverses_and_stops_immediately(isolated_config):
    sim = Simulation(isolated_config)
    sim.step((1, 0))
    assert sim.player.x == pytest.approx(0.9075 * DT)
    sim.step((-1, 0))
    assert sim.player.x == pytest.approx(0)
    sim.step((0, -1), dt=0.2)
    sim.step((0, 0))
    assert (sim.player.x, sim.player.y) == pytest.approx((0, -0.9075 * 0.2))


def test_magnetic_circle_is_independent_of_legacy_orb_collection(isolated_config):
    sim = Simulation(isolated_config)
    near, between_radii = Orb(0.27, 0, 1), Orb(0.29, 0, 1)
    sim.orbs.extend((near, between_radii))
    sim.advance_ticks((0, 0), 60)
    assert sim.player.xp == 1
    assert sim.orbs == [between_radii]
    assert (between_radii.x, between_radii.y) == (0.29, 0)


def test_replays_experimental_movement_in_the_simulator(config):
    fixture = Path(__file__).parent / "fixtures" / "movement_reference_60s.csv"
    report = replay_movement(config, fixture)
    assert report["updates"] == 3533
    assert report["simulated_seconds"] == pytest.approx(59.983866381, abs=1e-9)
    assert report["max_error_world"] < 0.0002
    assert report["final_error_world"] < 0.0002
    assert 0 <= report["mean_error_world"] <= report["max_error_world"]


@pytest.mark.parametrize("window_size", [(810, 456), (1620, 912), (1000, 456), (800, 1000)])
def test_orthographic_world_screen_conversion(config, window_size):
    camera = config.viewport
    world_size = camera.width, camera.height
    assert tuple(round(side * camera.reference_pixels_per_unit) for side in world_size) == (810, 456)
    center = 12.3, -4.6
    view = viewer.OrthographicViewport(window_size, world_size, center)
    width, height = window_size
    assert view.world_to_screen(*center) == (width / 2, height / 2)
    assert view.world_to_screen(center[0] + 1, center[1] + 1) == pytest.approx(
        (width / 2 + view.scale, height / 2 + view.scale),
    )
    left, top, right, bottom = view.bounds
    assert left == pytest.approx(width - right)
    assert top == pytest.approx(height - bottom)
    assert min(left, top) == pytest.approx(0)
    assert view.screen_to_world(left, top) == pytest.approx((center[0] - 4.05, center[1] - 2.28))
    assert view.screen_to_world(right, bottom) == pytest.approx((center[0] + 4.05, center[1] + 2.28))


def test_merchant_marker_converts_relative_experimental_offset(config):
    marker = config.merchant_marker
    placed = MerchantMarker.from_experimental(
        marker.offset_x, marker.offset_y, marker.radius, origin=(2, 3),
    )
    assert (placed.x, placed.y, placed.radius) == pytest.approx((5.93, 3.37, 0.16))


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("FlyingEnemy01", (0, 0.1, 0.35574, 5, 0.060, 0.076)),
        ("FlyingEnemy02", (1, 0.5, 0.35574, 5, 0.076, 0.100)),
        ("FlyingEnemy03", (2, 0.5, 0.35574, 5, 0.096, 0.120)),
        ("GroundEnemy01", (7, 1, 0.25410, 10, 0.124, 0.136)),
        ("GroundEnemy02", (8, 1.5, 0.25410, 10, 0.112, 0.140)),
    ],
)
def test_radii_are_sampled_per_enemy_with_the_instance_rng(config, kind, expected):
    spec = config.enemy_types[kind]
    assert (spec.experimental_id, spec.hp, spec.speed, spec.contact_damage, spec.radius, spec.radius_max) == expected
    wave = replace(config.waves[0], mix={kind: 1})
    sampled = replace(config, waves=(wave,), weapon_damage=0)
    sim = Simulation(sampled, seed=41)
    radii = [enemy.radius for enemy in sim.enemies]
    assert all(spec.radius <= radius <= spec.radius_max for radius in radii)
    assert len(set(radii)) > 1
    assert {enemy.experimental_id for enemy in sim.enemies} == {spec.experimental_id}
    sim.advance_ticks((0, 0), 60)
    assert [enemy.radius for enemy in sim.enemies[:10]] == radii
    assert all(spec.radius <= enemy.radius <= spec.radius_max for enemy in sim.enemies[10:])
    sim.reset(41)
    assert [enemy.radius for enemy in sim.enemies] == radii
    sim.reset(42)
    assert [enemy.radius for enemy in sim.enemies] != radii


def relative_overlap(a, b):
    return max(0, 1 - hypot(a.x - b.x, a.y - b.y) / (a.radius + b.radius))


@pytest.mark.parametrize("pair_x", [(-0.04, 0.04), (0.04, 0.04)], ids=["across-grid-boundary", "coincident"])
def test_separation_is_soft_and_tracks_applied_movement(isolated_config, pair_x):
    sim = Simulation(isolated_config)
    first, second = (
        Enemy(1, "test", pair_x[0], 2, 1, 0, 0, 0.10, 0, behavior="stationary"),
        Enemy(2, "test", pair_x[1], 2, 1, 0, 0, 0.12, 0, behavior="stationary"),
    )
    sim.enemies.extend((first, second))
    sim.step()
    assert 0 < relative_overlap(first, second) < 0.02
    for enemy, old_x in zip(sim.enemies, pair_x):
        assert enemy.desired_velocity == (0, 0)
        assert enemy.applied_velocity == pytest.approx(((enemy.x - old_x) / DT, (enemy.y - 2) / DT))
        assert hypot(*enemy.applied_velocity) > 0
    assert (first.x + second.x, first.y + second.y) == pytest.approx((sum(pair_x), 4))


def test_player_path_stays_kinematic_and_enemy_contact_is_preserved(isolated_config):
    sim = Simulation(isolated_config)
    enemy = Enemy(1, "test", 0.21, 0, 1, 0.35574, 5, 0.12, 0)
    sim.enemies.append(enemy)
    sim.step((1, 0))
    assert sim.player.x == pytest.approx(0.9075 * DT)
    assert enemy.desired_velocity == pytest.approx((-0.35574, 0))
    assert enemy.applied_velocity[0] > 0
    assert relative_overlap(sim.player, enemy) < 0.02
    assert sim.player.hp == 116


def test_legacy_attack_uses_damage_in_internal_enemy_hp_units(config):
    sim = Simulation(replace(config, waves=(), initial_enemy_count=0))
    spec = config.enemy_types["GroundEnemy02"]
    enemy = Enemy(1, "GroundEnemy02", 0.8, 0, spec.hp, 0, 0, spec.radius, 0, behavior="stationary")
    sim.enemies.append(enemy)
    sim.step()
    assert enemy.hp == pytest.approx(0.5)
    assert sim.player.hp == 120


@pytest.mark.parametrize("population, limit", [(9, 0.02), (10, 0.05), (15, 0.05), (39, 0.05)])
def test_overlap_in_seeded_small_crowds(config, population, limit):
    wave = replace(config.waves[0], min_alive=0)
    sim = Simulation(replace(config, waves=(wave,), initial_enemy_count=population, weapon_damage=0), seed=1)
    for _ in range(6):
        sim.advance_ticks((0, 0), 60)
        assert len(sim.enemies) == population
        assert max(relative_overlap(a, b) for a, b in combinations(sim.enemies, 2)) < limit


def test_physics_and_rng_are_deterministic(config):
    work = replace(config, initial_enemy_count=39, weapon_damage=0)
    first, second = Simulation(work, seed=41), Simulation(work, seed=41)
    for action in ((0, 0), (0, 0), (0, 0), (1, 1), (-1, 0), (0, -1)):
        assert first.advance_ticks(action, 60) == second.advance_ticks(action, 60)
        assert first.snapshot() == second.snapshot()
        assert first.enemies == second.enemies
    assert first.rng.getstate() == second.rng.getstate()


@pytest.mark.parametrize("population", SEPARATION_POPULATIONS)
def test_headless_separation_performance_workload(config, population):
    report = benchmark_separation(config, 1, population=population, steps=240)
    assert report["population"] == population
    assert report["steps"] == 240
    assert report["simulated_seconds"] == pytest.approx(4)
    assert report["ms_per_step"] > 0
    assert report["realtime_factor"] * report["wall_seconds"] == pytest.approx(4)


@pytest.fixture
def pygame_dummy(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    yield pygame
    pygame.quit()


@pytest.mark.parametrize("frame_ms", [(100,), (8, 9, 16, 17, 17, 17, 16)], ids=["slow", "fast"])
def test_calibrated_viewer_uses_fixed_ticks_at_different_frame_rates(
    pygame_dummy, monkeypatch, isolated_config, frame_ms,
):
    pygame = pygame_dummy
    monkeypatch.setattr(sys, "argv", ["vs-view", "--config", str(calibrated_config_path()), "--no-merchant"])
    frames = iter((*frame_ms, 0))
    events = iter([[]] * len(frame_ms) + [[pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: next(frames)))
    keys = defaultdict(bool, {pygame.K_d: True})
    monkeypatch.setattr(pygame.key, "get_pressed", lambda: keys)
    sim = Simulation(isolated_config)
    monkeypatch.setattr(viewer, "Simulation", lambda *args, **kwargs: sim)

    viewer.main()

    assert sim.t == pytest.approx(0.1)
    assert sim.player.x == pytest.approx(0.09075)


def test_calibrated_viewer_draws_debug_radii_and_letterboxing(pygame_dummy, monkeypatch):
    pygame = pygame_dummy
    monkeypatch.setattr(
        sys, "argv", ["vs-view", "--config", str(calibrated_config_path()), "--hitboxes", "--magnet"],
    )
    monkeypatch.setattr(pygame.event, "get", lambda: [pygame.event.Event(pygame.QUIT)])
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 0))
    set_mode = pygame.display.set_mode

    def wider_window(size, flags):
        assert size == (810, 456)
        assert flags & pygame.RESIZABLE
        return set_mode((1000, 456), flags)

    monkeypatch.setattr(pygame.display, "set_mode", wider_window)
    circles = []
    draw_circle = pygame.draw.circle

    def record_circle(surface, color, center, radius, width=0):
        assert surface.get_clip() == pygame.Rect(95, 0, 810, 456)
        assert surface.get_at((0, 228)) == (8, 12, 10, 255)
        circles.append((center, radius, width))
        return draw_circle(surface, color, center, radius, width)

    monkeypatch.setattr(pygame.draw, "circle", record_circle)
    viewer.main()

    assert ((500, 228), 9, 1) in circles
    assert ((500, 228), 30, 1) in circles
    assert ((893, 265), 16, 1) in circles
    assert len(circles) == 13
