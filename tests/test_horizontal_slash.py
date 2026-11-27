from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from vs_sim import Simulation, load_config, viewer
from vs_sim.attacks import AttackRectangle, CombatEvent, SlashKeyframe
from vs_sim.config import calibrated_config_path
from vs_sim.sim import Enemy
from vs_sim.validation import DT, collect_telemetry


@pytest.fixture(scope="module")
def isolated():
    config = load_config(calibrated_config_path())
    return replace(config, waves=(), initial_enemy_count=0)


def target(id, x, y, *, hp=2.0, radius=0.06, power=0):
    return Enemy(id, "target", x, y, hp, 0, power, radius, 1, behavior="stationary")


def events(sim, kind):
    return [event for event in sim.combat_events if event.kind == kind]


def test_automatic_cadence_and_entity_lifetime(isolated):
    sim = Simulation(isolated)
    sim.step()
    attack, = sim.slash.attacks
    assert attack.level == 1
    assert attack.damage == 1.0
    assert attack.created_at == DT
    assert attack.expires_at - attack.created_at == pytest.approx(0.216)
    sim.advance_ticks((0, 0), 12)
    assert sim.slash.attacks == [attack]
    sim.step()
    assert sim.slash.attacks == []
    sim.advance_ticks((0, 0), 240)
    created = events(sim, "attack_created")
    removed = events(sim, "attack_removed")
    assert [event.attack_id for event in created] == [1, 2, 3, 4]
    assert [event.time for event in created] == pytest.approx([DT + i * 1.35 for i in range(4)])
    assert [event.attack_id for event in removed] == [1, 2, 3]
    assert [event.time - birth.time for birth, event in zip(created, removed)] == pytest.approx([0.216] * 3)
    assert {event.reason for event in removed} == {"expired"}


def test_long_step_processes_complete_attack_lifetimes(isolated):
    sim = Simulation(replace(isolated, weapon_damage=0.125))
    sim.enemies.append(target(1, 0.8, -0.16))
    sim.step(dt=0.05)
    sim.step(dt=3.1)
    assert sim.slash.attacks == []
    assert [event.time for event in events(sim, "attack_created")] == pytest.approx([0.05, 1.4, 2.75])
    assert [event.time for event in events(sim, "attack_removed")] == pytest.approx([0.266, 1.616, 2.966])
    assert [event.attack_id for event in events(sim, "damage")] == [1, 2, 3]


def test_finish_removes_live_attacks_and_reset_restarts_identifiers(isolated):
    sim = Simulation(replace(isolated, duration=0.1))
    sim.advance_ticks((0, 0), 30)
    assert sim.slash.attacks == []
    assert events(sim, "attack_removed") == [CombatEvent("attack_removed", 0.1, 1, reason="episode_end")]
    sim.reset(1)
    assert sim.combat_events == []
    sim.step()
    assert sim.slash.attacks[0].id == 1


def test_spawn_geometry_mirrors_last_horizontal_input(isolated):
    sim = Simulation(isolated)
    sim.step((-1, 0))
    first, = sim.slash.attacks
    assert first.side == -1
    assert first.origin == (sim.player.x, sim.player.y)
    assert (first.body.x, first.body.y) == pytest.approx((sim.player.x - 0.64, sim.player.y - 0.16))
    assert (first.body.width, first.body.height) == (1.47, 0.22)
    sim.advance_ticks((0, -1), 40)
    sim.advance_ticks((0, 0), 41)
    second, = sim.slash.attacks
    assert second.side == -1
    sim.step((1, 0))
    assert second.side == -1
    sim.advance_ticks((0, 0), 80)
    third, = sim.slash.attacks
    assert third.side == 1
    assert (third.body.x, third.body.y) == pytest.approx((sim.player.x + 0.64, sim.player.y - 0.16))


@pytest.mark.parametrize("follows", [False, True])
def test_geometry_interpolates_in_world_space_and_following_is_optional(isolated, follows):
    spec = isolated.horizontal_slash
    geometry = (*spec.geometry, SlashKeyframe(1.0, 0.73, 0.42, 0.8, -0.24))
    sim = Simulation(replace(isolated, horizontal_slash=replace(spec, geometry=geometry, follow_player=follows)))
    sim.step()
    sim.step((1, 0), spec.lifetime / 2)
    attack, = sim.slash.attacks
    origin_x = sim.player.x if follows else 0.0
    assert (attack.body.x, attack.body.y) == pytest.approx((origin_x + 0.72, -0.20))
    assert (attack.body.width, attack.body.height) == pytest.approx((1.10, 0.32))


@pytest.mark.parametrize(
    "x, y, radius, hits",
    [
        (0, 0, 0, True),
        (1.1, 0, 0.1, True),
        (1.11, 0, 0.1, False),
        (1.06, 1.08, 0.1, True),
        (1.08, 1.08, 0.1, False),
    ],
)
def test_circle_rectangle_intersection_including_corner_and_tangency(x, y, radius, hits):
    assert AttackRectangle(0, 0, 2, 2).intersects_circle(x, y, radius) is hits


def test_multi_target_attack_collides_with_circles_and_records_deaths(isolated):
    sim = Simulation(isolated)
    sim.enemies.extend([
        target(1, 0.8, -0.16, hp=0.5),
        target(2, 1.41, -0.16, hp=0.1),
        target(3, 0.8, 0.16, hp=0.5),
        target(4, -0.8, -0.16, hp=0.5),
    ])
    sim.step()
    assert [e.id for e in sim.enemies] == [3, 4]
    assert len(sim.orbs) == sim.kills == 2
    assert sim.combat_events == [
        CombatEvent("attack_created", DT, 1),
        CombatEvent("intersection", DT, 1, 1),
        CombatEvent("damage", DT, 1, 1, 1.0, 0.5, 0.0),
        CombatEvent("enemy_died", DT, 1, 1),
        CombatEvent("intersection", DT, 1, 2),
        CombatEvent("damage", DT, 1, 2, 1.0, 0.1, 0.0),
        CombatEvent("enemy_died", DT, 1, 2),
    ]


def test_persistent_attack_hits_enemy_entering_after_spawn(isolated):
    sim = Simulation(isolated)
    sim.enemies.append(Enemy(1, "linear", 1.46, -0.16, 2, 0.35574, 0, 0.06, 1, behavior="linear",
                             heading_degrees=180))
    sim.step()
    assert events(sim, "intersection") == []
    sim.advance_ticks((0, 0), 6)
    damage, = events(sim, "damage")
    assert damage.time > sim.slash.attacks[0].created_at
    assert damage.attack_id == 1


def test_once_per_attack_preserves_fractional_damage_and_clears_between_attacks(isolated):
    sim = Simulation(replace(isolated, weapon_damage=0.125))
    enemy = target(1, 0.8, -0.16, hp=0.5)
    sim.enemies.append(enemy)
    sim.advance_ticks((0, 0), 84)
    assert enemy.hp == 0.25
    assert [event.attack_id for event in events(sim, "damage")] == [1, 2]
    assert len(events(sim, "intersection")) > 2


def test_repeat_hit_interval_is_sampled_individually(isolated):
    spec = replace(isolated.horizontal_slash, hit_policy="interval", repeat_interval=0.05)
    sim = Simulation(replace(isolated, weapon_damage=0.125, horizontal_slash=spec))
    sim.enemies.extend([target(1, 0.5, -0.16, hp=1), target(2, 0.9, -0.16, hp=1)])
    sim.advance_ticks((0, 0), 14)
    for enemy in sim.enemies:
        assert enemy.hp == 0.375
        times = [e.time for e in events(sim, "damage") if e.enemy_id == enemy.id]
        assert times == pytest.approx([DT + i * 0.05 for i in range(5)])


@pytest.mark.parametrize("power, hp_after", [(5, 116), (10, 111)])
def test_contact_mitigation_and_interval_from_same_enemy(isolated, power, hp_after):
    sim = Simulation(replace(isolated, weapon_damage=0))
    sim.enemies.append(target(1, -0.15, 0, power=power))
    sim.step()
    assert sim.player.hp == hp_after
    sim.advance_ticks((0, 0), 7)
    assert sim.player.hp == hp_after
    sim.step()
    first, second = events(sim, "contact_damage")
    assert (first.requested_damage, first.hp_before, first.hp_after) == (power, 120, hp_after)
    assert second.time - first.time == pytest.approx(8 * DT)
    assert second.hp_after == hp_after - (power - 1)


@pytest.mark.parametrize("individual, global_interval, ids", [(8 * DT, 0, [1, 2, 1, 2]), (0, 8 * DT, [1, 1])])
def test_contact_timer_hypotheses_are_independent(isolated, individual, global_interval, ids):
    config = replace(isolated, weapon_damage=0, contact_cooldown=individual, player_invulnerability=global_interval)
    sim = Simulation(config)
    sim.enemies.extend([target(1, -0.15, 0, power=5), target(2, 0.15, 0, power=5)])
    sim.advance_ticks((0, 0), 9)
    assert [event.enemy_id for event in events(sim, "contact_damage")] == ids
    assert sim.player.hp == 120 - 4 * len(ids)


def test_global_timer_excludes_swept_contact_before_it_is_ready(isolated):
    sim = Simulation(replace(isolated, weapon_damage=0, contact_cooldown=0, player_invulnerability=1))
    sim.enemies.extend([target(1, -0.15, 0, power=5), target(2, 0.4, 0, power=5)])
    sim.step()
    sim.step((1, 0), dt=1)
    assert [event.enemy_id for event in events(sim, "contact_damage")] == [1]


def test_playable_combat_and_telemetry_are_deterministic():
    config = load_config(calibrated_config_path())
    first = collect_telemetry(config, seed=1)
    second = collect_telemetry(config, seed=1)
    assert first == second
    assert first["final_snapshot"]["result"]["time"] == 60
    kinds = {event["kind"] for event in first["combat_events"]}
    assert {"attack_created", "attack_removed", "damage", "enemy_died", "contact_damage"} <= kinds


@pytest.mark.parametrize("frame_schedule", [(17,) * 15, (85,) * 3], ids=["fast", "slow"])
def test_viewer_combat_is_fixed_step_and_renders_only_live_hitboxes(isolated, monkeypatch, frame_schedule):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    args = ["vs-view", "--config", str(calibrated_config_path()), "--no-merchant", "--hitboxes"]
    monkeypatch.setattr(sys, "argv", args)
    frames = iter((*frame_schedule, 0))
    event_queue = iter([[]] * len(frame_schedule) + [[pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(event_queue))
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: next(frames)))
    actual, expected = Simulation(isolated), Simulation(isolated)
    for sim in (actual, expected):
        sim.enemies.append(target(1, 0.8, -0.16))
    expected.advance_ticks((0, 0), 15)
    monkeypatch.setattr(viewer, "Simulation", lambda *args, **kwargs: actual)
    frames_with_hitbox = []
    draw_rect = pygame.draw.rect

    def record_rectangle(surface, color, rectangle, width):
        frames_with_hitbox.append((actual.t, tuple(rectangle)))
        return draw_rect(surface, color, rectangle, width)

    monkeypatch.setattr(pygame.draw, "rect", record_rectangle)
    try:
        viewer.main()
    finally:
        pygame.quit()
    assert actual.snapshot() == expected.snapshot()
    assert actual.combat_events == expected.combat_events
    assert frames_with_hitbox
    assert all(time < DT + 0.216 for time, _ in frames_with_hitbox)
    assert all(rectangle == pytest.approx((395.5, 201, 147, 22), abs=1) for _, rectangle in frames_with_hitbox)
