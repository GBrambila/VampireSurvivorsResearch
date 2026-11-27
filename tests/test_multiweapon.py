from collections import defaultdict
from dataclasses import asdict, replace
import json
from math import cos, sin
import sys
from types import SimpleNamespace

import pytest

from vs_sim import Simulation, load_config, viewer
from vs_sim.circular_weapons import AttackCircle, reflect_axis
from vs_sim.config import multiweapon_config_path, progression_config_path
from vs_sim.dev import DevelopmentSession
from vs_sim.sim import Enemy
from vs_sim.validation import DT
from vs_sim.weapon_telemetry import analyze


@pytest.fixture(scope="module")
def profile():
    return load_config(multiweapon_config_path())


def sandbox(profile):
    return Simulation(replace(profile, waves=(), encounter=None, separation=None), seed=4)


def equip(sim, name, level=1, *, isolate=False):
    sim.progression.set_equipment_for_test(sim, name, level, isolate=isolate)
    return sim.progression.inventory[name].runtime if level else None


def enemy(id, x, y, hp=10):
    return Enemy(id, "test", x, y, hp, 0, 0, 0.05, 1, behavior="stationary")


def test_new_profile_preserves_foundation_and_level_one_slash(profile):
    prior = load_config(progression_config_path())
    assert replace(profile, progression=None) == replace(prior, progression=None)
    original = sandbox(prior)
    new = sandbox(profile)
    for sim in (original, new):
        sim.enemies.append(enemy(1, -0.8, -0.16))
        sim.step((-1, 0))
    assert new.result().kills == original.result().kills
    old_attack, = original.slash.attacks
    new_attack, = new.slash.attacks
    assert {k: v for k, v in asdict(new_attack).items() if k != "emission"} == asdict(old_attack)
    assert new.enemies[0].hp == original.enemies[0].hp
    assert new.slash.next_fire_at == original.slash.next_fire_at


def test_four_weapons_run_with_independent_cadences(profile):
    sim = sandbox(profile)
    for name in ("DamageAura", "OrbitalProjectile", "BouncingProjectile"):
        equip(sim, name)
    sim.advance_ticks((0, 0), 365)
    times = defaultdict(list)
    for event in sim.combat_events:
        if event.kind == "attack_created":
            times[event.equipment_id].append(event.time)
    for id, interval in (("HorizontalSlash", 1.35), ("DamageAura", 1.3),
                         ("OrbitalProjectile", 6), ("BouncingProjectile", 3)):
        assert times[id][0] == DT
        assert [b - a for a, b in zip(times[id], times[id][1:])] == pytest.approx(
            [interval] * (len(times[id]) - 1),
        )
        assert len(times[id]) >= 2


def test_circular_geometry_includes_tangency_and_excludes_a_corner():
    body = AttackCircle(1, 2, 0.30)
    assert body.intersects_circle(1.4, 2, 0.10)
    assert not body.intersects_circle(1.401, 2, 0.10)
    assert not body.intersects_circle(1.30, 2.30, 0.10)


def test_orbit_follows_player_and_tracks_visual_and_physical_centers(profile):
    sim = sandbox(profile)
    weapon = equip(sim, "OrbitalProjectile", 2, isolate=True)
    sim.step()
    assert len(weapon.attacks) == 2
    assert weapon.attacks[0].body.radius == 0
    assert weapon.attacks[0].position[0] - sim.player.x == 0.5
    assert weapon.attacks[1].position[0] - sim.player.x == -0.5
    sim.advance_ticks((1, 0), 30)
    attack = weapon.attacks[0]
    angle = 0.5 * weapon.config.speed
    assert attack.position == pytest.approx((sim.player.x + 0.5 * cos(angle), sim.player.y + 0.5 * sin(angle)))
    assert attack.body.radius == pytest.approx(0.104)
    assert attack.body.x - attack.position[0] == pytest.approx(0.026)
    assert attack.expires_at - attack.created_at == pytest.approx(3.5)
    sim.advance_ticks((0, 0), 180)
    assert not weapon.attacks


def test_damage_aura_tracks_individual_hit_intervals(profile):
    sim = sandbox(profile)
    aura = equip(sim, "DamageAura", isolate=True)
    aura.config = replace(aura.config, hit_interval=0.2)
    first, second = enemy(1, 0.24, 0), enemy(2, 0.6, 0)
    sim.enemies.extend((first, second))
    sim.step()
    assert first.hp == 9.5 and second.hp == 10
    sim.advance_ticks((0, 0), 3)
    second.x = -0.25
    sim.advance_ticks((0, 0), 20)
    hits = defaultdict(list)
    for event in sim.combat_events:
        if event.kind == "damage":
            hits[event.enemy_id].append(event.time)
    assert hits[1][0] == DT and hits[2][0] == pytest.approx(5 * DT)
    for times in hits.values():
        assert times[1] - times[0] == pytest.approx(0.2)


@pytest.mark.parametrize("age,expected", [(0, (0, 2)), (0.5, (1, -2)), (1, (0, -2)),
                                          (1.5, (-1, 2)), (4.5, (1, -2))])
def test_ricochet_supports_multiple_reflections(age, expected):
    assert reflect_axis(0, 1, 2, age) == pytest.approx(expected)


def test_bounce_moves_independently_and_second_shot_is_delayed(profile):
    sim = sandbox(profile)
    bounce = equip(sim, "BouncingProjectile", 2, isolate=True)
    sim.step()
    attack, = bounce.attacks
    first_origin = attack.origin
    sim.advance_ticks((1, 0), 11)
    assert len(bounce.attacks) == 1
    sim.step((1, 0))
    assert len(bounce.attacks) == 2
    assert bounce.attacks[1].created_at - attack.created_at == pytest.approx(0.2)
    assert attack.origin == first_origin
    assert attack.position != first_origin and attack.position != (sim.player.x, sim.player.y)
    assert attack.expires_at - attack.created_at == pytest.approx(2.35)


def test_bounce_runtime_reflects_velocity_in_world_bounds(profile):
    sim = sandbox(profile)
    weapon = equip(sim, "BouncingProjectile", isolate=True)
    weapon.config = replace(weapon.config, bounce_width=0.4, bounce_height=0.4)
    sim.step()
    attack, = weapon.attacks
    vx, vy = attack.velocity
    component = 0 if abs(vx) >= abs(vy) else 1
    initial = attack.velocity[component]
    sim.step(dt=0.11)
    assert attack.velocity[component] == pytest.approx(-initial)
    assert max(map(abs, attack.position)) <= 0.12 + 1e-10


def test_slash_level_six_schedules_opposite_and_elevated_attacks(profile):
    sim = sandbox(profile)
    slash = equip(sim, "HorizontalSlash", 6, isolate=True)
    sim.step()
    primary, = slash.attacks
    assert primary.damage == 3 and primary.body.width == pytest.approx(1.764)
    sim.advance_ticks((0, 0), 6)
    _, opposite = slash.attacks
    assert opposite.side == -primary.side and opposite.body.y == pytest.approx(-0.32)
    sim.advance_ticks((0, 0), 6)
    newest = slash.attacks[-1]
    assert newest.side == primary.side and newest.body.y == pytest.approx(-0.48)
    assert newest.created_at - primary.created_at == pytest.approx(0.2)


def test_simultaneous_hits_apply_passives_and_attribute_effective_damage_once(profile):
    sim = sandbox(profile)
    aura = equip(sim, "DamageAura")
    equip(sim, "DamageCharm", 3)
    equip(sim, "CooldownCharm", 3)
    sim.enemies.append(enemy(1, 0.1, -0.15, hp=1.50))
    sim.step()
    totals = sim.progression.report(sim.player.level)["weapons"]
    assert totals["HorizontalSlash"]["damage"] == pytest.approx(1.24)
    assert totals["DamageAura"]["damage"] == pytest.approx(0.26)
    assert totals["HorizontalSlash"]["kills"] == 0 and totals["DamageAura"]["kills"] == sim.kills == 1
    assert aura.next_fire_at - DT == pytest.approx(1.30 * 0.85)
    assert sim.slash.next_fire_at - DT == pytest.approx(1.35 * 0.85)


def test_timers_and_delayed_shots_pause_and_seeded_state_is_repeatable(profile):
    def run():
        sim = sandbox(profile)
        equip(sim, "BouncingProjectile", 2)
        equip(sim, "HorizontalSlash", 6)
        sim.step()
        sim.grant_xp(5)
        frozen = sim.snapshot()
        assert sim.pending_upgrades
        sim.step((1, -1), dt=12)
        assert sim.snapshot() == frozen
        with pytest.raises(ValueError, match="Resolva"):
            equip(sim, "DamageAura")
        sim.choose_upgrade(sim.pending_upgrades[0].equipment_id)
        sim.advance_ticks((1, 1), 90)
        return sim.snapshot(), sim.combat_events
    assert run() == run()


def test_dev_controls_keep_ids_and_attribution_after_removal(profile):
    sim = sandbox(profile)
    dev = DevelopmentSession(sim, "multiweapon")
    dev.toggle_equipment_panel()
    dev.edit_equipment("maximum")
    assert sim.progression.inventory["HorizontalSlash"].level == 6
    sim.step()
    dev.edit_equipment("remove")
    assert not sim.progression.inventory
    dev.edit_equipment("grant")
    dev.edit_equipment("hitbox")
    sim.step()
    assert sim.slash.attacks[0].id == 2
    assert dev.weapon_hitboxes == {"HorizontalSlash"}
    assert len(dev.report()["samples"][-1]["equipment_edits"]) == 3


def test_configurable_offer_weights_exclude_zero_weight_and_unimplemented(profile):
    items = tuple(replace(item, offer_weight=0) if item.id == "DamageAura" else item
                  for item in profile.progression.equipment)
    modified = replace(profile, progression=replace(profile.progression, equipment=items, offer_count=20))
    first, second = sandbox(modified), sandbox(modified)
    for sim in (first, second):
        sim.grant_xp(5)
    assert first.pending_upgrades == second.pending_upgrades
    ids = {option.equipment_id for option in first.pending_upgrades}
    assert "DamageAura" not in ids and "PersistentDamageZone" not in ids
    assert {"OrbitalProjectile", "BouncingProjectile"} <= ids


def test_telemetry_joins_game_clock_and_keeps_body_and_projectile_offsets(tmp_path):
    header = {"type": "session", "session_id": "fixture", "schema_version": 1, "ticks_per_second": 1000}
    point = lambda x, y: {"x": x, "y": y}
    weapon = {"type": 14, "level": 1}
    def event(kind, frame, ticks, data):
        return {"type": kind, "run": 1, "unity_frame": frame, "monotonic_ticks": ticks, "data": data}

    files = {
        "input-replay.jsonl": [
            {"type": "frame", "run": 1, "unity_frame": frame, "game_time_s": time,
             "player": {"position": point(0, 0)}}
            for frame, time in [(10, 1), (20, 2), (30, 3)]
        ],
        "entities.jsonl": [{"type": "snapshot", "data": {"environment": {"camera": {"width_world": 8.1}}}}],
        "events.jsonl": [
            event("weapon_fire", 10, 1000, {"weapon": weapon, "facing": point(1, 0)}),
            event("projectile_spawn", 10, 999, {"id": 8, "weapon": weapon, "projectile": {
                "position": point(0.50, 0), "body": {"center": point(0.526, 0), "radius": 0.104, "circle": True},
            }}),
            event("projectile_despawn", 20, 2000, {"id": 8, "lifetime_ticks": 1001}),
            event("weapon_fire", 30, 21000, {"weapon": weapon, "facing": point(1, 0)}),
        ],
    }
    for file, rows in files.items():
        (tmp_path / file).write_text("\n".join(map(json.dumps, [header, *rows])), encoding="utf-8")
    result = analyze(tmp_path)
    measured, = result["weapons"]
    assert measured["fire_interval_game_s"]["median"] == 2
    assert measured["lifetime_game_s"]["median"] == 1
    assert measured["spawn_offsets"]["projectile_x"]["median"] == 0.5
    assert measured["spawn_offsets"]["body_center_x"]["median"] == 0.526
    assert measured["projectiles_per_fire"] == [(0, 1), (1, 1)]


@pytest.mark.parametrize("explicit_old", [False, True])
def test_main_viewer_defaults_to_attributes_and_can_switch_legacy_without_ide_changes(explicit_old, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    args = ["vs-view"] + (["--dev", "--config", str(progression_config_path())] if explicit_old else [])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 0))
    simulations = []

    def simulation(*args, **kwargs):
        sim = Simulation(*args, **kwargs)
        simulations.append(sim)
        return sim

    keys = [pygame.K_F12, pygame.K_p, pygame.K_END] if explicit_old else []
    monkeypatch.setattr(viewer, "Simulation", simulation)
    monkeypatch.setattr(pygame.event, "get", lambda: [
        *[pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys], pygame.event.Event(pygame.QUIT),
    ])
    try:
        viewer.main()
    finally:
        pygame.quit()
    assert simulations[-1].cfg.progression.track_weapons
    assert (simulations[-1].player_stats is None) == explicit_old
    assert simulations[-1].progression.inventory["HorizontalSlash"].level == (6 if explicit_old else 1)
