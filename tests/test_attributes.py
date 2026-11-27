from dataclasses import replace
import json
from math import cos, hypot, sin, tau
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from vs_sim import Simulation, load_config, viewer
from vs_sim.config import attributes_config_path, multiweapon_config_path
from vs_sim.dev import DevelopmentSession
from vs_sim.gems import GemDrop
from vs_sim.player_stats import PlayerStats, PlayerStatsSpec, StatBounds, StatModifier, resolve_player_stats
from vs_sim.progression import UpgradeOption, xp_threshold
from vs_sim.sim import Enemy
from vs_sim.validation import DT


LEVELS = {
    # dano interno, quantidade, área, velocidade normalizada, duração própria, recarga própria
    "HorizontalSlash": list(zip(
        [1, 1, 1.5, 2, 2.5, 3, 3.5, 4], [1, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 1.1, 1.1, 1.2, 1.2, 1.2],
        [1] * 8, [.216, .2, .2, .2, .2, .183, .183, .183], [1.35] * 8,
    )),
    "OrbitalProjectile": list(zip(
        [1, 1, 1, 2, 2, 2, 3, 3], [1, 2, 2, 2, 3, 3, 3, 4], [1, 1, 1.25, 1.25, 1.25, 1.5, 1.5, 1.5],
        [1, 1, 1.3, 1.3, 1.3, 1.6, 1.6, 1.6], [3, 3, 3, 3.5, 3.5, 3.5, 4, 4], [3] * 8,
    )),
    "DamageAura": list(zip(
        [.5, .7, .8, .9, 1.1, 1.2, 1.3, 1.5], [1] * 8, [1, 1.4, 1.4, 1.6, 1.6, 1.8, 1.8, 2],
        [1] * 8, [0] * 8, [1.3, 1.3, 1.2, 1.2, 1.1, 1.1, 1, 1],
    )),
    "BouncingProjectile": list(zip(
        [1, 1.5, 2, 2, 2.5, 3, 3, 3], [1, 1, 1, 2, 2, 2, 3, 3], [1] * 8,
        [1, 1.2, 1.2, 1.2, 1.4, 1.4, 1.4, 1.4], [2.25, 2.25, 2.5, 2.5, 2.5, 2.75, 2.75, 3.25], [3] * 8,
    )),
}

MAGNET = (1, 1.5, 1.995, 2.49375, 2.9925, 3.980025)
PASSIVES = {
    "DamageCharm": ("Might", [1 + .10 * n for n in range(1, 6)]),
    "AreaCharm": ("Area", [1 + .10 * n for n in range(1, 6)]),
    "AmountCharm": ("Amount", [1, 2]),
    "ProjectileSpeedCharm": ("ProjectileSpeed", [1 + .10 * n for n in range(1, 6)]),
    "DurationCharm": ("Duration", [1 + .10 * n for n in range(1, 6)]),
    "CooldownCharm": ("Cooldown", [1 - .08 * n for n in range(1, 6)]),
    "MovementCharm": ("MoveSpeed", [.9075 * (1 + .10 * n) for n in range(1, 6)]),
    "GrowthCharm": ("Growth", [1 + .08 * n for n in range(1, 6)]),
    "MagnetCharm": ("Magnet", [.30 * factor for factor in MAGNET[1:]]),
    "ArmorCharm": ("Armor", [2, 3, 4, 5, 6]),
    "HealthCharm": ("MaxHealth", [120 * 1.2 ** n for n in range(1, 6)]),
    "RecoveryCharm": ("Recovery", [.20 * n for n in range(1, 6)]),
}


@pytest.fixture(scope="module")
def profile():
    return load_config(attributes_config_path())


def sandbox(profile):
    return Simulation(replace(profile, waves=(), encounter=None, separation=None), seed=4)


def equip(sim, name, level=1, *, isolate=False):
    sim.progression.set_equipment_for_test(sim, name, level, isolate=isolate)
    return sim.progression.inventory[name].runtime if level else None


def enemy(id, x, y=0, *, hp=100, radius=.04, contact=0):
    return Enemy(id, "test", x, y, hp, 0, contact, radius, 1, behavior="stationary")


def set_stats(sim, **values):
    sim.progression.set_temporary_modifiers(sim, "test", tuple(StatModifier(k, "set", v) for k, v in values.items()))


@pytest.mark.parametrize("name,level,values", [(k, i, v) for k, rows in LEVELS.items()
                                               for i, v in enumerate(rows, 1)])
def test_weapon_levels_exercise_runtime(profile, name, level, values):
    damage, amount, area, speed, duration, cooldown = values
    sim = sandbox(profile)
    weapon = equip(sim, name, level, isolate=True)
    sim.step()
    stats = weapon.stats
    assert (stats.damage, stats.amount, stats.area, stats.cooldown) == pytest.approx((damage, amount, area, cooldown))
    attack = weapon.attacks[0]
    assert attack.damage == damage
    if name == "HorizontalSlash":
        assert len(weapon.attacks) + len(weapon.queue) == amount
        if level > 1:
            assert attack.body.width == 0
            sim.advance_ticks((0, 0), 3)
            assert attack.body.width == pytest.approx(1.47 * area / 2)
            sim.advance_ticks((0, 0), 3)
        assert attack.body.width == pytest.approx(1.47 * area)
        assert attack.body.height == pytest.approx(.22 * area)
    elif name == "OrbitalProjectile":
        assert len(weapon.attacks) == amount
        assert stats.speed == pytest.approx(2.19 * speed)
        assert stats.cycle == pytest.approx(duration + cooldown)
        assert weapon.config.hit_interval == 1.7
        assert weapon.config.orbit_radius == pytest.approx(.50 * area)
        assert weapon.config.radius == pytest.approx(.104 + .024 * (area - 1))
    elif name == "DamageAura":
        assert attack.body.radius == pytest.approx(.32 * area)
        assert weapon.config.hit_interval == cooldown
        assert weapon.next_fire_at is None
        return
    else:
        assert len(weapon.attacks) + len(weapon.queue) == amount
        assert hypot(*attack.velocity) == pytest.approx(1.815 * speed)
        assert attack.body.radius == .08
        assert weapon.config.hit_interval == .50
    extension = {"OrbitalProjectile": .5, "BouncingProjectile": .1}.get(name, 0)
    assert attack.expires_at - attack.created_at == pytest.approx(duration + extension)


@pytest.mark.parametrize("name,stat,level,value", [(key, stat, index, value)
                         for key, (stat, values) in PASSIVES.items() for index, value in enumerate(values, 1)])
def test_passive_levels_are_applied_and_removed(profile, name, stat, level, value):
    sim = sandbox(profile)
    base = sim.player_stats
    equip(sim, name, level)
    assert getattr(sim.player_stats, stat) == pytest.approx(value)
    equip(sim, name, 0)
    assert sim.player_stats == base


@pytest.mark.parametrize("bonus", [0, 1, 2])
def test_slash_amount_has_staggered_independent_vertical_attacks(profile, bonus):
    sim = sandbox(profile)
    slash = equip(sim, "HorizontalSlash", 2)
    equip(sim, "AmountCharm", bonus)
    for index in range(2 + bonus):
        sim.advance_ticks((1, 0), 1 if index == 0 else 6)
        shot = slash.attacks[-1]
        assert shot.id == index + 1
        assert shot.created_at == pytest.approx(DT + index * .10)
        assert shot.origin == pytest.approx((sim.player.x, -index * .16))
        assert shot.body.y == pytest.approx(-.16 * (index + 1))
        assert shot.side == (-1) ** index
    assert not slash.queue
    assert len(slash.attacks) >= 2


def test_slash_uses_facing_at_each_emission_and_keeps_hit_history_per_shot(profile):
    sim = sandbox(profile)
    slash = equip(sim, "HorizontalSlash", 2)
    target = enemy(1, .52, -.24, radius=.14)
    sim.enemies.append(target)
    sim.step((1, 0))
    first = slash.attacks[0]
    sim.advance_ticks((-1, 0), 6)
    second = slash.attacks[1]
    assert first.side == second.side == 1
    assert second.origin[0] == sim.player.x != first.origin[0]
    sim.advance_ticks((0, 0), 6)
    assert first.hit_times.keys() == second.hit_times.keys() == {target.id}
    assert target.hp == 98


def test_slash_geometry_cooldown_and_compatibility(profile):
    sim = sandbox(profile)
    slash = equip(sim, "HorizontalSlash", 4)
    equip(sim, "AreaCharm", 2)
    equip(sim, "CooldownCharm", 5)
    effective = slash.stats
    set_stats(sim, ProjectileSpeed=1.5, Duration=1.5)
    assert slash.stats == effective
    sim.advance_ticks((0, 0), 7)
    hitbox = slash.attacks[0].body
    assert (hitbox.width, hitbox.height) == pytest.approx((1.47 * 1.1 * 1.2, .22 * 1.1 * 1.2))
    assert (hitbox.x, hitbox.y) == pytest.approx((.64, -.16))
    assert slash.next_fire_at - DT == pytest.approx(1.35 * .60)


def test_short_cooldown_allows_slash_activations_to_overlap(profile):
    sim = sandbox(profile)
    slash = equip(sim, "HorizontalSlash", 2)
    set_stats(sim, Amount=2, Cooldown=.10)
    sim.advance_ticks((0, 0), 30)
    created = [event.time for event in sim.combat_events if event.kind == "attack_created"]
    assert created[:5] == pytest.approx([DT + delay for delay in (0, .1, .135, .2, .235)])
    set_stats(sim, Amount=2, Cooldown=1e-6)
    assert slash.stats.cooldown < DT == slash.stats.cycle
    sim.advance_ticks((0, 0), 30)
    assert len(slash.queue) < 60


def test_compatible_gear_multiplies_weapon_data_with_independent_timers(profile):
    sim = sandbox(profile)
    for name in LEVELS:
        equip(sim, name, 2 if name == "HorizontalSlash" else 3)
    for name, level in (("DamageCharm", 3), ("AreaCharm", 2), ("AmountCharm", 2),
                        ("ProjectileSpeedCharm", 5), ("DurationCharm", 5), ("CooldownCharm", 5)):
        equip(sim, name, level)
    sim.step()
    slate = {runtime.equipment_id: runtime for runtime in sim.progression.active_weapons()}
    assert slate["HorizontalSlash"].stats.amount == 4
    assert slate["HorizontalSlash"].stats.damage == pytest.approx(1.30)
    assert slate["HorizontalSlash"].next_fire_at - DT == pytest.approx(.81)
    assert slate["OrbitalProjectile"].stats.speed == pytest.approx(2.19 * 1.3 * 1.5)
    assert slate["OrbitalProjectile"].stats.duration == pytest.approx(5)
    assert slate["OrbitalProjectile"].next_fire_at - DT == pytest.approx(4.8)
    assert slate["DamageAura"].stats.amount == 1
    assert slate["DamageAura"].stats.cooldown == pytest.approx(.72)
    assert slate["BouncingProjectile"].next_fire_at - DT == pytest.approx(1.8)


@pytest.mark.parametrize("amount,area,speed,duration,cooldown", [(0, 1, 1, 1, 1), (1, 1.2, 1.5, 1, .6),
                                                                 (2, 1.5, 1.25, 1.5, .55)])
def test_orbital_modifiers_and_generations(profile, amount, area, speed, duration, cooldown):
    sim = sandbox(profile)
    weapon = equip(sim, "OrbitalProjectile", 4, isolate=True)
    set_stats(sim, Amount=amount, Area=area, ProjectileSpeed=speed, Duration=duration, Cooldown=cooldown)
    sim.step()
    first = list(weapon.attacks)
    assert len(first) == 2 + amount
    radius = .5 * 1.25 * area
    radians = 2.19 * 1.3 * speed
    lifetime = 3.5 * duration + .5
    cycle = 3.5 + 3 * cooldown
    assert weapon.next_fire_at - DT == pytest.approx(cycle)
    assert first[0].expires_at - DT == pytest.approx(lifetime)
    sim.advance_ticks((1, 0), 30)
    for index, attack in enumerate(first):
        angle = tau * index / len(first) + .5 * radians
        assert attack.position == pytest.approx((sim.player.x + radius * cos(angle), radius * sin(angle)))
        assert attack.body.radius == pytest.approx(.104 + .024 * (1.25 * area - 1))
    while sim.t < DT + cycle:
        sim.step()
    assert len(weapon.attacks) == (2 + amount) * (2 if lifetime > cycle else 1)


def test_aura_keeps_individual_deadlines_across_exit_and_upgrade(profile):
    sim = sandbox(profile)
    aura = equip(sim, "DamageAura", isolate=True)
    stats = aura.stats
    set_stats(sim, Amount=2, ProjectileSpeed=1.5, Duration=1.5)
    assert aura.stats == stats
    a, b = enemy(1, .22), enemy(2, .7)
    sim.enemies.extend((a, b))
    sim.step()
    attack, = aura.attacks
    assert a.hp == 99.5 and b.hp == 100
    sim.advance_ticks((0, 0), 12)
    a.x, b.x = .7, -.22
    sim.step()
    assert b.hp == 99.5
    equip(sim, "DamageAura", 8)
    a.x = .22
    sim.advance_ticks((0, 0), 65)
    assert b.hp == 99.5 and a.hp == 98
    assert aura.attacks == [attack]
    sim.advance_ticks((0, 0), 13)
    assert b.hp == 98
    hits = [(event.enemy_id, event.time) for event in sim.combat_events if event.kind == "damage"]
    ids, times = zip(*hits)
    assert ids == (1, 2, 1, 2)
    assert times == pytest.approx((DT, 14 * DT, DT + 1.3, 14 * DT + 1.3))


def test_bounce_projectiles_pierce_with_separate_rehit_and_keep_spawn_stats(profile):
    sim = sandbox(profile)
    weapon = equip(sim, "BouncingProjectile", 4, isolate=True)
    set_stats(sim, Area=1.5, Amount=1, ProjectileSpeed=1.5, Duration=1.5)
    weapon.config = replace(weapon.config, bounce_width=.30, bounce_height=.30)
    a, b = enemy(1, .03), enemy(2, -.03)
    sim.enemies.extend((a, b))
    sim.step()
    first, = weapon.attacks
    assert weapon.stats.amount == 3 and first.body.radius == pytest.approx(.12)
    assert first.expires_at - DT == pytest.approx(2.5 * 1.5 + .1)
    set_stats(sim, Area=1, ProjectileSpeed=1)
    sim.advance_ticks((0, 0), 24)
    assert [attack.created_at - DT for attack in weapon.attacks] == pytest.approx([0, .2, .4])
    assert all(attack.emission.config.radius == pytest.approx(.12) for attack in weapon.attacks)
    assert weapon.config.radius == pytest.approx(.08)
    sim.advance_ticks((0, 0), 30)
    assert (a.hp, b.hp) == (88, 88)
    events = [event for event in sim.combat_events if event.kind == "damage"]
    for attack in weapon.attacks:
        for target in (a, b):
            hits = [event.time for event in events if event.attack_id == attack.id and event.enemy_id == target.id]
            assert hits == pytest.approx((attack.created_at, attack.created_at + .5))
    assert len(weapon.attacks) == 3


def test_bounce_reflection_is_fixed_at_emission_even_with_player_movement(profile):
    sim = sandbox(profile)
    weapon = equip(sim, "BouncingProjectile", isolate=True)
    weapon.config = replace(weapon.config, bounce_width=.4, bounce_height=.4)
    sim.step()
    attack, = weapon.attacks
    axis = max((0, 1), key=lambda i: abs(attack.velocity[i]))
    incoming = attack.velocity[axis]
    sim.step((1, 0), .11)
    assert attack.velocity[axis] == pytest.approx(-incoming)
    assert max(map(abs, attack.position)) <= .12 + 1e-12
    assert attack.origin == (0, 0) and sim.player.x > 0


@pytest.mark.parametrize("level,factor", [(9, 1), (10, 1.10), (39, 1.30), (50, 1.50), (70, 1.50)])
def test_character_intrinsic_might_is_additive_with_passive(profile, level, factor):
    spec = replace(profile.progression, equipment=tuple(
        replace(item, offer_weight=0) for item in profile.progression.equipment
    ))
    sim = sandbox(replace(profile, progression=spec))
    sim.grant_xp(xp_threshold(level))
    assert sim.player.level == level
    assert sim.player_stats.Might == pytest.approx(factor)
    equip(sim, "DamageCharm", 3)
    set_stats(sim, Curse=2)
    sim.step()
    assert sim.slash.attacks[0].damage == pytest.approx(factor + .30)


@pytest.mark.parametrize("level", range(6))
def test_magnet_checks_real_gem_position_at_every_level(profile, level):
    sim = sandbox(profile)
    equip(sim, "MagnetCharm", level)
    radius = .3 * MAGNET[level]
    sim.progression.gems.drop(radius - .005, 0, GemDrop(1, "BlueGem"))
    sim.progression.gems.drop(radius + .005, 0, GemDrop(1, "BlueGem"))
    sim.step()
    a, b = sim.progression.gems.entities.values()
    assert a.attracted and not b.attracted
    assert (a.x, b.x) == pytest.approx((radius - .005, radius + .005))


def test_growth_accounts_for_physical_gems_fractional_credit_and_artificial_xp(profile):
    sim = sandbox(profile)
    equip(sim, "GrowthCharm", 2)
    sim.progression.gems.drop(0, 0, GemDrop(3, "GreenGem"))
    sim.progression.gems.drop(1.1, 0, GemDrop(2, "BlueGem"))
    sim.step()
    assert sim.player.xp == pytest.approx(3.48)
    sim.grant_xp(1)
    report = sim.progression.report(1)
    assert report["xp_generated"] == report["xp_collected"] + report["xp_available"] == 5
    assert report["xp_collected"] == 3 and report["xp_granted"] == 1
    assert report["xp_growth_bonus"] == pytest.approx(.48)
    assert report["xp_total"] == pytest.approx(4.48)


def test_current_health_armor_recovery_and_movement_use_effective_values(profile):
    sim = sandbox(profile)
    sim.player.hp = 60
    equip(sim, "HealthCharm", 5)
    equip(sim, "RecoveryCharm", 5)
    equip(sim, "ArmorCharm", 2)
    equip(sim, "MovementCharm", 2)
    assert sim.player.max_hp == pytest.approx(120 * 2.48832)
    assert sim.player.hp == 60
    sim.step((1, 0), .5)
    assert sim.player.x == pytest.approx(.5 * .9075 * 1.2)
    assert sim.player.hp == 60.5
    sim.enemies.append(enemy(1, sim.player.x, contact=10))
    sim.step()
    assert sim.player.hp == pytest.approx(60.5 - 7 + DT)
    sim.player.hp = 200
    equip(sim, "HealthCharm", 0)
    assert sim.player.hp == 120
    sim.enemies.clear()
    sim.step()
    assert sim.player.hp == sim.player.max_hp


def test_stats_compose_permanent_temporary_limits_and_flat_values():
    base = PlayerStats(120, .9075, .30, Armor=1)
    spec = PlayerStatsSpec(base, bounds=(StatBounds("Armor", maximum=4),))
    stats = resolve_player_stats(spec, (
        StatModifier("Magnet", "percent", .20), StatModifier("Magnet", "multiply", 1.995),
        StatModifier("Armor", "flat", 5), StatModifier("Might", "percent", .30),
        StatModifier("Might", "percent", .10), StatModifier("Cooldown", "set", .25),
    ))
    assert stats.Magnet == pytest.approx(.30 * 1.2 * 1.995)
    assert stats.Armor == 4 and stats.Might == pytest.approx(1.40) and stats.Cooldown == .25


def test_independent_inventory_limits_unlocks_and_preview(profile):
    allowed = tuple(replace(item, unlock_level=4, requires=("ArmorCharm",)) if item.id == "DamageAura" else item
                    for item in profile.progression.equipment)
    config = replace(profile, progression=replace(profile.progression, active_limit=2, passive_limit=1,
                                                   offer_count=20, equipment=allowed))
    sim = sandbox(config)
    equip(sim, "ArmorCharm", 1)
    sim.grant_xp(xp_threshold(4))
    ids = {choice.equipment_id for choice in sim.pending_upgrades}
    assert "AreaCharm" not in ids and "DamageAura" not in ids and "OrbitalProjectile" in ids
    choose = next(choice for choice in sim.pending_upgrades if choice.equipment_id == "ArmorCharm")
    assert not choose.acquire and choose.level == 2
    assert sim.progression.preview_upgrade(sim, choose) == {"Armor": (2, 3)}
    sim.choose_upgrade("ArmorCharm")
    sim.choose_upgrade("HorizontalSlash")
    assert "DamageAura" in {choice.equipment_id for choice in sim.pending_upgrades}
    sim.choose_upgrade("DamageAura")
    with pytest.raises(ValueError, match="cheio"):
        equip(sim, "OrbitalProjectile")
    with pytest.raises(ValueError, match="cheio"):
        equip(sim, "DamageCharm")
    assert len(sim.progression.inventory) == 3


def test_level_up_freezes_timers_then_rearms_weapon_and_retains_existing_emissions(profile):
    sim = sandbox(replace(profile, progression=replace(profile.progression, offer_count=20)))
    slash = equip(sim, "HorizontalSlash", 2)
    orbit = equip(sim, "OrbitalProjectile")
    aura = equip(sim, "DamageAura")
    sim.enemies.append(enemy(1, 0, .24))
    sim.step()
    orbit_next = orbit.next_fire_at
    ready = aura.attacks[0].ready_at.copy()
    original = slash.queue[0]
    sim.grant_xp(5)
    frozen = sim.snapshot()
    sim.step((1, 0), 12)
    assert sim.snapshot() == frozen
    assert sim.progression.preview_upgrade(sim, UpgradeOption("HorizontalSlash", 3, False)) == {"Dano": (1, 1.5)}
    sim.choose_upgrade("HorizontalSlash")
    assert slash.next_fire_at is None and orbit.next_fire_at == orbit_next
    assert slash.queue[0] == original and aura.attacks[0].ready_at == ready
    sim.step()
    assert slash.attacks[0].damage == 1 and slash.attacks[1].damage == 1.5
    assert aura.attacks[0].ready_at == ready


def test_development_editor_updates_simulation_and_restores_only_edits(profile):
    sim = sandbox(profile)
    dev = DevelopmentSession(sim, "attributes")
    equip(sim, "AmountCharm", 2)
    sim.step()
    frozen = sim.slash.attacks[0]
    dev.toggle_equipment_panel()
    dev.toggle_attribute_table()
    dev.set_attribute("Area", 1.6)
    dev.set_attribute("Amount", 1)
    assert dev.attribute_table and sim.player_stats.Amount == 1
    assert sim.slash.stats.amount == 2 and frozen.body.width == 1.47
    assert dev.weapon_timers("HorizontalSlash")["queued"] == pytest.approx(.1)
    with pytest.raises(ValueError):
        dev.set_attribute("Cooldown", 0)
    dev.restore_attributes()
    assert sim.player_stats.Amount == 2 and sim.player_stats.Area == 1
    assert len(dev.report()["samples"][-1]["attribute_edits"]) == 3


def test_viewer_attribute_table_edits_exact_value_in_default_profile(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    monkeypatch.setattr(sys, "argv", ["vs-view", "--dev"])
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 0))
    drawn = []
    draw_attribute_table = viewer._draw_attribute_table

    def draw(screen, font, visible, dev):
        drawn.append(dev)
        draw_attribute_table(screen, font, visible, dev)

    def key(key, character=""):
        return pygame.event.Event(pygame.KEYDOWN, key=key, unicode=character)

    events = [key(pygame.K_F12), key(pygame.K_TAB), key(pygame.K_RETURN),
              *(key(ord(char), char) for char in "240,5"), key(pygame.K_RETURN), pygame.event.Event(pygame.QUIT)]
    monkeypatch.setattr(viewer, "_draw_attribute_table", draw)
    monkeypatch.setattr(pygame.event, "get", lambda: events)
    try:
        viewer.main()
    finally:
        pygame.quit()
    dev, = drawn
    assert dev.sim.cfg == load_config(attributes_config_path())
    assert dev.sim.player_stats.MaxHealth == dev.sim.player.max_hp == 240.5
    assert dev.sim.player.hp == 120 and dev.sim.t == 0


def test_headless_determinism_and_json_report(profile):
    def run():
        sim = sandbox(profile)
        for name in LEVELS:
            equip(sim, name, 8)
        equip(sim, "AmountCharm", 1)
        for _ in range(480):
            sim.step((-1 if sim.t > 2 else 1, 0))
        return json.dumps(sim.snapshot(), allow_nan=False), sim.combat_events

    assert run() == run()


def test_profiles_and_packaged_data_remain_independent(profile):
    previous = load_config(multiweapon_config_path())
    encounter = replace(profile.encounter, swarm=previous.encounter.swarm)
    assert replace(profile, progression=None, encounter=encounter) == replace(previous, progression=None)
    assert previous.progression.player_stats is None
    root = Path(__file__).resolve().parents[1]
    name = attributes_config_path().name
    assert (root / "config" / name).read_bytes() == (root / "src" / "vs_sim" / "data" / name).read_bytes()
    original, modern = sandbox(previous), sandbox(profile)
    for sim in (original, modern):
        sim.enemies.append(enemy(1, -.6, -.16))
        sim.step((-1, 0))
    assert original.result() == modern.result()
    assert original.slash.next_fire_at == modern.slash.next_fire_at
    assert original.slash.attacks[0].body == modern.slash.attacks[0].body
