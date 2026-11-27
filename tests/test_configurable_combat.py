from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

from vs_sim import Simulation, load_config
from vs_sim.config import WaveSpec
from vs_sim.sim import Enemy
from vs_sim.weapons import directional_targets, nearest_targets


DEMO = Path(__file__).resolve().parents[1] / "config" / "research_demo.json"


@pytest.fixture
def arena():
    cfg = load_config()
    return replace(
        cfg,
        waves=(),
        player_speed=2.0,
        weapon_mode="directional_area",
        weapon_damage=3.0,
        weapon_cooldown=0.75,
        weapon_range=10.0,
        weapon_area_width=4.0,
    )


def put_enemy(sim, x, y, **overrides):
    settings = dict(hp=20.0, speed=0.0, contact_damage=0.0, radius=1.0, xp=1)
    settings.update(overrides)
    enemy = Enemy(id=len(sim.enemies) + 1, kind="test", x=x, y=y, **settings)
    sim.enemies.append(enemy)
    return enemy


def test_nearest_mode_hits_one_target_and_breaks_ties_by_id(arena):
    sim = Simulation(replace(arena, weapon_mode="nearest"))
    first = put_enemy(sim, 5, 0)
    second = put_enemy(sim, -5, 0)
    sim.enemies.reverse()

    sim.step()

    assert (first.hp, second.hp) == (17, 20)


def test_area_attack_hits_multiple_centers_within_reach_and_width(arena):
    sim = Simulation(arena)
    inside = [put_enemy(sim, 5, 0), put_enemy(sim, 10, -2)]
    outside = [put_enemy(sim, 10.1, 0), put_enemy(sim, 5, 2.1), put_enemy(sim, -5, 0)]

    sim.step()

    assert [enemy.hp for enemy in inside] == [17, 17]
    assert [enemy.hp for enemy in outside] == [20, 20, 20]


def test_movement_rotates_attack_and_idle_keeps_facing(arena):
    sim = Simulation(arena)
    front = put_enemy(sim, 0, 6)
    old_front = put_enemy(sim, 6, 0)

    sim.step((0, 0.5), dt=0.25)
    sim.step(dt=0.125)

    assert sim.player.facing == (0.0, 1.0)
    assert sim.snapshot()["player_facing"] == [0.0, 1.0]
    assert front.hp == 17
    assert old_front.hp == 20
    sim.reset()
    assert sim.player.facing == (1.0, 0.0)


@pytest.mark.parametrize(
    "direction",
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)],
)
def test_directional_targets_in_eight_directions(arena, direction):
    sim = Simulation(arena)
    dx, dy = direction
    magnitude = math.hypot(dx, dy)
    fx, fy = dx / magnitude, dy / magnitude
    sim.step((dx / 4, dy / 4))
    sim.step()
    assert sim.player.facing == pytest.approx((fx, fy))
    assert math.hypot(*sim.player.facing) == pytest.approx(1.0)

    def at(forward, lateral, **overrides):
        return put_enemy(
            sim,
            sim.player.x + forward * fx - lateral * fy,
            sim.player.y + forward * fy + lateral * fx,
            **overrides,
        )

    inside = [at(0, 2), at(10, -2), at(5, 0)]
    at(-0.001, 0)
    at(10.001, 0)
    at(5, -2.001, radius=4)
    at(5, 2.001, radius=4)
    first = directional_targets(sim)
    sim.enemies.reverse()

    assert first == directional_targets(sim) == tuple(inside)


@pytest.mark.parametrize("selector", [nearest_targets, directional_targets])
def test_selectors_return_empty_tuple_without_enemies(arena, selector):
    assert selector(Simulation(arena)) == ()


@pytest.mark.parametrize(
    "facing", [(0, 0), (float("nan"), 1), (1, float("inf")), (1,), None, "12"]
)
def test_invalid_facing_preserves_last_valid_direction(arena, facing):
    sim = Simulation(arena)
    sim.player.facing = (0, 25)
    sim.player.facing = facing
    front = put_enemy(sim, 0, 5)
    put_enemy(sim, 5, 0)
    sim.step()

    assert sim.player.facing == (0.0, 1.0)
    assert directional_targets(sim) == (front,)


def test_amount_and_damage_apply_per_pulse_and_share_cooldown(arena):
    sim = Simulation(replace(arena, weapon_amount=2))
    target = put_enemy(sim, 5, 0)
    fragile = put_enemy(sim, 5, 1, hp=3.0)

    sim.step(dt=0.125)
    assert target.hp == 14
    assert fragile not in sim.enemies
    assert sim.kills == 1
    sim.step(dt=0.125)
    assert target.hp == 14
    sim.step(dt=0.5)
    assert target.hp == 8


@pytest.mark.parametrize(
    "behavior, expected",
    [("chase", (28, 0)), ("stationary", (30, 0)), ("linear", (30, 2))],
)
def test_enemy_behaviors_control_movement(arena, behavior, expected):
    sim = Simulation(arena)
    enemy = put_enemy(sim, 30, 0, speed=8, behavior=behavior, heading_degrees=90)

    sim.step(dt=0.25)

    assert (enemy.x, enemy.y) == pytest.approx(expected)


def test_linear_enemy_contacts_stationary_player_along_trajectory(arena):
    sim = Simulation(arena)
    enemy = put_enemy(sim, -20, 0, speed=40, contact_damage=4, behavior="linear")

    result = sim.step(dt=1.0)

    assert enemy.x == pytest.approx(20)
    assert result.damage_taken == 4


def test_json_waves_spawn_configured_types_and_obey_cap(tmp_path):
    data = json.loads(DEMO.read_text(encoding="utf-8"))
    data["waves"] = [
        {"start": 0, "end": 1, "spawn_rate": 8, "max_alive": 1, "mix": {"anchor": 1}},
        {"start": 1, "end": 12, "spawn_rate": 8, "max_alive": 2, "mix": {"drifter": 1}},
    ]
    data["weapon"]["damage"] = 0
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    cfg = load_config(path)
    sim = Simulation(cfg, seed=4)

    sim.step(dt=1.5)

    assert cfg.waves[1] == WaveSpec(1, 12, 8, 2, {"drifter": 1})
    assert cfg.weapon_mode == "directional_area"
    assert cfg.weapon_amount == 2
    assert cfg.weapon_area_width == 24
    assert [(enemy.kind, enemy.behavior) for enemy in sim.enemies] == [
        ("anchor", "stationary"),
        ("drifter", "linear"),
    ]
    assert sim.enemies[1].heading_degrees == 150


def test_research_demo_replays_deterministically():
    cfg = load_config(DEMO)
    first, second = Simulation(cfg, seed=7), Simulation(cfg, seed=7)
    first.player.hp = second.player.hp = 1_000
    for action in [(1, 0), (0, -1), (0, 0), (-1, -1)] * 180:
        assert first.step(action) == second.step(action)
    assert first.snapshot() == second.snapshot()
    assert first.done and first.t == cfg.duration


@pytest.mark.parametrize(
    "group, field, value, error",
    [
        ("weapon", "mode", "unknown", "weapon.mode"),
        ("weapon", "amount", 0, "weapon.amount"),
        ("weapon", "amount", 1.5, "weapon.amount"),
        ("weapon", "area_width", 0, "weapon.area_width"),
        ("drifter", "behavior", "unknown", "behavior"),
        ("drifter", "heading_degrees", math.inf, "heading_degrees"),
    ],
)
def test_json_rejects_invalid_combat_parameters(tmp_path, group, field, value, error):
    data = json.loads(DEMO.read_text(encoding="utf-8"))
    section = data[group] if group == "weapon" else data["enemy_types"][group]
    section[field] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        load_config(path)
