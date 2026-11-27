from dataclasses import replace
from pathlib import Path

import pytest

from vs_sim import Simulation, load_config
from vs_sim.sim import Enemy, Orb
from vs_sim.weapons import horizontal_targets


@pytest.fixture
def calibration():
    root = Path(__file__).resolve().parents[1]
    return load_config(root / "config" / "calibration_demo.json")


@pytest.mark.parametrize("raw, expected", [(4, 2), (2, 1), (0.5, 0.5), (0, 0)])
def test_armor_reduces_hp_loss_without_changing_nominal_counter(calibration, raw, expected):
    sim = Simulation(replace(calibration, waves=(), initial_enemy_count=0, weapon_damage=0))
    sim.enemies.append(Enemy(1, "probe", 0, 0, 8, 0, raw, 1, 0))

    result = sim.step()

    assert result.player_hp == calibration.player_max_hp - expected
    assert result.damage_taken == raw


def test_horizontal_attack_keeps_side_on_vertical_movement(calibration):
    sim = Simulation(replace(calibration, waves=(), initial_enemy_count=0))
    sim.step((-1, 0))
    sim.step((0, 1))
    x, y = sim.player.x, sim.player.y
    left = [Enemy(i, "probe", x - 15, y + offset, 8, 0, 0, 1, 0)
            for i, offset in ((1, 0), (2, 5))]
    right = Enemy(3, "probe", x + 15, y, 8, 0, 0, 1, 0)
    sim.enemies.extend([*left, right])

    assert horizontal_targets(sim) == tuple(left)
    sim.step()
    assert [enemy.hp for enemy in left] == [4, 4]
    assert right.hp == 8
    sim.step((1, 0))
    assert horizontal_targets(sim) == (right,)


def test_documented_xp_prefix_then_configured_fallback(calibration):
    sim = Simulation(replace(calibration, waves=(), initial_enemy_count=0))
    assert sim.result().xp_to_next == 5
    sim.orbs.append(Orb(0, 0, 5))
    assert sim.step().xp_to_next == 15
    sim.orbs.append(Orb(0, 0, 16))
    result = sim.step()
    assert (result.level, result.xp, result.xp_to_next) == (3, 1, 17)


def test_horizontal_attack_records_world_origin_even_when_it_misses(calibration):
    config = replace(calibration, waves=(), initial_enemy_count=0)
    sim = Simulation(config)
    target = Enemy(1, "probe", 200, 0, 8, 0, 0, 1, 0)
    sim.enemies.append(target)

    sim.step((-1, 0))
    attack = sim.last_horizontal_attack
    assert (attack.x, attack.y, attack.side, attack.time) == (-0.5, 0, -1, sim.t)
    assert target.hp == 8

    sim.step((1, 0))
    assert sim.last_horizontal_attack is attack
    sim.reset()
    assert sim.last_horizontal_attack is None


def test_initial_population_and_refill_deadline_are_deterministic(calibration):
    config = replace(calibration, weapon_damage=0, player_max_hp=1000)
    sim = Simulation(config, seed=49)
    assert sim.result().enemies == 3
    assert sim.t == 0
    initial = sim.snapshot()

    assert sim.step(dt=1).enemies == 3
    assert sim.step(dt=1).enemies == 4
    sim.enemies.clear()
    assert sim.step(dt=1).enemies == 0
    assert sim.step(dt=1).enemies == 4

    sim.reset(seed=49)
    assert sim.snapshot() == initial


@pytest.mark.parametrize("change", [
    {"player_armor": -1}, {"xp_initial_thresholds": (0,)}, {"initial_enemy_count": 9},
])
def test_calibration_rejects_invalid_parameters(calibration, change):
    with pytest.raises(ValueError):
        Simulation(replace(calibration, **change))
