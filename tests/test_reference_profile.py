from dataclasses import replace
import math
from pathlib import Path

import pytest

from vs_sim import Simulation, load_config
from vs_sim.config import reference_config_path, default_config_path
from vs_sim.sim import Enemy


def test_reference_documented_values_and_legacy_preserved():
    cfg = load_config(reference_config_path())
    assert (cfg.duration, cfg.player_max_hp, cfg.player_armor) == (60, 120, 1)
    assert (cfg.weapon_mode, cfg.weapon_damage, cfg.weapon_cooldown, cfg.weapon_amount) == ('horizontal_area', 10, 1.35, 1)
    assert cfg.xp_initial_thresholds == (5, 15)
    bat = cfg.enemy_types['red_eyed_bat']
    assert (bat.hp, bat.contact_damage, bat.xp) == (5, 5, 1)
    assert (cfg.waves[0].min_alive, cfg.waves[0].refill_interval) == (15, 1)
    assert load_config(default_config_path()).weapon_mode == 'nearest'
    assert reference_config_path().read_bytes() == (Path(__file__).resolve().parents[1] / 'src/vs_sim/data/mad_forest_reference.json').read_bytes()


def test_reference_initial_population_and_replenishment():
    cfg = load_config(reference_config_path())
    sim = Simulation(cfg, seed=11)
    assert len(sim.enemies) == 10
    assert all(70 <= math.hypot(e.x, e.y) <= 160 for e in sim.enemies)
    before = sim.snapshot()
    sim.reset(11)
    assert sim.snapshot() == before
    sim.advance_ticks((0,0), 59)
    assert sim.next_enemy_id == 11
    sim.advance_ticks((0,0), 1)
    assert len(sim.enemies) == 15
    assert all(math.hypot(e.x,e.y) >= 380 for e in sim.enemies if e.id > 10)


def sandbox(**changes):
    return Simulation(replace(load_config(reference_config_path()), waves=(), initial_enemy_count=0, **changes))


def test_whip_hits_multiple_targets_and_preserves_horizontal_side():
    sim = sandbox()
    sim.enemies = [Enemy(1,'test',40,0,20,0,0,1,1), Enemy(2,'test',80,10,20,0,0,1,1), Enemy(3,'test',-40,0,20,0,0,1,1), Enemy(4,'test',40,40,20,0,0,1,1)]
    sim.step()
    assert [e.hp for e in sim.enemies] == [10,10,20,20]
    sim.advance_ticks((0,1),1)
    assert sim.player.horizontal_facing == 1


def test_empty_attack_still_cycles_and_uses_documented_interval():
    sim = sandbox()
    sim.step()
    first = sim.last_horizontal_attack
    assert first is not None
    sim.advance_ticks((0,0),79)
    assert sim.last_horizontal_attack == first
    sim.advance_ticks((0,0),2)
    assert sim.last_horizontal_attack.time - first.time == pytest.approx(1.35, abs=1/60)


def test_player_global_damage_cooldown_and_armor():
    sim = sandbox(weapon_damage=0)
    sim.enemies = [Enemy(i,'test',0,0,50,0,5,1,0) for i in (1,2,3)]
    sim.step()
    assert sim.player.hp == 116
    sim.advance_ticks((0,0),29)
    assert sim.player.hp == 116
    sim.advance_ticks((0,0),2)
    assert sim.player.hp == 112


@pytest.mark.parametrize('level, damage', [(1,10),(10,11),(50,15),(60,15)])
def test_antonio_might(level,damage):
    sim = sandbox()
    sim.player.level = level
    sim.enemies = [Enemy(1,'test',50,0,100,0,0,1,1)]
    sim.step()
    assert sim.enemies[0].hp == pytest.approx(100-damage)


def test_reference_full_episode_is_deterministic():
    a,b = (Simulation(load_config(reference_config_path()), seed=1) for _ in range(2))
    for i in range(60):
        action = (math.cos(i*.55),math.sin(i*.55))
        assert a.advance_ticks(action,60) == b.advance_ticks(action,60)
    assert a.snapshot() == b.snapshot()
    assert a.rng.getstate() == b.rng.getstate()
    assert a.done
