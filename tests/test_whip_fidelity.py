from dataclasses import replace
from pathlib import Path

import pytest

from vs_sim.attacks import Attack, AttackRectangle
from vs_sim.config import load_config, parse_config, read_config_data
from vs_sim.sim import Simulation
from vs_sim.spatial import experimental_to_world


CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="module")
def corrected():
    return load_config(CONFIG / "forest_rl_487s_whip_v1.json")


def _isolated(config):
    return Simulation(replace(config, waves=(), encounter=None, separation=None))


def test_level_one_reuses_the_growth_curve_and_preserves_cadence(corrected):
    sim = _isolated(corrected)
    sim._add_enemy("FlyingEnemy02", 1.30, -.16)
    target, = sim.enemies
    target.speed = 0
    sim.advance_ticks((0, 0), 81)
    first, = sim.slash.attacks
    assert first.created_at == pytest.approx(1.35)
    assert first.expires_at - first.created_at == pytest.approx(.216)
    assert first.body.width == first.body.height == 0 and target.hp == .5

    for tick in range(1, 7):
        sim.step()
        assert (first.body.width, first.body.height) == pytest.approx((1.47 * tick / 6, .22 * tick / 6))
        if tick == 1:
            assert first.body.bounds[2] == pytest.approx(.7625)
        if tick < 5:
            assert target.hp == .5
    assert target.hp == 0
    hit, = [event for event in sim.combat_events if event.kind == "damage"]
    assert hit.time == pytest.approx(1.35 + 5 / 60)
    sim.advance_ticks((0, 0), 75)
    second, = sim.slash.attacks
    assert second.created_at == pytest.approx(2.70)


@pytest.mark.parametrize(
    "kind,anchor,rectangle,radius,expected",
    [
        # control-jk3ctexu, frames 11769 e 5397. O segundo é limítrofe na amostra.
        ("FlyingEnemy01", (22.981333, -14.820697), (22.787529, -14.605739, .98000926, .14666806), .076, True),
        ("GroundEnemy01", (41.43957, -31.861582), (41.931973, -31.483822, 1.4699999, .22), .128, False),
        # control-kcx4scuh, frame 18638, largura aproximada de um passo de crescimento.
        ("FlyingEnemy03", (.7252927, -17.862413), (.6353327, -17.69207, .245243, .036703035), .096, True),
        # control-jk3ctexu, frame 13542. O tipo 8 ainda não tem offset calibrado.
        ("GroundEnemy02", (20.590002, -4.824077), (20.853573, -4.5430803, .49000385, .07333391), .136, False),
    ],
)
def test_whip_intersection_uses_calibrated_circle_against_recorded_rectangle(
    corrected, kind, anchor, rectangle, radius, expected,
):
    x, y, width, height = rectangle
    body = AttackRectangle(x, -y, width, height)
    for use_fidelity in (False, True):
        profile = corrected if use_fidelity else replace(corrected, whip_fidelity=None)
        sim = _isolated(profile)
        sim._add_enemy(kind, *experimental_to_world(*anchor), initial_hp=4)
        enemy, = sim.enemies
        enemy.radius = radius
        assert not body.intersects_circle(enemy.x, enemy.y, radius)
        attack = Attack(1, 1, 0, .216, (0, 0), 1, 1, body)
        sim.slash._hit(sim, attack, .05)
        sim.slash._hit(sim, attack, .06)
        hits = int(use_fidelity and expected)
        assert enemy.hp == 4 - hits
        assert len(attack.hit_times) == hits


def test_higher_levels_keep_growth_cooldown_amount_and_lifetime(corrected):
    sim = _isolated(corrected)
    item = sim.progression.inventory["HorizontalSlash"]
    item.level = 8
    sim.progression._refresh_modifiers(sim)
    sim.advance_ticks((1, 0), 81)
    first, = sim.slash.attacks
    sim.advance_ticks((-1, 0), 6)
    second = sim.slash.attacks[-1]
    assert second.created_at - first.created_at == pytest.approx(.10)
    assert first.side == second.side == 1 and first.origin != second.origin
    assert first.body.width == pytest.approx(1.764)
    assert first.expires_at - first.created_at == pytest.approx(.183)
    assert sim.slash.next_fire_at == pytest.approx(2.70)


def test_whip_profile_only_adds_versioned_settings():
    baseline = read_config_data(CONFIG / "forest_rl_487s_v1.json")
    raw = read_config_data(CONFIG / "forest_rl_487s_whip_v1.json")
    assert raw.pop("whip_fidelity") == {"version": 1, "level_1_growth_s": .10}
    assert raw == baseline
    with pytest.raises(ValueError, match="whip_fidelity"):
        parse_config(raw | {"whip_fidelity": {"version": 2, "level_1_growth_s": .1}})


@pytest.mark.parametrize(
    "weapon_level,player,attack_center,target_center",
    [
        # JEV v0.19.2, frames 2851 e 4984, projéteis 18 e 57.
        (1, (11.533633, -15.15022), (12.173634, -14.99022), (12.165908, -14.903668)),
        (2, (13.968809, -16.291836), (14.608809, -16.131836), (14.543586, -16.127983)),
    ],
)
def test_whip_point_hit_matches_native_emission(weapon_level, player, attack_center, target_center):
    config = load_config(CONFIG / "forest_rl_487s_whip_emission_v1.json")
    for enabled in (False, True):
        sim = _isolated(replace(config, whip_fidelity=replace(config.whip_fidelity, emission_contact=enabled)))
        sim.player.x, sim.player.y = experimental_to_world(*player)
        sim.progression.inventory["HorizontalSlash"].level = weapon_level
        sim.progression._refresh_modifiers(sim)
        sim._add_enemy("FlyingEnemy03", 0, 0, initial_hp=4)
        enemy, = sim.enemies
        enemy.radius, enemy.speed = .108, 0
        x, y = experimental_to_world(*target_center)
        ox, oy = enemy.body_offset
        enemy.x, enemy.y = x - ox, y - oy

        sim.advance_ticks((0, 0), 81)
        attack, = sim.slash.attacks
        assert (attack.body.x, attack.body.y) == pytest.approx(experimental_to_world(*attack_center), abs=2e-6)
        assert attack.body.width == attack.body.height == 0
        assert bool(attack.hit_times) is enabled
        sim.advance_ticks((0, 0), 4)
        assert len([event for event in sim.combat_events if event.kind == "damage"]) == 1
        assert attack.hit_times[enemy.id] == pytest.approx(1.35 + (0 if enabled else 1 / 60))


@pytest.mark.parametrize("reverse", [False, True])
def test_whip_second_emission_reads_current_facing_and_stays_at_its_origin(reverse):
    sim = _isolated(load_config(CONFIG / "forest_rl_487s_whip_emission_v1.json"))
    sim.progression.inventory["HorizontalSlash"].level = 2
    sim.progression._refresh_modifiers(sim)
    sim.advance_ticks((-1, 0), 81)
    first, = sim.slash.attacks
    first_center = first.body.x, first.body.y
    sim.advance_ticks((1 if reverse else -1, 0), 6)
    _, second = sim.slash.attacks
    second_center = second.body.x, second.body.y
    assert second.created_at - first.created_at == pytest.approx(.1)
    assert (first.side, second.side) == (-1, -1 if reverse else 1)
    assert second_center == pytest.approx((sim.player.x + second.side * .64, sim.player.y - .32))
    sim.advance_ticks((0, 1), 4)
    assert (first.body.x, first.body.y) == first_center
    assert (second.body.x, second.body.y) == second_center


def test_emission_profile_adds_a_version_without_changes_to_the_combined_profile():
    baseline = read_config_data(CONFIG / "forest_rl_487s_whip_relocation_v1.json")
    resolved = read_config_data(CONFIG / "forest_rl_487s_whip_emission_v1.json")
    assert resolved.pop("whip_emission_contact") == {"version": 1}
    assert resolved == baseline
    with pytest.raises(ValueError, match="whip_emission_contact"):
        parse_config(resolved | {"whip_emission_contact": {"version": 2}})
