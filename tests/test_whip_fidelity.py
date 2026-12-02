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
