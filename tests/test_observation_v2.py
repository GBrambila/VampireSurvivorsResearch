import json
from math import cos, hypot, pi, sin
from pathlib import Path

import pytest

from vs_sim.config import experimental_config_path, load_config
from vs_sim.gems import GemDrop
from vs_sim.research.contract import HP_EDGES
from vs_sim.research.observation import ObservationOptions, ObservationV2
from vs_sim.research.spatial_observation import SpatialWindow, region_index
from vs_sim.sim import Simulation


FIXTURES = Path(__file__).parent / "fixtures" / "observation_contract"


@pytest.fixture
def simulation():
    return Simulation(load_config(experimental_config_path()), seed=5)


def test_structured_schema_validates_real_and_synthetic(simulation):
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    base, schema = (json.loads((FIXTURES / f"ai-observation.v{version}.schema.json").read_bytes())
                    for version in (1, 2))
    schemas = Registry().with_resource(base["$id"], Resource.from_contents(base))
    validate = Draft202012Validator(schema, registry=schemas).validate
    for path in sorted(FIXTURES.glob("live-*.json")):
        validate(json.loads(path.read_bytes()))

    observe = ObservationV2(simulation).observe
    validate(observe())
    simulation.advance_ticks((1, -1), 70)
    validate(observe(1))
    simulation.grant_xp(5)
    validate(observe(2))
    simulation.choose_upgrade("AmountCharm")
    validate(observe(3))


def test_axes_velocity_camera_and_last_movement(simulation):
    sim = simulation
    observe = ObservationV2(sim).observe
    assert observe()["base"]["player"]["last_move_dir"] == [0, 0]
    sim.advance_ticks((1, -1), 4)
    one = observe()
    context = one["perception"]["context"]
    assert context["velocity_u_s"][0] == pytest.approx(context["velocity_u_s"][1])
    assert hypot(*context["velocity_u_s"]) == pytest.approx(0.9075)
    assert one["perception"]["origin_world_u"][0] == pytest.approx(0.9075 * 4 / (60 * 2 ** 0.5))
    assert one["perception"]["origin_world_u"][1] == pytest.approx(one["perception"]["origin_world_u"][0])
    assert one["base"]["player"]["last_move_dir"] == [0.707, 0.707]
    assert one["base"]["player"]["facing_x"] == 1
    sim.advance_ticks((0, 0), 4)
    two = observe()
    assert two["perception"]["origin_world_u"] == one["perception"]["origin_world_u"]
    assert two["perception"]["context"]["velocity_u_s"] == [0, 0]
    assert two["base"]["player"]["last_move_dir"] == [0.707, 0.707]
    assert two["perception"]["camera"] == {
        "size_u": [8.1, 4.56],
        "corners_relative_u": [[-4.05, -2.28], [4.05, -2.28], [4.05, 2.28], [-4.05, 2.28]],
    }
    assert two["perception"]["radii_u"] == pytest.approx([0.6384, 1.3224, hypot(4.05, 2.28)])
    sim.reset(5)
    assert observe() == ObservationV2(Simulation(sim.cfg, seed=5)).observe()


def test_polar_edges_follow_clockwise_and_inclusive_detail():
    radii = (1, 2, 4)
    for sector in range(8):
        middle = sector * pi / 4
        edge = middle + pi / 8
        assert region_index(sin(middle), cos(middle), 1, radii) == sector + 8
        assert region_index(sin(edge - 1e-8), cos(edge - 1e-8), 2, radii) == sector + 16
        assert region_index(sin(edge + 1e-8), cos(edge + 1e-8), 4, radii) == (sector + 1) % 8 + 16
    assert region_index(0, -0.00001, 0.00001, radii) == 0
    assert [region_index(0, r, r, radii) for r in (0, 0.9999, 1, 1.9999, 2, 4, 4.0001)] == [
        0, 0, 8, 8, 16, 16, 24
    ]
    assert SpatialWindow.from_viewport(None, None).radii == (6, 16, 40)
    window = SpatialWindow.from_viewport(None, 1)
    assert window.radii == (0.40, 0.75, 1)
    assert window.basis == "configured"
    assert window.camera() is None


@pytest.mark.parametrize("count", (0, 16, 32, 64, 128, 513, 1024))
def test_census_precedes_pin_and_property_budgets(simulation, count):
    sim = simulation
    for i in range(count):
        sim._add_enemy("FlyingEnemy03", 0.40, 0)
        sim.enemies[-1].hp = 0.25 if i % 2 == 0 else 0.75
    pe = ObservationV2(sim).observe()["perception"]
    population = pe["population"]
    assert sum(cell["enemy_count"] for cell in pe["regions"]) == count
    assert population["positioned"] == population["in_detail"] == count
    assert population["common_published"] == min(count, 32)
    assert population["common_cap_omitted"] == max(0, count - 32)
    assert population["property_samples"] == population["property_valid"]["hp"] == min(count, 512)
    if count == 1024:
        assert pe["regions"][0]["hp_bins"] == [0, 512, 0, 0, 0, 0, 0, 0, 0]
        # Pins ainda podem receber propriedades de posições que não entraram no censo de HP.
        assert pe["enemies"][0]["hp"] == 0.25
        sim.enemies[1].x = float("nan")
        sim.enemies[3].hp = float("inf")
        partial = ObservationV2(sim).observe()["perception"]["population"]
        assert partial["complete"] is False
        assert partial["positioned"] == 1023
        assert partial["invalid_positions"] == 1
        assert partial["property_samples"] == 511
        assert partial["property_valid"]["hp"] == 510


def test_bosses_and_common_ties_follow_native_list_order(simulation):
    sim = simulation
    sim._add_enemy("SwarmEnemy01", -1, 0, special=True)
    sim._add_enemy("FlyingEnemy03", 1, 0)
    sim._add_enemy("GroundEnemy01", 5, 0)
    sim.enemies.append(sim.enemies[0])
    for i in range(18):
        sim._add_enemy("EliteEnemy01", 6 + i, 0, special=False)
    pe = ObservationV2(sim, ObservationOptions(common_limit=16)).observe()["perception"]
    pop = pe["population"]
    assert [enemy["type_raw"] for enemy in pe["enemies"]] == [6, 2]
    assert all(enemy["boss"] is False for enemy in pe["enemies"])
    assert [enemy["distance_u"] for enemy in pe["priority_enemies"]] == list(range(6, 22))
    assert sum(region["boss_count"] for region in pe["regions"]) == 18
    assert (pop["far"], pop["priority_cap_omitted"], pop["duplicates"]) == (19, 2, 1)
    assert pop["complete"] is True
    assert pe["diagnostics"]["priority_lifetime_ids"] == [None] * 16


def test_hp_bins_closing_coverage_and_missing_velocity(simulation):
    sim = simulation
    sim.player.velocity = (0.25, 0)
    for hp in (*HP_EDGES, 150):
        sim._add_enemy("FlyingEnemy03", 0.5, 0)
        enemy = sim.enemies[-1]
        enemy.hp = hp
        enemy.desired_velocity = (-0.35, 0)
        enemy.applied_velocity = (0, 1.5)
    sim._add_enemy("FlyingEnemy03", 0.5, 0)
    sim.enemies[-1].hp = 0
    sim._add_enemy("FlyingEnemy03", 0, 0)
    sim.enemies[-1].desired_velocity = (0, 0.25)
    pe = ObservationV2(sim).observe()["perception"]
    center, east = pe["regions"]
    assert center["closing_u_s"] is None
    assert center["speed_u_s"]["mean"] == 0.25
    assert pe["enemies"][0]["velocity_u_s"] == [0, -0.25]
    assert pe["enemies"][1]["velocity_u_s"] == [-0.35, 0]
    assert pe["enemies"][-1]["velocity_u_s"] is None
    assert east["hp_bins"] == [2] + [1] * 8
    assert east["closing_u_s"]["samples"] == 9
    assert east["closing_u_s"]["mean"] == pytest.approx(0.60)
    assert east["footprint_u2"]["sum"] == pytest.approx(
        sum(pi * e.radius ** 2 for e in sim.enemies[:-1]), abs=1e-6
    )


def test_gems_keep_near_and_best_and_count_far(simulation):
    sim = simulation
    gems = sim.progression.gems
    for i in range(1, 28):
        gems.drop(i / 10, 0, GemDrop(9 if i in (25, 26) else 1, "RedGem"))
    gems.drop(5, 0, GemDrop(200, "BlueGem"))
    gems.entities[1].xp = 0
    gems.entities[2].xp = None
    pe = ObservationV2(sim).observe()["perception"]
    resources = pe["resources"]
    group = resources["gems"]
    near = group["pins"]
    assert [r["xy_u"][0] for r in near] == [i / 10 for i in range(1, 26)]
    assert [r["value_raw"] for r in near[:2]] == [0, None]
    assert near[-1]["value_raw"] == 9
    assert (group["listed"], group["eligible"], group["outside"], group["omitted"]) == (28, 27, 1, 2)
    assert pe["regions"][-1]["gem_value_raw"]["sum"] == 200
    assert sum(r["gem_count"] for r in pe["regions"]) == 28
    assert resources["chests"]["complete"] is False and resources["chests"]["listed"] is None
    assert pe["merchant"] == {"present": None, "xy_u": None}
    sim.reset()
    group = ObservationV2(sim).observe()["perception"]["resources"]["gems"]
    assert group["complete"] and group["pins"] == [] and group["listed"] == 0


def test_weapon_raw_stats_xp_and_timer_have_distinct_scales(simulation):
    sim = simulation
    observe = ObservationV2(sim).observe
    context = observe()["perception"]["context"]
    assert context["weapons"][0] == {
        "type_raw": 3, "level": 1, "power_configured_raw": 1, "area_configured_raw": 1,
        "amount_configured": 1, "speed_configured_raw": 1, "interval_configured_raw": 1350,
        "cooldown_configured_raw": 0, "duration_native_raw": 1000, "whip_native_remaining_s": 1.35,
    }
    assert context["active_hitboxes"] is None
    first, = context["whip_geometry_estimate"]["rectangles"]
    assert first == {"center_xy_u": [0.64, 0.16], "size_u": [1.47, 0.22]}
    initial_deadline = sim.slash.next_fire_at
    sim.advance_ticks((-1, 0), 12)
    assert observe()["perception"]["context"]["weapons"][0]["whip_native_remaining_s"] == pytest.approx(
        initial_deadline - sim.t
    )
    sim.grant_xp(6)
    assert observe()["base"]["match"]["status"] == "level_up"
    sim.choose_upgrade("HorizontalSlash")
    observation = observe()
    assert observation["base"]["weapons"][0]["remaining"] is None
    assert observation["perception"]["context"]["weapons"][0]["whip_native_remaining_s"] is None
    assert observation["base"]["player"]["xp"] == 6
    assert observation["base"]["player"]["xp_next_raw"] == 20
    assert sim.player.xp == 1 and sim.player.xp_to_next == 15
    sim.slash.next_fire_at = sim.t
    assert observe()["base"]["weapons"][0]["remaining"]["seconds"] == 0
    assert observe()["perception"]["context"]["weapons"][0]["whip_native_remaining_s"] is None


def test_pin_on_camera_corner_is_inside_detail_and_camera(simulation):
    sim = simulation
    sim._add_enemy("FlyingEnemy03", 4.05, -2.28)
    sim._add_enemy("FlyingEnemy03", 4.06, -2.28)
    pe = ObservationV2(sim).observe()["perception"]
    assert pe["population"]["far"] == 1
    assert pe["enemies"][0]["xy_u"] == [4.05, 2.28]
    assert pe["enemies"][0]["in_camera"] is True
    fixed = ObservationV2(sim, ObservationOptions(detail_radius=1)).observe()["perception"]
    assert fixed["radius_basis"] == "configured"
    assert fixed["enemies"] == []
    no_camera = Simulation()
    assert ObservationV2(no_camera).observe()["perception"]["population"]["in_camera"] is None
