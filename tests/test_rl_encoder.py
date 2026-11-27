from copy import deepcopy
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from vs_sim.config import experimental_config_path, load_config
from vs_sim.gems import GemDrop
from vs_sim.research.encoder import Encoder
from vs_sim.research.observation import ObservationV2
from vs_sim.sim import Simulation


FIXTURES = Path(__file__).parent / "fixtures" / "observation_contract"


def load_live(sequence=280):
    return json.loads((FIXTURES / f"live-{sequence:04}.json").read_bytes())


def field(encoder, vector, group, name, slot=0):
    fields = [key for key, _ in encoder.groups[group].fields]
    row = encoder.view(vector, group)[slot]
    index = fields.index(name)
    return row[index], row[index + len(fields)]


@pytest.mark.parametrize("limit", (16, 32, 64))
def test_shapes_padding_and_recorded_frames(limit):
    encoder = Encoder(limit)
    vector = encoder.encode(load_live())
    assert vector.shape == encoder.shape
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all() and np.abs(vector).max() <= 1
    assert encoder.view(vector, "common").shape == (limit, 53)
    assert encoder.view(vector, "priority").shape == (16, 53)
    assert encoder.view(vector, "regions").shape == (32, 91)
    assert encoder.view(vector, "common")[:, -1].sum() == 13
    assert encoder.view(vector, "priority")[:, -1].sum() == 1
    assert not encoder.view(vector, "common")[13:].any()
    assert field(encoder, vector, "common", "type_2") == (1, 1)
    assert field(encoder, vector, "priority", "type_other") == (1, 1)
    no_player = encoder.encode(load_live(1))
    assert field(encoder, no_player, "global", "hp") == (0, 0)
    assert field(encoder, no_player, "global", "v2_observed") == (0, 1)
    assert not encoder.view(no_player, "common").any()
    assert encoder.view(np.stack([vector, no_player]), "common").shape == (2, limit, 53)


def test_encoder_only_reads_allowlisted_live_fields():
    encoder = Encoder()
    live = load_live()
    alternative = deepcopy(live)
    alternative["base"]["input"] = {"kind": "synthetic", "seq": 9, "bytes": None}
    alternative["base"]["time"]["capture_utc_ms"] = 1
    alternative["base"]["time"]["unity_frame"] = 1
    alternative["base"]["time"]["game_monotonic_ticks"] = 1
    alternative["perception"]["population"]["scan_us"] = 0
    alternative["perception"]["diagnostics"] = {"enemy_lifetime_ids": [1], "priority_lifetime_ids": [2]}
    alternative["perception"]["origin_world_u"] = [900, 100]
    alternative["perception"]["context"]["active_hitboxes"] = [{"hp": 10}]
    alternative["perception"]["enemies"][0]["contact_cooldown"] = 2
    alternative["transport"] = None
    alternative["processing_us"] = 0
    alternative.update(seed=123, spawn_budget=90, future_events=[100], rng=[2])
    np.testing.assert_array_equal(encoder.encode(live), encoder.encode(alternative))


def test_real_and_simulated_matching_player_weapon_gem_and_enemy():
    encoder = Encoder()
    live = load_live()
    perception = live["perception"]
    sim = Simulation(load_config(experimental_config_path()))
    sim.t = live["base"]["time"]["phase_s"] + 0.2
    sim.player.horizontal_facing = -1
    sim.player.last_move_dir = (-1, 0)
    sim.progression.add_xp(sim, 1, collected=True, time=sim.t)
    sim.slash.next_fire_at = sim.t + perception["context"]["weapons"][0]["whip_native_remaining_s"]
    enemy = perception["enemies"][0]
    x, y = enemy["xy_u"]
    sim._add_enemy("FlyingEnemy03", x, -y)
    sim.enemies[0].radius = enemy["body"]["radius_u"]
    vx, vy = enemy["velocity_u_s"]
    sim.enemies[0].desired_velocity = vx, -vy
    gem, = perception["resources"]["gems"]["pins"]
    x, y = gem["xy_u"]
    sim.progression.gems.drop(x, -y, GemDrop(gem["value_raw"], "BlueGem"))

    reference = encoder.encode(live)
    produced = encoder.encode(ObservationV2(sim).observe())
    for group in ("weapons", "whip_geometry", "passives", "gems"):
        np.testing.assert_array_equal(encoder.view(reference, group), encoder.view(produced, group))
    np.testing.assert_array_equal(encoder.view(reference, "common")[0], encoder.view(produced, "common")[0])
    for name in ("phase_s", "hp", "hp_max", "level", "xp", "xp_next_raw", "facing_x", "last_move_x",
                 "last_move_y", "vx", "vy", "player_radius_u", "invulnerable", "magnet_radius_raw",
                 "might_raw", "area_raw", "armor_raw", "move_speed_raw"):
        np.testing.assert_allclose(field(encoder, reference, "global", name),
                                   field(encoder, produced, "global", name), rtol=1e-6)


def test_scalar_validity_region_zeros_and_partial_coverage():
    encoder = Encoder()
    live = load_live()
    perception = live["perception"]
    enemy = perception["enemies"][0]
    enemy.update(hp=0, in_camera=False, velocity_u_s=None, attack_power_raw=float("inf"))
    enemy["xy_u"][0] = 1e308
    enemy["xy_u"][1] = float("nan")
    empty_index = next(i for i in range(32) if i not in {c["index"] for c in perception["regions"]})
    vector = encoder.encode(live)
    assert np.isfinite(vector).all()
    assert field(encoder, vector, "common", "x") == (1, 1)
    for key in ("y", "vx", "vy", "attack_power_raw"):
        assert field(encoder, vector, "common", key) == (0, 0)
    assert field(encoder, vector, "common", "hp") == (0, 1)
    assert field(encoder, vector, "common", "in_camera") == (0, 1)
    assert field(encoder, vector, "regions", "enemy_count", empty_index) == (0, 1)
    assert field(encoder, vector, "regions", "nearest_u", empty_index) == (0, 0)
    assert encoder.view(vector, "regions")[empty_index, -1] == 0
    assert field(encoder, vector, "passives", "equipped") == (0, 1)
    assert encoder.view(vector, "passives")[0, -1] == 0

    perception["population"]["complete"] = False
    perception["resources"]["gems"].update(listed=None, complete=False, pins=[], positioned=0)
    perception["context"]["passives"] = None
    vector = encoder.encode(live)
    assert field(encoder, vector, "regions", "enemy_count", empty_index) == (0, 0)
    assert field(encoder, vector, "regions", "gem_count", empty_index) == (0, 0)
    assert field(encoder, vector, "global", "gems.positioned") == (0, 0)
    assert field(encoder, vector, "passives", "equipped") == (0, 0)


def test_weapon_timer_zero_unavailable_and_causal_value():
    encoder = Encoder()
    live = load_live()
    weapon = live["perception"]["context"]["weapons"][0]
    key = "whip_native_remaining_s"
    value, present = field(encoder, encoder.encode(live), "weapons", key)
    assert value > 0 and present == 1
    weapon[key] = None
    assert field(encoder, encoder.encode(live), "weapons", key) == (0, 0)
    live["base"]["weapons"][0]["remaining"] = {"seconds": 0, "origin": "observed", "method": "native_timer"}
    assert field(encoder, encoder.encode(live), "weapons", key) == (0, 1)
    live["base"]["weapons"][0]["remaining"]["origin"] = "estimated"
    assert field(encoder, encoder.encode(live), "weapons", key) == (0, 0)
