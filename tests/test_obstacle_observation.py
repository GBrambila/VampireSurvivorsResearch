from dataclasses import replace
from math import hypot
from pathlib import Path
from random import Random

import numpy as np
import pytest

from vs_sim.config import load_config
from vs_sim.obstacles import ObstacleMap
from vs_sim.research.encoder import Encoder
from vs_sim.research.observation import ObservationV2
from vs_sim.research.obstacle_observation import (
    OBSTACLE_DIRECTIONS, OBSTACLE_PROBE_STEP_U, OBSTACLE_RANGE_U, observe_obstacles, obstacle_values,
)
from vs_sim.rl import Action, discrete_direction
from vs_sim.sim import Simulation


CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture
def sim():
    return Simulation(load_config(CONFIG / "forest_rl_487s_fidelity_v2.json"), seed=17)


def _position(sim, cx, cy):
    ox, oy = sim.player.body_offset
    sim.player.x, sim.player.y = cx - ox, cy - oy


def _tick_distance(sim, tilemap, action, *, player=False):
    x, y = sim.player.x, sim.player.y
    dx, dy = discrete_direction(action)
    scale = OBSTACLE_PROBE_STEP_U / hypot(dx, dy)
    dx, dy = dx * scale, dy * scale
    steps = round(OBSTACLE_RANGE_U / OBSTACLE_PROBE_STEP_U)
    for step in range(steps):
        start = x + step * dx, y + step * dy
        end = x + (step + 1) * dx, y + (step + 1) * dy
        stop = tilemap.clip(*start, *end, sim.player.radius, sim.player.body_offset, player=player)
        if stop is not None and max(abs(a - b) for a, b in zip(stop, end, strict=True)) > 1e-10:
            return step * OBSTACLE_PROBE_STEP_U
    return OBSTACLE_RANGE_U


def test_swept_face_projection_matches_real_wall_resolution(sim):
    spec = sim.obstacles.spec
    ox, oy = spec.origin
    period = spec.cell_size * spec.cells_per_side
    cells = tuple(sim.obstacles.cells_in_window(ox, oy, ox + period, oy + period))
    shared = {cell[:2] for cell in spec.walls}
    exclusive = tuple(cell for cell in spec.player_walls if cell[:2] not in shared)
    maps = {name: ObstacleMap(replace(spec, walls=layer, player_walls=()))
            for name, layer in (("walls", spec.walls), ("player_wall", exclusive))}
    rng = Random(6649)
    for _ in range(110):
        x, y, _, _ = rng.choice(cells)
        offsets = (-.09, -.016, 0.0, .16, .32, .41, rng.uniform(-2, 2))
        _position(sim, x + rng.choice(offsets) + rng.randint(-5, 5) * period,
                  y + rng.choice(offsets) + rng.randint(-5, 5) * period)
        observation = observe_obstacles(sim)
        for name, tilemap in maps.items():
            expected = [_tick_distance(sim, tilemap, action) for action in OBSTACLE_DIRECTIONS]
            assert observation[name] == expected
        both = [_tick_distance(sim, sim.obstacles, action, player=True) for action in OBSTACLE_DIRECTIONS]
        assert list(map(min, zip(*[observation[k] for k in maps], strict=True))) == both


def test_clearance_sees_player_wall_opening_shared_cell_and_active_face(sim):
    spec = sim.obstacles.spec
    ox, oy = spec.origin
    size = spec.cell_size
    # As duas células ausentes são a abertura sul do perímetro.
    _position(sim, ox + 28 * size, oy + 48.8 * size)
    opening = observe_obstacles(sim)["player_wall"][Action.NORTH - 1]
    _position(sim, ox + 26.5 * size, oy + 48.8 * size)
    assert opening > 1.2
    assert observe_obstacles(sim)["player_wall"][Action.NORTH - 1] < .3

    _position(sim, ox + 52 * size - sim.player.radius, oy + 30.5 * size)
    side = observe_obstacles(sim)
    assert side["walls"][Action.EAST - 1] == 0.0
    assert side["player_wall"][Action.EAST - 1] == OBSTACLE_RANGE_U
    # O mesmo retângulo emite somente a face direita.
    sim.obstacles = ObstacleMap(replace(spec, walls=((52, 30, 8),), player_walls=()))
    assert observe_obstacles(sim)["walls"][Action.EAST - 1] == OBSTACLE_RANGE_U
    _position(sim, ox + 53 * size + sim.player.radius, oy + 30.5 * size)
    assert observe_obstacles(sim)["walls"][Action.WEST - 1] == 0.0


def test_v4_masks_and_preserves_v3_values_without_advancing_physics(sim, monkeypatch):
    pytest.importorskip("stable_baselines3")
    from vs_sim.research.obstacle_migration import global_columns

    old, new = Encoder(version=3), Encoder(version=4)
    legacy, added = global_columns(old, new)
    assert (old.shape, new.shape) == ((6200,), (6232,))
    observer = ObservationV2(sim, obstacle_clearance=True)
    ox, oy = sim.obstacles.spec.origin
    _position(sim, ox + 52 * .32 - sim.player.radius, oy + 30.5 * .32)
    before = sim.snapshot(), sim.rng.getstate()
    v3 = ObservationV2(sim, defensive_geometry=True).observe()
    raw = observer.observe()
    vector = new.encode(raw)
    previous = old.encode(v3)
    assert (sim.snapshot(), sim.rng.getstate()) == before
    for group in old.groups:
        current = new.view(vector, group)
        np.testing.assert_array_equal(current[:, legacy] if group == "global" else current, old.view(previous, group))
    fields = new.view(vector, "global")[0]
    assert fields[added[0]] == 0.0 and fields[added[16]] == 1.0
    assert fields[added[8]] == .5 and fields[added[24]] == 1.0

    raw["obstacle_clearance"]["walls"][0] = None
    unknown = new.view(new.encode(raw), "global")[0]
    assert unknown[added[0]] == unknown[added[16]] == 0.0
    monkeypatch.setattr(sim, "obstacles", None)
    masked = new.view(new.encode(observer.observe()), "global")[0]
    assert not masked[list(added)].any() and masked[-1] == 1.0
    with pytest.raises(ValueError, match="contrato"):
        new.encode(v3)


@pytest.mark.parametrize("value", [True, -1.0, float("nan"), OBSTACLE_RANGE_U + .1])
def test_obstacle_packet_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="Distâncias inválidas"):
        obstacle_values({"version": 1, "range_u": OBSTACLE_RANGE_U, "walls": [value] + [None] * 7})


def test_global_column_remapping_follows_names_masks_and_presence():
    pytest.importorskip("stable_baselines3")
    from vs_sim.research.obstacle_migration import global_columns

    source, destination = Encoder(version=3), Encoder(version=4)
    group = destination.groups["global"]
    destination.groups["global"] = replace(group, fields=group.fields[::-1])
    legacy, added = global_columns(source, destination)
    fields = len(group.fields)
    assert legacy[0] == fields - 1 and legacy[-1] == 2 * fields
    assert added[0] == 15 and added[16] == fields + 15
    with pytest.raises(ValueError, match="Somente a entrada global"):
        destination.groups["common"] = replace(destination.groups["common"], fields=group.fields)
        global_columns(source, destination)
