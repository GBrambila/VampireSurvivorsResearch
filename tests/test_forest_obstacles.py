from dataclasses import replace
from pathlib import Path

import pytest

from vs_sim.config import load_config, parse_config, read_config_data
from vs_sim.obstacles import ObstacleMap
from vs_sim.research.observation import ObservationV2
from vs_sim.sim import Simulation
from vs_sim.spatial import experimental_to_world


CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG / "forest_rl_487s_fidelity_v2.json")


def _isolated(config) -> Simulation:
    return Simulation(replace(config, waves=(), encounter=None, separation=None))


@pytest.mark.parametrize("tx,ty", [(0, 0), (-120, 47), (4, -192)])
@pytest.mark.parametrize("dx,dy", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_wall_faces_repeat_and_block_both_groups(config, tx, ty, dx, dy):
    spec = config.forest_obstacles
    assert len(spec.walls) == 22 and len(spec.player_walls) == 24
    obstacles = ObstacleMap(spec)
    ox, oy = spec.origin
    cell = spec.cell_size
    period = cell * spec.cells_per_side
    cx, cy = ox + 46.5 * cell + tx * period, oy + 8.5 * cell + ty * period
    start_x, start_y = cx - dx * .29, cy - dy * .29
    end = cx + dx, cy + dy
    stop = cx - dx * (.16 + .09), cy - dy * (.16 + .09)
    for player in (False, True):
        assert obstacles.clip(start_x, start_y, *end, .09, (0, 0), player=player) == pytest.approx(stop)
    assert list(obstacles.visible_cells(cx - .2, cy - .2, cx + .2, cy + .2)) == [
        pytest.approx((cx - .16, cy - .16, cell, False)),
    ]


@pytest.mark.parametrize(
    "frame,before,velocity,dt,after",
    [
        (1857, (7.599992, -15.020413), (.64169943, -.64169943), .016666802, (7.599992, -15.031109)),
        (1928, (7.9640594, -15.520007), (.64169943, .64169943), .016683403, (7.9747653, -15.520007)),
        (3431, (14.87693, -23.01999), (.64169943, -.64169943), .01665, (14.887614, -23.01999)),
        (11853, (28.079992, -56.33392), (.64169943, -.64169943), .01665, (28.079992, -56.344604)),
    ],
)
def test_player_wall_slide_matches_jev_single_steps(config, frame, before, velocity, dt, after):
    # InputReplay da coleta 204320, com a âncora de início da partida removida.
    sim = _isolated(config)
    ox, oy = sim.obstacles.spec.origin
    x, y = experimental_to_world(*before)
    vx, vy = experimental_to_world(*velocity)
    sim.player.x, sim.player.y = x + ox, y + oy
    sim.step((vx / sim.player.speed, vy / sim.player.speed), dt)
    x, y = experimental_to_world(*after)
    assert (sim.player.x, sim.player.y) == pytest.approx((x + ox, y + oy), abs=3e-5), frame
    assert len(sim.wall_blocked_sides) == 1
    observed = ObservationV2(sim).observe()
    assert observed["base"]["player"]["blocked_sides"] == list(sim.wall_blocked_sides)
    assert observed["base"]["environment"]["solid_bodies"] is None
    assert 0 in observed["perception"]["context"]["velocity_u_s"]
    sim.reset(321)
    assert sim.wall_blocked_sides == ()


@pytest.mark.parametrize("wall_col,wall_row,blocks_enemy", [(46, 8, True), (24, 46, False), (52, 30, True)])
def test_enemy_movement_uses_its_body_and_only_the_walls_layer(config, wall_col, wall_row, blocks_enemy):
    sim = _isolated(config)
    tx, ty = sim.obstacles.spec.origin
    edge, y = tx + wall_col * .32, ty + (wall_row + .5) * .32
    sim.player.x, sim.player.y = edge + .8, y
    sim._add_enemy("FlyingEnemy03", 0, 0)
    enemy, = sim.enemies
    enemy.radius, enemy.speed = .108, .6
    ox, oy = enemy.body_offset
    enemy.x, enemy.y = edge - enemy.radius - .002 - ox, y - oy
    sim.player.y = enemy.y
    sim.advance_ticks((0, 0), 3)
    expected_center = edge - enemy.radius + (-.002 + .6 * 3 / 60 if not blocks_enemy else 0)
    assert enemy.body_center[0] == pytest.approx(expected_center)
    assert enemy.desired_velocity[0] > 0
    if blocks_enemy:
        assert enemy.applied_velocity[0] == pytest.approx(0)


def test_contact_push_cannot_put_enemy_through_wall(config):
    sim = _isolated(config)
    ox, oy = sim.obstacles.spec.origin
    edge, cy = ox + 46 * .32, oy + 8.5 * .32
    sim._add_enemy("FlyingEnemy03", 0, 0)
    enemy, = sim.enemies
    enemy.radius, enemy.speed = .108, 0
    ex, ey = enemy.body_offset
    enemy.x, enemy.y = edge - enemy.radius - ex, cy - ey
    px, py = sim.player.body_offset
    sim.player.x, sim.player.y = edge - enemy.radius - .1 - px, cy - py
    sim.step()
    assert [event.kind for event in sim.combat_events] == ["contact_damage"]
    assert sim.player.hp < sim.player.max_hp
    assert enemy.body_center[0] == pytest.approx(edge - enemy.radius)


def test_space_in_player_wall_enclosure_and_shared_cell_visual_category(config):
    walls = ObstacleMap(config.forest_obstacles)
    ox, oy = walls.spec.origin
    # Porta de duas células ao sul da estrutura maior.
    x, y = ox + 28 * .32, oy + 48.8 * .32
    assert walls.clip(x, y, x, y - .9, .09, (0, 0), player=True) is None
    cx, cy = ox + 52.5 * .32, oy + 30.5 * .32
    assert [cell[-1] for cell in walls.visible_cells(cx - .1, cy - .1, cx + .1, cy + .1)] == [False]


def test_long_walk_and_return_preserve_local_tiles_in_negative_coordinates(config):
    sim = _isolated(config)
    spec = sim.obstacles.spec
    period = spec.cells_per_side * spec.cell_size
    sim.player.x = spec.origin[0] - 4 * period
    sim.player.y = spec.origin[1] + 22.5 * spec.cell_size
    x, y = sim.player.x, sim.player.y
    before = list(sim.obstacles.visible_cells(x - 4.05, y - 2.28, x + 4.05, y + 2.28))
    assert before
    sim.advance_ticks((1, 0), 2800)
    assert sim.player.x > x + 2 * period
    sim.advance_ticks((-1, 0), 2800)
    assert (sim.player.x, sim.player.y) == pytest.approx((x, y))
    x, y = sim.player.x, sim.player.y
    after = list(sim.obstacles.visible_cells(x - 4.05, y - 2.28, x + 4.05, y + 2.28))
    assert after == before


def test_viewer_draws_the_physics_cell_on_an_offscreen_surface(config):
    pygame = pytest.importorskip("pygame")
    from vs_sim.viewer import _draw_obstacles

    walls = ObstacleMap(config.forest_obstacles)
    ox, oy = walls.spec.origin
    cx, cy = ox + 52.5 * .32, oy + 30.5 * .32
    surface = pygame.Surface((80, 80))
    world_to_screen = lambda x, y: (round(40 + (x - cx) * 100), round(40 + (y - cy) * 100))
    _draw_obstacles(pygame, surface, walls, world_to_screen, (cx, cy), (.8, .8))
    assert surface.get_at((40, 40))[:3] == (41, 60, 65)
    assert surface.get_at((60, 40))[:3] == (0, 0, 0)


def test_obstacle_profile_is_self_contained_and_preserves_legacy_observation():
    baseline = read_config_data(CONFIG / "forest_rl_487s_whip_relocation_v1.json")
    raw = read_config_data(CONFIG / "forest_rl_487s_obstacles_v1.json")
    field = raw.pop("forest_obstacles")
    assert field["version"] == 1 and raw == baseline
    old_sim = Simulation(parse_config(baseline))
    assert old_sim.obstacles is None and ObservationV2(old_sim).observe()["base"]["player"]["blocked_sides"] is None
    with pytest.raises(ValueError, match="forest_obstacles"):
        parse_config(raw | {"forest_obstacles": field | {"version": 3}})
    with pytest.raises(ValueError, match="forest_obstacles"):
        parse_config(raw | {"forest_obstacles": field | {"walls": [[64, 0, 15]]}})
