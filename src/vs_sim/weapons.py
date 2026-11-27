from __future__ import annotations

from math import ulp
from operator import attrgetter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .sim import Enemy, Simulation


def nearest_targets(sim: Simulation) -> tuple[Enemy, ...]:
    px, py = sim.player.x, sim.player.y
    best = None
    distance_limit = sim.cfg.weapon_range * sim.cfg.weapon_range
    for enemy in sim.enemies:
        dx, dy = enemy.x - px, enemy.y - py
        distance = dx * dx + dy * dy
        if distance <= distance_limit and (
            best is None or distance < distance_limit or enemy.id < best.id
        ):
            best = enemy
            distance_limit = distance
    return (best,) if best is not None else ()


def _rectangle_contains_center(
    forward: float, lateral: float, length: float, half_width: float, margin: float
) -> bool:
    return -margin <= forward <= length + margin and abs(lateral) <= half_width + margin


def directional_targets(sim: Simulation) -> tuple[Enemy, ...]:
    """Seleciona centros no retângulo frontal e retorna os alvos por ID."""
    return _area_targets(sim, *sim.player.facing)


def horizontal_targets(sim: Simulation) -> tuple[Enemy, ...]:
    return _area_targets(sim, sim.player.horizontal_facing, 0.0)


def _area_targets(
    sim: Simulation, forward_x: float, forward_y: float
) -> tuple[Enemy, ...]:
    px, py = sim.player.x, sim.player.y
    length = sim.cfg.weapon_range
    half_width = sim.cfg.weapon_area_width / 2
    # Absorve o arredondamento das projeções, especialmente nas diagonais.
    margin = 4 * ulp(max(length, half_width))
    targets = []
    for enemy in sim.enemies:
        dx, dy = enemy.x - px, enemy.y - py
        forward = dx * forward_x + dy * forward_y
        lateral = dy * forward_x - dx * forward_y
        if _rectangle_contains_center(forward, lateral, length, half_width, margin):
            targets.append(enemy)
    if len(targets) > 1:
        targets.sort(key=attrgetter("id"))
    return tuple(targets)


TARGET_SELECTORS = {
    "nearest": nearest_targets,
    "directional_area": directional_targets,
    "horizontal_area": horizontal_targets,
}
