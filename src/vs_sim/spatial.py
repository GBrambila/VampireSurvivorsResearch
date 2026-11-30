"""Convenções espaciais e projeção aproximada dos círculos físicos."""

from __future__ import annotations

from collections import defaultdict
from math import floor, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import SeparationSpec
    from .sim import Enemy, Player


def experimental_to_world(x: float, y: float) -> tuple[float, float]:
    """Converte +Y para cima dos dados experimentais em +Y para baixo."""
    return x, -y


def body_offset(radius: float, samples: tuple[tuple[float, float, float], ...]) -> tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    lo, x, y = samples[0]
    if radius > lo:
        for hi, next_x, next_y in samples[1:]:
            if radius <= hi:
                t = (radius - lo) / (hi - lo)
                return x + t * (next_x - x), y + t * (next_y - y)
            lo, x, y = hi, next_x, next_y
    return x, y


_ADJACENT_CELLS = ((0, 1), (1, -1), (1, 0), (1, 1))
_COINCIDENT_NORMALS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))


def _separate_pair(first: Enemy, second: Enemy, clearance: float, half_relaxation: float,
                   offsets: dict[int, tuple[float, float]] | None) -> bool:
    dx = second.x - first.x
    dy = second.y - first.y
    if offsets is not None:
        ax, ay = offsets[first.id]
        bx, by = offsets[second.id]
        dx += bx - ax
        dy += by - ay
    distance_sq = dx * dx + dy * dy
    limit = (first.radius + second.radius) * clearance
    if distance_sq >= limit * limit:
        return False

    if distance_sq:
        distance = sqrt(distance_sq)
        scale = (limit - distance) * half_relaxation / distance
        shift_x, shift_y = dx * scale, dy * scale
    else:
        nx, ny = _COINCIDENT_NORMALS[(first.id + second.id) % 4]
        shift_x, shift_y = nx * limit * half_relaxation, ny * limit * half_relaxation
    first.x -= shift_x
    first.y -= shift_y
    second.x += shift_x
    second.y += shift_y
    return True


def separate_enemies(enemies: list[Enemy], player: Player | None, config: SeparationSpec, *,
                     offsets: dict[int, tuple[float, float]] | None = None) -> None:
    """Aplica correções parciais locais, mantendo a trajetória do jogador."""
    # A maior soma de dois raios cabe na largura de uma célula.
    cell_size = 2 * max(enemy.radius for enemy in enemies)
    clearance = 1 - config.allowed_overlap
    half_relaxation = config.relaxation / 2
    for _ in range(config.iterations):
        changed = False
        if cell_size > 0 and len(enemies) > 1:
            grid: dict[tuple[int, int], list[Enemy]] = defaultdict(list)
            for enemy in enemies:
                x, y = enemy.x, enemy.y
                if offsets is not None:
                    ox, oy = offsets[enemy.id]
                    x, y = x + ox, y + oy
                grid[floor(x / cell_size), floor(y / cell_size)].append(enemy)

            # Cada par é visitado uma vez por iteração, na ordem de inserção.
            for (cell_x, cell_y), cell in grid.items():
                for index, first in enumerate(cell):
                    for second in cell[index + 1:]:
                        changed |= _separate_pair(first, second, clearance, half_relaxation, offsets)
                for offset_x, offset_y in _ADJACENT_CELLS:
                    adjacent = grid.get((cell_x + offset_x, cell_y + offset_y))
                    if adjacent is not None:
                        for first in cell:
                            for second in adjacent:
                                changed |= _separate_pair(first, second, clearance, half_relaxation, offsets)

        if player is None:
            if not changed:
                break
            continue
        for enemy in enemies:
            dx = enemy.x - player.x
            dy = enemy.y - player.y
            distance_sq = dx * dx + dy * dy
            limit = (enemy.radius + player.radius) * clearance
            if distance_sq >= limit * limit:
                continue
            if distance_sq:
                distance = sqrt(distance_sq)
                scale = (limit - distance) * config.relaxation / distance
                enemy.x += dx * scale
                enemy.y += dy * scale
            else:
                nx, ny = _COINCIDENT_NORMALS[enemy.id % 4]
                enemy.x += nx * limit * config.relaxation
                enemy.y += ny * limit * config.relaxation
            changed = True

        if not changed:
            break


def resolve_player_contact(enemy: Enemy, dx: float, dy: float, radius: float, slop: float) -> bool:
    """Aceita o contato antes do ajuste e afasta o inimigo pela normal."""
    distance_sq = dx * dx + dy * dy
    if distance_sq > radius * radius * (1.0 + 1e-12):
        return False
    if distance_sq:
        distance = sqrt(distance_sq)
        shift = (radius + slop - distance) / distance
        enemy.x += dx * shift
        enemy.y += dy * shift
    else:
        nx, ny = _COINCIDENT_NORMALS[enemy.id % 4]
        enemy.x += nx * (radius + slop)
        enemy.y += ny * (radius + slop)
    return True
