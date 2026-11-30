"""Convenções espaciais e projeção aproximada dos círculos físicos."""

from __future__ import annotations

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


def _separate_candidates(left: tuple[Enemy, float, float], candidates: list[tuple[Enemy, float, float]],
                         clearance: float, half_relaxation: float, centered: bool) -> bool:
    first, ax, ay = left
    x, y, radius = first.x, first.y, first.radius
    changed = False
    for second, bx, by in candidates:
        same = second is first
        dx = (x if same else second.x) - x
        dy = (y if same else second.y) - y
        if centered:
            dx += bx - ax
            dy += by - ay
        distance_sq = dx * dx + dy * dy
        limit = (radius + second.radius) * clearance
        if distance_sq >= limit * limit:
            continue

        if distance_sq:
            distance = sqrt(distance_sq)
            scale = (limit - distance) * half_relaxation / distance
            shift_x, shift_y = dx * scale, dy * scale
        else:
            nx, ny = _COINCIDENT_NORMALS[(first.id + second.id) % 4]
            shift_x, shift_y = nx * limit * half_relaxation, ny * limit * half_relaxation
        x -= shift_x
        y -= shift_y
        if same:
            x += shift_x
            y += shift_y
        else:
            second.x += shift_x
            second.y += shift_y
        changed = True
    if changed:
        first.x, first.y = x, y
    return changed


def separate_enemies(enemies: list[Enemy], player: Player | None, config: SeparationSpec, *,
                     offsets: dict[int, tuple[float, float]] | None = None) -> None:
    """Aplica correções parciais locais, mantendo a trajetória do jogador."""
    # A maior soma de dois raios cabe na largura de uma célula.
    cell_size = 2 * max(enemy.radius for enemy in enemies)
    clearance = 1 - config.allowed_overlap
    half_relaxation = config.relaxation / 2
    centered = offsets is not None
    use_grid = cell_size > 0 and len(enemies) > 1
    entries = []
    if use_grid:
        entries = ([(enemy, *offsets[enemy.id]) for enemy in enemies] if centered
                   else [(enemy, 0.0, 0.0) for enemy in enemies])
    previous_cells = []
    neighborhoods = []
    for _ in range(config.iterations):
        changed = False
        if use_grid:
            if centered:
                cells = [(floor((enemy.x + ox) / cell_size), floor((enemy.y + oy) / cell_size))
                         for enemy, ox, oy in entries]
            else:
                cells = [(floor(enemy.x / cell_size), floor(enemy.y / cell_size)) for enemy in enemies]
            # Reutiliza a vizinhança somente se cada inimigo permanecer exatamente na mesma célula.
            if cells != previous_cells:
                grid = {}
                for cell, entry in zip(cells, entries, strict=True):
                    grid.setdefault(cell, []).append(entry)
                neighborhoods = []
                for (x, y), cell in grid.items():
                    adjacent = [other for dx, dy in _ADJACENT_CELLS
                                if (other := grid.get((x + dx, y + dy))) is not None]
                    neighborhoods.append((cell, adjacent))
                previous_cells = cells

            # Cada par é visitado uma vez por iteração, na ordem de inserção.
            for cell, neighbors in neighborhoods:
                for index, first in enumerate(cell[:-1], 1):
                    changed |= _separate_candidates(first, cell[index:], clearance, half_relaxation, centered)
                for adjacent in neighbors:
                    for first in cell:
                        changed |= _separate_candidates(first, adjacent, clearance, half_relaxation, centered)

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
