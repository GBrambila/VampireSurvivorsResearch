"""Colisão local com as células de um mapa periódico."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from typing import Iterator


_TOP, _BOTTOM, _LEFT, _RIGHT = 1, 2, 4, 8
_EDGE_ROUNDING = 1e-10


@dataclass(frozen=True)
class ObstacleTileSpec:
    origin: tuple[float, float]
    cell_size: float
    cells_per_side: int
    walls: tuple[tuple[int, int, int], ...]
    player_walls: tuple[tuple[int, int, int], ...]

    def __post_init__(self) -> None:
        if (len(self.origin) != 2 or not all(map(isfinite, self.origin))
                or not isfinite(self.cell_size) or self.cell_size <= 0
                or type(self.cells_per_side) is not int or self.cells_per_side < 1):
            raise ValueError("Geometria inválida em forest_obstacles")
        for cells in (self.walls, self.player_walls):
            seen = set()
            for x, y, faces in cells:
                if (any(type(value) is not int for value in (x, y, faces))
                        or not (0 <= x < self.cells_per_side and 0 <= y < self.cells_per_side)
                        or not 0 <= faces <= 15 or (x, y) in seen):
                    raise ValueError("Célula inválida ou duplicada em forest_obstacles")
                seen.add((x, y))


def _collision_tables(side: int, cells: tuple[tuple[int, int, int], ...]) -> tuple[bytes, bytes, bytes]:
    horizontal, vertical, nearby = (bytearray(side * side) for _ in range(3))
    for x, y, faces in cells:
        horizontal[y * side + x] |= faces
        vertical[x * side + y] |= ((faces & (_TOP | _BOTTOM)) << 2) | ((faces & (_LEFT | _RIGHT)) >> 2)
        if faces:
            for row in range(y - 1, y + 2):
                for col in range(x - 1, x + 2):
                    nearby[(row % side) * side + col % side] = 1
    return bytes(horizontal), bytes(vertical), bytes(nearby)


def _clip_axis(table: bytes, side: int, size: float, start: float, target: float,
               transverse: float, radius: float) -> float:
    if start == target:
        return target
    if target > start:
        step, face = 1, _LEFT
        first = ceil((start - _EDGE_ROUNDING) / size)
        last = min(floor((target + radius) / size), first + side - 1)
        edge_offset, padding = 0, -radius
    else:
        step, face = -1, _RIGHT
        first = floor((start + _EDGE_ROUNDING) / size) - 1
        last = max(ceil((target - radius) / size) - 1, first - side + 1)
        edge_offset, padding = 1, radius
    row_start = floor((transverse - radius + _EDGE_ROUNDING) / size)
    row_end = floor((transverse + radius - _EDGE_ROUNDING) / size)
    for col in range(first, last + step, step):
        cell = col % side
        for row in range(row_start, min(row_end + 1, row_start + side)):
            if table[(row % side) * side + cell] & face:
                return (col + edge_offset) * size + padding
    return target


class ObstacleMap:
    def __init__(self, spec: ObstacleTileSpec) -> None:
        self.spec = spec
        self._player = _collision_tables(spec.cells_per_side, spec.walls + spec.player_walls)
        self._enemy = _collision_tables(spec.cells_per_side, spec.walls)
        shared = {(x, y) for x, y, _ in spec.walls}
        self._visible = ((False, spec.walls), (True, tuple(cell for cell in spec.player_walls if cell[:2] not in shared)))

    def clip(self, x0: float, y0: float, x: float, y: float, radius: float, offset: tuple[float, float],
             *, player: bool = False) -> tuple[float, float] | None:
        """Devolve a âncora corrigida quando o AABB do corpo cruza uma face."""
        if x == x0 and y == y0:
            return None
        spec = self.spec
        size, side = spec.cell_size, spec.cells_per_side
        ox, oy = offset
        tx, ty = spec.origin
        sx, sy = x0 + ox - tx, y0 + oy - ty
        dx, dy = x - x0, y - y0
        columns, rows, nearby = self._player if player else self._enemy
        slack = size - radius
        if (-slack <= dx <= slack and -slack <= dy <= slack
                and not nearby[(floor(sy / size) % side) * side + floor(sx / size) % side]):
            return None
        ex, ey = sx + dx, sy + dy
        cx = _clip_axis(columns, side, size, sx, ex, sy, radius)
        cy = _clip_axis(rows, side, size, sy, ey, cx, radius)
        if cx == ex and cy == ey:
            return None
        return (x if cx == ex else x0 + (cx - sx), y if cy == ey else y0 + (cy - sy))

    def cells_in_window(self, left: float, top: float, right: float, bottom: float
                        ) -> Iterator[tuple[float, float, int, bool]]:
        """Enumera cantos mínimos, faces e categoria das células na região pedida."""
        spec = self.spec
        ox, oy = spec.origin
        size = spec.cell_size
        period = size * spec.cells_per_side
        for row in range(floor((top - oy) / period), floor((bottom - oy) / period) + 1):
            for col in range(floor((left - ox) / period), floor((right - ox) / period) + 1):
                for player_only, cells in self._visible:
                    for x, y, faces in cells:
                        xmin, ymin = ox + col * period + x * size, oy + row * period + y * size
                        if xmin < right and xmin + size > left and ymin < bottom and ymin + size > top:
                            yield xmin, ymin, faces, player_only

    def visible_cells(self, left: float, top: float, right: float, bottom: float
                      ) -> Iterator[tuple[float, float, float, bool]]:
        """Enumera retângulos ocupados na região pedida, em coordenadas do simulador."""
        size = self.spec.cell_size
        for x, y, _, player_only in self.cells_in_window(left, top, right, bottom):
            yield x, y, size, player_only
