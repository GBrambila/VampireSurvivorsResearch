"""Distância livre local usando o corpo e as faces do mapa de colisão."""

from math import ceil, floor, hypot, isclose, isfinite

from ..obstacles import _BOTTOM, _EDGE_ROUNDING, _LEFT, _RIGHT, _TOP
from ..rl import Action, discrete_direction


OBSTACLE_DIRECTIONS = tuple(action for action in Action if action is not Action.IDLE)
OBSTACLE_LAYERS = ("walls", "player_wall")
OBSTACLE_PROBE_STEP_U = 0.9075 / 60
_STEPS = 128
OBSTACLE_RANGE_U = OBSTACLE_PROBE_STEP_U * _STEPS
OBSTACLE_FIELDS = tuple((f"obstacles.{layer}.{action.name.lower()}.free_u", OBSTACLE_RANGE_U)
                        for layer in OBSTACLE_LAYERS for action in OBSTACLE_DIRECTIONS)
_DELTAS = tuple((x * OBSTACLE_PROBE_STEP_U / hypot(x, y), y * OBSTACLE_PROBE_STEP_U / hypot(x, y))
                for x, y in map(discrete_direction, OBSTACLE_DIRECTIONS))
_UNKNOWN = (None,) * len(OBSTACLE_DIRECTIONS)


def _first_clipped_step(distance: float, along: float, across: float, low: float, high: float,
                        radius: float, phase: int, limit: int) -> int:
    # A face deve estar à frente do centro antigo e atrás da borda do destino.
    eps = _EDGE_ROUNDING
    if distance < -eps or distance >= radius + limit * along:
        return limit
    step = max(0, floor((distance - radius + eps) / along))
    # Mesmos intervalos transversais de _clip_axis. Em Y o X já avançou.
    low += eps - radius
    high += radius - eps
    if across > 0:
        step = max(step, ceil(low / across) - phase)
    elif across < 0:
        step = max(step, floor(high / across) + 1 - phase)
    position = (step + phase) * across
    if step < limit and step * along <= distance + eps and low <= position < high:
        return step
    return limit


def observe_obstacles(sim) -> dict | None:
    obstacles = sim.obstacles
    if obstacles is None:
        return None
    x, y = sim.player.body_center
    radius = sim.player.radius
    reach = OBSTACLE_RANGE_U + radius
    size = obstacles.spec.cell_size
    steps = [[_STEPS] * len(_DELTAS) for _ in OBSTACLE_LAYERS]
    for xmin, ymin, faces, player_only in obstacles.cells_in_window(x - reach, y - reach, x + reach, y + reach):
        left, top = xmin - x, ymin - y
        right, bottom = left + size, top + size
        row = steps[player_only]
        for index, (dx, dy) in enumerate(_DELTAS):
            limit = row[index]
            if dx and faces & (_LEFT if dx > 0 else _RIGHT):
                limit = _first_clipped_step(left if dx > 0 else -right, abs(dx), dy, top, bottom, radius, 0, limit)
            if dy and faces & (_TOP if dy > 0 else _BOTTOM):
                limit = _first_clipped_step(top if dy > 0 else -bottom, abs(dy), dx, left, right, radius, 1, limit)
            row[index] = limit
    return {"version": 1, "range_u": OBSTACLE_RANGE_U,
            **{layer: [n * OBSTACLE_PROBE_STEP_U for n in values]
               for layer, values in zip(OBSTACLE_LAYERS, steps, strict=True)}}


def obstacle_values(probe: dict | None) -> tuple:
    if probe is None:
        return _UNKNOWN * len(OBSTACLE_LAYERS)
    if (not isinstance(probe, dict) or type(probe.get("version")) is not int or probe["version"] != 1
            or type(probe.get("range_u")) not in (int, float)
            or not isclose(probe["range_u"], OBSTACLE_RANGE_U, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Versão ou alcance incompatível para as distâncias de obstáculos")
    result = []
    for layer in OBSTACLE_LAYERS:
        values = probe.get(layer)
        if values is None:
            result.extend(_UNKNOWN)
            continue
        if (not isinstance(values, (tuple, list)) or len(values) != len(_UNKNOWN)
                or any(value is not None and (
                    type(value) not in (int, float) or not 0 <= value <= OBSTACLE_RANGE_U + 1e-9
                    or not isfinite(value)
                ) for value in values)):
            raise ValueError(f"Distâncias inválidas para {layer}")
        result.extend(values)
    return tuple(result)
