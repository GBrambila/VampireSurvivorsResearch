"""Geometria derivada dos corpos e velocidades publicados na Observação v2."""

from math import hypot, isfinite


ENEMY_GEOMETRY_FIELDS = (("clearance_u", 0.1), ("relative_vx", 1.0), ("relative_vy", 1.0), ("closing_u_s", 1.0))
_UNKNOWN = (None, None)


def _finite(value) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _point(point) -> bool:
    return isinstance(point, (tuple, list)) and len(point) == 2 and all(map(_finite, point))


def _body(body) -> tuple[float, float, float] | None:
    body = body or {}
    if body.get("active") is not True:
        return None
    radius = body.get("radius_u")
    if body.get("shape") == "circle" and _finite(radius) and radius >= 0:
        return 0.0, 0.0, radius
    size = body.get("size_u")
    if body.get("shape") == "box" and _point(size) and min(size) > 0:
        return size[0] / 2, size[1] / 2, 0.0
    return None


def _clearance(x, y, player, enemy):
    # Distância assinada à soma de Minkowski dos corpos alinhados aos eixos.
    dx, dy = abs(x) - player[0] - enemy[0], abs(y) - player[1] - enemy[1]
    return hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0) - player[2] - enemy[2]


class EnemyGeometry:
    def __init__(self, context: dict):
        self.player_body = _body(context.get("body"))
        velocity = context.get("velocity_u_s")
        self.player_velocity = velocity if _point(velocity) else None

    def values(self, pin: dict) -> tuple:
        xy, velocity = pin.get("xy_u"), pin.get("velocity_u_s")
        position_known = _point(xy)
        distance = hypot(*xy) if position_known else 0.0
        body = _body(pin.get("body")) if position_known and self.player_body is not None else None
        clearance = _clearance(*xy, self.player_body, body) if body is not None else None
        relative = _UNKNOWN
        closing = None
        if self.player_velocity is not None and _point(velocity):
            relative = velocity[0] - self.player_velocity[0], velocity[1] - self.player_velocity[1]
            if distance > 1e-8:
                closing = -(xy[0] * relative[0] + xy[1] * relative[1]) / distance
        return clearance, *relative, closing
