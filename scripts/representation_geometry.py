"""Geometria e intervenções de observação exclusivas dos diagnósticos."""

from copy import copy
from dataclasses import replace
from math import hypot, isfinite

import numpy as np

from .diagnose_ppo import Fields
from vs_sim.research.observation import ObservationV2, PHYSICAL_REFERENCE_SPEED
from vs_sim.research.spatial_observation import BOSS_BY_TYPE
from vs_sim.rl import Action, discrete_direction
from vs_sim.validation import DT


ENEMIES = {"common": "enemies", "priority": "priority_enemies"}
GEOMETRY_FIELDS = ("clearance_u", "relative_vx", "relative_vy", "closing_u_s")
GEOMETRY_SCALES = (0.1, 1.0, 1.0, 1.0)
HP_GROUPS = {"common": ("hp",), "priority": ("hp",),
             "regions": tuple(f"hp_bin_{i}" for i in range(9)) +
             tuple(f"hp.{name}" for name in ("samples", "min", "max", "sum", "mean"))}
HP_MODES = ("standard", "quantized")
WEAK_HP = 1.0


def _point(point):
    return (isinstance(point, (tuple, list)) and len(point) == 2
            and all(type(x) in (float, int) and isfinite(x) for x in point))


def _body(body):
    body = body or {}
    if body.get("active") is not True:
        return None
    radius = body.get("radius_u")
    if body.get("shape") == "circle" and type(radius) in (int, float) and isfinite(radius) and radius >= 0:
        return 0.0, 0.0, radius
    size = body.get("size_u")
    if body.get("shape") == "box" and _point(size) and min(size) > 0:
        return size[0] / 2, size[1] / 2, 0.0
    return None


def _clearance(x, y, player, enemy):
    # Distância assinada à soma de Minkowski: caixa, círculo ou caixa arredondada.
    dx, dy = abs(x) - player[0] - enemy[0], abs(y) - player[1] - enemy[1]
    return hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0) - player[2] - enemy[2]


def geometry(observation, encoder):
    """Quatro valores normalizados e quatro máscaras, alinhados aos pins publicados."""
    perception = observation.get("perception") or {}
    context = perception.get("context") or {}
    player, player_velocity = _body(context.get("body")), context.get("velocity_u_s")
    blocks = []
    for group, key in ENEMIES.items():
        block = np.zeros((encoder.groups[group].shape[0], 2 * len(GEOMETRY_FIELDS)), dtype=np.float32)
        for row, pin in zip(block, perception.get(key) or []):
            xy, enemy = pin.get("xy_u"), _body(pin.get("body"))
            rel = None
            velocity = pin.get("velocity_u_s")
            if _point(velocity) and _point(player_velocity):
                rel = velocity[0] - player_velocity[0], velocity[1] - player_velocity[1]
            distance = hypot(*xy) if _point(xy) else 0.0
            values = (_clearance(*xy, player, enemy) if _point(xy) and player and enemy else None,
                      *(rel if rel is not None else (None, None)),
                      -(xy[0] * rel[0] + xy[1] * rel[1]) / distance if rel is not None and distance > 1e-8 else None)
            for i, (value, scale) in enumerate(zip(values, GEOMETRY_SCALES, strict=True)):
                if value is not None and isfinite(value):
                    row[i], row[i + len(GEOMETRY_FIELDS)] = value / (abs(value) + scale), 1.0
        blocks.append(block)
    return np.concatenate(blocks)


DIRECTIONS = np.array([discrete_direction(a) for a in Action], dtype=np.float64)
DIRECTIONS[:, 1] *= -1
DIRECTIONS /= np.maximum(1, np.linalg.norm(DIRECTIONS, axis=1, keepdims=True))


def geometric_scores(vector, encoder, spec):
    """Referência cinemática. Retorna risco ranqueável e folga prevista para as nove ações."""
    state = encoder.view(vector, "global")[0]
    context = Fields(spec["global"], ("player_radius_u", "move_speed_raw"))
    radius, speed_scale = context.raw(state)
    valid_radius, valid_speed = context.valid(state)
    if not valid_radius:
        return np.zeros(len(Action)), None
    action_velocity = DIRECTIONS * PHYSICAL_REFERENCE_SPEED * (speed_scale if valid_speed else 1.0)
    pins = np.concatenate([encoder.view(vector, group) for group in ENEMIES])
    fields = Fields(spec["common"], ("x", "y", "vx", "vy", "radius_u", "body_circle", "body_active"))
    valid = (pins[:, -1] > 0) & fields.valid(pins).all(axis=1)
    bodies = fields.raw(pins[valid])
    bodies = bodies[(bodies[:, 5] > 0) & (bodies[:, 6] > 0)]
    if not len(bodies):
        return np.zeros(len(Action)), None
    starts = bodies[:, None, :2]
    paths = (bodies[:, None, 2:4] - action_velocity) * (4 * DT)
    position = np.clip(-(starts * paths).sum(axis=-1) / np.maximum((paths * paths).sum(axis=-1), 1e-16), 0, 1)
    gap = (np.linalg.norm(starts + position[..., None] * paths, axis=-1) - bodies[:, 4:5] - radius).min(axis=0)
    return 1 / (1 + np.exp(np.clip(gap / 0.03, -60, 60))), gap


def _hp(enemy, kind):
    hp = enemy.hp
    if kind == "standard":
        return 0.5 if BOSS_BY_TYPE.get(enemy.experimental_id) is False and 0 < hp <= WEAK_HP else hp
    if hp <= 0:
        return hp
    return (0.1 if hp <= 0.25 else 0.5 if hp <= 1 else 2.0 if hp <= 5 else 20.0)


def hp_projection(episode, encoder, kind):
    """Refaz o censo sobre uma cópia de leitura, com a população inteira e a cota original."""
    sim = copy(episode.sim)
    sim.enemies = [replace(e, hp=value) if (value := _hp(e, kind)) != e.hp else e for e in sim.enemies]
    return encoder.encode(ObservationV2(sim, episode.settings.observation).observe(episode.decisions))


def hp_layout(spec):
    return {group: Fields(spec[group], fields) for group, fields in HP_GROUPS.items()}


def hp_patch(vector, encoder, layout):
    return np.concatenate([encoder.view(vector, group)[..., fields.columns].reshape(*vector.shape[:-1], -1)
                           for group, fields in layout.items()], axis=-1)


def apply_hp_patch(output, encoder, layout, patch, scope):
    offset = 0
    for group, fields in layout.items():
        rows = encoder.view(output, group)
        size = rows.shape[-2] * len(fields.columns)
        if scope == "both" or (group == "regions") == (scope == "regional"):
            rows[..., fields.columns] = patch[..., offset:offset + size].reshape(*rows.shape[:-1], len(fields.columns))
        offset += size


def mask_fields(vector, encoder, group, names):
    spec = encoder.specification()["groups"][group]
    fields = Fields(spec, names)
    rows = encoder.view(vector, group)
    rows[..., fields.columns] = 0
    rows[..., fields.width + np.array(fields.columns)] = 0


def type_edit(output, encoder, standard=False):
    for group in ("common",) if standard else ENEMIES:
        spec = encoder.specification()["groups"][group]
        names = tuple(item["name"] for item in spec["fields"] if item["name"].startswith("type_"))
        fields = Fields(spec, names)
        pins = encoder.view(output, group)
        if standard:
            known = (pins[..., -1] > 0) & fields.valid(pins).all(axis=-1)
            for name, column in zip(names, fields.columns, strict=True):
                pins[..., column][known] = name == "type_2"
        else:
            mask_fields(output, encoder, group, names)
