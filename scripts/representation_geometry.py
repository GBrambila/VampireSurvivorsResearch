"""Geometria e intervenções de observação exclusivas dos diagnósticos."""

from copy import copy
from dataclasses import replace

import numpy as np

from .diagnose_ppo import Fields
from vs_sim.research.encoder import _write
from vs_sim.research.geometry import ENEMY_GEOMETRY_FIELDS, EnemyGeometry
from vs_sim.research.observation import ObservationV2, PHYSICAL_REFERENCE_SPEED
from vs_sim.research.spatial_observation import BOSS_BY_TYPE
from vs_sim.rl import Action, discrete_direction
from vs_sim.validation import DT


ENEMIES = {"common": "enemies", "priority": "priority_enemies"}
GEOMETRY_FIELDS = tuple(name for name, _ in ENEMY_GEOMETRY_FIELDS)
HP_GROUPS = {"common": ("hp",), "priority": ("hp",),
             "regions": tuple(f"hp_bin_{i}" for i in range(9)) +
             tuple(f"hp.{name}" for name in ("samples", "min", "max", "sum", "mean"))}
HP_MODES = ("standard", "quantized")
WEAK_HP = 1.0


def zero_geometry(vector, encoder, columns):
    for group in ENEMIES:
        encoder.view(vector, group)[..., columns] = 0
    return vector


def geometry(observation, encoder):
    """Quatro valores normalizados e quatro máscaras, alinhados aos pins publicados."""
    perception = observation.get("perception") or {}
    geometry = EnemyGeometry(perception.get("context") or {})
    blocks = []
    for group, key in ENEMIES.items():
        block = np.zeros((encoder.groups[group].shape[0], 2 * len(GEOMETRY_FIELDS) + 1), dtype=np.float32)
        for row, pin in zip(block, perception.get(key) or []):
            _write(row, ENEMY_GEOMETRY_FIELDS, geometry.values(pin))
        blocks.append(block[:, :-1])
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
