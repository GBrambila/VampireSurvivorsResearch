"""Encoder determinístico do JSON v2. Depende do contrato e do NumPy."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .contract import (
    DEFENSIVE_OBSERVATION_CONTRACT, DEFENSIVE_OBSERVATION_KIND, ENEMY_STATS, ENEMY_TYPES,
    GEM_NEIGHBORS, HP_EDGES, MODIFIER_FIELDS, OBSERVATION_CONTRACT, OBSTACLE_OBSERVATION_CONTRACT,
    OBSTACLE_OBSERVATION_SCHEMA_VERSION,
    PASSIVE_TYPES, PRIORITY_CAP, REGION_COUNT, WHIP_TYPE,
)
from .geometry import ENEMY_GEOMETRY_FIELDS, EnemyGeometry
from .obstacle_observation import OBSTACLE_FIELDS, obstacle_values


ENCODER_VERSION = 1
GEOMETRY_ENCODER_VERSION = 2
DEFENSIVE_ENCODER_VERSION = 3
OBSTACLE_ENCODER_VERSION = 4
SPACE_SCALE = 4.65

# None significa identidade com recorte para [-1, 1], usada para flags e face.
_PLAYER = (("hp", 120), ("hp_max", 120), ("hp_fraction", None), ("level", 10), ("xp", 50),
           ("xp_next_raw", 50), ("facing_x", None))
_POPULATION = (("listed", 32), ("positioned", 32), ("in_camera", 32), ("in_detail", 32), ("far", 32),
               ("boss_classified", 32), ("common_eligible", 32), ("common_published", 32),
               ("common_cap_omitted", 32), ("priority_eligible", 4), ("priority_published", 4),
               ("priority_cap_omitted", 4), ("property_samples", 32))
_LOOT = (("listed", 24), ("positioned", 24), ("eligible", 24), ("outside", 24), ("omitted", 24))
_GLOBAL = (
    ("v2_observed", None), ("phase_s", 60), *_PLAYER, ("last_move_x", None), ("last_move_y", None),
    ("vx", 1), ("vy", 1), ("player_radius_u", 0.1), ("invulnerable", None), ("magnet_radius_raw", 30),
    ("near_radius", SPACE_SCALE), ("mid_radius", SPACE_SCALE), ("detail_radius", SPACE_SCALE),
    ("camera_width", 8.1), ("camera_height", 4.56), ("scan_complete", None), *_POPULATION,
    *((f"property_valid.{key}", 32) for key in ENEMY_STATS),
    ("gems_available", None), ("gems_complete", None), *((f"gems.{name}", scale) for name, scale in _LOOT),
    *((name, 1) for name in MODIFIER_FIELDS), ("weapons_available", None),
    ("passives_available", None), ("passives_listed", 4),
)
_ENEMY = (
    ("x", SPACE_SCALE), ("y", SPACE_SCALE), ("distance_u", SPACE_SCALE), ("in_camera", None),
    ("vx", 1), ("vy", 1), ("hp", 5), ("attack_power_raw", 5),
    ("body_active", None), ("body_circle", None), ("radius_u", 0.1), ("width_u", 0.2), ("height_u", 0.2),
    ("boss", None), *((f"type_{kind}", None) for kind in ENEMY_TYPES), ("type_other", None),
)
_CATEGORIES = (*ENEMY_TYPES, "other")
_CATEGORY_FLAGS = {kind: tuple(kind == field for field in _CATEGORIES) for kind in _CATEGORIES}
_UNKNOWN_CATEGORY = (None,) * len(_CATEGORIES)
_REGION_STATS = (*ENEMY_STATS, "gem_value_raw")
_MOMENTS = ("samples", "min", "max", "sum", "mean")
_UNKNOWN_MOMENTS = (None,) * len(_MOMENTS)
_REGION_COUNTS = (("enemy_count", 16), ("camera_count", 16), ("boss_samples", 16), ("boss_count", 4))
_REGION = (
    *_REGION_COUNTS, ("nearest_u", SPACE_SCALE), ("gem_count", 16),
    *((f"hp_bin_{i}", 8) for i in range(len(HP_EDGES) + 1)),
    *((f"{key}.{moment}", 16 if moment == "samples" else scale * 8 if moment == "sum" else scale)
      for key, scale in zip(_REGION_STATS, (5, 1, 1, 5, 0.05, 5)) for moment in _MOMENTS),
)
_GEM = (("x", SPACE_SCALE), ("y", SPACE_SCALE), ("value_raw", 5))
_WEAPON = (("level", 8), ("power_configured_raw", 2), ("area_configured_raw", 1), ("amount_configured", 2),
           ("speed_configured_raw", 1), ("interval_configured_raw", 1350), ("cooldown_configured_raw", 1350),
           ("duration_native_raw", 1000), ("whip_native_remaining_s", 1.35),
           ("additional_strikes_unrepresented", 3))
_RECTANGLE = (("x", SPACE_SCALE), ("y", SPACE_SCALE), ("width", 1.47), ("height", 0.22))
_PASSIVE = (("equipped", None), ("level", 4))


@dataclass(frozen=True)
class _Group:
    offset: int
    rows: int
    fields: tuple

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, 2 * len(self.fields) + 1

    def view(self, values: np.ndarray) -> np.ndarray:
        rows, columns = self.shape
        return values[..., self.offset:self.offset + rows * columns].reshape(*values.shape[:-1], rows, columns)


def _vector(value, width: int = 2) -> tuple:
    return tuple(value) if isinstance(value, (list, tuple)) and len(value) == width else (None,) * width


def _get(source: dict, fields: tuple) -> tuple:
    return tuple(source.get(name) for name, _ in fields)


def _write(row: np.ndarray, fields: tuple, values, *, present: bool = True) -> None:
    width = len(fields)
    for column, ((_, scale), value) in enumerate(zip(fields, values, strict=True)):
        kind = type(value)
        if kind is float:
            if not isfinite(value):
                continue
        elif kind is int or kind is bool:
            try:
                value = float(value)
            except OverflowError:
                continue
        else:
            continue
        if scale is not None:
            value = value / (abs(value) + scale)
        elif value < -1.0:
            value = -1.0
        elif value > 1.0:
            value = 1.0
        row[column] = value
        row[width + column] = 1
    row[-1] = present


def _gems_available(group: dict) -> bool:
    return bool(group.get("complete") or group.get("listed") is not None or group.get("positioned"))


def _global(base: dict, pe: dict | None, context: dict, gems: dict) -> tuple:
    pe, observed = pe or {}, pe is not None
    player = (base.get("player") or {}) if observed else {}
    pop = pe.get("population") or {}
    properties = pop.get("property_valid") or {}
    modifiers = context.get("modifiers_raw") or {}
    camera = pe.get("camera") or {}
    available = _gems_available(gems)
    return (
        observed, (base.get("time") or {}).get("phase_s") if observed else None, *_get(player, _PLAYER),
        *_vector(player.get("last_move_dir")), *_vector(context.get("velocity_u_s")),
        (context.get("body") or {}).get("radius_u"), context.get("invulnerable"),
        context.get("magnet_radius_raw"), *_vector(pe.get("radii_u"), 3), *_vector(camera.get("size_u")),
        pop.get("complete"), *_get(pop, _POPULATION), *(properties.get(name) for name in ENEMY_STATS),
        available if observed else None, gems.get("complete"),
        *(_get(gems, _LOOT) if available else (None,) * len(_LOOT)),
        *(modifiers.get(name) for name in MODIFIER_FIELDS),
        context.get("weapons") is not None if observed else None,
        context.get("passives") is not None if observed else None, context.get("passives_listed"),
    )


def _enemy(enemy: dict) -> tuple:
    body = enemy.get("body") or {}
    kind = enemy.get("type_raw")
    category = _CATEGORY_FLAGS.get(kind, _CATEGORY_FLAGS["other"]) if type(kind) is int else _UNKNOWN_CATEGORY
    return (
        *_vector(enemy.get("xy_u")), enemy.get("distance_u"), enemy.get("in_camera"),
        *_vector(enemy.get("velocity_u_s")), enemy.get("hp"), enemy.get("attack_power_raw"),
        body.get("active"), body["shape"] == "circle" if body.get("shape") is not None else None,
        body.get("radius_u"), *_vector(body.get("size_u")), enemy.get("boss"),
        *category,
    )


def _region(region: dict, pop: dict, camera: dict | None, gems: dict) -> tuple:
    empty_enemies = 0 if pop.get("complete") else None
    empty_gems = 0 if gems.get("complete") else None
    scan_available = pop.get("listed") is not None or pop.get("complete") or pop.get("positioned")
    counts = (region.get("enemy_count", empty_enemies), region.get("camera_count",
              empty_enemies if camera is not None else None),
              region.get("boss_samples", empty_enemies), region.get("boss_count", empty_enemies))
    moments = []
    for key in _REGION_STATS:
        stats = region.get(key)
        moments.extend(map(stats.get, _MOMENTS) if stats else _UNKNOWN_MOMENTS)
    return (
        *(counts if scan_available else (None,) * len(_REGION_COUNTS)),
        region.get("nearest_u"), region.get("gem_count", empty_gems) if _gems_available(gems) else None,
        *_vector(region.get("hp_bins"), len(HP_EDGES) + 1),
        *moments,
    )


class Encoder:
    """Cada linha guarda valores, máscaras escalares alinhadas e presença no último campo."""

    def __init__(self, common_limit: int = 32, *, version: int = ENCODER_VERSION):
        if type(common_limit) is not int or not 1 <= common_limit <= 128:
            raise ValueError("common_limit deve estar entre 1 e 128")
        if type(version) is not int or version not in (ENCODER_VERSION, GEOMETRY_ENCODER_VERSION,
                                                       DEFENSIVE_ENCODER_VERSION, OBSTACLE_ENCODER_VERSION):
            raise ValueError(f"Versão do encoder desconhecida: {version}")
        self.version = version
        enemy_fields = _ENEMY if version == ENCODER_VERSION else _ENEMY + ENEMY_GEOMETRY_FIELDS
        global_fields = _GLOBAL + OBSTACLE_FIELDS if self.obstacle_clearance else _GLOBAL
        self.groups = {}
        offset = 0
        for name, rows, fields in (
            ("global", 1, global_fields), ("common", common_limit, enemy_fields), ("priority", PRIORITY_CAP, enemy_fields),
            ("regions", REGION_COUNT, _REGION), ("gems", GEM_NEIGHBORS + 1, _GEM),
            ("weapons", 1, _WEAPON), ("whip_geometry", 3, _RECTANGLE), ("passives", len(PASSIVE_TYPES), _PASSIVE),
        ):
            group = self.groups[name] = _Group(offset, rows, fields)
            offset += rows * group.shape[1]
        self.shape = (offset,)

    @property
    def defensive_geometry(self) -> bool:
        return self.version in (DEFENSIVE_ENCODER_VERSION, OBSTACLE_ENCODER_VERSION)

    @property
    def obstacle_clearance(self) -> bool:
        return self.version == OBSTACLE_ENCODER_VERSION

    def specification(self) -> dict:
        contract = {DEFENSIVE_ENCODER_VERSION: DEFENSIVE_OBSERVATION_CONTRACT,
                    OBSTACLE_ENCODER_VERSION: OBSTACLE_OBSERVATION_CONTRACT}.get(self.version, OBSERVATION_CONTRACT)
        return {
            "version": self.version, "observation_contract": contract,
            "dtype": "float32", "shape": list(self.shape), "hp_bin_upper_edges": list(HP_EDGES),
            "layout": "values, valid, present", "normalization": "x/(abs(x)+scale); clip(x,-1,1) if scale is null",
            "passive_types": dict(PASSIVE_TYPES),
            "groups": {key: {"shape": list(group.shape), "offset": group.offset,
                             "fields": [{"name": name, "scale": scale} for name, scale in group.fields]}
                       for key, group in self.groups.items()},
        }

    def view(self, vector: np.ndarray, name: str) -> np.ndarray:
        """Vista sobre um vetor ou lote, sem alterar a ordenação dos campos."""
        return self.groups[name].view(vector)

    def encode(self, observation: dict) -> np.ndarray:
        defensive = self.defensive_geometry
        schema = OBSTACLE_OBSERVATION_SCHEMA_VERSION if self.obstacle_clearance else 1
        contract = (DEFENSIVE_OBSERVATION_KIND, schema) if defensive else ("ai_observation", 2)
        if (observation.get("kind"), observation.get("schema_version")) != contract:
            raise ValueError(f"O encoder exige o contrato de observação {contract}")
        values = np.zeros(self.shape, dtype=np.float32)
        base, pe = observation.get("base") or {}, observation.get("perception")
        context = (pe or {}).get("context") or {}
        gems = ((pe or {}).get("resources") or {}).get("gems") or {}
        global_values = _global(base, pe, context, gems)
        if self.obstacle_clearance:
            global_values += obstacle_values(observation.get("obstacle_clearance"))
        _write(self.view(values, "global")[0], self.groups["global"].fields, global_values)
        if pe is None:
            return values

        geometry = None if self.version == ENCODER_VERSION else EnemyGeometry(context)
        for group, key in (("common", "enemies"), ("priority", "priority_enemies")):
            fields = self.groups[group].fields
            enemies = pe.get(key) or []
            centers = (observation.get("defensive_xy_u") or {}).get(key) if defensive else None
            if defensive and (not isinstance(centers, list) or len(centers) != len(enemies)):
                raise ValueError(f"Centros defensivos desalinhados com os pins de {key}")
            for i, (row, enemy) in enumerate(zip(self.view(values, group), enemies)):
                pin = _enemy(enemy)
                if geometry is not None:
                    pin += geometry.values(enemy if centers is None else {**enemy, "xy_u": centers[i]})
                _write(row, fields, pin)

        pop, camera = pe.get("population") or {}, pe.get("camera")
        regions = self.view(values, "regions")
        cells = pe.get("regions") or []
        if len(cells) < REGION_COUNT:
            empty = np.zeros(regions.shape[1], dtype=values.dtype)
            _write(empty, _REGION, _region({}, pop, camera, gems), present=False)
            regions[:] = empty
        for cell in cells:
            row = regions[cell["index"]]
            row.fill(0)
            _write(row, _REGION, _region(cell, pop, camera, gems))

        for row, gem in zip(self.view(values, "gems"), gems.get("pins") or []):
            _write(row, _GEM, (*_vector(gem.get("xy_u")), gem.get("value_raw")))

        whip = next((item for item in context.get("weapons") or [] if item.get("type_raw") == WHIP_TYPE), None)
        if whip is not None:
            geometry = context.get("whip_geometry_estimate") or {}
            remaining = whip.get("whip_native_remaining_s")
            if remaining is None:
                legacy = next((item for item in base.get("weapons") or []
                               if item.get("type_raw", "").upper() == "WHIP"), {})
                timer = legacy.get("remaining") or {}
                if timer.get("seconds") == 0 and timer.get("method") == "native_timer" and timer.get("origin") == "observed":
                    remaining = 0.0
            _write(self.view(values, "weapons")[0], _WEAPON,
                   (*_get(whip, _WEAPON[:-2]), remaining, geometry.get("additional_strikes_unrepresented")))
            for row, rect in zip(self.view(values, "whip_geometry"), geometry.get("rectangles") or []):
                _write(row, _RECTANGLE, (*_vector(rect.get("center_xy_u")), *_vector(rect.get("size_u"))))

        passives = context.get("passives")
        by_type = {item.get("type_raw"): item.get("level") for item in passives or []}
        listed = context.get("passives_listed")
        complete = passives is not None and (listed is None or listed == len(passives)) and None not in by_type
        for row, kind in zip(self.view(values, "passives"), PASSIVE_TYPES.values(), strict=True):
            present = kind in by_type
            _write(row, _PASSIVE, (present if present or complete else None, by_type.get(kind)), present=present)
        return values
