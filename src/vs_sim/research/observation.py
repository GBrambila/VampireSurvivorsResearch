"""Subconjunto estruturado da Observação v2 para o perfil Forest experimental."""

from dataclasses import dataclass
from math import isfinite

from ..attacks import TIME_MARGIN
from ..progression import xp_threshold
from ..sim import Simulation
from .contract import DEFENSIVE_OBSERVATION_KIND, OBSTACLE_OBSERVATION_SCHEMA_VERSION, PASSIVE_TYPES, PROPERTY_CAP, WHIP_TYPE
from .obstacle_observation import observe_obstacles
from .spatial_observation import SpatialWindow, circle_body, observe_space, world_vector


DIRECT_MODIFIERS = {
    "might_raw": "Might", "area_raw": "Area", "amount_raw": "Amount",
    "projectile_speed_raw": "ProjectileSpeed", "duration_raw": "Duration",
    "cooldown_raw": "Cooldown", "armor_raw": "Armor", "growth_raw": "Growth",
    "luck_raw": "Luck", "recovery_raw": "Recovery", "curse_raw": "Curse",
}
PHYSICAL_REFERENCE_SPEED = 0.9075


@dataclass(frozen=True)
class ObservationOptions:
    common_limit: int = 32
    property_limit: int = PROPERTY_CAP
    detail_radius: float | None = None

    def __post_init__(self) -> None:
        if type(self.common_limit) is not int or not 1 <= self.common_limit <= 128:
            raise ValueError("common_limit deve estar entre 1 e 128")
        if type(self.property_limit) is not int or not 1 <= self.property_limit <= PROPERTY_CAP:
            raise ValueError("property_limit deve estar entre 1 e 512")
        if self.detail_radius is not None and (
            type(self.detail_radius) not in (int, float)
            or not isfinite(self.detail_radius) or self.detail_radius <= 0
        ):
            raise ValueError("detail_radius deve ser positivo e finito")


def _modifiers(sim: Simulation) -> dict:
    stats = sim.player_stats
    modifiers = {key: getattr(stats, field, None) for key, field in DIRECT_MODIFIERS.items()}
    # Bônus nativo de movimento e modificador de Magnet são distintos dos valores em u.
    modifiers["move_speed_raw"] = 1.0 if sim.player.speed == PHYSICAL_REFERENCE_SPEED else None
    modifiers["magnet_raw"] = 0.0 if sim.player.magnetic_radius == 0.30 else None
    return modifiers


def _whip_geometry(weapon: dict, modifiers: dict, facing: int) -> dict | None:
    if not 1 <= weapon["level"] <= 6 or modifiers["area_raw"] is None:
        return None
    amount = weapon["amount_configured"] + (modifiers["amount_raw"] or 0)
    scale = weapon["area_configured_raw"] * modifiers["area_raw"]
    return {
        "origin": "estimated", "method": "reference_whip",
        "rectangles": [
            {"center_xy_u": [0.64 * facing * (-1) ** i, 0.16 * (i + 1)],
             "size_u": [1.47 * scale, 0.22 * scale]} for i in range(min(amount, 3))
        ],
        "additional_strikes_unrepresented": max(0, amount - 3),
    }


def _weapons(sim: Simulation, modifiers: dict) -> tuple[list[dict] | None, list[dict] | None, dict | None]:
    if sim.progression is None:
        return None, None, None
    item = sim.progression.inventory.get("HorizontalSlash")
    if item is None or item.spec.definition is None:
        return [], [], None

    own = item.spec.definition.levels[item.level - 1]
    deadline = item.runtime.next_fire_at
    remaining = max(0.0, deadline - sim.t) if deadline is not None and not sim.done else None
    if remaining is not None and remaining <= TIME_MARGIN:
        remaining = 0.0
    raw = {
        "type_raw": WHIP_TYPE, "level": item.level, "power_configured_raw": own.damage,
        "area_configured_raw": own.area, "amount_configured": own.amount,
        "speed_configured_raw": own.speed, "interval_configured_raw": own.cooldown * 1000,
        "cooldown_configured_raw": 0 if item.level <= 4 else None,
        "duration_native_raw": 1000 if item.level <= 6 else None,
        "whip_native_remaining_s": remaining if remaining else None,
    }
    geometry = _whip_geometry(raw, modifiers, sim.player.horizontal_facing)
    legacy = {
        "type_raw": "WHIP", "level": item.level, "evolved": False, "behavior": "horizontal",
        "orientation": "facing", "power_configured_raw": own.damage, "effective_damage_hp": None,
        "interval": None, "remaining": None if remaining is None else
        {"seconds": remaining, "origin": "observed", "method": "native_timer"},
        "area_configured_raw": own.area, "amount_configured": own.amount, "geometry": geometry,
        "duration_s": None, "projectile_speed_u_s": None,
    }
    return [raw], [legacy], geometry


def _player(sim: Simulation, origin: list[float], modifiers: dict, magnet: float | None) -> dict:
    player, progression = sim.player, sim.progression
    xp = float(progression.total_xp) if progression is not None else None
    return {
        "xy_world_u": [round(value, 3) for value in origin], "velocity_world_u_s": None,
        "hp": player.hp, "hp_max": player.max_hp, "hp_fraction": player.hp / player.max_hp,
        "level": player.level, "xp": xp,
        "xp_next_raw": xp_threshold(player.level + 1) if progression is not None else None,
        "facing_x": player.horizontal_facing,
        "last_move_dir": [round(value, 3) for value in world_vector(player.last_move_dir)],
        "speed_raw": 0.015 if modifiers["move_speed_raw"] == 1.0 else None,
        "body_radius_factor_raw": None, "pickup_radius_u": None, "collision_body": None,
        "blocked_sides": list(sim.wall_blocked_sides) if sim.obstacles is not None else None,
        "invulnerable": None, "invulnerability_remaining_s": None,
        "character": None,
        "attributes": {
            "max_health_hp": player.max_hp, "might_raw": modifiers["might_raw"],
            "area_raw": modifiers["area_raw"], "amount_bonus_raw": modifiers["amount_raw"],
            "magnet_raw": magnet, **dict.fromkeys((
                "armor", "recovery", "move_speed_modifier", "cooldown_multiplier", "duration_multiplier",
                "projectile_speed_multiplier", "growth", "luck", "curse", "temporary_modifiers",
            )),
        },
    }


def _empty_legacy_group() -> dict:
    return {"channels_present": [], "received": None, "invalid_position": None, "outside_radius": None,
            "represented": 0, "excluded_by_limit": 0, "sampled_in_radius": 0}


def _legacy_projection(sim: Simulation, sequence: int, player: dict, weapons: list[dict] | None) -> dict:
    status = "recap" if sim.done else "level_up" if sim.pending_upgrades else "playing"
    return {
        "kind": "ai_observation", "schema_version": 1,
        "input": {"kind": "synthetic", "snapshot_schema": 4, "seq": sequence, "bytes": None},
        "time": {"phase_s": int(sim.t + 1e-9), **dict.fromkeys((
            "capture_utc_ms", "game_monotonic_ticks", "ticks_per_second", "unity_frame",
            "received_monotonic_ns", "capture_to_receive_ms", "sample_interval_s", "age_at_build_ms",
        ))},
        "match": {"status": status, **dict.fromkeys(("ordinal", "session", "run", "native_state", "app_state"))},
        "player": player, "weapons": weapons, "passives": None,
        "environment": dict.fromkeys(("stage", "hard_bounds_world_xywh_u", "hard_bounds_relative_xywh_u",
                                     "camera", "solid_bodies", "merchant", "points_of_interest")),
        "active_effects": dict.fromkeys(("player", "enemies", "hazards")),
        "enemies": [], "priority_enemies": [], "resources": [], "breakables": [], "native_polar": None,
        "grid": None,
        "coverage": {**{key: _empty_legacy_group() for key in ("enemies", "priority", "resources", "breakables")},
                     "native_totals": None, "partial_input": True},
        "recent": [
            {"window_s": window, "covered_s": 0.0, "event_covered_s": 0.0, "intervals": 0,
             **dict.fromkeys(("net_hp_decrease", "xp_progress_gain", "inner_enemy_count_peak",
                              "nearest_pin_min_u", "nearest_pin_change_u", "enemy_hp_loss_observed",
                              "player_hp_loss_observed", "enemy_deaths_observed", "pickup_xp_observed"))}
            for window in (1.0, 5.0, 15.0)
        ],
        "quality": {
            "frequency_hz": None, "clock": None, "clock_skew": False, "adjacent_active_interval": False,
            "missing_sequences_before": None, "source_probe_us": None, "raw_invalid": 0,
            "events": "unavailable",
            "stream": dict.fromkeys(("accepted", "sequence_gaps", "duplicate", "out_of_order", "too_old", "invalid"), 0),
        },
    }


class ObservationV2:
    """Projeta o estado atual sem histórico, rede ou dependências do bridge."""

    def __init__(self, sim: Simulation, options: ObservationOptions = ObservationOptions(), *,
                 defensive_geometry: bool = False, obstacle_clearance: bool = False):
        if (defensive_geometry or obstacle_clearance) and sim.cfg.contact_fidelity is None:
            raise ValueError("A projeção defensiva exige a física de contato calibrada")
        self._sim = sim
        self._options = options
        self._window = SpatialWindow.from_viewport(sim.cfg.viewport, options.detail_radius)
        self._defensive_geometry = defensive_geometry or obstacle_clearance
        self._obstacle_clearance = obstacle_clearance

    def observe(self, sequence: int = 0) -> dict:
        sim = self._sim
        player = sim.player
        origin = world_vector((player.x, player.y))
        modifiers = _modifiers(sim)
        weapons, legacy_weapons, geometry = _weapons(sim, modifiers)
        passives = None if sim.progression is None else [
            {"type_raw": PASSIVE_TYPES.get(item.spec.id), "level": item.level}
            for item in sim.progression.inventory.values() if item.spec.category == "passive"
        ]
        magnet = 30.0 if modifiers["magnet_raw"] == 0.0 else None
        is_reference = sim.cfg.player_name == "Character01" and sim.cfg.encounter is not None
        context = {
            "character_type": 1 if is_reference else None, "stage_type": 0 if is_reference else None,
            "velocity_u_s": world_vector(player.velocity), "body": circle_body(player.radius),
            "magnet_radius_raw": magnet, "invulnerable": sim.player_hit_cooldown > 0,
            "invulnerability_timer_raw": None,
            "modifiers_raw": modifiers, "modifier_read_failures": [],
            "passives_listed": len(passives) if passives is not None else None,
            "passives": passives, "weapons": weapons,
            "active_hitboxes": None, "whip_geometry_estimate": geometry,
        }
        defensive_centers = {} if self._defensive_geometry else None
        perception = {
            "origin_world_u": origin,
            **observe_space(sim, self._window, self._options.common_limit, self._options.property_limit,
                            defensive_centers=defensive_centers),
            "merchant": {"present": None, "xy_u": None}, "context": context,
        }
        base = _legacy_projection(sim, sequence, _player(sim, origin, modifiers, magnet), legacy_weapons)
        if defensive_centers is not None:
            result = {"kind": DEFENSIVE_OBSERVATION_KIND, "schema_version": 1,
                      "base": base, "perception": perception, "defensive_xy_u": defensive_centers}
            if self._obstacle_clearance:
                result["schema_version"] = OBSTACLE_OBSERVATION_SCHEMA_VERSION
                result["obstacle_clearance"] = observe_obstacles(sim)
            return result
        return {"kind": "ai_observation", "schema_version": 2, "base": base, "perception": perception,
                "perception_status": "observed", "transport": None, "processing_us": 0.0}
