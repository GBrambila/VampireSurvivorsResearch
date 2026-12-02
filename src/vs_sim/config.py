from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import json
import math
from typing import Mapping
from .attacks import HORIZONTAL_SLASH, HorizontalSlashSpec, SlashKeyframe, SlashShot, WhipFidelitySpec
from .circular_weapons import CIRCULAR_BEHAVIORS, CircularWeaponSpec
from .encounter import EncirclementFormation, EncounterSpec, SpawnEvent, SpawnRectangle, SwarmArc, SwarmFormation
from .gems import GEM_APPEARANCES, GemDrop, GemSpec
from .obstacles import ObstacleTileSpec
from .player_stats import (
    RESERVED_STATS, STAT_NAMES, PlayerStats, PlayerStatsSpec, StatBounds, StatModifier,
    resolve_player_stats, validate_stat_modifier, validate_stat_value,
)
from .progression import EquipmentModifiers, EquipmentSpec, ProgressionSpec
from .spatial import experimental_to_world
from .weapon_stats import OFFENSIVE_STATS, WeaponDefinition, WeaponLevelDelta
from .weapons import TARGET_SELECTORS

SCENARIO_FIDELITY_FIELDS = frozenset({"whip_fidelity", "enemy_relocation", "whip_emission_contact", "forest_obstacles"})

@dataclass(frozen=True)
class EnemySpec:
    hp: float
    speed: float
    contact_damage: float
    radius: float
    xp: int
    behavior: str = "chase"
    heading_degrees: float = 0.0
    radius_max: float | None = None
    experimental_id: int | None = None
    hp_max: float | None = None

@dataclass(frozen=True)
class WaveSpec:
    start: float
    end: float
    spawn_rate: float
    max_alive: int
    mix: Mapping[str, float]
    min_alive: int = 0
    refill_interval: float = 0.0


@dataclass(frozen=True)
class ViewportSpec:
    width: float
    height: float
    reference_pixels_per_unit: float


@dataclass(frozen=True)
class SeparationSpec:
    iterations: int
    relaxation: float
    allowed_overlap: float


@dataclass(frozen=True)
class ContactFidelitySpec:
    player_offset: tuple[float, float]
    enemy_offset_samples: Mapping[int, tuple[tuple[float, float, float], ...]]
    separation_slop: float
    damage_lock: float


@dataclass(frozen=True)
class MerchantMarkerSpec:
    offset_x: float
    offset_y: float
    radius: float


@dataclass(frozen=True)
class SimConfig:
    duration: float

    player_max_hp: float
    player_speed: float
    player_radius: float
    collect_radius: float
    weapon_damage: float
    weapon_cooldown: float
    weapon_range: float
    enemy_types: Mapping[str, EnemySpec]
    waves: tuple[WaveSpec, ...]
    spawn_min_radius: float
    spawn_max_radius: float
    contact_cooldown: float
    xp_base_to_next: int
    xp_growth_per_level: int
    weapon_mode: str = "nearest"
    weapon_amount: int = 1
    weapon_area_width: float = 0.0
    player_armor: float = 0.0
    minimum_contact_damage: float = 0.0
    xp_initial_thresholds: tuple[int, ...] = ()
    initial_enemy_count: int = 0
    initial_spawn_radius: tuple[float, float] | None = None
    weapon_cycle_when_empty: bool = False
    player_invulnerability: float = 0.0
    might_per_10_levels: float = 0.0
    might_bonus_cap: float = 0.0
    player_name: str = "Jogador"
    player_magnetic_radius: float = 0.0
    player_visual_radius: float | None = None
    viewport: ViewportSpec | None = None
    separation: SeparationSpec | None = None
    merchant_marker: MerchantMarkerSpec | None = None
    horizontal_slash: HorizontalSlashSpec | None = None
    contact_timing: str = "legacy"
    encounter: EncounterSpec | None = None
    progression: ProgressionSpec | None = None
    contact_fidelity: ContactFidelitySpec | None = None
    whip_fidelity: WhipFidelitySpec | None = None
    forest_obstacles: ObstacleTileSpec | None = None

def default_config_path() -> Path:
    return _scenario_path("waves_0_5min.json")


def reference_config_path() -> Path:
    return _scenario_path("mad_forest_reference.json")


def calibration_config_path() -> Path:
    return _scenario_path("calibration_demo.json")


def calibrated_config_path() -> Path:
    return _scenario_path("forest_calibrated.json")


def calibrated_300s_config_path() -> Path:
    return _scenario_path("forest_calibrated_300s.json")


def calibrated_315s_config_path() -> Path:
    return _scenario_path("forest_calibrated_315s.json")


def progression_config_path() -> Path:
    return _scenario_path("forest_progression_315s.json")


def multiweapon_config_path() -> Path:
    return _scenario_path("forest_multiweapon_315s.json")


def attributes_config_path() -> Path:
    return _scenario_path("forest_attributes_315s.json")


def experimental_config_path() -> Path:
    return _scenario_path("forest_rl_315s.json")


def _scenario_path(filename: str) -> Path:
    package = Path(__file__).resolve().parent
    checkout = package.parent.parent / "config" / filename
    if package.parent.name == "src" and checkout.is_file():
        return checkout
    return package / "data" / filename

def load_config(path: str | Path | None = None) -> SimConfig:
    return parse_config(read_config_data(path))


def read_config_data(path: str | Path | None = None, *, contact_base: dict | None = None) -> dict:
    """Resolve o cenário para que possa ser registrado e carregado sem o checkout."""
    config_path = Path(path) if path else default_config_path()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("O cenário deve ser um objeto JSON")
    if "fidelity_profile" in raw:
        if set(raw) != {"fidelity_profile"} or contact_base is not None:
            raise ValueError("fidelity_profile exige um perfil independente")
        return _read_fidelity_profile(config_path, raw["fidelity_profile"])
    if "horizon_extension" in raw:
        return _read_horizon_extension(config_path, raw["horizon_extension"], contact_base)
    if "contact_fidelity_profile" in raw:
        base = contact_base if contact_base is not None else read_config_data(
            config_path.with_name("forest_rl_315s.json"))
        return _apply_contact_fidelity_profile(base, raw["contact_fidelity_profile"])
    if contact_base is not None:
        raise ValueError("O cenário arquivado exige um perfil explícito contact_fidelity_profile")
    if "experimental_rl" not in raw:
        return raw

    experiment = raw["experimental_rl"]
    required = {"base_profile", "eligible_passives", "initial_fire_delay_s"}
    if not isinstance(experiment, dict) or set(experiment) != required:
        raise ValueError("experimental_rl exige base_profile, eligible_passives e initial_fire_delay_s")
    base_name = experiment["base_profile"]
    passives = experiment["eligible_passives"]
    if (not isinstance(base_name, str) or Path(base_name).name != base_name
            or Path(base_name).suffix != ".json"):
        raise ValueError("base_profile deve identificar um JSON na pasta do perfil")
    if (not isinstance(passives, list) or any(not isinstance(name, str) for name in passives)
            or len(set(passives)) != len(passives)):
        raise ValueError("eligible_passives deve listar identificadores distintos")

    base = json.loads(config_path.with_name(base_name).read_text(encoding="utf-8"))
    try:
        progression = base["progression"]
        catalog = progression["equipment"]
        available = {item["id"] for item in catalog if item["category"] == "passive"
                     and item["behavior"] == "Attributes"}
        if not set(passives) <= available:
            raise ValueError("eligible_passives contém passivo sem implementação no perfil base")
        progression["equipment"] = [
            item for item in catalog if item["id"] in passives or item["id"] == "HorizontalSlash"
        ]
        progression["starting_equipment"] = ["HorizontalSlash"]
        progression["active_limit"] = 1
        slash = next(item for item in progression["equipment"] if item["id"] == "HorizontalSlash")
        slash["weapon_definition"]["initial_fire_delay"] = experiment["initial_fire_delay_s"]
        base["meta"]["fidelity"] += " | experimento com um ativo e passivos selecionados"
        return base
    except (AttributeError, KeyError, StopIteration, TypeError) as exc:
        raise ValueError("Estrutura inválida no perfil base do experimento") from exc


def _apply_contact_fidelity_profile(base: dict, profile: dict) -> dict:
    if (not isinstance(profile, dict)
            or set(profile) != {"contact_fidelity", "encirclement_hp_per_player_level"}):
        raise ValueError("Perfil de fidelidade de contato inválido")
    scenario = deepcopy(base)
    events = [event for event in scenario.get("encounter", {}).get("events", ())
              if (event["time"], event.get("formation"), event["count"]) == (300, "encirclement", 100)
              and scenario["enemy_types"][event["kind"]].get("experimental_id") == 16]
    if len(events) != 1 or "contact_fidelity" in scenario or "hp_per_player_level" in events[0]:
        raise ValueError("O perfil exige o cerco original de 300 s e física de contato legada")
    scenario["contact_fidelity"] = profile["contact_fidelity"]
    events[0]["hp_per_player_level"] = profile["encirclement_hp_per_player_level"]
    return scenario


def _read_horizon_extension(path: Path, extension: dict, base: dict | None) -> dict:
    fields = {"base_profile", "after_s", "waves", "events", "enemies", "offset_samples_u", "drops",
              "encirclement_lifetime_s"}
    if not isinstance(extension, dict) or set(extension) != fields:
        raise ValueError("Campos desconhecidos ou ausentes na extensão de cenário")
    profile = extension["base_profile"]
    if not isinstance(profile, str) or Path(profile).name != profile or Path(profile).suffix != ".json":
        raise ValueError("base_profile deve identificar um JSON na pasta do perfil")
    if base is None:
        path_base = path.with_name(profile)
        if "contact_fidelity_profile" not in json.loads(path_base.read_bytes()):
            raise ValueError("A extensão exige um perfil de fidelidade de contato como base")
        base = read_config_data(path_base)
    scenario = deepcopy(base)
    after = extension["after_s"]
    waves, events = extension["waves"], extension["events"]
    offsets, enemies, drops = extension["offset_samples_u"], extension["enemies"], extension["drops"]
    contact = scenario["contact_fidelity"]["enemy_offset_samples_u"]
    gems = scenario["progression"]["gems"]["drops"]
    if (after != scenario["meta"]["window_seconds"] or not waves or waves[0]["start"] != after
            or any(event["time"] < after for event in events) or contact.keys() & offsets.keys()
            or scenario["enemy_types"].keys() & enemies.keys() or not drops.keys() <= enemies.keys()
            or gems.keys() & drops.keys()):
        raise ValueError("A extensão precisa preservar os tipos, as ondas e os eventos do prefixo")
    scenario["meta"]["window_seconds"] = waves[-1]["end"]
    scenario["waves"].extend(waves)
    scenario["encounter"]["encirclement"]["lifetime_s"] = extension["encirclement_lifetime_s"]
    scenario["encounter"]["events"].extend(events)
    scenario["enemy_types"].update(enemies)
    contact.update(offsets)
    gems.update(drops)
    return scenario


def _read_fidelity_profile(path: Path, profile: dict) -> dict:
    if not isinstance(profile, dict):
        raise ValueError("fidelity_profile deve ser um objeto")
    changes = profile.keys() - {"base_profile"}
    name = profile.get("base_profile")
    if (not changes or not changes <= SCENARIO_FIDELITY_FIELDS
            or not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".json"):
        raise ValueError("fidelity_profile exige base_profile local e correções de fidelidade conhecidas")
    base_path = path.with_name(name)
    if "fidelity_profile" in json.loads(base_path.read_bytes()):
        raise ValueError("Use diretamente o cenário-base e declare as correções no mesmo fidelity_profile")
    base = read_config_data(base_path)
    if changes & base.keys():
        raise ValueError("fidelity_profile só pode adicionar correções ao cenário-base")
    additions = {key: profile[key] for key in changes}
    source = additions.get("forest_obstacles")
    if isinstance(source, str):
        if Path(source).name != source or Path(source).suffix != ".json":
            raise ValueError("forest_obstacles deve identificar um JSON na pasta do perfil")
        additions["forest_obstacles"] = json.loads(path.with_name(source).read_bytes())
    return base | additions


def _read_forest_obstacles(raw: dict) -> ObstacleTileSpec:
    keys = {"version", "origin_u", "cell_size_u", "cells_per_side", "walls", "player_walls"}
    if (not isinstance(raw, dict) or set(raw) != keys or type(raw["version"]) is not int or raw["version"] != 1):
        raise ValueError("Versão ou campos de forest_obstacles desconhecidos")
    return ObstacleTileSpec(
        tuple(_read_float(v, "forest_obstacles.origin_u") for v in raw["origin_u"]),
        _read_float(raw["cell_size_u"], "forest_obstacles.cell_size_u"),
        raw["cells_per_side"], tuple(map(tuple, raw["walls"])), tuple(map(tuple, raw["player_walls"])),
    )


def _read_whip_fidelity(raw: dict) -> WhipFidelitySpec:
    if (not isinstance(raw, dict) or set(raw) != {"version", "level_1_growth_s"}
            or type(raw["version"]) is not int or raw["version"] != 1):
        raise ValueError("Versão ou campos de whip_fidelity desconhecidos")
    return WhipFidelitySpec(_read_float(raw["level_1_growth_s"], "whip_fidelity.level_1_growth_s"))


def _read_enemy_relocation(raw: dict) -> frozenset[str]:
    if (not isinstance(raw, dict) or set(raw) != {"version", "kinds"}
            or type(raw["version"]) is not int or raw["version"] != 1):
        raise ValueError("Versão ou campos de enemy_relocation desconhecidos")
    kinds = raw["kinds"]
    if (not isinstance(kinds, list) or not kinds or any(not isinstance(kind, str) for kind in kinds)
            or len(set(kinds)) != len(kinds)):
        raise ValueError("enemy_relocation.kinds exige uma lista de tipos distintos")
    return frozenset(kinds)


def _read_contact_fidelity(raw: dict) -> ContactFidelitySpec:
    if (not isinstance(raw, dict)
            or set(raw) != {"version", "player_offset_u", "enemy_offset_samples_u", "separation_slop_u", "damage_lock_s"}
            or type(raw["version"]) is not int or raw["version"] != 1):
        raise ValueError("Versão ou campos de contact_fidelity desconhecidos")
    return ContactFidelitySpec(
        experimental_to_world(*(_read_float(value, "player_offset_u") for value in raw["player_offset_u"])),
        {int(kind): tuple((_read_float(radius, "enemy_offset_samples_u"), *experimental_to_world(
            _read_float(x, "enemy_offset_samples_u"), _read_float(y, "enemy_offset_samples_u")))
            for radius, x, y in samples) for kind, samples in raw["enemy_offset_samples_u"].items()},
        _read_float(raw["separation_slop_u"], "separation_slop_u"),
        _read_float(raw["damage_lock_s"], "damage_lock_s"),
    )


def parse_config(raw: dict) -> SimConfig:
    try:
        player = raw["player"]
        weapon = raw["weapon"]
        mode = weapon.get("mode", "nearest")
        encounter = _read_encounter(raw["encounter"]) if "encounter" in raw else None
        if "enemy_relocation" in raw:
            if encounter is None:
                raise ValueError("enemy_relocation exige encounter")
            encounter = replace(encounter, relocation_kinds=_read_enemy_relocation(raw["enemy_relocation"]))
        whip_fidelity = _read_whip_fidelity(raw["whip_fidelity"]) if "whip_fidelity" in raw else None
        if "whip_emission_contact" in raw:
            contact = raw["whip_emission_contact"]
            if (whip_fidelity is None or not isinstance(contact, dict) or set(contact) != {"version"}
                    or type(contact["version"]) is not int or contact["version"] != 1):
                raise ValueError("whip_emission_contact exige a versão 1 e uma configuração whip_fidelity")
            whip_fidelity = replace(whip_fidelity, emission_contact=True)
        spawn = raw.get("spawn", {}) if encounter is not None else raw["spawn"]
        combat = raw["combat"]
        xp = raw["xp"]
        config = SimConfig(
            duration=_read_float(raw["meta"]["window_seconds"], "meta.window_seconds"),
            player_max_hp=_read_float(player["max_hp"], "player.max_hp"),
            player_speed=_read_float(player["move_speed"], "player.move_speed"),
            player_radius=_read_float(player["radius"], "player.radius"),
            collect_radius=_read_float(player["collect_radius"], "player.collect_radius"),
            weapon_damage=_read_float(weapon["damage"], "weapon.damage"),
            weapon_cooldown=_read_float(weapon["cooldown"], "weapon.cooldown"),
            weapon_range=_read_float(
                weapon.get("range", 0) if mode == HORIZONTAL_SLASH else weapon["range"], "weapon.range",
            ),
            enemy_types={
                name: EnemySpec(**spec) for name, spec in raw["enemy_types"].items()
            },
            waves=tuple(WaveSpec(**wave) for wave in raw["waves"]),
            spawn_min_radius=_read_float(
                spawn.get("min_radius", 0) if encounter is not None else spawn["min_radius"], "spawn.min_radius",
            ),
            spawn_max_radius=_read_float(
                spawn.get("max_radius", 0) if encounter is not None else spawn["max_radius"], "spawn.max_radius",
            ),
            contact_cooldown=_read_float(combat["contact_cooldown"], "combat.contact_cooldown"),
            xp_base_to_next=_read_int(xp["base_to_next"], "xp.base_to_next"),
            xp_growth_per_level=_read_int(xp["growth_per_level"], "xp.growth_per_level"),
            weapon_mode=mode,
            weapon_amount=weapon.get("amount", 1),
            weapon_area_width=_read_float(weapon.get("area_width", 0), "weapon.area_width"),
            player_armor=_read_float(player.get("armor", 0), "player.armor"),
            minimum_contact_damage=_read_float(combat.get("minimum_damage", 0), "combat.minimum_damage"),
            xp_initial_thresholds=tuple(xp.get("initial_thresholds", ())),
            initial_enemy_count=spawn.get("initial_count", 0),
            initial_spawn_radius=tuple(spawn["initial_radius"]) if "initial_radius" in spawn else None,
            weapon_cycle_when_empty=weapon.get("cycle_when_empty", False),
            player_invulnerability=_read_float(combat.get("player_invulnerability", 0), "combat.player_invulnerability"),
            might_per_10_levels=_read_float(player.get("might_per_10_levels", 0), "player.might_per_10_levels"),
            might_bonus_cap=_read_float(player.get("might_bonus_cap", 0), "player.might_bonus_cap"),
            player_name=player.get("name", "Jogador"),
            player_magnetic_radius=_read_float(player.get("magnetic_radius", 0), "player.magnetic_radius"),
            player_visual_radius=(
                _read_float(player["visual_radius"], "player.visual_radius") if "visual_radius" in player else None
            ),
            viewport=ViewportSpec(**raw["viewport"]) if "viewport" in raw else None,
            separation=SeparationSpec(**raw["separation"]) if "separation" in raw else None,
            merchant_marker=MerchantMarkerSpec(**raw["merchant_marker"]) if "merchant_marker" in raw else None,
            horizontal_slash=_read_slash(weapon["attack"]) if "attack" in weapon else None,
            contact_timing=combat.get("contact_timing", "legacy"),
            encounter=encounter,
            progression=_read_progression(raw["progression"], player) if "progression" in raw else None,
            contact_fidelity=_read_contact_fidelity(raw["contact_fidelity"]) if "contact_fidelity" in raw else None,
            whip_fidelity=whip_fidelity,
            forest_obstacles=_read_forest_obstacles(raw["forest_obstacles"]) if "forest_obstacles" in raw else None,
        )
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"Estrutura de configuração inválida: {exc}") from exc

    validate_config(config, require_full_coverage=True)
    return config


def _read_encounter(raw: dict) -> EncounterSpec:
    swarm = raw["swarm"]
    if "arc_degrees" in swarm:
        formation = SwarmArc(**(swarm | {"centers_degrees": tuple(swarm["centers_degrees"])}))
    else:
        formation = SwarmFormation(**swarm)
    return EncounterSpec(
        inner=SpawnRectangle(**raw["inner"]),
        outer=SpawnRectangle(**raw["outer"]),
        removal=SpawnRectangle(**raw["removal"]),
        starting_spawns=raw["starting_spawns"],
        starting_at=raw["starting_at"],
        periodic_per_type=raw["periodic_per_type"],
        refill_multiplier=raw["refill_multiplier"],
        swarm=formation,
        encirclement=EncirclementFormation(**raw["encirclement"]),
        events=tuple(SpawnEvent(**event) for event in raw.get("events", ())),
    )


def _read_progression(raw: dict, player: dict) -> ProgressionSpec:
    gems = raw["gems"].copy()
    gems["default_drop"] = GemDrop(**gems["default_drop"])
    gems["drops"] = {kind: GemDrop(**drop) for kind, drop in gems["drops"].items()}
    equipment = []
    for item in raw["equipment"]:
        weapon = CircularWeaponSpec(**item["weapon"]) if "weapon" in item else None
        definition = None
        if "weapon_definition" in item:
            fields = dict(item["weapon_definition"])
            fields["levels"] = tuple(WeaponLevelDelta(**level) for level in fields["levels"])
            fields["compatibility"] = tuple(fields["compatibility"])
            definition = WeaponDefinition(**fields)
        levels = []
        for level in item.get("levels", ()):
            fields = dict(level)
            if "parameters" in fields:
                if weapon is None:
                    raise ValueError("parameters exige uma arma circular base")
                fields["parameters"] = replace(weapon, **fields["parameters"])
            if "shots" in fields:
                fields["shots"] = tuple(SlashShot(
                    shot["delay"], shot["side"], -shot.get("offset_y_up", 0.0),
                ) for shot in fields["shots"])
            if "attributes" in fields:
                fields["attributes"] = tuple(StatModifier(**modifier) for modifier in fields["attributes"])
            levels.append(EquipmentModifiers(**fields))
        equipment.append(EquipmentSpec(item["id"], item["category"], item["behavior"], tuple(levels),
                                       tuple(item.get("requires", ())), item.get("offer_weight", 1.0), weapon,
                                       definition, item.get("unlock_level", 1)))
    stats = None
    if "player_stats" in raw:
        options = raw["player_stats"]
        base = {
            "MaxHealth": player["max_hp"], "MoveSpeed": player["move_speed"],
            "Magnet": player.get("magnetic_radius", 0), "Armor": player.get("armor", 0),
        } | options.get("base", {})
        stats = PlayerStatsSpec(PlayerStats(**base),
                               tuple(StatModifier(**modifier) for modifier in options.get("permanent", ())),
                               tuple(StatBounds(**bounds) for bounds in options.get("bounds", ())))
    return ProgressionSpec(
        GemSpec(**gems), tuple(equipment), tuple(raw["starting_equipment"]),
        raw["active_limit"], raw["passive_limit"], raw["offer_count"], raw.get("track_weapons", False), stats,
    )


def _read_slash(raw: dict) -> HorizontalSlashSpec:
    frames = []
    for frame in raw["geometry"]:
        x, y = experimental_to_world(
            _read_float(frame["offset_x"], "weapon.attack.geometry.offset_x"),
            _read_float(frame["offset_y_up"], "weapon.attack.geometry.offset_y_up"),
        )
        frames.append(SlashKeyframe(
            _read_float(frame["progress"], "weapon.attack.geometry.progress"),
            _read_float(frame["width"], "weapon.attack.geometry.width"),
            _read_float(frame["height"], "weapon.attack.geometry.height"),
            x, y,
        ))
    return HorizontalSlashSpec(
        level=raw["level"], lifetime=raw["lifetime"], follow_player=raw["follow_player"],
        hit_policy=raw["hit_policy"], geometry=tuple(frames), repeat_interval=raw.get("repeat_interval", 0.0),
    )


def _read_float(value: object, field: str) -> float:
    try:
        if isinstance(value, bool):
            raise ValueError
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} deve ser um número") from exc


def _read_int(value: object, field: str) -> int:
    try:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} deve ser um inteiro") from exc


def _is_finite_number(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_number(value: float, field: str, *, positive: bool = False) -> None:
    if not _is_finite_number(value) or value < 0 or (positive and value == 0):
        minimum = "positivo" if positive else "não negativo"
        raise ValueError(f"{field} deve ser um número finito e {minimum}")


def _validate_int(value: int, field: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} deve ser um inteiro não negativo")


def validate_config(config: SimConfig, *, require_full_coverage: bool = False) -> None:
    _validate_number(config.duration, "meta.window_seconds", positive=True)
    _validate_number(config.player_max_hp, "player.max_hp", positive=True)
    _validate_number(config.weapon_cooldown, "weapon.cooldown", positive=True)
    if not isinstance(config.weapon_mode, str) or (
        config.weapon_mode not in TARGET_SELECTORS and config.weapon_mode != HORIZONTAL_SLASH
    ):
        raise ValueError("weapon.mode desconhecido")
    if config.weapon_mode == HORIZONTAL_SLASH:
        _validate_slash(config.horizontal_slash)
    elif config.horizontal_slash is not None:
        raise ValueError("weapon.attack exige o modo horizontal_slash")
    if config.contact_timing not in ("legacy", "inclusive"):
        raise ValueError("combat.contact_timing desconhecido")
    _validate_int(config.weapon_amount, "weapon.amount")
    if config.weapon_amount == 0:
        raise ValueError("weapon.amount deve ser positivo")
    _validate_number(
        config.weapon_area_width,
        "weapon.area_width",
        positive=config.weapon_mode in ("directional_area", "horizontal_area"),
    )
    for field, value in (
        ("player.move_speed", config.player_speed),
        ("player.radius", config.player_radius),
        ("player.magnetic_radius", config.player_magnetic_radius),
        ("player.collect_radius", config.collect_radius),
        ("weapon.damage", config.weapon_damage),
        ("weapon.range", config.weapon_range),
        ("spawn.min_radius", config.spawn_min_radius),
        ("spawn.max_radius", config.spawn_max_radius),
        ("combat.contact_cooldown", config.contact_cooldown),
        ("player.armor", config.player_armor),
        ("combat.player_invulnerability", config.player_invulnerability),
        ("player.might_per_10_levels", config.might_per_10_levels),
        ("player.might_bonus_cap", config.might_bonus_cap),
        ("combat.minimum_damage", config.minimum_contact_damage),
    ):
        _validate_number(value, field)
    if not isinstance(config.player_name, str) or not config.player_name.strip():
        raise ValueError("player.name deve ser um nome não vazio")
    if config.player_visual_radius is not None:
        _validate_number(config.player_visual_radius, "player.visual_radius", positive=True)
    _validate_spatial_config(config)
    if config.spawn_min_radius > config.spawn_max_radius:
        raise ValueError("spawn.min_radius deve ser menor ou igual a spawn.max_radius")

    _validate_int(config.xp_base_to_next, "xp.base_to_next")
    _validate_int(config.xp_growth_per_level, "xp.growth_per_level")
    if not isinstance(config.xp_initial_thresholds, (tuple, list)):
        raise ValueError("xp.initial_thresholds deve ser uma sequência")
    for threshold in config.xp_initial_thresholds:
        _validate_int(threshold, "xp.initial_thresholds")
        if threshold == 0:
            raise ValueError("xp.initial_thresholds deve conter valores positivos")
    if config.xp_base_to_next + config.xp_growth_per_level == 0:
        raise ValueError("O primeiro nível de XP deve exigir um valor positivo")

    if not isinstance(config.enemy_types, Mapping):
        raise ValueError("enemy_types deve ser um mapa de inimigos")
    for name, enemy in config.enemy_types.items():
        field = f"enemy_types.{name}"
        if not isinstance(enemy, EnemySpec):
            raise ValueError(f"{field} deve ser um EnemySpec")
        _validate_number(enemy.hp, f"{field}.hp", positive=True)
        if enemy.hp_max is not None:
            _validate_number(enemy.hp_max, f"{field}.hp_max", positive=True)
            if enemy.hp_max < enemy.hp:
                raise ValueError(f"{field}.hp_max deve ser maior ou igual a hp")
        _validate_number(enemy.speed, f"{field}.speed")
        _validate_number(enemy.contact_damage, f"{field}.contact_damage")
        _validate_number(enemy.radius, f"{field}.radius")
        if enemy.radius_max is not None:
            _validate_number(enemy.radius_max, f"{field}.radius_max")
            if enemy.radius_max < enemy.radius:
                raise ValueError(f"{field}.radius_max deve ser maior ou igual a radius")
        if enemy.experimental_id is not None:
            _validate_int(enemy.experimental_id, f"{field}.experimental_id")
        _validate_int(enemy.xp, f"{field}.xp")
        if enemy.behavior not in ("chase", "stationary", "linear"):
            raise ValueError(f"{field}.behavior desconhecido")
        if not _is_finite_number(enemy.heading_degrees):
            raise ValueError(f"{field}.heading_degrees deve ser um ângulo finito")

    if not isinstance(config.waves, (tuple, list)):
        raise ValueError("waves deve ser uma sequência de ondas")
    if require_full_coverage and not config.waves:
        raise ValueError("É necessária ao menos uma onda")
    _validate_int(config.initial_enemy_count, "spawn.initial_count")
    if not isinstance(config.weapon_cycle_when_empty, bool):
        raise ValueError("weapon.cycle_when_empty deve ser booleano")
    if config.initial_spawn_radius is not None:
        if not isinstance(config.initial_spawn_radius, (tuple, list)) or len(config.initial_spawn_radius) != 2:
            raise ValueError("spawn.initial_radius deve conter dois raios")
        lo, hi = config.initial_spawn_radius
        _validate_number(lo, "spawn.initial_radius[0]")
        _validate_number(hi, "spawn.initial_radius[1]")
        if lo > hi:
            raise ValueError("spawn.initial_radius deve estar em ordem crescente")
    previous_end = 0.0
    for index, wave in enumerate(config.waves):
        field = f"waves[{index}]"
        if not isinstance(wave, WaveSpec):
            raise ValueError(f"{field} deve ser um WaveSpec")
        _validate_number(wave.start, f"{field}.start")
        _validate_number(wave.end, f"{field}.end")
        _validate_number(wave.spawn_rate, f"{field}.spawn_rate")
        _validate_int(wave.max_alive, f"{field}.max_alive")
        _validate_int(wave.min_alive, f"{field}.min_alive")
        _validate_number(wave.refill_interval, f"{field}.refill_interval", positive=wave.min_alive > 0)
        if wave.min_alive > wave.max_alive:
            raise ValueError(f"{field}.min_alive excede max_alive")
        if wave.end <= wave.start:
            raise ValueError(f"{field} possui intervalo inválido")
        gap = wave.start - previous_end
        if gap < -1e-9 or (require_full_coverage and gap > 1e-9):
            raise ValueError(f"Lacuna ou sobreposição antes de {field}")
        if not isinstance(wave.mix, Mapping) or not wave.mix:
            raise ValueError(f"{field}.mix deve ser um mapa de pesos não vazio")
        for kind, weight in wave.mix.items():
            if kind not in config.enemy_types:
                raise ValueError(f"{field}.mix referencia inimigo desconhecido: {kind}")
            _validate_number(weight, f"{field}.mix.{kind}")
        total_weight = sum(wave.mix.values(), 0.0)
        if not math.isfinite(total_weight) or total_weight <= 0.0:
            raise ValueError(f"{field}.mix deve ter soma finita e positiva")
        previous_end = wave.end

    if require_full_coverage and abs(previous_end - config.duration) > 1e-9:
        raise ValueError(f"Ondas devem cobrir 0..{config.duration}s, terminam em {previous_end}s")
    if config.initial_enemy_count and (
        not config.waves
        or config.waves[0].start != 0
        or config.initial_enemy_count > config.waves[0].max_alive
    ):
        raise ValueError("spawn.initial_count exige onda inicial com vagas suficientes")
    if config.encounter is not None:
        _validate_encounter(config)
    if config.progression is not None:
        _validate_progression(config)
    if (fidelity := config.whip_fidelity) is not None:
        if (not isinstance(fidelity, WhipFidelitySpec) or config.contact_fidelity is None
                or config.progression is None or not any(
                    item.behavior == "HorizontalSlash" and item.definition is not None
                    for item in config.progression.equipment)):
            raise ValueError("whip_fidelity exige geometria de contato e Whip no modelo de atributos")
        _validate_number(fidelity.level_1_growth, "whip_fidelity.level_1_growth_s", positive=True)
        if type(fidelity.emission_contact) is not bool:
            raise ValueError("whip_fidelity.emission_contact deve ser booleano")
    if config.forest_obstacles is not None and (
        not isinstance(config.forest_obstacles, ObstacleTileSpec) or config.contact_fidelity is None
    ):
        raise ValueError("forest_obstacles exige geometria física de contato")


def _validate_progression(config: SimConfig) -> None:
    spec = config.progression
    if not isinstance(spec, ProgressionSpec) or not isinstance(spec.gems, GemSpec):
        raise ValueError("progression exige uma configuração de gemas e equipamentos")
    gems = spec.gems
    for name in ("cap", "blood_cap"):
        count = getattr(gems, name)
        _validate_int(count, f"progression.gems.{name}")
        if count == 0:
            raise ValueError(f"progression.gems.{name} deve ser positivo")
    for name in ("radius", "cell_size", "magnetic_scale", "acceleration", "max_speed"):
        _validate_number(getattr(gems, name), f"progression.gems.{name}", positive=name in ("radius", "cell_size"))
    if gems.consolidation not in ("nearest", "oldest"):
        raise ValueError("Política de consolidação desconhecida")
    if not isinstance(gems.drops, Mapping) or not gems.drops.keys() <= config.enemy_types.keys():
        raise ValueError("progression.gems.drops exige tipos cadastrados")
    for drop in (gems.default_drop, *gems.drops.values()):
        if not isinstance(drop, GemDrop) or drop.appearance not in GEM_APPEARANCES:
            raise ValueError("Aparência de gema desconhecida")
        _validate_int(drop.xp, "progression.gems.xp")

    for name in ("offer_count", "active_limit", "passive_limit"):
        _validate_int(getattr(spec, name), f"progression.{name}")
    if spec.offer_count == 0:
        raise ValueError("progression.offer_count deve ser positivo")
    if not isinstance(spec.track_weapons, bool):
        raise ValueError("progression.track_weapons deve ser booleano")
    if spec.player_stats is not None:
        _validate_player_stats(spec.player_stats)
        if not spec.track_weapons:
            raise ValueError("player_stats exige rastreamento de armas")
    catalog = {}
    for item in spec.equipment:
        if (not isinstance(item, EquipmentSpec) or not isinstance(item.id, str) or not item.id
                or item.id in catalog or item.category not in ("active", "passive")
                or not isinstance(item.behavior, str) or not item.max_level):
            raise ValueError("Equipamento inválido ou duplicado")
        if item.behavior == "HorizontalSlash" and item.implemented and config.horizontal_slash is None:
            raise ValueError("HorizontalSlash exige weapon.attack")
        _validate_number(item.offer_weight, "equipment.offer_weight")
        _validate_int(item.unlock_level, "equipment.unlock_level")
        if not item.unlock_level:
            raise ValueError("equipment.unlock_level deve ser positivo")
        if item.weapon is not None:
            if item.category != "active" or item.behavior not in CIRCULAR_BEHAVIORS:
                raise ValueError("weapon exige um comportamento circular disponível")
            _validate_circular_weapon(item.behavior, item.weapon)
        if item.definition is not None:
            if spec.player_stats is None or item.category != "active" or not item.implemented or item.levels:
                raise ValueError("weapon_definition exige uma arma implementada com player_stats")
            _validate_weapon_definition(item)
        elif spec.player_stats is not None and item.implemented:
            if item.category != "passive" or item.behavior != "Attributes":
                raise ValueError("Equipamento no modelo de atributos exige weapon_definition ou Attributes")
        for level in item.levels:
            if not isinstance(level, EquipmentModifiers):
                raise ValueError("Tabela de níveis inválida")
            _validate_number(level.damage_multiplier, "equipment.damage_multiplier", positive=True)
            _validate_number(level.cooldown_multiplier, "equipment.cooldown_multiplier", positive=True)
            _validate_number(level.area_multiplier, "equipment.area_multiplier", positive=True)
            _validate_number(level.lifetime_multiplier, "equipment.lifetime_multiplier", positive=True)
            if item.behavior == "Attributes":
                if spec.player_stats is None or item.category != "passive" or not level.attributes:
                    raise ValueError("Attributes exige efeitos passivos e player_stats")
                for modifier in level.attributes:
                    validate_stat_modifier(modifier)
                    if modifier.stat in RESERVED_STATS:
                        raise ValueError(f"Efeito de equipamento indisponível para {modifier.stat}")
                resolve_player_stats(spec.player_stats, (*spec.player_stats.permanent, *level.attributes))
            elif level.attributes:
                raise ValueError("attributes exige comportamento Attributes")
            if level.parameters is not None:
                if item.weapon is None:
                    raise ValueError("parameters exige uma arma circular base")
                _validate_circular_weapon(item.behavior, level.parameters)
            if level.shots and (item.behavior != "HorizontalSlash" or not spec.track_weapons):
                raise ValueError("shots exige HorizontalSlash com rastreamento de armas")
            for shot in level.shots:
                if (not isinstance(shot, SlashShot) or type(shot.side) is not int or shot.side not in (-1, 1)
                        or not _is_finite_number(shot.offset_y)):
                    raise ValueError("Disparo escalonado inválido")
                _validate_number(shot.delay, "equipment.shots.delay")
        catalog[item.id] = item
    for item in catalog.values():
        if any(not isinstance(req, str) or req not in catalog or req == item.id for req in item.requires):
            raise ValueError("Requisito de equipamento inválido")
    starting = set(spec.starting_equipment)
    if len(starting) != len(spec.starting_equipment) or not starting <= catalog.keys():
        raise ValueError("Equipamento inicial inválido ou duplicado")
    active = slash_count = 0
    for id in starting:
        item = catalog[id]
        if not item.implemented or item.unlock_level != 1 or not set(item.requires) <= starting:
            raise ValueError("Equipamento inicial indisponível")
        if item.category == "active":
            active += 1
            slash_count += item.behavior == "HorizontalSlash"
    if slash_count > 1 or active > spec.active_limit or len(starting) - active > spec.passive_limit:
        raise ValueError("Inventário inicial excede o limite")


def _validate_player_stats(spec: PlayerStatsSpec) -> None:
    if not isinstance(spec, PlayerStatsSpec) or not isinstance(spec.base, PlayerStats):
        raise ValueError("player_stats exige atributos base")
    for name in STAT_NAMES:
        validate_stat_value(name, getattr(spec.base, name))
    for modifier in spec.permanent:
        validate_stat_modifier(modifier)
    bound_names = set()
    for bound in spec.bounds:
        if bound.stat not in STAT_NAMES or bound.stat in bound_names:
            raise ValueError("Limite de atributo inválido ou duplicado")
        for value in (bound.minimum, bound.maximum):
            if value is not None:
                validate_stat_value(bound.stat, value)
        if bound.minimum is not None and bound.maximum is not None and bound.minimum > bound.maximum:
            raise ValueError("Limite mínimo de atributo superior ao máximo")
        bound_names.add(bound.stat)
    resolve_player_stats(spec, spec.permanent)


def _validate_weapon_definition(item: EquipmentSpec) -> None:
    definition = item.definition
    compatibility = definition.compatibility
    excluded = {"HorizontalSlash": ("ProjectileSpeed", "Duration"),
                "DamageAura": ("Amount", "ProjectileSpeed", "Duration")}
    supported = set(OFFENSIVE_STATS).difference(excluded.get(item.behavior, ()))
    if len(set(compatibility)) != len(compatibility) or not set(compatibility) <= supported:
        raise ValueError("Compatibilidade de atributos de arma inválida")
    for name in ("base_speed", "lifetime_extension", "minimum_cycle", "slash_shot_interval",
                 "slash_vertical_step", "orbital_radius_per_area"):
        _validate_number(getattr(definition, name), f"weapon_definition.{name}")
    if definition.initial_fire_delay is not None:
        _validate_number(definition.initial_fire_delay, "weapon_definition.initial_fire_delay")
    for name in ("continuous", "cooldown_includes_intrinsic_duration", "reset_cooldown_on_upgrade"):
        if type(getattr(definition, name)) is not bool:
            raise ValueError(f"weapon_definition.{name} deve ser booleano")
    if definition.continuous != (item.behavior == "DamageAura"):
        raise ValueError("Operação contínua exige DamageAura")
    if item.behavior == "OrbitalProjectile" and definition.orbital_radius_per_area > item.weapon.radius:
        raise ValueError("O raio orbital mínimo deve ser não negativo")
    for level in definition.levels:
        for name in ("damage", "area", "speed", "duration", "cooldown", "hitbox_growth"):
            positive = name in ("area", "cooldown") or (name == "duration" and not definition.continuous)
            _validate_number(getattr(level, name), f"weapon_definition.levels.{name}", positive=positive)
        _validate_int(level.amount, "weapon_definition.levels.amount")
        if level.amount == 0 or (definition.continuous and level.amount != 1):
            raise ValueError("Quantidade de ataques inválida no nível da arma")


def _validate_circular_weapon(behavior: str, spec: CircularWeaponSpec) -> None:
    if not isinstance(spec, CircularWeaponSpec):
        raise ValueError("Parâmetros de arma circular inválidos")
    for name in ("damage", "interval", "lifetime", "radius", "shot_interval", "orbit_radius",
                 "speed", "grow_time", "shrink_time", "bounce_width", "bounce_height"):
        _validate_number(getattr(spec, name), f"equipment.weapon.{name}",
                         positive=name in ("interval", "lifetime", "radius"))
    _validate_int(spec.amount, "equipment.weapon.amount")
    if not spec.amount or (behavior == "DamageAura" and spec.amount != 1):
        raise ValueError("Quantidade de ataques inválida para a arma circular")
    if spec.hit_interval is not None:
        _validate_number(spec.hit_interval, "equipment.weapon.hit_interval", positive=True)
    if not _is_finite_number(spec.body_offset_x):
        raise ValueError("equipment.weapon.body_offset_x deve ser finito")
    if behavior == "BouncingProjectile" and min(spec.bounce_width, spec.bounce_height) <= 2 * spec.radius:
        raise ValueError("Retângulo de ricochete deve comportar o projétil")


def _validate_encounter(config: SimConfig) -> None:
    spec = config.encounter
    if not isinstance(spec, EncounterSpec) or config.viewport is None:
        raise ValueError("encounter exige uma configuração de geração e viewport")
    if config.initial_enemy_count or config.initial_spawn_radius is not None:
        raise ValueError("encounter usa starting_spawns em lugar de spawn.initial_count e spawn.initial_radius")
    if any(wave.spawn_rate or wave.refill_interval <= 0 for wave in config.waves):
        raise ValueError("encounter exige refill_interval positivo e spawn_rate igual a zero")
    _validate_int(spec.starting_spawns, "encounter.starting_spawns")
    _validate_number(spec.starting_at, "encounter.starting_at")
    if spec.starting_spawns and (
        not config.waves
        or config.waves[0].start != 0
        or spec.starting_at >= min(config.waves[0].end, config.duration)
    ):
        raise ValueError("encounter.starting_at deve caber na primeira onda")
    _validate_int(spec.periodic_per_type, "encounter.periodic_per_type")
    _validate_number(spec.refill_multiplier, "encounter.refill_multiplier")
    for name, rect in (("inner", spec.inner), ("outer", spec.outer), ("removal", spec.removal)):
        if not isinstance(rect, SpawnRectangle):
            raise ValueError(f"encounter.{name} deve ser um retângulo")
        _validate_number(rect.width, f"encounter.{name}.width", positive=True)
        _validate_number(rect.height, f"encounter.{name}.height", positive=True)
    if not (spec.inner.width < spec.outer.width < spec.removal.width
            and spec.inner.height < spec.outer.height < spec.removal.height):
        raise ValueError("encounter exige retângulos de geração e remoção em ordem crescente")
    if (not isinstance(spec.relocation_kinds, frozenset)
            or not spec.relocation_kinds <= config.enemy_types.keys()
            or any(config.enemy_types[kind].behavior != "chase" for kind in spec.relocation_kinds)):
        raise ValueError("enemy_relocation.kinds exige tipos de perseguição cadastrados")

    if not isinstance(spec.swarm, (SwarmFormation, SwarmArc)) or not isinstance(spec.encirclement, EncirclementFormation):
        raise ValueError("encounter exige as configurações de swarm e encirclement")
    for name, formation in (("swarm", spec.swarm), ("encirclement", spec.encirclement)):
        _validate_number(formation.width, f"encounter.{name}.width", positive=True)
        _validate_number(formation.height, f"encounter.{name}.height", positive=True)
    _validate_number(spec.encirclement.removal_grace, "encounter.encirclement.removal_grace")
    if spec.encirclement.lifetime_s is not None:
        _validate_number(spec.encirclement.lifetime_s, "encounter.encirclement.lifetime_s", positive=True)
        if spec.encirclement.lifetime_s < spec.encirclement.removal_grace:
            raise ValueError("A vida do cerco deve cobrir a janela de proteção espacial")
    if isinstance(spec.swarm, SwarmArc):
        _validate_number(spec.swarm.arc_degrees, "encounter.swarm.arc_degrees", positive=True)
        _validate_number(spec.swarm.lifetime_s, "encounter.swarm.lifetime_s", positive=True)
        if spec.swarm.arc_degrees > 360:
            raise ValueError("encounter.swarm.arc_degrees deve ser no máximo 360")
        if not spec.swarm.centers_degrees or any(
            not _is_finite_number(center) or not -180 <= center <= 180 for center in spec.swarm.centers_degrees
        ):
            raise ValueError("encounter.swarm.centers_degrees exige ângulos em [-180, 180]")
    else:
        _validate_int(spec.swarm.columns, "encounter.swarm.columns")
        if spec.swarm.columns == 0:
            raise ValueError("encounter.swarm.columns deve ser positivo")
        _validate_number(spec.swarm.side_offset, "encounter.swarm.side_offset", positive=True)
        _validate_number(spec.swarm.removal_grace, "encounter.swarm.removal_grace")

    if not isinstance(spec.events, (list, tuple)):
        raise ValueError("encounter.events deve ser uma sequência de eventos")
    peripheral = {kind for wave in config.waves for kind, weight in wave.mix.items() if weight > 0}
    last = 0.0
    for event in spec.events:
        if not isinstance(event, SpawnEvent) or not isinstance(event.kind, str) or event.kind not in config.enemy_types:
            raise ValueError("encounter.events exige eventos de tipos cadastrados")
        _validate_number(event.time, "encounter.events.time")
        _validate_int(event.count, "encounter.events.count")
        if event.time < last or event.time > config.duration or event.count == 0:
            raise ValueError("encounter.events exige datas ordenadas dentro da duração e contagens positivas")
        if event.formation not in ("periphery", "swarm", "encirclement"):
            raise ValueError("encounter.events.formation desconhecida")
        if event.hp_per_player_level is not None:
            _validate_number(event.hp_per_player_level, "encounter.events.hp_per_player_level", positive=True)
            if event.formation == "swarm":
                raise ValueError("hp_per_player_level está disponível no cerco ou na periferia")
        if event.probability is not None:
            _validate_number(event.probability, "encounter.events.probability")
            if event.probability > 1:
                raise ValueError("encounter.events.probability deve estar em [0, 1]")
        if event.persist_offscreen is not None and (
                type(event.persist_offscreen) is not bool or event.formation != "periphery"):
            raise ValueError("persist_offscreen exige evento periférico e valor booleano")
        if event.formation == "periphery":
            peripheral.add(event.kind)
        last = event.time

    for kind in peripheral | spec.relocation_kinds:
        enemy = config.enemy_types[kind]
        radius = enemy.radius if enemy.radius_max is None else enemy.radius_max
        if (config.viewport.width / 2 + radius >= spec.outer.width / 2
                and config.viewport.height / 2 + radius >= spec.outer.height / 2):
            raise ValueError(f"encounter.outer não comporta {kind} fora da área visível")


def _validate_spatial_config(config: SimConfig) -> None:
    contact = config.contact_fidelity
    if contact is not None:
        if (not isinstance(contact, ContactFidelitySpec) or config.player_name != "Character01"
                or config.player_radius != 0.09 or config.contact_timing != "inclusive"):
            raise ValueError("A fidelidade de contato v1 exige Antonio com o corpo e o perfil de contato calibrados")
        if len(contact.player_offset) != 2 or not all(map(_is_finite_number, contact.player_offset)):
            raise ValueError("contact_fidelity exige um offset de jogador finito em dois eixos")
        _validate_number(contact.separation_slop, "contact_fidelity.separation_slop_u", positive=True)
        _validate_number(contact.damage_lock, "contact_fidelity.damage_lock_s", positive=True)
        known_ids = {spec.experimental_id for spec in config.enemy_types.values()}
        for kind, samples in contact.enemy_offset_samples.items():
            if type(kind) is not int or kind not in known_ids or not samples:
                raise ValueError("contact_fidelity exige tabela de offsets de um tipo conhecido")
            previous = 0.0
            for radius, x, y in samples:
                if not all(map(_is_finite_number, (radius, x, y))) or radius <= previous:
                    raise ValueError("contact_fidelity exige raios positivos crescentes e offsets finitos")
                previous = radius

    viewport = config.viewport
    if viewport is not None:
        if not isinstance(viewport, ViewportSpec):
            raise ValueError("viewport deve ser um ViewportSpec")
        _validate_number(viewport.width, "viewport.width", positive=True)
        _validate_number(viewport.height, "viewport.height", positive=True)
        _validate_number(viewport.reference_pixels_per_unit, "viewport.reference_pixels_per_unit", positive=True)

    separation = config.separation
    if separation is not None:
        if not isinstance(separation, SeparationSpec):
            raise ValueError("separation deve ser um SeparationSpec")
        _validate_int(separation.iterations, "separation.iterations")
        if separation.iterations == 0:
            raise ValueError("separation.iterations deve ser positivo")
        _validate_number(separation.relaxation, "separation.relaxation", positive=True)
        _validate_number(separation.allowed_overlap, "separation.allowed_overlap")
        if separation.relaxation > 1 or separation.allowed_overlap >= 1:
            raise ValueError("separation exige relaxation em (0, 1] e allowed_overlap em [0, 1)")

    marker = config.merchant_marker
    if marker is not None:
        if not isinstance(marker, MerchantMarkerSpec):
            raise ValueError("merchant_marker deve ser um MerchantMarkerSpec")
        if not _is_finite_number(marker.offset_x) or not _is_finite_number(marker.offset_y):
            raise ValueError("merchant_marker exige coordenadas finitas")
        _validate_number(marker.radius, "merchant_marker.radius", positive=True)


def _validate_slash(spec: HorizontalSlashSpec | None) -> None:
    if not isinstance(spec, HorizontalSlashSpec):
        raise ValueError("horizontal_slash exige a seção weapon.attack")
    _validate_int(spec.level, "weapon.attack.level")
    if spec.level == 0:
        raise ValueError("weapon.attack.level deve ser positivo")
    _validate_number(spec.lifetime, "weapon.attack.lifetime", positive=True)
    if not isinstance(spec.follow_player, bool):
        raise ValueError("weapon.attack.follow_player deve ser booleano")
    if spec.hit_policy not in ("once_per_attack", "interval"):
        raise ValueError("weapon.attack.hit_policy desconhecida")
    _validate_number(spec.repeat_interval, "weapon.attack.repeat_interval", positive=spec.hit_policy == "interval")
    if not isinstance(spec.geometry, (tuple, list)) or not spec.geometry:
        raise ValueError("weapon.attack.geometry exige ao menos um quadro")
    previous = -1.0
    for frame in spec.geometry:
        if not isinstance(frame, SlashKeyframe):
            raise ValueError("weapon.attack.geometry exige quadros SlashKeyframe")
        _validate_number(frame.progress, "weapon.attack.geometry.progress")
        if frame.progress > 1 or frame.progress <= previous or (previous == -1 and frame.progress != 0):
            raise ValueError("weapon.attack.geometry exige progresso crescente de 0 a 1")
        _validate_number(frame.width, "weapon.attack.geometry.width", positive=True)
        _validate_number(frame.height, "weapon.attack.geometry.height", positive=True)
        if not _is_finite_number(frame.offset_x) or not _is_finite_number(frame.offset_y):
            raise ValueError("weapon.attack.geometry exige offsets finitos")
        previous = frame.progress
