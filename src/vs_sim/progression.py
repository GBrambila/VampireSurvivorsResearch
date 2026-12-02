"""Experiência cumulativa, inventário e escolhas determinísticas."""

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import isqrt
from random import Random
from typing import TYPE_CHECKING

from .attacks import HorizontalSlash, SlashShot, WeaponRuntime, WeaponTotals
from .circular_weapons import CIRCULAR_BEHAVIORS, CircularWeapon, CircularWeaponSpec
from .gems import Gems, GemSpec
from .player_stats import PlayerStats, PlayerStatsSpec, StatModifier, resolve_player_stats, validate_stat_modifier
from .weapon_stats import WeaponDefinition

if TYPE_CHECKING:
    from .sim import Simulation


@dataclass(frozen=True)
class EquipmentModifiers:
    damage_multiplier: float = 1.0
    cooldown_multiplier: float = 1.0
    area_multiplier: float = 1.0
    lifetime_multiplier: float = 1.0
    shots: tuple[SlashShot, ...] = ()
    parameters: CircularWeaponSpec | None = None
    attributes: tuple[StatModifier, ...] = ()


@dataclass(frozen=True)
class EquipmentSpec:
    id: str
    category: str
    behavior: str
    levels: tuple[EquipmentModifiers, ...]
    requires: tuple[str, ...] = ()
    offer_weight: float = 1.0
    weapon: CircularWeaponSpec | None = None
    definition: WeaponDefinition | None = None
    unlock_level: int = 1

    @property
    def max_level(self) -> int:
        return len(self.levels) if self.definition is None else len(self.definition.levels)

    @property
    def implemented(self) -> bool:
        if self.category == "active":
            return self.behavior == "HorizontalSlash" or (
                self.behavior in CIRCULAR_BEHAVIORS and self.weapon is not None
            )
        return self.category == "passive" and self.behavior in ("Modifiers", "Attributes")


@dataclass(frozen=True)
class ProgressionSpec:
    gems: GemSpec
    equipment: tuple[EquipmentSpec, ...]
    starting_equipment: tuple[str, ...]
    active_limit: int
    passive_limit: int
    offer_count: int
    track_weapons: bool = False
    player_stats: PlayerStatsSpec | None = None


@dataclass
class Equipment:
    spec: EquipmentSpec
    level: int
    runtime: WeaponRuntime | None = None


@dataclass(frozen=True)
class UpgradeOption:
    equipment_id: str
    level: int
    acquire: bool


def xp_threshold(level: int) -> int:
    return 5 * (level - 1) ** 2


def _reported_xp(value: int | Fraction) -> int | float:
    return int(value) if value.denominator == 1 else float(value)


class Progression:
    def __init__(self, spec: ProgressionSpec, sim: "Simulation") -> None:
        self.spec = spec
        self.gems = Gems(spec.gems)
        self.rng = Random(sim.seed ^ 0xC51E)
        self.inventory: dict[str, Equipment] = {}
        self.catalog = {item.id: item for item in spec.equipment}
        self.weapon_totals: dict[str, WeaponTotals] = {}
        self.total_xp = 0
        self.collected_xp = 0
        self.granted_xp = 0
        self.growth_xp = Fraction()
        self.damage_multiplier = 1.0
        self.cooldown_multiplier = 1.0
        self.player_stats: PlayerStats | None = None
        self.temporary_modifiers: dict[str, tuple[StatModifier, ...]] = {}
        self.pending: tuple[UpgradeOption, ...] = ()
        self.offers: list[dict] = []
        self.selections: list[dict] = []
        self.levels_reached: list[dict] = []
        for id in spec.starting_equipment:
            equipment = self.catalog[id]
            self._equip(sim, equipment)
            definition = equipment.definition
            if definition is not None and definition.initial_fire_delay is not None:
                self.inventory[id].runtime.next_fire_at = definition.initial_fire_delay
        self._refresh_modifiers(sim)
        self._sync_xp(sim)

    def _equip(self, sim: "Simulation", spec: EquipmentSpec, level: int = 1) -> None:
        runtime = None
        if spec.behavior == "HorizontalSlash":
            totals = self.weapon_totals.setdefault(spec.id, WeaponTotals()) if self.spec.track_weapons else None
            runtime = HorizontalSlash(sim.cfg.horizontal_slash, spec.id if totals is not None else None,
                                      totals, fidelity=sim.cfg.whip_fidelity)
            sim.slash = runtime
        elif spec.weapon is not None:
            totals = self.weapon_totals.setdefault(spec.id, WeaponTotals())
            runtime = CircularWeapon(spec.id, spec.behavior, spec.weapon, sim.seed, totals)
        self.inventory[spec.id] = Equipment(spec, level, runtime)

    def _refresh_modifiers(self, sim: "Simulation") -> None:
        if self.spec.player_stats is not None:
            self._refresh_attributes(sim, self._resolve_stats(sim))
            return
        damage = cooldown = 1.0
        passive_damage = passive_cooldown = 1.0
        for item in self.inventory.values():
            modifiers = item.spec.levels[item.level - 1]
            if item.spec.category == "passive":
                passive_damage *= modifiers.damage_multiplier
                passive_cooldown *= modifiers.cooldown_multiplier
            if item.spec.category == "passive" or isinstance(item.runtime, HorizontalSlash):
                damage *= modifiers.damage_multiplier
                cooldown *= modifiers.cooldown_multiplier
        for item in self.inventory.values():
            modifiers = item.spec.levels[item.level - 1]
            runtime = item.runtime
            if isinstance(runtime, HorizontalSlash):
                base = runtime.base_spec
                runtime.spec = replace(base, level=item.level, lifetime=base.lifetime * modifiers.lifetime_multiplier,
                                       geometry=tuple(
                                           replace(frame, width=frame.width * modifiers.area_multiplier,
                                                   height=frame.height * modifiers.area_multiplier)
                                           for frame in base.geometry))
                runtime.shots = modifiers.shots
            elif isinstance(runtime, CircularWeapon):
                runtime.level = item.level
                runtime.config = modifiers.parameters or item.spec.weapon
                runtime.damage_multiplier = passive_damage * modifiers.damage_multiplier
                runtime.cooldown_multiplier = passive_cooldown * modifiers.cooldown_multiplier
        self.damage_multiplier = damage
        self.cooldown_multiplier = cooldown

    def stat_sources(self, sim: "Simulation", passive_change: tuple[str, int] | None = None,
                     temporary: dict[str, tuple[StatModifier, ...]] | None = None,
                     *, player_level: int | None = None) -> dict:
        level = sim.player.level if player_level is None else player_level
        bonus = min(sim.cfg.might_bonus_cap, level // 10 * sim.cfg.might_per_10_levels)
        passive_levels = {key: item.level for key, item in self.inventory.items() if item.spec.category == "passive"}
        if passive_change is not None:
            key, level = passive_change
            passive_levels[key] = level
        return {
            "intrinsic": (StatModifier("Might", "percent", bonus),) if bonus else (),
            "permanent": self.spec.player_stats.permanent,
            "passives": {key: self.catalog[key].levels[level - 1].attributes
                         for key, level in passive_levels.items() if level},
            "temporary": self.temporary_modifiers if temporary is None else temporary,
        }

    def _resolve_stats(self, sim: "Simulation", passive_change: tuple[str, int] | None = None,
                       temporary: dict[str, tuple[StatModifier, ...]] | None = None,
                       *, player_level: int | None = None) -> PlayerStats:
        sources = self.stat_sources(sim, passive_change, temporary, player_level=player_level)
        modifiers = (*sources["intrinsic"], *sources["permanent"],
                     *(modifier for group in sources["passives"].values() for modifier in group),
                     *(modifier for group in sources["temporary"].values() for modifier in group))
        return resolve_player_stats(self.spec.player_stats, modifiers)

    def _refresh_attributes(self, sim: "Simulation", stats: PlayerStats) -> None:
        player = sim.player
        player.hp = stats.MaxHealth if self.player_stats is None else min(player.hp, stats.MaxHealth)
        player.max_hp = stats.MaxHealth
        player.speed = stats.MoveSpeed
        player.magnetic_radius = stats.Magnet
        self.player_stats = stats
        for item in self.inventory.values():
            definition = item.spec.definition
            if definition is None:
                continue
            effective = definition.resolve(item.level, stats)
            runtime = item.runtime
            if isinstance(runtime, HorizontalSlash):
                runtime.configure_attributes(item.level, definition, effective)
            else:
                runtime.configure_attributes(item.level, definition, effective, item.spec.weapon)

    def set_temporary_modifiers(self, sim: "Simulation", source: str, modifiers: tuple[StatModifier, ...]) -> None:
        if self.player_stats is None or sim.done or self.pending:
            raise ValueError("Atributos indisponíveis durante a escolha ou após o episódio")
        for modifier in modifiers:
            validate_stat_modifier(modifier)
        temporary = self.temporary_modifiers.copy()
        if modifiers:
            temporary[source] = modifiers
        else:
            temporary.pop(source, None)
        stats = self._resolve_stats(sim, temporary=temporary)
        self._refresh_attributes(sim, stats)
        self.temporary_modifiers = temporary

    def active_weapons(self):
        return (item.runtime for item in self.inventory.values() if item.runtime is not None)

    def set_equipment_for_test(self, sim: "Simulation", equipment_id: str, level: int, *, isolate=False) -> None:
        spec = self.catalog.get(equipment_id)
        if sim.done or self.pending:
            raise ValueError("Resolva a escolha ou reinicie antes de editar o inventário")
        if spec is None or not spec.implemented or type(level) is not int or not 0 <= level <= spec.max_level:
            raise ValueError("Equipamento ou nível indisponível")
        if isolate and self.player_stats is not None and (spec.category != "active" or level == 0):
            raise ValueError("Selecione uma arma para isolar")
        if not isolate and level and equipment_id not in self.inventory:
            limit = self.spec.active_limit if spec.category == "active" else self.spec.passive_limit
            if sum(item.spec.category == spec.category for item in self.inventory.values()) >= limit:
                raise ValueError("Inventário cheio")
            if spec.behavior == "HorizontalSlash" and sim.slash is not None:
                raise ValueError("HorizontalSlash já está ativo")
        remove = [key for key, item in self.inventory.items()
                  if (key == equipment_id and not level)
                  or (isolate and key != equipment_id and (self.player_stats is None or item.spec.category == "active"))]
        for key in remove:
            runtime = self.inventory.pop(key).runtime
            if runtime is not None:
                runtime.finish(sim, sim.t, reason="equipment_removed")
                if runtime is sim.slash:
                    sim.slash = None
                    sim.weapon_timer = 0.0
        if level:
            if equipment_id in self.inventory:
                self.inventory[equipment_id].level = level
            else:
                self._equip(sim, spec, level)
        self._refresh_modifiers(sim)

    def _offer(self, options: list[UpgradeOption]) -> tuple[UpgradeOption, ...]:
        count = min(len(options), self.spec.offer_count)
        weights = [self.catalog[option.equipment_id].offer_weight for option in options]
        if len(set(weights)) == 1:
            return tuple(self.rng.sample(options, count))
        chosen = []
        for _ in range(count):
            index = self.rng.choices(range(len(options)), weights=weights)[0]
            chosen.append(options.pop(index))
            weights.pop(index)
        return tuple(chosen)

    def _sync_xp(self, sim: "Simulation") -> None:
        level = sim.player.level
        current = xp_threshold(level)
        sim.player.xp = _reported_xp(self.total_xp - current)
        sim.player.xp_to_next = xp_threshold(level + 1) - current

    def add_xp(self, sim: "Simulation", amount: int, *, collected: bool, time: float) -> None:
        if collected:
            self.collected_xp += amount
            if self.player_stats is not None and self.player_stats.Growth != 1:
                self.growth_xp += amount * (Fraction(str(self.player_stats.Growth)) - 1)
        else:
            self.granted_xp += amount
        self.total_xp = self.collected_xp + self.granted_xp
        if self.growth_xp:
            self.total_xp += self.growth_xp
        self._prepare(sim, time)

    def _prepare(self, sim: "Simulation", time: float) -> None:
        self._sync_xp(sim)
        if self.pending:
            return
        if self.total_xp >= xp_threshold(sim.player.level + 1):
            options = self._eligible(sim.player.level + 1)
            if options:
                self.pending = self._offer(options)
                self.offers.append({
                    "level": sim.player.level + 1, "time": time,
                    "options": [asdict(option) for option in self.pending],
                })
                return
            first = sim.player.level + 1
            last = isqrt(self.total_xp // 5) + 1
            # Ao pular níveis sem escolhas, pare no primeiro desbloqueio alcançável.
            unlock = min((item.unlock_level for item in self.catalog.values()
                          if first < item.unlock_level <= last and item.implemented and item.offer_weight), default=None)
            sim.player.level = last if unlock is None else unlock - 1
            self.levels_reached.append({"first": first, "last": sim.player.level, "time": time})
            if self.player_stats is not None:
                self._refresh_modifiers(sim)
            if unlock is None:
                self._sync_xp(sim)
            else:
                self._prepare(sim, time)

    def _eligible(self, player_level: int) -> list[UpgradeOption]:
        active = sum(item.spec.category == "active" for item in self.inventory.values())
        passive = len(self.inventory) - active
        options = []
        for spec in self.catalog.values():
            if (not spec.implemented or spec.offer_weight == 0 or player_level < spec.unlock_level
                    or not all(req in self.inventory for req in spec.requires)):
                continue
            item = self.inventory.get(spec.id)
            if item is not None:
                if item.level < spec.max_level:
                    options.append(UpgradeOption(spec.id, item.level + 1, False))
            elif ((spec.category == "active" and active < self.spec.active_limit
                   and (spec.behavior != "HorizontalSlash"
                        or not any(isinstance(owned.runtime, HorizontalSlash) for owned in self.inventory.values())))
                  or (spec.category == "passive" and passive < self.spec.passive_limit)):
                options.append(UpgradeOption(spec.id, 1, True))
        return options

    def preview_upgrade(self, sim: "Simulation", option: UpgradeOption) -> dict[str, tuple[float | None, float]]:
        spec = self.catalog[option.equipment_id]
        if self.player_stats is None:
            return {}
        next_player_level = sim.player.level + 1
        if spec.category == "passive":
            after = self._resolve_stats(sim, (spec.id, option.level), player_level=next_player_level)
            return {modifier.stat: (getattr(self.player_stats, modifier.stat), getattr(after, modifier.stat))
                    for modifier in spec.levels[option.level - 1].attributes}
        definition = spec.definition
        after = definition.resolve(option.level, self._resolve_stats(sim, player_level=next_player_level))
        before = None if option.acquire else definition.resolve(option.level - 1, self.player_stats)
        labels = {"damage": "Dano", "area": "Área", "amount": "Qtd.", "speed": "Velocidade",
                  "duration": "Vida (s)", "cooldown": "Reacerto (s)" if definition.continuous else "Recarga (s)",
                  "cycle": "Ciclo (s)"}
        result = {}
        for name, label in labels.items():
            value = getattr(after, name)
            old = getattr(before, name) if before is not None else None
            if value is not None and (old != value if before is not None else value != 0):
                if name != "cycle" or after.cycle != after.cooldown:
                    result[label] = old, value
        return result

    def choose(self, sim: "Simulation", equipment_id: str) -> UpgradeOption:
        option = next((opt for opt in self.pending if opt.equipment_id == equipment_id), None)
        if option is None:
            raise ValueError("Melhoria indisponível")
        if option.acquire:
            self._equip(sim, self.catalog[option.equipment_id])
        else:
            self.inventory[option.equipment_id].level = option.level
        self.pending = ()
        sim.player.level += 1
        self._refresh_modifiers(sim)
        equipped = self.inventory[option.equipment_id]
        definition = equipped.spec.definition
        if definition is not None and definition.reset_cooldown_on_upgrade:
            equipped.runtime.next_fire_at = None
        self.levels_reached.append({"first": sim.player.level, "last": sim.player.level, "time": sim.t})
        self.selections.append({"level": sim.player.level, "time": sim.t, **asdict(option)})
        self._prepare(sim, sim.t)
        return option

    def report(self, level: int) -> dict:
        report = {
            "xp_total": _reported_xp(self.total_xp), "xp_collected": self.collected_xp, "xp_granted": self.granted_xp,
            "xp_generated": self.gems.generated_xp, "xp_available": self.gems.available_xp,
            "gems_consolidated": self.gems.consolidated, "level_reached": level,
            "levels_reached": self.levels_reached.copy(),
            "offers": self.offers.copy(), "selections": self.selections.copy(),
            "equipment": [
                {"id": item.spec.id, "category": item.spec.category, "level": item.level,
                 "max_level": item.spec.max_level,
                 "next_fire_at": item.runtime.next_fire_at if item.runtime is not None else None}
                for item in self.inventory.values()
            ],
        }
        if self.spec.track_weapons or self.weapon_totals:
            report["weapons"] = {id: asdict(totals) for id, totals in self.weapon_totals.items()}
        if self.player_stats is not None:
            report["xp_growth_bonus"] = _reported_xp(self.growth_xp)
            report["player_stats"] = asdict(self.player_stats)
            report["effective_weapons"] = {
                weapon.equipment_id: asdict(weapon.stats) for weapon in self.active_weapons()
            }
        return report


def choose_automatic_upgrades(sim: "Simulation") -> None:
    """Política de bancada estável: escolhe sempre a primeira opção oferecida."""
    while sim.pending_upgrades:
        sim.choose_upgrade(sim.pending_upgrades[0].equipment_id)
