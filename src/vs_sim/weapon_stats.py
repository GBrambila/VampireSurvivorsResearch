"""Níveis de armas e aplicação explícita de atributos ofensivos."""

from dataclasses import dataclass

from .player_stats import PlayerStats


OFFENSIVE_STATS = ("Might", "Area", "Amount", "ProjectileSpeed", "Duration", "Cooldown")


@dataclass(frozen=True)
class WeaponLevelDelta:
    """Valores acumulados do nível, relativos à arma base onde indicado."""

    damage: float
    amount: int
    cooldown: float
    duration: float = 0.0
    area: float = 1.0
    speed: float = 1.0
    hitbox_growth: float = 0.0


@dataclass(frozen=True)
class EffectiveWeaponStats:
    damage: float
    amount: int
    area: float
    speed: float
    duration: float
    cooldown: float
    cycle: float | None


@dataclass(frozen=True)
class WeaponDefinition:
    levels: tuple[WeaponLevelDelta, ...]
    compatibility: tuple[str, ...]
    base_speed: float = 0.0
    lifetime_extension: float = 0.0
    cooldown_includes_intrinsic_duration: bool = False
    continuous: bool = False
    minimum_cycle: float = 0.0
    reset_cooldown_on_upgrade: bool = False
    slash_shot_interval: float = 0.0
    slash_vertical_step: float = 0.0
    orbital_radius_per_area: float = 0.0
    initial_fire_delay: float | None = None

    def resolve(self, level: int, player: PlayerStats) -> EffectiveWeaponStats:
        own = self.levels[level - 1]

        def bonus(name: str, neutral: float = 1.0):
            return getattr(player, name) if name in self.compatibility else neutral

        cooldown = own.cooldown * bonus("Cooldown")
        duration_for_cooldown = own.duration if self.cooldown_includes_intrinsic_duration else 0.0
        return EffectiveWeaponStats(
            damage=own.damage * bonus("Might"),
            amount=own.amount + bonus("Amount", 0),
            area=own.area * bonus("Area"),
            speed=self.base_speed * own.speed * bonus("ProjectileSpeed"),
            duration=own.duration * bonus("Duration") + self.lifetime_extension,
            cooldown=cooldown,
            cycle=None if self.continuous else max(self.minimum_cycle, cooldown + duration_for_cooldown),
        )
