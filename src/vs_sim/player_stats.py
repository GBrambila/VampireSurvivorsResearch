"""Atributos efetivos do personagem e composição das fontes de bônus."""

from dataclasses import dataclass, fields
from math import fsum, isfinite, prod
from typing import Iterable


@dataclass(frozen=True)
class PlayerStats:
    MaxHealth: float
    MoveSpeed: float
    Magnet: float
    Armor: float = 0.0
    Recovery: float = 0.0
    Might: float = 1.0
    Area: float = 1.0
    Amount: int = 0
    ProjectileSpeed: float = 1.0
    Duration: float = 1.0
    Cooldown: float = 1.0
    Growth: float = 1.0
    Luck: float = 1.0
    Curse: float = 1.0
    Greed: float = 1.0
    Revival: int = 0


STAT_NAMES = tuple(field.name for field in fields(PlayerStats))
INTEGER_STATS = frozenset(("Amount", "Revival"))
POSITIVE_STATS = frozenset(("MaxHealth", "Area", "Duration", "Cooldown"))
RESERVED_STATS = frozenset(("Luck", "Curse", "Greed", "Revival"))


@dataclass(frozen=True)
class StatModifier:
    stat: str
    operation: str
    value: float


@dataclass(frozen=True)
class StatBounds:
    stat: str
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class PlayerStatsSpec:
    base: PlayerStats
    permanent: tuple[StatModifier, ...] = ()
    bounds: tuple[StatBounds, ...] = ()


def validate_stat_value(name: str, value: float) -> None:
    if (name not in STAT_NAMES or type(value) not in (int, float) or not isfinite(value)
            or value < 0 or (name in POSITIVE_STATS and value == 0)
            or (name in INTEGER_STATS and value != int(value))):
        raise ValueError(f"Valor inválido para {name}")


def validate_stat_modifier(modifier: StatModifier) -> None:
    name, operation, value = modifier.stat, modifier.operation, modifier.value
    if (name not in STAT_NAMES or operation not in ("flat", "percent", "multiply", "set")
            or type(value) not in (int, float) or not isfinite(value)
            or (operation == "multiply" and value < 0)
            or (name in INTEGER_STATS and (operation not in ("flat", "set") or value != int(value)))):
        raise ValueError(f"Modificador inválido para {name}")
    if operation == "set":
        validate_stat_value(name, value)


def resolve_player_stats(spec: PlayerStatsSpec, modifiers: Iterable[StatModifier]) -> PlayerStats:
    grouped = {name: {} for name in STAT_NAMES}
    for modifier in modifiers:
        grouped[modifier.stat].setdefault(modifier.operation, []).append(modifier.value)
    bounds = {limit.stat: limit for limit in spec.bounds}
    resolved = {}
    for name, operations in grouped.items():
        if "set" in operations:
            value = operations["set"][-1]
        else:
            base = getattr(spec.base, name) + fsum(operations.get("flat", ()))
            value = base * (1 + fsum(operations.get("percent", ()))) * prod(operations.get("multiply", ()))
        limit = bounds.get(name)
        if limit is not None:
            if limit.minimum is not None:
                value = max(value, limit.minimum)
            if limit.maximum is not None:
                value = min(value, limit.maximum)
        validate_stat_value(name, value)
        resolved[name] = int(value) if name in INTEGER_STATS else value
    return PlayerStats(**resolved)
