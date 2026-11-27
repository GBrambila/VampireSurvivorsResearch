"""Ações discretas e adaptador legado de observação para replays."""

from dataclasses import dataclass
from enum import IntEnum
import math
from numbers import Integral

from .config import SimConfig
from .progression import UpgradeOption
from .sim import Simulation, StepResult


class Action(IntEnum):
    IDLE = 0
    EAST = 1
    SOUTHEAST = 2
    SOUTH = 3
    SOUTHWEST = 4
    WEST = 5
    NORTHWEST = 6
    NORTH = 7
    NORTHEAST = 8


_DIRECTIONS = {
    Action.IDLE: (0.0, 0.0),
    Action.EAST: (1.0, 0.0),
    Action.SOUTHEAST: (1.0, 1.0),
    Action.SOUTH: (0.0, 1.0),
    Action.SOUTHWEST: (-1.0, 1.0),
    Action.WEST: (-1.0, 0.0),
    Action.NORTHWEST: (-1.0, -1.0),
    Action.NORTH: (0.0, -1.0),
    Action.NORTHEAST: (1.0, -1.0),
}

ACTION_KEYS = (
    (), ("D",), ("D", "S"), ("S",), ("S", "A"), ("A",), ("A", "W"), ("W",), ("W", "D"),
)


def discrete_direction(action: Action | int) -> tuple[float, float]:
    if not isinstance(action, Integral) or isinstance(action, bool):
        raise ValueError("A ação discreta deve ser um inteiro de 0 a 8")
    try:
        return _DIRECTIONS[Action(action)]
    except ValueError as exc:
        raise ValueError("A ação discreta deve ser um inteiro de 0 a 8") from exc


@dataclass(frozen=True)
class EnemyObservation:
    id: int
    kind: str
    relative_xy: tuple[float, float]
    hp: float
    contact_cooldown: float


@dataclass(frozen=True)
class OrbObservation:
    relative_xy: tuple[float, float]
    xp: int


@dataclass(frozen=True)
class Observation:
    result: StepResult
    duration: float
    player_xy: tuple[float, float]
    player_facing: tuple[float, float]
    weapon_timer: float
    spawn_budget: float
    enemies: tuple[EnemyObservation, ...]
    orbs: tuple[OrbObservation, ...]


class SimulationEnv:
    """Adaptador com passo fixo que delega as regras ao simulador."""

    def __init__(
        self, config: SimConfig | None = None, *, seed: int = 1, dt: float = 1 / 60
    ) -> None:
        try:
            valid_dt = not isinstance(dt, bool) and math.isfinite(dt) and dt > 0
        except (TypeError, ValueError, OverflowError):
            valid_dt = False
        if not valid_dt:
            raise ValueError("dt deve ser finito e > 0")
        self._dt = float(dt)
        self._sim = Simulation(config, seed=seed)

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def simulation(self) -> Simulation:
        return self._sim

    def advance_ticks(self, movement: tuple[float, float], ticks: int) -> StepResult:
        """Avança em ticks nominais sem produzir a observação diagnóstica legada."""
        return self._sim.advance_ticks(movement, ticks)

    @property
    def pending_upgrades(self) -> tuple[UpgradeOption, ...]:
        return self._sim.pending_upgrades

    def choose_upgrade(self, equipment_id: str) -> Observation:
        self._sim.choose_upgrade(equipment_id)
        return self.observe()

    def reset(self, seed: int | None = None) -> Observation:
        self._sim.reset(seed)
        return self.observe()

    def step(self, action: Action | int | tuple[float, float]) -> Observation:
        if self._sim.done:
            return self.observe()
        if isinstance(action, int):
            action = discrete_direction(action)
        result = self._sim.step(action, self._dt)
        return self._observe(result)

    def observe(self) -> Observation:
        return self._observe(self._sim.result())

    def _observe(self, result: StepResult) -> Observation:
        sim = self._sim
        x, y = sim.player.x, sim.player.y
        if sim.progression is None:
            orbs = tuple(OrbObservation((orb.x - x, orb.y - y), orb.value) for orb in sim.orbs)
        else:
            orbs = tuple(
                OrbObservation((gem.x - x, gem.y - y), gem.xp)
                for gem in sim.progression.gems.entities.values()
            )
        return Observation(
            result=result,
            duration=sim.cfg.duration,
            player_xy=(x, y),
            player_facing=sim.player.facing,
            weapon_timer=sim.weapon_timer,
            spawn_budget=sim.spawn_budget,
            enemies=tuple(
                EnemyObservation(
                    enemy.id, enemy.kind, (enemy.x - x, enemy.y - y),
                    enemy.hp, enemy.touch_cd,
                )
                for enemy in sorted(sim.enemies, key=lambda enemy: enemy.id)
            ),
            orbs=orbs,
        )
