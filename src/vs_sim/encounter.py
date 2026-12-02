"""Geração periférica, ondas periódicas e eventos do cenário ampliado."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atan2, ceil, cos, degrees, inf, nextafter, radians, sin, tau
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import WaveSpec
    from .sim import Simulation


SCHEDULE_MARGIN = 1e-9


@dataclass(frozen=True)
class SpawnRectangle:
    width: float
    height: float


@dataclass(frozen=True)
class SwarmFormation:
    columns: int
    width: float
    height: float
    side_offset: float
    removal_grace: float


@dataclass(frozen=True)
class SwarmArc:
    width: float
    height: float
    arc_degrees: float
    centers_degrees: tuple[float, ...]
    lifetime_s: float


@dataclass(frozen=True)
class EncirclementFormation:
    width: float
    height: float
    removal_grace: float
    lifetime_s: float | None = None


@dataclass(frozen=True)
class SpawnEvent:
    time: float
    kind: str
    count: int
    formation: str = "periphery"
    hp_per_player_level: float | None = None
    probability: float | None = None
    persist_offscreen: bool | None = None


@dataclass(frozen=True)
class EncounterSpec:
    inner: SpawnRectangle
    outer: SpawnRectangle
    removal: SpawnRectangle
    starting_spawns: int
    starting_at: float
    periodic_per_type: int
    refill_multiplier: float
    swarm: SwarmFormation | SwarmArc
    encirclement: EncirclementFormation
    events: tuple[SpawnEvent, ...] = ()
    relocation_kinds: frozenset[str] = frozenset()


class Encounter:
    def __init__(self, spec: EncounterSpec, duration: float) -> None:
        self.spec = spec
        self.events = tuple(event for event in spec.events if event.time < duration)
        self.executed: list[SpawnEvent] = []
        self._skipped_events = 0
        self.starting_pending = spec.starting_spawns > 0
        self.wave: WaveSpec | None = None
        self.pulse_index = 1
        self.next_pulse = inf
        self.regular_spawned = 0
        self.special_spawned = 0
        self.removed = 0
        self.relocated = 0
        self.peak_alive = 0
        self._next_expiry = inf

    @property
    def next_event(self) -> SpawnEvent | None:
        index = len(self.executed) + self._skipped_events
        return self.events[index] if index < len(self.events) else None

    def boundary(self, wave: WaveSpec | None, limit: float) -> float:
        if wave is not self.wave:
            self.wave = wave
            self.pulse_index = 1
            self._set_pulse()
        event = self.next_event
        return min(
            limit, self.next_pulse, self._next_expiry,
            self.spec.starting_at if self.starting_pending else inf,
            event.time if event is not None else inf,
        )

    def _set_pulse(self) -> None:
        self.next_pulse = inf
        if self.wave is not None:
            deadline = self.wave.start + self.pulse_index * self.wave.refill_interval
            if deadline < self.wave.end - SCHEDULE_MARGIN:
                self.next_pulse = deadline

    def advance(self, sim: Simulation, wave: WaveSpec | None) -> None:
        self._remove_distant(sim)
        if sim.done or sim.t >= sim.cfg.duration:
            return

        if self.starting_pending and sim.t >= self.spec.starting_at and wave is not None:
            regular = sum(not enemy.special for enemy in sim.enemies)
            count = min(self.spec.starting_spawns, max(0, wave.max_alive - regular))
            for _ in range(count):
                self._spawn_peripheral(sim, sim._weighted_kind(wave.mix))
            self.regular_spawned += count
            self.starting_pending = False

        if wave is not None and sim.t >= self.next_pulse:
            self._spawn_regular(sim, wave)
            self.pulse_index += 1
            self._set_pulse()

        while (event := self.next_event) is not None and event.time <= sim.t:
            if event.probability is None or event.probability == 1 or sim.rng.random() < event.probability:
                self.spawn_special(sim, event)
                self.executed.append(event)
            else:
                self._skipped_events += 1
        self.peak_alive = max(self.peak_alive, len(sim.enemies))

    def spawn_special(self, sim: Simulation, event: SpawnEvent) -> None:
        self._spawn_event(sim, event)
        self.special_spawned += event.count
        self.peak_alive = max(self.peak_alive, len(sim.enemies))

    def _spawn_regular(self, sim: Simulation, wave: WaveSpec) -> None:
        regular = sum(not enemy.special for enemy in sim.enemies)
        available = max(0, wave.max_alive - regular)
        if not available:
            return
        kinds = tuple(kind for kind, weight in wave.mix.items() if weight > 0)
        shortfall = max(0, wave.min_alive - regular)
        per_type = self.spec.periodic_per_type + ceil(shortfall * self.spec.refill_multiplier / len(kinds))
        count = min(available, per_type * len(kinds))
        for index in range(count):
            self._spawn_peripheral(sim, kinds[index % len(kinds)])
        self.regular_spawned += count

    def _spawn_peripheral(self, sim: Simulation, kind: str, *, special: bool = False,
                          initial_hp: float | None = None, removable_at: float = 0.0) -> None:
        spec = sim.cfg.enemy_types[kind]
        radius = spec.radius if spec.radius_max is None else spec.radius_max
        x, y = self._peripheral_position(sim, radius)
        sim._add_enemy(kind, x, y, special=special, initial_hp=initial_hp, removable_at=removable_at)

    def _peripheral_position(self, sim: Simulation, radius: float) -> tuple[float, float]:
        view = sim.cfg.viewport
        outer_x, outer_y = self.spec.outer.width / 2, self.spec.outer.height / 2
        clear_x = max(self.spec.inner.width / 2, view.width / 2 + radius)
        clear_y = max(self.spec.inner.height / 2, view.height / 2 + radius)
        side_height = min(clear_y, outer_y)
        side_area = max(0.0, outer_x - clear_x) * side_height
        end_area = max(0.0, outer_y - clear_y) * outer_x
        rng = sim.rng
        sign = rng.choice((-1, 1))
        if rng.random() * (side_area + end_area) < side_area:
            x = sign * rng.uniform(clear_x, outer_x)
            y = rng.uniform(-side_height, side_height)
        else:
            x = rng.uniform(-outer_x, outer_x)
            y = sign * rng.uniform(clear_y, outer_y)
        return sim.player.x + x, sim.player.y + y

    def _spawn_event(self, sim: Simulation, event: SpawnEvent) -> None:
        px, py = sim.player.x, sim.player.y
        hp = sim.player.level * event.hp_per_player_level if event.hp_per_player_level is not None else None
        if event.formation == "swarm":
            formation = self.spec.swarm
            if isinstance(formation, SwarmArc):
                self._spawn_swarm_arc(sim, event, formation)
                return
            side = sim.rng.choice((-1, 1))
            heading = 0.0 if side < 0 else 180.0
            columns = min(event.count, formation.columns)
            rows = ceil(event.count / columns)
            for index in range(event.count):
                row, column = divmod(index, columns)
                x = (column / (columns - 1) - 0.5) * formation.width if columns > 1 else 0.0
                y = (row / (rows - 1) - 0.5) * formation.height if rows > 1 else 0.0
                sim._add_enemy(
                    event.kind, px + side * formation.side_offset + x, py + y, special=True,
                    heading_degrees=heading, removable_at=sim.t + formation.removal_grace,
                )
        elif event.formation == "encirclement":
            formation = self.spec.encirclement
            expiry = self._schedule_expiry(sim.t, formation.lifetime_s) if formation.lifetime_s is not None else None
            phase = sim.rng.random() * tau
            for index in range(event.count):
                angle = phase + tau * index / event.count
                x, y = formation.width / 2 * cos(angle), formation.height / 2 * sin(angle)
                sim._add_enemy(
                    event.kind, px + x, py + y, special=True,
                    heading_degrees=degrees(atan2(-y, -x)), removable_at=sim.t + formation.removal_grace,
                    initial_hp=hp, expires_at=expiry,
                )
        else:
            for _ in range(event.count):
                self._spawn_peripheral(sim, event.kind, special=True, initial_hp=hp,
                                       removable_at=sim.cfg.duration if event.persist_offscreen else 0.0)

    def _schedule_expiry(self, time: float, lifetime: float) -> float:
        expiry = max(time + lifetime, nextafter(time, inf))
        self._next_expiry = min(self._next_expiry, expiry)
        return expiry

    def _spawn_swarm_arc(self, sim: Simulation, event: SpawnEvent, formation: SwarmArc) -> None:
        phase = radians(sim.rng.choice(formation.centers_degrees))
        spacing = radians(formation.arc_degrees) / event.count
        start = phase - spacing * (event.count - 1) / 2
        expires_at = self._schedule_expiry(sim.t, formation.lifetime_s)
        px, py = sim.player.x, sim.player.y
        for index in range(event.count):
            angle = start + index * spacing
            x = formation.width / 2 * cos(angle)
            y = formation.height / 2 * sin(angle)
            sim._add_enemy(
                event.kind, px + x, py + y, special=True,
                heading_degrees=degrees(atan2(-y, -x)), expires_at=expires_at,
            )

    def _remove_distant(self, sim: Simulation) -> None:
        px, py = sim.player.x, sim.player.y
        half_x, half_y = self.spec.removal.width / 2, self.spec.removal.height / 2
        left, right = px - half_x, px + half_x
        top, bottom = py - half_y, py + half_y
        kept = []
        next_expiry = inf
        relocation_kinds = self.spec.relocation_kinds
        for enemy in sim.enemies:
            expiry = enemy.expires_at
            if expiry is not None:
                # A formação atravessa os limites regulares durante sua vida ativa.
                if sim.t >= expiry:
                    continue
                if expiry < next_expiry:
                    next_expiry = expiry
            elif sim.t >= enemy.removable_at and not (left <= enemy.x <= right and top <= enemy.y <= bottom):
                if enemy.kind not in relocation_kinds or enemy.behavior != "chase":
                    continue
                enemy.x, enemy.y = self._peripheral_position(sim, enemy.radius)
                self.relocated += 1
            kept.append(enemy)
        self._next_expiry = next_expiry
        removed = len(sim.enemies) - len(kept)
        if removed:
            sim.enemies[:] = kept
            self.removed += removed

    def counts(self) -> dict[str, int]:
        counts = {
            "regular_spawned": self.regular_spawned,
            "special_spawned": self.special_spawned,
            "removed": self.removed,
            "peak_alive": self.peak_alive,
        }
        if self.spec.relocation_kinds:
            counts["relocated"] = self.relocated
        return counts

    def snapshot(self) -> dict:
        return {
            **self.counts(),
            "starting_pending": self.starting_pending,
            "events_executed": [{key: value for key, value in asdict(event).items() if value is not None}
                                for event in self.executed],
            "next_pulse": self.next_pulse if self.next_pulse != inf else None,
        }
