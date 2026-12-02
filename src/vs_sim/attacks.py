"""Entidades de ataque temporárias e colisões do HorizontalSlash."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from heapq import heappop, heappush
from math import inf
from typing import TYPE_CHECKING

from .weapon_stats import EffectiveWeaponStats, WeaponDefinition

if TYPE_CHECKING:
    from .sim import Simulation


HORIZONTAL_SLASH = "horizontal_slash"
TIME_MARGIN = 1e-12


@dataclass(frozen=True)
class SlashKeyframe:
    progress: float
    width: float
    height: float
    offset_x: float
    offset_y: float


@dataclass(frozen=True)
class HorizontalSlashSpec:
    level: int
    lifetime: float
    follow_player: bool
    hit_policy: str
    geometry: tuple[SlashKeyframe, ...]
    repeat_interval: float = 0.0


@dataclass(frozen=True)
class WhipFidelitySpec:
    level_1_growth: float
    emission_contact: bool = False


@dataclass(frozen=True)
class AttackRectangle:
    x: float
    y: float
    width: float
    height: float

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        half_width, half_height = self.width / 2, self.height / 2
        return self.x - half_width, self.y - half_height, self.x + half_width, self.y + half_height

    def intersects_circle(self, x: float, y: float, radius: float) -> bool:
        dx = max(0.0, abs(x - self.x) - self.width / 2)
        dy = max(0.0, abs(y - self.y) - self.height / 2)
        return dx * dx + dy * dy <= radius * radius * (1.0 + 1e-12)


@dataclass
class Attack:
    id: int
    level: int
    created_at: float
    expires_at: float
    origin: tuple[float, float]
    side: int
    damage: float
    body: AttackRectangle
    hit_times: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CombatEvent:
    kind: str
    time: float
    attack_id: int | None = None
    enemy_id: int | None = None
    requested_damage: float | None = None
    hp_before: float | None = None
    hp_after: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class WeaponCombatEvent(CombatEvent):
    equipment_id: str = ""


@dataclass
class WeaponTotals:
    damage: float = 0.0
    kills: int = 0
    attacks: int = 0


class WeaponRuntime:
    def __init__(self, equipment_id: str | None = None, totals: WeaponTotals | None = None) -> None:
        self.equipment_id = equipment_id
        self.totals = totals
        self.next_id = totals.attacks + 1 if totals is not None else 1
        self.next_fire_at: float | None = None
        self.queue = []
        self._sequence = 0

    def _event(self, sim, kind, time, *details, **fields) -> None:
        if self.equipment_id is None:
            event = CombatEvent(kind, time, *details, **fields)
        else:
            event = WeaponCombatEvent(kind, time, *details, **fields, equipment_id=self.equipment_id)
        sim.combat_events.append(event)

    def _created(self, sim, attack) -> None:
        self.next_id += 1
        if self.totals is not None:
            self.totals.attacks += 1
        self.attacks.append(attack)
        self._event(sim, "attack_created", attack.created_at, attack.id)

    def _damage(self, sim, attack, enemy, time: float) -> bool:
        previous_hp = enemy.hp
        enemy.hp = max(0.0, previous_hp - attack.damage)
        effective = previous_hp - enemy.hp
        if sim._dev_metrics is not None:
            sim._dev_metrics.damage_dealt += effective
        if self.totals is not None:
            self.totals.damage += effective
            self.totals.kills += enemy.hp <= 0
        self._event(sim, "damage", time, attack.id, enemy.id, attack.damage, previous_hp, enemy.hp)
        if enemy.hp <= 0:
            self._event(sim, "enemy_died", time, attack.id, enemy.id)
            return True
        return False

    def _enqueue(self, time: float, payload) -> None:
        self._sequence += 1
        heappush(self.queue, (time, self._sequence, payload))

    def _schedule(self, sim, time: float, interval: float) -> None:
        if self.next_fire_at is None:
            self.next_fire_at = time
        while True:
            shot_at = self.queue[0][0] if self.queue else inf
            fire_at = self.next_fire_at if self.next_fire_at is not None else inf
            if shot_at <= min(fire_at + TIME_MARGIN, time + TIME_MARGIN):
                deadline, _, payload = heappop(self.queue)
                self._emit(sim, min(time, deadline), payload)
            elif fire_at <= time + TIME_MARGIN:
                if not sim.enemies and not sim.cfg.weapon_cycle_when_empty:
                    self.next_fire_at = None
                    continue
                next_fire = fire_at + interval
                if next_fire <= fire_at:
                    raise ValueError("Intervalo pequeno demais para avançar o temporizador")
                self._activate(sim, min(fire_at, time))
                self.next_fire_at = next_fire
            else:
                break

    def _expire(self, sim, time: float) -> None:
        expired = [attack for attack in self.attacks if attack.expires_at <= time + TIME_MARGIN]
        if expired:
            for attack in sorted(expired, key=lambda item: (item.expires_at, item.id)):
                self._event(sim, "attack_removed", min(time, attack.expires_at), attack.id, reason="expired")
            self.attacks[:] = [attack for attack in self.attacks if attack.expires_at > time + TIME_MARGIN]

    def finish(self, sim, time: float, *, reason: str = "episode_end") -> None:
        self._expire(sim, time)
        for attack in self.attacks:
            self._event(sim, "attack_removed", time, attack.id, reason=reason)
        self.attacks.clear()
        self.queue.clear()


@dataclass(frozen=True)
class SlashShot:
    delay: float
    side: int
    offset_y: float


@dataclass(frozen=True)
class SlashEmission:
    spec: HorizontalSlashSpec
    side: int
    offset_y: float
    damage: float


@dataclass(frozen=True)
class FacingSlashEmission(SlashEmission):
    """O sinal do golpe é relativo à orientação no momento da emissão."""

    grow_time: float


@dataclass
class PatternAttack(Attack):
    emission: SlashEmission | None = None


class HorizontalSlash(WeaponRuntime):
    def __init__(self, spec: HorizontalSlashSpec, equipment_id=None, totals=None, *,
                 fidelity: WhipFidelitySpec | None = None) -> None:
        super().__init__(equipment_id, totals)
        self.base_spec = spec
        self.spec = spec
        self.fidelity = fidelity
        self.attacks: list[Attack] = []
        self.shots: tuple[SlashShot, ...] = ()
        self.stats: EffectiveWeaponStats | None = None
        self.grow_time = 0.0

    def configure_attributes(self, level: int, definition: WeaponDefinition, stats: EffectiveWeaponStats) -> None:
        self.stats = stats
        self.grow_time = (self.fidelity.level_1_growth if level == 1 and self.fidelity is not None
                          else definition.levels[level - 1].hitbox_growth)
        self.spec = replace(
            self.base_spec, level=level, lifetime=stats.duration,
            geometry=tuple(replace(frame, width=frame.width * stats.area, height=frame.height * stats.area)
                           for frame in self.base_spec.geometry),
        )
        self.shots = tuple(SlashShot(index * definition.slash_shot_interval, (-1) ** index,
                                     -index * definition.slash_vertical_step)
                           for index in range(stats.amount))

    @staticmethod
    def _body(origin: tuple[float, float], side: int, age: float, spec: HorizontalSlashSpec,
              grow_time: float = 0.0) -> AttackRectangle:
        frames = spec.geometry
        progress = age / spec.lifetime
        scale = min(1.0, age / grow_time) if grow_time else 1.0
        first = frames[0]
        for second in frames[1:]:
            if progress < second.progress:
                fraction = (progress - first.progress) / (second.progress - first.progress)
                return AttackRectangle(
                    origin[0] + side * (first.offset_x + (second.offset_x - first.offset_x) * fraction),
                    origin[1] + first.offset_y + (second.offset_y - first.offset_y) * fraction,
                    scale * (first.width + (second.width - first.width) * fraction),
                    scale * (first.height + (second.height - first.height) * fraction),
                )
            first = second
        return AttackRectangle(origin[0] + side * first.offset_x, origin[1] + first.offset_y,
                               scale * first.width, scale * first.height)

    def _activate(self, sim: Simulation, time: float) -> None:
        if self.stats is not None:
            for shot in self.shots:
                self._enqueue(time + shot.delay, FacingSlashEmission(
                    self.spec, shot.side, shot.offset_y, self.stats.damage, self.grow_time,
                ))
            return
        shots = self.shots or (SlashShot(0.0, 1, 0.0),) * sim.cfg.weapon_amount
        damage = sim._weapon_power()
        for shot in shots:
            self._enqueue(time + shot.delay, SlashEmission(
                self.spec, sim.player.horizontal_facing * shot.side, shot.offset_y, damage,
            ))

    def _emit(self, sim: Simulation, time: float, emission: SlashEmission) -> None:
        self._expire(sim, time)
        origin = sim.player.x, sim.player.y + emission.offset_y
        spec, side = emission.spec, emission.side
        growth = 0.0
        if isinstance(emission, FacingSlashEmission):
            side *= sim.player.horizontal_facing
            growth = emission.grow_time
        args = (self.next_id, spec.level, time, time + spec.lifetime, origin, side,
                emission.damage, self._body(origin, side, 0.0, spec, growth))
        attack = PatternAttack(*args, emission=emission) if self.equipment_id is not None else Attack(*args)
        self._created(sim, attack)
        self._hit(sim, attack, time)

    def _hit(self, sim: Simulation, attack: Attack, time: float) -> None:
        body = attack.body
        physical_targets = self.fidelity is not None
        if not body.width or not body.height:
            # O ponto no centro da hitbox também pode tocar o corpo na emissão.
            if not (physical_targets and self.fidelity.emission_contact and body.width == body.height == 0):
                return
        dead = []
        spec = attack.emission.spec if isinstance(attack, PatternAttack) else self.spec
        for enemy in sim.enemies:
            if physical_targets and enemy.body_offset_samples:
                x, y = enemy.body_center
            else:
                x, y = enemy.x, enemy.y
            if not body.intersects_circle(x, y, enemy.radius):
                continue
            self._event(sim, "intersection", time, attack.id, enemy.id)
            last_hit = attack.hit_times.get(enemy.id)
            if last_hit is not None and (
                spec.hit_policy == "once_per_attack"
                or time + TIME_MARGIN < last_hit + spec.repeat_interval
            ):
                continue
            attack.hit_times[enemy.id] = time
            if self._damage(sim, attack, enemy, time):
                dead.append(enemy)
        for enemy in dead:
            sim._kill_enemy(enemy)

    def advance(self, sim: Simulation, time: float) -> None:
        interval = sim._weapon_interval() if self.stats is None else self.stats.cycle
        self._schedule(sim, time, interval)
        self._expire(sim, time)
        for attack in self.attacks:
            if attack.created_at >= time - TIME_MARGIN:
                continue
            emission = attack.emission if isinstance(attack, PatternAttack) else None
            spec = emission.spec if emission is not None else self.spec
            offset_y = emission.offset_y if emission is not None else 0.0
            origin = (sim.player.x, sim.player.y + offset_y) if spec.follow_player else attack.origin
            growth = emission.grow_time if isinstance(emission, FacingSlashEmission) else 0.0
            attack.body = self._body(origin, attack.side, time - attack.created_at, spec, growth)
            self._hit(sim, attack, time)
        sim.weapon_timer = max(0.0, self.next_fire_at - time) if self.next_fire_at is not None else 0.0

    def snapshot(self) -> dict:
        state = {
            "next_id": self.next_id,
            "next_fire_at": self.next_fire_at,
            "attacks": [asdict(attack) for attack in self.attacks],
        }
        if self.equipment_id is not None:
            state["queued"] = [(time, order, asdict(payload)) for time, order, payload in sorted(self.queue)]
        return state
