"""Armas circulares com movimento e colisão em unidades de mundo."""

from dataclasses import asdict, dataclass, field, replace
from math import atan2, cos, sin, tau
from random import Random
from zlib import crc32

from .attacks import TIME_MARGIN, WeaponRuntime
from .weapon_stats import EffectiveWeaponStats, WeaponDefinition


CIRCULAR_BEHAVIORS = ("OrbitalProjectile", "DamageAura", "BouncingProjectile")


@dataclass(frozen=True)
class CircularWeaponSpec:
    damage: float
    interval: float
    lifetime: float
    radius: float
    amount: int = 1
    shot_interval: float = 0.0
    hit_interval: float | None = None
    orbit_radius: float = 0.0
    speed: float = 0.0
    body_offset_x: float = 0.0
    grow_time: float = 0.0
    shrink_time: float = 0.0
    bounce_width: float = 0.0
    bounce_height: float = 0.0


@dataclass(frozen=True)
class AttackCircle:
    x: float
    y: float
    radius: float

    def intersects_circle(self, x: float, y: float, radius: float) -> bool:
        dx, dy = x - self.x, y - self.y
        reach = self.radius + radius
        return dx * dx + dy * dy <= reach * reach * (1 + 1e-12)


@dataclass(frozen=True)
class CircleEmission:
    config: CircularWeaponSpec
    level: int
    angle: float
    damage: float


@dataclass
class CircleAttack:
    id: int
    created_at: float
    expires_at: float
    origin: tuple[float, float]
    position: tuple[float, float]
    velocity: tuple[float, float]
    body: AttackCircle
    emission: CircleEmission
    hit_times: dict[int, float] = field(default_factory=dict)

    @property
    def damage(self) -> float:
        return self.emission.damage


@dataclass
class AuraAttack(CircleAttack):
    ready_at: dict[int, float] = field(default_factory=dict)


def reflect_axis(center: float, half_extent: float, velocity: float, age: float) -> tuple[float, float]:
    if half_extent <= 0:
        return center, 0.0
    span = 2 * half_extent
    phase = (half_extent + velocity * age) % (2 * span)
    if phase == 0:
        return center - half_extent, abs(velocity)
    if phase == span:
        return center + half_extent, -abs(velocity)
    if phase < span:
        return center - half_extent + phase, velocity
    return center - half_extent + 2 * span - phase, -velocity


class CircularWeapon(WeaponRuntime):
    def __init__(self, equipment_id, behavior, config, seed, totals) -> None:
        super().__init__(equipment_id, totals)
        self.behavior = behavior
        self.config = config
        self.level = 1
        self.damage_multiplier = 1.0
        self.cooldown_multiplier = 1.0
        self.attacks: list[CircleAttack] = []
        self.rng = Random(seed ^ crc32(equipment_id.encode("utf-8")) ^ self.next_id)
        self.stats: EffectiveWeaponStats | None = None
        self.continuous = False

    def configure_attributes(self, level: int, definition: WeaponDefinition, stats: EffectiveWeaponStats,
                             base: CircularWeaponSpec) -> None:
        self.level = level
        self.stats = stats
        self.continuous = definition.continuous
        radius = base.radius * stats.area
        if self.behavior == "OrbitalProjectile":
            radius = base.radius + definition.orbital_radius_per_area * (stats.area - 1)
        self.config = replace(
            base, damage=stats.damage, radius=radius, amount=stats.amount, speed=stats.speed,
            interval=stats.cooldown if stats.cycle is None else stats.cycle, lifetime=stats.duration,
            orbit_radius=base.orbit_radius * stats.area,
            hit_interval=stats.cooldown if self.continuous else base.hit_interval,
        )

    def _activate(self, sim, time: float) -> None:
        config = self.config
        damage = config.damage
        if self.stats is None:
            damage = sim._base_weapon_power(damage) * self.damage_multiplier
            if config.hit_interval is not None:
                config = replace(config, hit_interval=config.hit_interval * self.cooldown_multiplier)
        phase = atan2(sim.player.facing[1], sim.player.facing[0])
        for index in range(config.amount):
            angle = self.rng.random() * tau if self.behavior == "BouncingProjectile" else phase + tau * index / config.amount
            self._enqueue(time + index * config.shot_interval, CircleEmission(config, self.level, angle, damage))

    def _emit(self, sim, time: float, emission: CircleEmission) -> None:
        self._expire(sim, time)
        if self.behavior == "DamageAura" and self.attacks:
            for active in self.attacks:
                self._event(sim, "attack_removed", time, active.id, reason="refresh")
            self.attacks.clear()
        origin = sim.player.x, sim.player.y
        attack_type = AuraAttack if self.continuous else CircleAttack
        expires_at = sim.cfg.duration if self.continuous else time + emission.config.lifetime
        attack = attack_type(self.next_id, time, expires_at, origin, origin,
                             (0.0, 0.0), AttackCircle(*origin, 0.0), emission)
        self._pose(attack, sim.player, time)
        self._created(sim, attack)
        self._hit(sim, attack, time)

    def _pose(self, attack: CircleAttack, player, time: float) -> None:
        config = attack.emission.config
        age = max(0.0, time - attack.created_at)
        angle = attack.emission.angle
        scale = 1.0
        if config.grow_time:
            scale = min(scale, age / config.grow_time)
        if config.shrink_time:
            scale = min(scale, max(0.0, attack.expires_at - time) / config.shrink_time)
        if self.behavior == "OrbitalProjectile":
            angle += age * config.speed
            x = player.x + cos(angle) * config.orbit_radius
            y = player.y + sin(angle) * config.orbit_radius
            tangential_speed = config.speed * config.orbit_radius
            attack.velocity = -sin(angle) * tangential_speed, cos(angle) * tangential_speed
        elif self.behavior == "BouncingProjectile":
            x, vx = reflect_axis(attack.origin[0], config.bounce_width / 2 - config.radius,
                                 cos(angle) * config.speed, age)
            y, vy = reflect_axis(attack.origin[1], config.bounce_height / 2 - config.radius,
                                 sin(angle) * config.speed, age)
            attack.velocity = vx, vy
        else:
            x, y = player.x, player.y
        attack.position = x, y
        attack.body = AttackCircle(x + config.body_offset_x * scale, y, config.radius * scale)

    def _hit(self, sim, attack: CircleAttack, time: float) -> None:
        body = attack.body
        if not body.radius:
            return
        dead = []
        interval = attack.emission.config.hit_interval
        ready_at = attack.ready_at if isinstance(attack, AuraAttack) else None
        for enemy in sim.enemies:
            if not body.intersects_circle(enemy.x, enemy.y, enemy.radius):
                continue
            self._event(sim, "intersection", time, attack.id, enemy.id)
            if ready_at is None:
                previous = attack.hit_times.get(enemy.id)
                if previous is not None and (interval is None or time + TIME_MARGIN < previous + interval):
                    continue
                attack.hit_times[enemy.id] = time
            else:
                if time + TIME_MARGIN < ready_at.get(enemy.id, time):
                    continue
                ready_at[enemy.id] = time + interval
            if self._damage(sim, attack, enemy, time):
                dead.append(enemy)
        for enemy in dead:
            sim._kill_enemy(enemy)

    def advance(self, sim, time: float) -> None:
        if self.continuous:
            self._advance_aura(sim, time)
            return
        self._schedule(sim, time, self.config.interval * self.cooldown_multiplier)
        self._expire(sim, time)
        for attack in self.attacks:
            if attack.created_at < time - TIME_MARGIN:
                self._pose(attack, sim.player, time)
                self._hit(sim, attack, time)

    def _advance_aura(self, sim, time: float) -> None:
        if not self.attacks:
            emission = CircleEmission(self.config, self.level, 0.0, self.config.damage)
            self._emit(sim, time, emission)
            return
        attack = self.attacks[0]
        attack.ready_at = {
            enemy_id: deadline for enemy_id, deadline in attack.ready_at.items() if deadline > time + TIME_MARGIN
        }
        if attack.emission.config is not self.config or attack.emission.level != self.level:
            attack.emission = CircleEmission(self.config, self.level, 0.0, self.config.damage)
        self._pose(attack, sim.player, time)
        self._hit(sim, attack, time)

    def snapshot(self) -> dict:
        return {
            "next_id": self.next_id, "next_fire_at": self.next_fire_at,
            "attacks": [asdict(attack) for attack in self.attacks],
            "queued": [(time, order, asdict(payload)) for time, order, payload in sorted(self.queue)],
            "rng": self.rng.getstate(),
        }
