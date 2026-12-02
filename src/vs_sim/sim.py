from __future__ import annotations
from dataclasses import dataclass
from dataclasses import asdict
from dataclasses import field
import math
import random
from typing import TYPE_CHECKING, Iterable
from .attacks import CombatEvent, HorizontalSlash, TIME_MARGIN
from .config import ContactFidelitySpec, SimConfig
from .config import WaveSpec
from .config import load_config
from .config import validate_config
from .encounter import Encounter, SCHEDULE_MARGIN
from .obstacles import ObstacleMap
from .player_stats import PlayerStats
from .progression import Progression, UpgradeOption
from .spatial import body_offset, resolve_player_contact, separate_enemies
from .weapons import TARGET_SELECTORS

if TYPE_CHECKING:
    from .dev import DevelopmentMetrics


# Margem relativa para erros de arredondamento na tangência.
_COLLISION_ROUNDING = 1.0 + 1e-12


def _segment_touches_circle(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    radius_sq: float,
) -> bool:
    dx = end_x - start_x
    dy = end_y - start_y
    length_sq = dx * dx + dy * dy
    if length_sq > 0.0:
        closest = min(1.0, max(0.0, -(start_x * dx + start_y * dy) / length_sq))
        start_x += dx * closest
        start_y += dy * closest
    return start_x * start_x + start_y * start_y <= radius_sq


@dataclass
class Player:
    x: float
    y: float
    hp: float
    max_hp: float
    speed: float
    radius: float
    collect_radius: float
    level: int = 1
    xp: int | float = 0
    xp_to_next: int = 9
    facing: tuple[float, float] = (1.0, 0.0)
    horizontal_facing: int = 1
    magnetic_radius: float = 0.0
    visual_radius: float | None = None
    body_offset: tuple[float, float] = (0.0, 0.0)
    velocity: tuple[float, float] = field(init=False, default=(0.0, 0.0))
    last_move_dir: tuple[float, float] = field(init=False, default=(0.0, 0.0))

    def __setattr__(self, name: str, value: object) -> None:
        if name == "facing":
            if isinstance(value, (str, bytes, dict)):
                return
            try:
                x, y = value
                x, y = float(x), float(y)
            except (TypeError, ValueError, OverflowError):
                return
            if not (math.isfinite(x) and math.isfinite(y)) or not (x or y):
                return
            scale = max(abs(x), abs(y))
            x, y = x / scale, y / scale
            length = math.hypot(x, y)
            value = x / length, y / length
        object.__setattr__(self, name, value)

    @property
    def body_center(self) -> tuple[float, float]:
        return self.x + self.body_offset[0], self.y + self.body_offset[1]


@dataclass
class Enemy:
    id: int
    kind: str
    x: float
    y: float
    hp: float
    speed: float
    contact_damage: float
    radius: float
    xp: int | float
    touch_cd: float = 0.0
    behavior: str = "chase"
    heading_degrees: float = 0.0
    radius_max: float | None = None
    experimental_id: int | None = None
    hp_max: float | None = None
    special: bool = False
    removable_at: float = 0.0
    expires_at: float | None = None
    body_offset_samples: tuple[tuple[float, float, float], ...] = ()
    desired_velocity: tuple[float, float] | None = field(init=False, default=None)
    applied_velocity: tuple[float, float] | None = field(init=False, default=None)
    _heading: tuple[float, float] = field(init=False, default=(1.0, 0.0), repr=False)

    def __post_init__(self) -> None:
        if self.behavior == "linear":
            angle = math.radians(self.heading_degrees % 360.0)
            self._heading = math.cos(angle), math.sin(angle)

    @property
    def body_offset(self) -> tuple[float, float]:
        return body_offset(self.radius, self.body_offset_samples)

    @property
    def body_center(self) -> tuple[float, float]:
        ox, oy = self.body_offset
        return self.x + ox, self.y + oy


def _after_armor(power: float, armor: float, floor: float) -> float:
    return max(min(power, floor), power - armor) if armor else power


def _move_enemy(
    enemy: Enemy,
    dx: float,
    dy: float,
    distance: float,
    contact_radius: float,
    dt: float,
    *,
    track_velocity: bool = False,
) -> float:
    if enemy.behavior == "chase" and distance > 1e-12:
        if not track_velocity and distance <= contact_radius:
            return 0.0
        heading_x, heading_y = dx / distance, dy / distance
        movement = min(enemy.speed * dt, max(0.0, distance - contact_radius))
    elif enemy.behavior == "linear":
        heading_x, heading_y = enemy._heading
        movement = enemy.speed * dt
    else:
        if track_velocity:
            enemy.desired_velocity = (0.0, 0.0)
        return 0.0

    if track_velocity:
        enemy.desired_velocity = heading_x * enemy.speed, heading_y * enemy.speed
    if movement:
        enemy.x += heading_x * movement
        enemy.y += heading_y * movement
    return movement


@dataclass
class Orb:
    x: float
    y: float
    value: int


@dataclass(frozen=True)
class HorizontalAttack:
    time: float
    x: float
    y: float
    side: int

@dataclass(frozen=True)
class StepResult:
    time: float
    done: bool
    victory: bool
    player_hp: float
    level: int
    xp: int
    xp_to_next: int
    enemies: int
    orbs: int
    kills: int
    damage_taken: float

class Simulation:
    """Núcleo determinístico e headless em unidades espaciais do perfil."""
    def __init__(
        self,
        config: SimConfig | None = None,
        seed: int = 1,
    ):
        if config is None:
            config = load_config()
        else:
            validate_config(config)
        self.cfg = config
        self.obstacles = ObstacleMap(config.forest_obstacles) if config.forest_obstacles is not None else None
        self.seed = int(seed)
        self.rng = random.Random(
            self.seed
        )
        self.reset(
            self.seed
        )
    def reset(
        self,
        seed: int | None = None,
    ) -> StepResult:
        if seed is not None:
            self.seed = int(seed)
        self.rng = random.Random(
            self.seed
        )
        self.t = 0.0
        self.done = False
        self.victory = False
        self.wall_blocked_sides: tuple[str, ...] = ()
        contact = self.cfg.contact_fidelity
        self.player = Player(
            x=0.0,
            y=0.0,
            hp=self.cfg.player_max_hp,
            max_hp=self.cfg.player_max_hp,
            speed=self.cfg.player_speed,
            radius=self.cfg.player_radius,
            collect_radius=(
                self.cfg.collect_radius
            ),
            xp_to_next=(
                self._xp_needed(1)
            ),
            magnetic_radius=self.cfg.player_magnetic_radius,
            visual_radius=self.cfg.player_visual_radius,
            body_offset=contact.player_offset if contact is not None else (0.0, 0.0),
        )
        self.enemies: list[Enemy] = []
        self.orbs: list[Orb] = []
        self.spawn_budget = 0.0
        self.weapon_timer = 0.0
        self.last_horizontal_attack: HorizontalAttack | None = None
        self.slash = None
        self.progression = None
        if self.cfg.progression is not None:
            self.progression = Progression(self.cfg.progression, self)
        elif self.cfg.horizontal_slash is not None:
            self.slash = HorizontalSlash(self.cfg.horizontal_slash)
        self.combat_events: list[CombatEvent] = []
        self._dev_metrics: DevelopmentMetrics | None = None
        self.next_enemy_id = 1
        self.kills = 0
        self.damage_taken = 0.0
        self.player_hit_cooldown = 0.0
        self.player_damage_lock_until = 0.0
        self.encounter = Encounter(self.cfg.encounter, self.cfg.duration) if self.cfg.encounter is not None else None
        if self.encounter is not None:
            self.encounter.advance(self, self.wave_at())
        if self.cfg.initial_enemy_count:
            for _ in range(self.cfg.initial_enemy_count):
                self._spawn_one(self.cfg.waves[0], initial=True)
        return self.result()
    def _xp_needed(
        self,
        level: int,
    ) -> int:
        if level <= len(self.cfg.xp_initial_thresholds):
            return self.cfg.xp_initial_thresholds[level - 1]
        return (
            self.cfg.xp_base_to_next
            + self.cfg.xp_growth_per_level
            * level
        )
    def wave_at(
        self,
        t: float | None = None,
    ) -> WaveSpec | None:
        now = (
            self.t
            if t is None
            else t
        )
        if now >= self.cfg.duration:
            return None
        for wave in self.cfg.waves:
            if (
                wave.start
                <= now
                < wave.end
            ):
                return wave
        return None
    @staticmethod
    def _normalize_action(
        action: tuple[float, float],
    ) -> tuple[float, float]:
        message = "A ação deve conter dois componentes numéricos finitos"
        if isinstance(action, (str, bytes, dict)):
            raise ValueError(message)
        try:
            ax, ay = action
            ax, ay = float(ax), float(ay)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(message) from exc
        if not (math.isfinite(ax) and math.isfinite(ay)):
            raise ValueError(message)
        magnitude = math.hypot(ax, ay)
        if magnitude > 1.0:
            if math.isinf(magnitude):
                scale = max(abs(ax), abs(ay))
                ax, ay = ax / scale, ay / scale
                magnitude = math.hypot(ax, ay)
            return ax / magnitude, ay / magnitude
        return ax, ay
    def step(
        self,
        action: tuple[float, float] = (0.0, 0.0),
        dt: float = 1 / 60,
    ) -> StepResult:
        if self.done or self.pending_upgrades:
            return self.result()
        try:
            valid_dt = math.isfinite(dt) and dt > 0 and not isinstance(dt, bool)
        except (TypeError, ValueError, OverflowError):
            valid_dt = False
        if not valid_dt:
            raise ValueError("dt deve ser finito e > 0")
        remaining = min(float(dt), self.cfg.duration - self.t)
        if remaining <= 0:
            self._finish_by_time()
            return self.result()
        ax, ay = self._normalize_action(action)
        end = self.t + remaining
        if end <= self.t:
            raise ValueError("dt é pequeno demais para avançar o relógio neste instante")

        while True:
            wave = self.wave_at()
            if wave is None:
                boundary = next(
                    (wave.start for wave in self.cfg.waves if wave.start > self.t),
                    self.cfg.duration,
                )
            else:
                boundary = wave.end
            if self.encounter is not None:
                boundary = self.encounter.boundary(wave, boundary)
                if abs(end - boundary) <= SCHEDULE_MARGIN:
                    end = boundary
                    remaining = end - self.t
            if end <= boundary:
                self._advance(ax, ay, remaining, wave)
                self.t = end
            else:
                self._advance(ax, ay, boundary - self.t, wave)
                self.t = boundary
            if self.encounter is not None:
                self.encounter.advance(self, wave)
            if end <= boundary or self.done or self.pending_upgrades:
                break
            remaining = end - boundary

        if not self.done and not self.pending_upgrades and self.t >= self.cfg.duration - 1e-9:
            self.t = self.cfg.duration
            self._finish_by_time()
        return self.result()

    def advance_ticks(self, action: tuple[float, float], ticks: int) -> StepResult:
        """Mantém a ação por até ticks chamadas de 1/60 s."""
        if not isinstance(ticks, int) or isinstance(ticks, bool) or ticks < 0:
            raise ValueError("ticks deve ser um inteiro não negativo")
        result = self.result()
        for _ in range(ticks):
            if result.done or self.pending_upgrades:
                break
            result = self.step(action, 1 / 60)
        return result

    def _advance(self, ax: float, ay: float, dt: float, wave: WaveSpec | None) -> None:
        previous_x = self.player.x
        previous_y = self.player.y
        self.player.x += ax * self.player.speed * dt
        self.player.y += ay * self.player.speed * dt
        movement = self.player.x - previous_x, self.player.y - previous_y
        self.player.velocity = ax * self.player.speed, ay * self.player.speed
        if movement[0] or movement[1]:
            self.player.facing = ax, ay
            self.player.last_move_dir = self.player.facing
            if movement[0] and (self.cfg.weapon_mode == "horizontal_area" or self.cfg.horizontal_slash is not None):
                self.player.horizontal_facing = 1 if movement[0] > 0 else -1
        if self.obstacles is not None:
            movement = self._clip_player_at_walls(previous_x, previous_y, movement)

        existing_enemies = len(self.enemies)
        if wave is not None and self.encounter is None:
            self._spawn_from_wave(wave, dt)
            if wave.min_alive:
                interval = wave.refill_interval
                elapsed = (self.t - wave.start) / interval
                end = (self.t + dt - wave.start) / interval
                if end >= math.floor(elapsed) + 1:
                    for _ in range(wave.min_alive - len(self.enemies)):
                        self._spawn_one(wave)
        global_cooldown = self.player_hit_cooldown
        self.player_hit_cooldown = max(0.0, global_cooldown - dt)
        self._update_enemies(dt, movement, existing_enemies, global_cooldown)
        if self.player.hp <= 0:
            self.player.hp = 0.0
            self.done = True
            self.victory = False
            self._finish_weapons(self.t + dt)
        else:
            existing_orbs = len(self.orbs)
            progression = self.progression
            gem_limit = progression.gems.next_id if progression is not None else 0
            stats = self.player_stats
            if stats is not None and stats.Recovery:
                self.player.hp = min(self.player.max_hp, self.player.hp + stats.Recovery * dt)
            if progression is not None:
                for weapon in progression.active_weapons():
                    weapon.advance(self, self.t + dt)
            elif self.slash is not None:
                self.slash.advance(self, self.t + dt)
            else:
                self._update_weapon(dt)
            if progression is None:
                self._collect_orbs(movement, existing_orbs)
            else:
                gained = progression.gems.advance(self.player, movement, dt, gem_limit)
                if gained:
                    progression.add_xp(self, gained, collected=True, time=self.t + dt)
    def _finish_by_time(
        self,
    ) -> None:
        self.done = True
        self.victory = (
            self.player.hp > 0
        )
        self._finish_weapons(self.t)

    def _finish_weapons(self, time: float) -> None:
        if self.progression is not None:
            for weapon in self.progression.active_weapons():
                weapon.finish(self, time)
        elif self.slash is not None:
            self.slash.finish(self, time)
    def _spawn_from_wave(
        self,
        wave: WaveSpec,
        dt: float,
    ) -> None:
        self.spawn_budget += (
            wave.spawn_rate
            * dt
        )
        want = int(
            self.spawn_budget
        )
        if want <= 0:
            return
        available = max(
            0,
            wave.max_alive
            - len(self.enemies),
        )
        count = min(
            want,
            available,
        )
        self.spawn_budget -= count
        if count < want:
            # A cota bloqueada pelo teto não pode virar spawns futuros.
            self.spawn_budget = min(self.spawn_budget, 0.999999)
        for _ in range(count):
            self._spawn_one(
                wave
            )
    def _weighted_kind(
        self,
        mix: (
            dict[str, float]
            | Iterable[tuple[str, float]]
        ),
    ) -> str:
        if hasattr(
            mix,
            "items",
        ):
            items = list(
                mix.items()
            )
        else:
            items = list(
                mix
            )
        total = sum(
            weight
            for _,
            weight
            in items
        )
        r = (
            self.rng.random()
            * total
        )
        accumulator = 0.0
        for (
            kind,
            weight,
        ) in items:
            accumulator += weight
            if weight > 0 and r <= accumulator:
                return kind
        return next(kind for kind, weight in reversed(items) if weight > 0)
    def _spawn_one(
        self,
        wave: WaveSpec,
        *, initial: bool = False,
    ) -> None:
        kind = self._weighted_kind(
            wave.mix
        )
        angle = (
            self.rng.random()
            * math.tau
        )
        bounds = (self.cfg.initial_spawn_radius if initial else None)
        radius = self.rng.uniform(*(bounds or (self.cfg.spawn_min_radius, self.cfg.spawn_max_radius)))
        x = (
            self.player.x
            + math.cos(angle)
            * radius
        )
        y = (
            self.player.y
            + math.sin(angle)
            * radius
        )
        self._add_enemy(kind, x, y)

    def _add_enemy(
        self, kind: str, x: float, y: float, *, special: bool = False,
        heading_degrees: float | None = None, removable_at: float = 0.0, expires_at: float | None = None,
        initial_hp: float | None = None,
    ) -> None:
        spec = self.cfg.enemy_types[kind]
        hp = spec.hp if initial_hp is None else initial_hp
        hp_max = spec.hp_max if initial_hp is None else initial_hp
        if hp_max is not None and hp < hp_max:
            hp = self.rng.uniform(hp, hp_max)
        contact = self.cfg.contact_fidelity
        enemy = Enemy(
            id=self.next_enemy_id,
            kind=kind,
            x=x,
            y=y,
            hp=hp,
            speed=spec.speed,
            contact_damage=(
                spec.contact_damage
            ),
            radius=spec.radius,
            xp=spec.xp,
            behavior=spec.behavior if heading_degrees is None else "linear",
            heading_degrees=spec.heading_degrees if heading_degrees is None else heading_degrees,
            radius_max=spec.radius_max,
            experimental_id=spec.experimental_id,
            hp_max=hp_max,
            special=special,
            removable_at=removable_at,
            expires_at=expires_at,
            body_offset_samples=contact.enemy_offset_samples.get(spec.experimental_id, ()) if contact else (),
        )
        if enemy.radius_max is not None and enemy.radius < enemy.radius_max:
            enemy.radius = self.rng.uniform(enemy.radius, enemy.radius_max)
        self.enemies.append(
            enemy
        )
        self.next_enemy_id += 1
    def _update_enemies(
        self,
        dt: float,
        player_movement: tuple[float, float],
        existing_enemies: int,
        global_cooldown: float,
    ) -> None:
        if not self.enemies:
            return
        px, py = self.player.x, self.player.y
        player_radius = self.player.radius
        player_dx, player_dy = player_movement
        player_travel = math.hypot(player_dx, player_dy)
        stats = self.player_stats
        armor = self.cfg.player_armor if stats is None else stats.Armor
        floor = self.cfg.minimum_contact_damage
        if (contact := self.cfg.contact_fidelity) is not None:
            self._update_physical_contacts(dt, contact, armor, floor)
            return
        separation = self.cfg.separation
        inclusive_contact = self.cfg.contact_timing == "inclusive"
        contact_deadline = dt + TIME_MARGIN if inclusive_contact else dt
        starts = []
        if separation is not None:
            # Primeiro aplica o movimento desejado, sujeito ao alcance de contato.
            for enemy in self.enemies:
                starts.append((enemy.x, enemy.y))
                dx, dy = px - enemy.x, py - enemy.y
                _move_enemy(
                    enemy, dx, dy, math.hypot(dx, dy), player_radius + enemy.radius, dt, track_velocity=True,
                )
            separate_enemies(self.enemies, self.player, separation)

        for index, enemy in enumerate(self.enemies):
            contact_radius = player_radius + enemy.radius
            if separation is None:
                dx, dy = px - enemy.x, py - enemy.y
                distance = math.hypot(dx, dy)
                movement = _move_enemy(enemy, dx, dy, distance, contact_radius, dt)
            else:
                previous_x, previous_y = starts[index]
                dx, dy = px - previous_x, py - previous_y
                distance = math.hypot(dx, dy)
                applied_x, applied_y = enemy.x - previous_x, enemy.y - previous_y
                enemy.applied_velocity = applied_x / dt, applied_y / dt
                movement = math.hypot(applied_x, applied_y)

            cooldown = enemy.touch_cd
            if cooldown > contact_deadline:
                enemy.touch_cd = cooldown - dt
                continue
            enemy.touch_cd = 0.0
            # O alcance inclui o deslocamento máximo de ambas as entidades.
            reach = contact_radius + player_travel
            if distance > movement + reach * _COLLISION_ROUNDING:
                continue

            end_x, end_y = px - enemy.x, py - enemy.y
            distance_sq = end_x * end_x + end_y * end_y
            radius_sq = contact_radius * contact_radius * _COLLISION_ROUNDING
            if not distance_sq <= radius_sq:
                if index < existing_enemies and player_travel > 0.0:
                    start_x, start_y = dx - player_dx, dy - player_dy
                elif separation is not None or enemy.behavior == "linear":
                    start_x, start_y = dx, dy
                else:
                    continue
                if inclusive_contact:
                    cooldown = max(cooldown, global_cooldown)
                if cooldown > 0.0:
                    ready_at = min(1.0, cooldown / dt) if inclusive_contact else cooldown / dt
                    start_x += (end_x - start_x) * ready_at
                    start_y += (end_y - start_y) * ready_at
                if not _segment_touches_circle(start_x, start_y, end_x, end_y, radius_sq):
                    continue

            if self.player_hit_cooldown > 1e-12:
                continue
            damage = _after_armor(enemy.contact_damage, armor, floor)
            previous_hp = self.player.hp
            metrics = self._dev_metrics
            if metrics is None or not metrics.invulnerable:
                self.player.hp -= damage
                if metrics is not None:
                    metrics.damage_received += max(0.0, min(previous_hp, damage))
            self.damage_taken += enemy.contact_damage
            if inclusive_contact and damage > 0:
                self.combat_events.append(CombatEvent(
                    "contact_damage", self.t + dt, enemy_id=enemy.id,
                    requested_damage=enemy.contact_damage, hp_before=max(0.0, previous_hp),
                    hp_after=max(0.0, self.player.hp),
                ))
            if damage > 0:
                self.player_hit_cooldown = self.cfg.player_invulnerability
            enemy.touch_cd = self.cfg.contact_cooldown

    def _update_physical_contacts(self, dt: float, contact: ContactFidelitySpec, armor: float, floor: float) -> None:
        player = self.player
        starts = [(enemy.x, enemy.y) for enemy in self.enemies]
        offsets = {enemy.id: enemy.body_offset for enemy in self.enemies}
        for enemy in self.enemies:
            dx, dy = player.x - enemy.x, player.y - enemy.y
            _move_enemy(enemy, dx, dy, math.hypot(dx, dy), 0.0, dt, track_velocity=True)

        if self.cfg.separation is not None:
            separate_enemies(self.enemies, None, self.cfg.separation, offsets=offsets)
        px, py = player.body_center
        now = self.t + dt
        walls = self.obstacles
        for enemy, (x, y) in zip(self.enemies, starts, strict=True):
            offset = offsets[enemy.id]
            ox, oy = offset
            if walls is not None:
                clipped = walls.clip(x, y, enemy.x, enemy.y, enemy.radius, offset)
                if clipped is not None:
                    enemy.x, enemy.y = clipped
                wall_x, wall_y = enemy.x, enemy.y
            dx, dy = enemy.x + ox - px, enemy.y + oy - py
            if resolve_player_contact(enemy, dx, dy, player.radius + enemy.radius, contact.separation_slop):
                if walls is not None:
                    clipped = walls.clip(wall_x, wall_y, enemy.x, enemy.y, enemy.radius, offset)
                    if clipped is not None:
                        enemy.x, enemy.y = clipped
                self._process_physical_contact(enemy, now, contact.damage_lock, armor, floor)
            enemy.applied_velocity = (enemy.x - x) / dt, (enemy.y - y) / dt

    def _clip_player_at_walls(self, x: float, y: float, movement: tuple[float, float]) -> tuple[float, float]:
        player = self.player
        self.wall_blocked_sides = ()
        clipped = self.obstacles.clip(x, y, player.x, player.y, player.radius, player.body_offset, player=True)
        if clipped is None:
            return movement
        end_x, end_y = clipped
        blocked_x, blocked_y = abs(end_x - player.x) > 1e-10, abs(end_y - player.y) > 1e-10
        if blocked_x or blocked_y:
            dx, dy = movement
            sides = []
            if blocked_x:
                sides.append("right" if dx > 0 else "left")
            if blocked_y:
                sides.append("down" if dy > 0 else "up")
            self.wall_blocked_sides = tuple(sorted(sides))
            vx, vy = player.velocity
            player.velocity = 0.0 if blocked_x else vx, 0.0 if blocked_y else vy
        player.x, player.y = end_x, end_y
        return end_x - x, end_y - y

    def _process_physical_contact(self, enemy: Enemy, now: float, lock: float, armor: float, floor: float) -> None:
        player = self.player
        hp_before = player.hp
        metrics = self._dev_metrics
        reason = None
        if enemy.hp <= 0 or hp_before <= 0:
            reason = "dead"
        elif self.player_hit_cooldown > 1e-12 or (metrics is not None and metrics.invulnerable):
            reason = "invulnerability"
        elif now + TIME_MARGIN < self.player_damage_lock_until:
            reason = "receiving_damage"
        else:
            damage = _after_armor(enemy.contact_damage, armor, floor)
            player.hp = max(0.0, hp_before - damage)
            if player.hp < hp_before:
                self.damage_taken += enemy.contact_damage
                self.player_damage_lock_until = now + lock
                self.player_hit_cooldown = self.cfg.player_invulnerability
                if metrics is not None:
                    metrics.damage_received += hp_before - player.hp
            else:
                reason = "no_hp_loss"
        self.combat_events.append(CombatEvent(
            "contact_damage" if reason is None else "contact_blocked", now, enemy_id=enemy.id,
            requested_damage=enemy.contact_damage, hp_before=hp_before, hp_after=player.hp, reason=reason,
        ))

    def _base_weapon_power(self, damage: float) -> float:
        bonus = min(self.cfg.might_bonus_cap, (self.player.level // 10) * self.cfg.might_per_10_levels)
        return damage * (1 + bonus)

    def _weapon_power(self) -> float:
        power = self._base_weapon_power(self.cfg.weapon_damage)
        return power * self.progression.damage_multiplier if self.progression is not None else power

    def _weapon_interval(self) -> float:
        cooldown = self.cfg.weapon_cooldown
        return cooldown * self.progression.cooldown_multiplier if self.progression is not None else cooldown

    def _update_weapon(self, dt: float) -> None:
        self.weapon_timer -= dt
        while self.weapon_timer <= 0.0 and (self.enemies or self.cfg.weapon_cycle_when_empty):
            self.weapon_timer += self.cfg.weapon_cooldown
            if self.cfg.weapon_mode == "horizontal_area":
                self.last_horizontal_attack = HorizontalAttack(
                    self.t + dt, self.player.x, self.player.y, self.player.horizontal_facing
                )
            select_targets = TARGET_SELECTORS[self.cfg.weapon_mode]
            for _ in range(self.cfg.weapon_amount):
                targets = select_targets(self)
                if not targets:
                    break
                damage = self._weapon_power()
                for target in targets:
                    if self._dev_metrics is not None:
                        self._dev_metrics.damage_dealt += max(0.0, min(target.hp, damage))
                    target.hp -= damage
                    if target.hp <= 0:
                        self._kill_enemy(target)
            if not targets:
                # Tentativas sem alvos válidos não ficam em atraso.
                self.weapon_timer = max(0.0, self.weapon_timer)
                break
        # Sem inimigos, a arma pode ficar pronta sem acumular disparos.
        if self.weapon_timer < 0.0 and not self.enemies and not self.cfg.weapon_cycle_when_empty:
            self.weapon_timer = 0.0
    def _kill_enemy(
        self,
        enemy: Enemy,
    ) -> None:
        self.enemies.remove(
            enemy
        )
        if self.progression is None:
            self.orbs.append(Orb(x=enemy.x, y=enemy.y, value=enemy.xp))
        else:
            gems = self.progression.gems
            drop = gems.spec.drops.get(enemy.kind, gems.spec.default_drop)
            gems.drop(enemy.x, enemy.y, drop, (enemy.id, enemy.kind))
        self.kills += 1
    def _collect_orbs(
        self,
        player_movement: tuple[float, float],
        existing_orbs: int,
    ) -> None:
        if not self.orbs:
            return
        px, py = self.player.x, self.player.y
        player_dx, player_dy = player_movement
        player_travel = math.hypot(player_dx, player_dy)
        collect_radius = self.player.collect_radius
        collect_radius_sq = collect_radius * collect_radius * _COLLISION_ROUNDING
        reach = collect_radius + player_travel
        reach_sq = reach * reach * _COLLISION_ROUNDING
        kept: list[Orb] = []
        gained = 0
        for index, orb in enumerate(self.orbs):
            dx, dy = px - orb.x, py - orb.y
            distance_sq = dx * dx + dy * dy
            if distance_sq <= collect_radius_sq or (
                distance_sq <= reach_sq
                and index < existing_orbs
                and _segment_touches_circle(
                    dx - player_dx, dy - player_dy, dx, dy, collect_radius_sq
                )
            ):
                gained += orb.value
            else:
                kept.append(orb)
        self.orbs = kept
        if gained:
            if self._dev_metrics is not None:
                self._dev_metrics.xp_collected += gained
            self._gain_xp(gained)
    def _gain_xp(
        self,
        value: int,
    ) -> None:
        self.player.xp += int(
            value
        )
        while (
            self.player.xp
            >= self.player.xp_to_next
        ):
            self.player.xp -= (
                self.player.xp_to_next
            )
            self.player.level += 1
            self.player.xp_to_next = (
                self._xp_needed(
                    self.player.level
                )
            )

    @property
    def pending_upgrades(self) -> tuple[UpgradeOption, ...]:
        return self.progression.pending if self.progression is not None else ()

    @property
    def player_stats(self) -> PlayerStats | None:
        return self.progression.player_stats if self.progression is not None else None

    def choose_upgrade(self, equipment_id: str) -> UpgradeOption:
        if self.progression is None or self.done:
            raise ValueError("Nenhuma melhoria pendente")
        option = self.progression.choose(self, equipment_id)
        if not self.pending_upgrades and self.t >= self.cfg.duration - 1e-9:
            self.t = self.cfg.duration
            self._finish_by_time()
        return option

    def grant_xp(self, amount: int) -> None:
        if type(amount) is not int or amount <= 0:
            raise ValueError("XP concedido deve ser um inteiro positivo")
        if not self.done:
            if self.progression is None:
                self._gain_xp(amount)
            else:
                self.progression.add_xp(self, amount, collected=False, time=self.t)
    def result(
        self,
    ) -> StepResult:
        return StepResult(
            time=self.t,
            done=self.done,
            victory=self.victory,
            player_hp=(
                self.player.hp
            ),
            level=(
                self.player.level
            ),
            xp=(
                self.player.xp
            ),
            xp_to_next=(
                self.player.xp_to_next
            ),
            enemies=len(
                self.enemies
            ),
            orbs=len(self.progression.gems.entities) if self.progression is not None else len(self.orbs),
            kills=(
                self.kills
            ),
            damage_taken=(
                self.damage_taken
            ),
        )
    def snapshot(
        self,
    ) -> dict:
        state = {
            "seed": self.seed,
            "result": asdict(
                self.result()
            ),
            "player_xy": [
                self.player.x,
                self.player.y,
            ],
            "spawn_budget": (
                self.spawn_budget
            ),
            "weapon_timer": (
                self.weapon_timer
            ),
            "enemies": [
                [
                    enemy.id,
                    enemy.kind,
                    enemy.x,
                    enemy.y,
                    enemy.hp,
                    enemy.touch_cd,
                ]
                for enemy
                in self.enemies
            ],
            "orbs": [
                [
                    orb.x,
                    orb.y,
                    orb.value,
                ]
                for orb
                in self.orbs
            ],
        }
        if self.cfg.weapon_mode in ("directional_area", "horizontal_area") or self.slash is not None:
            state["player_facing"] = list(self.player.facing)
        if self.cfg.weapon_mode == "horizontal_area" or self.slash is not None:
            state["horizontal_facing"] = self.player.horizontal_facing
        if self.slash is not None:
            state["slash"] = self.slash.snapshot()
        if self.cfg.player_invulnerability:
            state["player_hit_cooldown"] = self.player_hit_cooldown
        if self.cfg.contact_fidelity is not None:
            state["player_damage_lock_until"] = self.player_damage_lock_until
        if self.encounter is not None:
            state["encounter"] = self.encounter.snapshot()
            state["special_enemies"] = [
                [enemy.id, enemy.heading_degrees, enemy.removable_at]
                for enemy in self.enemies if enemy.special
            ]
        if self.progression is not None:
            state["progression"] = self.progression.report(self.player.level)
            if self.player_stats is not None:
                state["player_stat_sources"] = self.progression.stat_sources(self)
                state["player_stat_sources"]["intrinsic"] = [asdict(item) for item in state["player_stat_sources"]["intrinsic"]]
                state["player_stat_sources"]["permanent"] = [asdict(item) for item in state["player_stat_sources"]["permanent"]]
                for group in ("passives", "temporary"):
                    state["player_stat_sources"][group] = {
                        key: [asdict(item) for item in items] for key, items in state["player_stat_sources"][group].items()
                    }
            state["pending_upgrades"] = [asdict(option) for option in self.pending_upgrades]
            state["gems"] = [asdict(gem) for gem in self.progression.gems.entities.values()]
            if self.progression.spec.track_weapons:
                state["weapon_states"] = {
                    weapon.equipment_id: weapon.snapshot() for weapon in self.progression.active_weapons()
                }
        return state
