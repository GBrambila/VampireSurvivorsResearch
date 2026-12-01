"""Censo e seleção espacial do subconjunto da Observação v2."""

from bisect import bisect_left
from dataclasses import dataclass, field
from math import atan2, hypot, isfinite, pi, tau

from ..config import ViewportSpec
from ..sim import Enemy, Simulation
from .contract import ENEMY_STATS, ENEMY_TYPES, GEM_NEIGHBORS, HP_EDGES, PRIORITY_CAP, REGION_COUNT


# Tipos confirmados por telemetria. 17 e 51 usam a categoria other do encoder v3.
BOSS_BY_TYPE = {kind: kind in (3, 51, 53) for kind in (*ENEMY_TYPES, 17, 51)}
_REGION_STATS = (*ENEMY_STATS, "gem_value_raw")


def world_vector(vector: tuple[float, float]) -> list[float]:
    x, y = vector
    return [x, -y]


def circle_body(radius: float | None) -> dict | None:
    if radius is None:
        return None
    return {"active": True, "shape": "circle", "radius_u": radius, "size_u": [2 * radius, 2 * radius]}


def region_index(x: float, y: float, distance: float, radii: tuple[float, float, float]) -> int:
    """Setores centrados em N, NE, E etc. A borda horária pertence ao setor seguinte."""
    sector = 0
    if x * x + y * y >= 1e-8:
        angle = (atan2(x, y) + pi / 8) % tau
        sector = int(angle / tau * 8) % 8
    near, mid, detail = radii
    ring = 0 if distance < near else 1 if distance < mid else 2 if distance <= detail else 3
    return ring * 8 + sector


@dataclass(frozen=True)
class SpatialWindow:
    size: tuple[float, float] | None
    radii: tuple[float, float, float]
    basis: str

    @classmethod
    def from_viewport(cls, viewport: ViewportSpec | None, detail: float | None) -> "SpatialWindow":
        if viewport is None:
            size = None
            near, mid, fallback = 6.0, 16.0, 40.0
        else:
            half_width, half_height = viewport.width / 2, viewport.height / 2
            size = (half_width, half_height)
            near, mid, fallback = 0.28 * half_height, 0.58 * half_height, hypot(*size)
        radius = fallback if detail is None else detail
        basis = "configured" if detail is not None else "camera_corner" if size else "fallback"
        near = min(near, radius * 0.40)
        mid = min(mid, radius * 0.75) if mid > near else radius * 0.75
        return cls(size, (near, mid, radius), basis)

    def camera(self) -> dict | None:
        if self.size is None:
            return None
        x, y = self.size
        return {"size_u": [x * 2, y * 2],
                "corners_relative_u": [[-x, -y], [x, -y], [x, y], [-x, y]]}

    def contains(self, x: float, y: float) -> bool | None:
        if self.size is None:
            return None
        return abs(x) <= self.size[0] and abs(y) <= self.size[1]


@dataclass(slots=True)
class _Stats:
    samples: int = 0
    low: float = float("inf")
    high: float = float("-inf")
    total: float = 0.0

    def add(self, value: float) -> None:
        self.samples += 1
        if value < self.low:
            self.low = value
        if value > self.high:
            self.high = value
        self.total += value

    def report(self) -> dict:
        total = round(self.total, 6)
        return {"samples": self.samples, "min": round(self.low, 6), "max": round(self.high, 6),
                "sum": total, "mean": total / self.samples}


@dataclass(slots=True)
class _Region:
    enemy_count: int = 0
    camera_count: int = 0
    nearest: float | None = None
    boss_samples: int = 0
    boss_count: int = 0
    gem_count: int = 0
    hp_bins: list[int] = field(default_factory=lambda: [0] * (len(HP_EDGES) + 1))
    stats: dict[str, _Stats] = field(default_factory=dict)

    def add(self, key: str, value: float | None) -> None:
        if value is not None:
            stat = self.stats.get(key)
            if stat is None:
                stat = self.stats[key] = _Stats()
            stat.add(value)

    def report(self, index: int, camera: bool) -> dict:
        return {
            "index": index, "enemy_count": self.enemy_count,
            "camera_count": self.camera_count if camera else None, "nearest_u": self.nearest,
            "boss_samples": self.boss_samples, "boss_count": self.boss_count, "elite_count": None,
            "hp_bins": self.hp_bins if "hp" in self.stats else None, "gem_count": self.gem_count,
            **{key: self.stats[key].report() if key in self.stats else None
               for key in _REGION_STATS},
        }


def _nonnegative(value: float | None) -> float | None:
    return value if value is not None and isfinite(value) and value >= 0 else None


def _enemy_velocity(enemy: Enemy) -> list[float] | None:
    # O getter nativo costuma conservar a norma nominal mesmo perto do contato.
    velocity = enemy.desired_velocity
    return world_vector(velocity) if velocity is not None and all(map(isfinite, velocity)) else None


def _enemy_pin(enemy: Enemy, x: float, y: float, distance: float, visible: bool | None,
               boss: bool | None) -> dict:
    return {"xy_u": [x, y], "distance_u": distance, "in_camera": visible,
            "velocity_u_s": _enemy_velocity(enemy), "hp": _nonnegative(enemy.hp),
            "attack_power_raw": _nonnegative(enemy.contact_damage),
            "body": circle_body(_nonnegative(enemy.radius)), "boss": boss, "elite": None,
            "type_raw": enemy.experimental_id}


def _enemy_census(sim: Simulation, regions: list[_Region], window: SpatialWindow,
                   common_cap: int, property_cap: int,
                   defensive_centers: dict | None) -> tuple[dict, list[dict], list[dict]]:
    px, py = sim.player.x, sim.player.y
    vx, vy = world_vector(sim.player.velocity)
    listed = len(sim.enemies)
    sample_all = property_cap >= listed
    common, priority = [], []
    seen = set()
    positioned = far = invalid = duplicates = property_samples = 0
    for index, enemy in enumerate(sim.enemies):
        identity = id(enemy)
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        x, y = enemy.x - px, py - enemy.y
        distance = hypot(x, y)
        if not isfinite(distance):
            invalid += 1
            continue
        positioned += 1
        in_detail = distance <= window.radii[2]
        far += not in_detail
        region = regions[region_index(x, y, distance, window.radii)]
        region.enemy_count += 1
        if region.nearest is None or distance < region.nearest:
            region.nearest = distance
        visible = window.contains(x, y)
        region.camera_count += visible is True
        boss = BOSS_BY_TYPE.get(enemy.experimental_id)
        region.boss_samples += boss is not None
        region.boss_count += boss is True
        if sample_all or (index + 1) * property_cap // listed != index * property_cap // listed:
            property_samples += 1
            hp = _nonnegative(enemy.hp)
            if hp is not None:
                region.hp_bins[bisect_left(HP_EDGES, hp)] += 1
                region.add("hp", hp)
            velocity = _enemy_velocity(enemy)
            if velocity is not None:
                ex, ey = velocity
                region.add("speed_u_s", hypot(ex, ey))
                if distance > 0:
                    region.add("closing_u_s", ((vx - ex) * x + (vy - ey) * y) / distance)
            region.add("attack_power_raw", _nonnegative(enemy.contact_damage))
            radius = _nonnegative(enemy.radius)
            if radius is not None and radius > 0:
                region.add("footprint_u2", pi * radius ** 2)

        if boss is True or in_detail:
            entries = priority if boss is True else common
            entries.append((x * x + y * y, enemy, x, y, distance, visible, boss))

    def pins(entries: list, cap: int, group: str) -> list[dict]:
        # A ordenação estável conserva o índice na enumeração em empates.
        entries.sort(key=lambda entry: entry[0])
        selected = entries[:cap]
        if defensive_centers is not None:
            cx, cy = sim.player.body_center
            centers = []
            for _, enemy, *_ in selected:
                x, y = enemy.body_center
                centers.append([x - cx, cy - y] if enemy.body_offset_samples else None)
            defensive_centers[group] = centers
        return [_enemy_pin(*entry[1:]) for entry in selected]

    common_pins = pins(common, common_cap, "enemies")
    priority_pins = pins(priority, PRIORITY_CAP, "priority_enemies")
    population = {
        "listed": listed, "complete": invalid == 0, "positioned": positioned,
        "in_camera": sum(region.camera_count for region in regions) if window.size is not None else None,
        "in_detail": positioned - far, "far": far, "entry_failures": 0, "invalid_positions": invalid,
        "duplicates": duplicates, "common_eligible": len(common), "priority_eligible": len(priority),
        "common_cap": common_cap, "priority_cap": PRIORITY_CAP, "property_cap": property_cap,
        "property_samples": property_samples, "scan_us": 0, "disabled_reads": [],
        "common_published": len(common_pins), "priority_published": len(priority_pins),
        "boss_classified": sum(region.boss_samples for region in regions),
        "common_cap_omitted": len(common) - len(common_pins),
        "priority_cap_omitted": len(priority) - len(priority_pins),
        "property_valid": {
            key: sum(r.stats[key].samples for r in regions if key in r.stats) for key in ENEMY_STATS
        },
    }
    return population, common_pins, priority_pins


def unavailable_resource() -> dict:
    return {"pins": [], "listed": None, "complete": False, "positioned": 0,
            "eligible": 0, "outside": 0, "omitted": 0}


def _gem_census(sim: Simulation, regions: list[_Region], radii: tuple[float, float, float]) -> dict:
    if sim.progression is None:
        return unavailable_resource()
    gems = sim.progression.gems.entities
    px, py = sim.player.x, sim.player.y
    positioned = 0
    eligible = []
    for gem in gems.values():
        x, y = gem.x - px, py - gem.y
        distance = hypot(x, y)
        if not isfinite(distance):
            continue
        positioned += 1
        region = regions[region_index(x, y, distance, radii)]
        value = _nonnegative(gem.xp)
        region.gem_count += 1
        region.add("gem_value_raw", value)
        if distance <= radii[2]:
            eligible.append((x * x + y * y, x, y, value))
    eligible.sort(key=lambda row: row[0])
    selected = eligible[:GEM_NEIGHBORS]
    best = max((i for i, row in enumerate(eligible) if row[3] is not None),
               key=lambda i: eligible[i][3], default=None)
    if best is not None and best >= GEM_NEIGHBORS:
        selected.append(eligible[best])
    pins = [{"xy_u": [x, y], "type_raw": None, "category": "xp", "value_raw": value}
            for _, x, y, value in selected]
    return {"pins": pins, "listed": len(gems), "complete": positioned == len(gems),
            "positioned": positioned, "eligible": len(eligible),
            "outside": positioned - len(eligible), "omitted": len(eligible) - len(pins)}


def observe_space(sim: Simulation, window: SpatialWindow, common_cap: int, property_cap: int, *,
                  defensive_centers: dict | None = None) -> dict:
    regions = [_Region() for _ in range(REGION_COUNT)]
    population, common, priority = _enemy_census(sim, regions, window, common_cap, property_cap, defensive_centers)
    gems = _gem_census(sim, regions, window.radii)
    return {
        "radii_u": list(window.radii), "radius_basis": window.basis, "camera": window.camera(),
        "population": population, "enemies": common, "priority_enemies": priority,
        "regions": [region.report(index, window.size is not None) for index, region in enumerate(regions)
                    if region.enemy_count or region.gem_count],
        "hp_bin_upper_edges": list(HP_EDGES),
        "resources": {"gems": gems, **{key: unavailable_resource() for key in ("chests", "pickups", "breakables")}},
        "diagnostics": {"enemy_lifetime_ids": [None] * len(common), "priority_lifetime_ids": [None] * len(priority)},
    }
