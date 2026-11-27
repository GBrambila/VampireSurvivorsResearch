"""Gemas persistentes e atração indexada espacialmente."""

from dataclasses import dataclass
from math import floor, hypot


GEM_APPEARANCES = ("BlueGem", "GreenGem", "RedGem", "BloodGem")


@dataclass(frozen=True)
class GemDrop:
    xp: int
    appearance: str


@dataclass(frozen=True)
class GemSpec:
    cap: int
    blood_cap: int
    radius: float
    cell_size: float
    magnetic_scale: float
    acceleration: float
    max_speed: float
    consolidation: str
    default_drop: GemDrop
    drops: dict[str, GemDrop]


@dataclass
class Gem:
    id: int
    x: float
    y: float
    xp: int
    appearance: str
    radius: float
    origin: tuple[int, str] | None
    blood: bool = False
    attracted: bool = False
    speed: float = 0.0


def _crosses_circle(x: float, y: float, dx: float, dy: float, radius: float) -> bool:
    travel_sq = dx * dx + dy * dy
    if travel_sq:
        fraction = max(0.0, min(1.0, -(x * dx + y * dy) / travel_sq))
        x += dx * fraction
        y += dy * fraction
    return x * x + y * y <= radius * radius * (1 + 1e-12)


class Gems:
    def __init__(self, spec: GemSpec) -> None:
        self.spec = spec
        self.entities: dict[int, Gem] = {}
        self._grid: dict[tuple[int, int], set[int]] = {}
        self._attracted: dict[int, Gem] = {}
        self.next_id = 1
        self.blood_count = 0
        self.generated_xp = 0
        self.available_xp = 0
        self.consolidated = 0

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return floor(x / self.spec.cell_size), floor(y / self.spec.cell_size)

    def drop(self, x: float, y: float, drop: GemDrop, origin: tuple[int, str] | None = None) -> None:
        if not drop.xp:
            return
        self.generated_xp += drop.xp
        self.available_xp += drop.xp
        blood = drop.appearance == "BloodGem"
        blood_full = blood and self.blood_count >= self.spec.blood_cap
        if blood_full or len(self.entities) >= self.spec.cap:
            candidates = (gem for gem in self.entities.values() if not blood_full or gem.blood)
            if self.spec.consolidation == "nearest":
                target = min(candidates, key=lambda gem: (hypot(x - gem.x, y - gem.y), gem.id))
            else:
                target = next(candidates)
            target.xp += drop.xp
            if not target.blood:
                target.appearance = "RedGem"
            if target.origin != origin:
                target.origin = None
            self.consolidated += 1
            return
        gem = Gem(self.next_id, x, y, drop.xp, drop.appearance, self.spec.radius, origin, blood)
        self.entities[gem.id] = gem
        self._grid.setdefault(self._cell(x, y), set()).add(gem.id)
        self.next_id += 1
        self.blood_count += blood

    def _unindex(self, gem: Gem) -> None:
        cell = self._cell(gem.x, gem.y)
        ids = self._grid[cell]
        ids.remove(gem.id)
        if not ids:
            del self._grid[cell]

    def _nearby(self, x: float, y: float, dx: float, dy: float, radius: float) -> list[int]:
        left, top = self._cell(min(x, x + dx) - radius, min(y, y + dy) - radius)
        right, bottom = self._cell(max(x, x + dx) + radius, max(y, y + dy) + radius)
        ids = []
        cells = (right - left + 1) * (bottom - top + 1)
        if cells > len(self._grid):
            for (cx, cy), occupants in self._grid.items():
                if left <= cx <= right and top <= cy <= bottom:
                    ids.extend(occupants)
        else:
            for cx in range(left, right + 1):
                for cy in range(top, bottom + 1):
                    ids.extend(self._grid.get((cx, cy), ()))
        return sorted(ids)

    def advance(self, player, movement: tuple[float, float], dt: float, existing_id_limit: int) -> int:
        if not self.entities:
            return 0
        px, py = player.x, player.y
        dx, dy = movement
        collected = []
        # Primeiro movem-se as gemas já atraídas. Uma nova atração começa no próximo passo.
        for gem in self._attracted.values():
            x, y = px - gem.x, py - gem.y
            distance = hypot(x, y)
            gem.speed = min(self.spec.max_speed, gem.speed + self.spec.acceleration * dt)
            fraction = min(1.0, gem.speed * dt / distance) if distance else 0.0
            gx, gy = x * fraction, y * fraction
            gem.x += gx
            gem.y += gy
            if _crosses_circle(x - dx, y - dy, dx - gx, dy - gy, player.radius + gem.radius):
                collected.append(gem)

        magnet = player.magnetic_radius * self.spec.magnetic_scale
        reach = max(magnet, player.radius + self.spec.radius)
        for id in self._nearby(px, py, -dx, -dy, reach):
            gem = self.entities[id]
            x, y = px - gem.x, py - gem.y
            sx, sy = (dx, dy) if gem.id < existing_id_limit else (0.0, 0.0)
            if _crosses_circle(x - sx, y - sy, sx, sy, player.radius + gem.radius):
                self._unindex(gem)
                collected.append(gem)
            elif magnet and _crosses_circle(x - sx, y - sy, sx, sy, magnet):
                self._unindex(gem)
                gem.attracted = True
                self._attracted[id] = gem

        gained = 0
        for gem in collected:
            del self.entities[gem.id]
            self._attracted.pop(gem.id, None)
            self.blood_count -= gem.blood
            gained += gem.xp
        self.available_xp -= gained
        return gained
