"""Diagnostic world landmark; not an implementation of the merchant shop."""
from dataclasses import dataclass
from math import hypot, isfinite

from .spatial import experimental_to_world


@dataclass
class MerchantMarker:
    # Deliberately provisional distance; direction is documented, length is not.
    x: float = 360.0
    y: float = 0.0
    radius: float = 16.0
    arrived_at: float | None = None

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.radius)) or self.radius <= 0:
            raise ValueError('invalid landmark coordinates or radius')

    @classmethod
    def from_experimental(
        cls, offset_x: float, offset_y: float, radius: float, *, origin: tuple[float, float]
    ) -> "MerchantMarker":
        x, y = experimental_to_world(offset_x, offset_y)
        return cls(origin[0] + x, origin[1] + y, radius)

    def distance(self, x: float, y: float) -> float:
        return hypot(self.x - x, self.y - y)

    def update(self, x: float, y: float, time: float) -> None:
        if self.arrived_at is None and self.distance(x, y) <= self.radius + 1e-9:
            self.arrived_at = time

    def reset(self) -> None:
        self.arrived_at = None
