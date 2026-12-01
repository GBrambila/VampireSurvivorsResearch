"""Variação física por episódio, independente do RNG do simulador."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random

from ..config import SimConfig, validate_config


def _positive(value) -> bool:
    return type(value) in (int, float) and isfinite(value) and value > 0


@dataclass(frozen=True)
class EnemyPhysics:
    speed_multiplier: float = 1.0
    radius_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if not all(map(_positive, (self.speed_multiplier, self.radius_multiplier))):
            raise ValueError("Multiplicadores físicos devem ser positivos e finitos")

    def apply(self, base: SimConfig) -> SimConfig:
        speed, radius = self.speed_multiplier, self.radius_multiplier
        if speed == radius == 1.0:
            return base
        contact = base.contact_fidelity
        if contact is not None and radius != 1.0:
            contact = replace(contact, enemy_offset_samples={
                kind: tuple((r * radius, x * radius, y * radius) for r, x, y in samples)
                for kind, samples in contact.enemy_offset_samples.items()
            })
        effective = replace(base, enemy_types={
            kind: replace(spec, speed=spec.speed * speed, radius=spec.radius * radius,
                          radius_max=None if spec.radius_max is None else spec.radius_max * radius)
            for kind, spec in base.enemy_types.items()
        }, contact_fidelity=contact)
        validate_config(effective)
        return effective


ORIGINAL_PHYSICS = EnemyPhysics()


@dataclass(frozen=True)
class DomainEpisode:
    scenario_seed: int
    seed_origin_cursor: int
    worker: int
    episode_cursor: int
    original: bool
    physics: EnemyPhysics


@dataclass(frozen=True)
class DomainRandomization:
    seed: int
    original_probability: float
    speed_range: tuple[float, float]
    radius_range: tuple[float, float]
    version: int = 1

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Versão de randomização física desconhecida")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed da randomização física inválida")
        chance = self.original_probability
        if type(chance) not in (int, float) or not 0 <= chance <= 1:
            raise ValueError("Probabilidade de episódio original deve estar entre 0 e 1")
        for name in ("speed_range", "radius_range"):
            bounds = getattr(self, name)
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                    or not all(map(_positive, bounds)) or bounds[0] > bounds[1]):
                raise ValueError(f"{name} deve conter dois limites positivos, finitos e ordenados")
            object.__setattr__(self, name, tuple(bounds))

    @classmethod
    def read(cls, path: Path) -> "DomainRandomization":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def sample(self, scenario_seed: int, seed_origin_cursor: int, worker: int, episode_cursor: int) -> DomainEpisode:
        key = f"vs-sim/domain/{self.version}/{self.seed}/{scenario_seed}/{seed_origin_cursor}/{worker}/{episode_cursor}"
        rng = Random(int.from_bytes(sha256(key.encode("ascii")).digest(), "big"))
        original = rng.random() < self.original_probability
        physics = ORIGINAL_PHYSICS if original else EnemyPhysics(
            rng.uniform(*self.speed_range), rng.uniform(*self.radius_range))
        return DomainEpisode(scenario_seed, seed_origin_cursor, worker, episode_cursor, original, physics)


def empty_counts() -> dict[str, dict[str, int]]:
    return {kind: dict(episodes_started=0, episodes_completed=0, transitions=0) for kind in ("original", "varied")}


def domain_progress(counts: dict, worker_episodes: list) -> dict:
    fractions = {}
    for name, varied in counts["varied"].items():
        total = counts["original"][name] + varied
        fractions[name] = varied / total if total else None
    return {"counts": counts, "varied_fraction": fractions, "worker_episodes": worker_episodes}


def validate_domain_progress(randomization: DomainRandomization, execution: dict, cursor: int, timesteps: int, *,
                             inherited_cursor: int = 0, inherited_timesteps: int = 0) -> None:
    """Confere os totais publicados e reproduz o sorteio de cada episódio registrado."""
    try:
        progress = execution["domain_randomization"]
        counts, episodes = progress["counts"], progress["worker_episodes"]
        cursors, origin = execution["worker_episode_cursors"], execution["seed_origin_cursor"]
        if (counts.keys() != empty_counts().keys() or len(episodes) != len(cursors)
                or len(cursors) != execution["n_envs"]
                or type(origin) is not int or origin < 0
                or any(type(value) is not int or value < 0 for value in cursors)
                or origin + sum(cursors) != cursor):
            raise ValueError
        for row in counts.values():
            if (row.keys() != empty_counts()["original"].keys()
                    or any(type(value) is not int or value < 0 for value in row.values())
                    or row["episodes_completed"] > min(row["episodes_started"], row["transitions"])):
                raise ValueError
        if (sum(row["episodes_started"] for row in counts.values()) + inherited_cursor != cursor
                or sum(row["transitions"] for row in counts.values()) + inherited_timesteps != timesteps
                or progress != domain_progress(counts, episodes)):
            raise ValueError
        for worker, (episode, count) in enumerate(zip(episodes, cursors, strict=True)):
            if episode is not None and (not count or episode != asdict(
                    randomization.sample(episode["scenario_seed"], origin, worker, count - 1))):
                raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Progresso e sorteios da randomização física incompatíveis com o checkpoint") from exc
