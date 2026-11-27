"""Execução de episódios, upgrades e recompensas, sem dependências neurais."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, floor, isfinite

from ..config import SimConfig
from ..progression import UpgradeOption
from ..rl import Action, SimulationEnv, discrete_direction
from ..validation import DT
from .observation import ObservationOptions, ObservationV2


HORIZON_MARGIN = 1e-9


@dataclass(frozen=True)
class RewardWeights:
    survival_per_second: float = 0.10
    raw_xp: float = 0.20
    death_penalty: float = 2.0

    def __post_init__(self) -> None:
        if any(type(weight) not in (int, float) or not isfinite(weight) or weight < 0
               for weight in (self.survival_per_second, self.raw_xp, self.death_penalty)):
            raise ValueError("Os coeficientes da recompensa devem ser finitos e não negativos")


@dataclass(frozen=True)
class EpisodeSettings:
    horizon_s: float = 60.0
    action_ticks: int = 4
    upgrades: str = "prefer_slash"
    reward: RewardWeights = RewardWeights()
    observation: ObservationOptions = ObservationOptions()

    def __post_init__(self) -> None:
        if (type(self.horizon_s) not in (int, float) or not isfinite(self.horizon_s)
                or self.horizon_s <= HORIZON_MARGIN):
            raise ValueError("O horizonte precisa ser finito e superior à margem do relógio")
        if type(self.action_ticks) is not int or self.action_ticks < 1:
            raise ValueError("action_ticks precisa ser um inteiro positivo")
        if self.upgrades not in ("prefer_slash", "first"):
            raise ValueError("Política de melhorias desconhecida")

    @classmethod
    def from_dict(cls, values: dict) -> "EpisodeSettings":
        fields = dict(values)
        fields["reward"] = RewardWeights(**fields.get("reward", {}))
        fields["observation"] = ObservationOptions(**fields.get("observation", {}))
        return cls(**fields)


def _first_offer(offers: tuple[UpgradeOption, ...]) -> str:
    return offers[0].equipment_id


def _prefer_slash(offers: tuple[UpgradeOption, ...]) -> str:
    return next((option.equipment_id for option in offers if option.equipment_id == "HorizontalSlash"),
                offers[0].equipment_id)


class Episode:
    def __init__(self, config: SimConfig, settings: EpisodeSettings, *, seed: int = 1,
                 upgrade_selector: Callable[[tuple[UpgradeOption, ...]], str] | None = None):
        progression = config.progression
        if (progression is None or progression.player_stats is None or config.viewport is None
                or config.contact_timing != "inclusive" or progression.starting_equipment != ("HorizontalSlash",)
                or progression.active_limit != 1):
            raise ValueError("O experimento exige um perfil calibrado com HorizontalSlash e um único ativo")
        self.settings = settings
        self._adapter = SimulationEnv(config, seed=seed, dt=DT)
        self.sim = self._adapter.simulation
        self._observer = ObservationV2(self.sim, settings.observation)
        self._upgrade = upgrade_selector or (_prefer_slash if settings.upgrades == "prefer_slash" else _first_offer)
        self._clear_metrics()

    def _clear_metrics(self) -> None:
        self.ticks = self.decisions = 0
        self.termination = None
        self.hp_lost = 0.0
        self.reward_components = {"survival": 0.0, "xp": 0.0, "death": 0.0}

    def reset(self, seed: int | None = None) -> None:
        self.sim.reset(seed)
        self._clear_metrics()

    def observe(self) -> dict:
        return self._observer.observe(self.decisions)

    def step(self, action: Action | int) -> tuple[float, bool, bool, dict]:
        if self.termination is not None:
            raise RuntimeError("Reinicie o episódio antes de avançar")
        movement = discrete_direction(action)
        sim, settings = self.sim, self.settings
        progression = sim.progression
        start = sim.t
        first_event = len(sim.combat_events)
        first_upgrade = len(progression.selections)
        previous_xp, previous_kills = progression.collected_xp, sim.kills

        remaining = settings.horizon_s - start
        full_ticks = floor(min(settings.action_ticks, (remaining + HORIZON_MARGIN) / DT))
        self._adapter.advance_ticks(movement, full_ticks)
        remaining = settings.horizon_s - sim.t
        if full_ticks < settings.action_ticks and remaining > HORIZON_MARGIN and not sim.done and not sim.pending_upgrades:
            sim.step(movement, min(DT, remaining))

        # O tempo restante do lote é descartado ao pedir melhoria. Ofertas em cascata
        # são resolvidas na mesma transição, antes da próxima amostra para a política.
        while sim.pending_upgrades:
            sim.choose_upgrade(self._upgrade(sim.pending_upgrades))

        active = sim.t - start
        ticks = max(1, ceil((active - HORIZON_MARGIN) / DT)) if active > 0 else 0
        self.ticks += ticks
        self.decisions += 1
        terminated = sim.done
        truncated = not terminated and sim.t >= settings.horizon_s - HORIZON_MARGIN
        if terminated:
            self.termination = "scenario_end" if sim.victory else "death"
        elif truncated:
            self.termination = "horizon"

        xp = progression.collected_xp - previous_xp
        hp_lost = sum(event.hp_before - event.hp_after for event in sim.combat_events[first_event:]
                      if event.kind == "contact_damage")
        self.hp_lost += hp_lost
        weights = settings.reward
        terms = {"survival": weights.survival_per_second * active, "xp": weights.raw_xp * xp,
                 "death": -weights.death_penalty if self.termination == "death" else 0.0}
        for name, value in terms.items():
            self.reward_components[name] += value
        info = {
            "action": int(action), "ticks": ticks, "active_s": active, "time_s": sim.t,
            "xp_collected": xp, "kills": sim.kills - previous_kills, "hp_lost": hp_lost, "hp": sim.player.hp,
            "upgrades": [dict(choice) for choice in progression.selections[first_upgrade:]],
            "reward_components": terms, "termination": self.termination,
        }
        if self.termination is not None:
            info["episode_metrics"] = self.metrics()
        return sum(terms.values()), terminated, truncated, info

    def metrics(self) -> dict:
        sim = self.sim
        player, progression = sim.player, sim.progression
        return {
            "seed": sim.seed, "time_s": sim.t, "ticks": self.ticks, "decisions": self.decisions,
            "reached_horizon": self.termination in ("horizon", "scenario_end")
            and sim.t >= self.settings.horizon_s - HORIZON_MARGIN,
            "xp_collected": progression.collected_xp, "kills": sim.kills,
            "hp_lost": self.hp_lost, "hp_remaining": player.hp, "level": player.level,
            "upgrades": [dict(choice) for choice in progression.selections],
            "termination": self.termination, "reward_components": self.reward_components.copy(),
            "return": sum(self.reward_components.values()),
        }
