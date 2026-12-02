"""Execução de episódios, upgrades e recompensas, sem dependências neurais."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, isfinite

from ..config import SimConfig
from ..progression import UpgradeOption, xp_threshold
from ..rl import Action, SimulationEnv, discrete_direction
from ..validation import DT
from .defense import DefenseMetrics, HP_MARKS_S
from .domain_randomization import EnemyPhysics, ORIGINAL_PHYSICS
from .observation import ObservationOptions, ObservationV2


HORIZON_MARGIN = 1e-9


def _valid_weight(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def hp_potential(h: float) -> float:
    h = min(1.0, max(0.0, h))
    return 0.5 * (1.0 - 0.2 * (1.0 - h) - 0.8 * max(0.0, (0.7 - h) / 0.7) ** 2)


@dataclass(frozen=True)
class RewardWeights:
    survival_per_second: float = 0.10
    raw_xp: float = 0.20
    death_penalty: float = 2.0
    xp_by_level: tuple[tuple[int, float], ...] = ()
    hp_potential_v1_gamma: float | None = None

    def __post_init__(self) -> None:
        if not all(_valid_weight(weight) for weight in (self.survival_per_second, self.raw_xp, self.death_penalty)):
            raise ValueError("Os coeficientes da recompensa devem ser finitos e não negativos")
        gamma = self.hp_potential_v1_gamma
        if gamma is not None and (not _valid_weight(gamma) or not 0 < gamma <= 1):
            raise ValueError("O desconto do potencial de HP precisa estar em (0, 1]")
        if not isinstance(self.xp_by_level, (list, tuple)):
            raise ValueError("xp_by_level deve ser uma lista de pares [nível inicial, coeficiente]")
        schedule = []
        previous = 1
        for entry in self.xp_by_level:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("xp_by_level deve conter pares [nível inicial, coeficiente]")
            level, weight = entry
            if type(level) is not int or level <= previous or not _valid_weight(weight):
                raise ValueError("xp_by_level exige níveis crescentes a partir de 2 e coeficientes finitos e não negativos")
            schedule.append((level, weight))
            previous = level
        object.__setattr__(self, "xp_by_level", tuple(schedule))

    def collected_reward(self, raw: int, before: int | Fraction, after: int | Fraction) -> float:
        if not raw or not self.xp_by_level:
            return self.raw_xp * raw

        # Divida o XP bruto da coleta na proporção do progresso efetivo em cada faixa.
        start, weight, weighted_progress = before, self.raw_xp, 0.0
        for level, next_weight in self.xp_by_level:
            threshold = xp_threshold(level)
            if threshold <= start:
                weight = next_weight
            elif threshold < after:
                weighted_progress += (threshold - start) * weight
                start, weight = threshold, next_weight
            else:
                break
        if after == before:
            return raw * weight
        return raw * (weighted_progress + (after - start) * weight) / (after - before)


@dataclass(frozen=True)
class EpisodeSettings:
    horizon_s: float = 60.0
    action_ticks: int = 4
    upgrades: str = "prefer_slash"
    reward: RewardWeights = RewardWeights()
    observation: ObservationOptions = ObservationOptions()
    defense_metrics: bool = False
    defense_hp_marks_s: tuple[float, ...] = HP_MARKS_S

    def __post_init__(self) -> None:
        if (type(self.horizon_s) not in (int, float) or not isfinite(self.horizon_s)
                or self.horizon_s <= HORIZON_MARGIN):
            raise ValueError("O horizonte precisa ser finito e superior à margem do relógio")
        if type(self.action_ticks) is not int or self.action_ticks < 1:
            raise ValueError("action_ticks precisa ser um inteiro positivo")
        if self.upgrades not in ("prefer_slash", "first"):
            raise ValueError("Política de melhorias desconhecida")
        if type(self.defense_metrics) is not bool:
            raise ValueError("defense_metrics precisa ser booleano")
        if not isinstance(self.defense_hp_marks_s, (list, tuple)):
            raise ValueError("defense_hp_marks_s deve listar os marcos de HP")
        marks = tuple(self.defense_hp_marks_s)
        if (any(not _valid_weight(mark) or mark <= 0 for mark in marks)
                or any(a >= b for a, b in zip(marks, marks[1:]))):
            raise ValueError("Os marcos de HP precisam ser positivos, finitos e crescentes")
        object.__setattr__(self, "defense_hp_marks_s", marks)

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
                 upgrade_selector: Callable[[tuple[UpgradeOption, ...]], str] | None = None,
                 physics: EnemyPhysics = ORIGINAL_PHYSICS, defensive_geometry: bool = False,
                 obstacle_clearance: bool = False):
        progression = config.progression
        if (progression is None or progression.player_stats is None or config.viewport is None
                or config.contact_timing != "inclusive" or progression.starting_equipment != ("HorizontalSlash",)
                or progression.active_limit != 1):
            raise ValueError("O experimento exige um perfil calibrado com HorizontalSlash e um único ativo")
        self.settings = settings
        self._base_config = config
        self.physics = physics
        self._adapter = SimulationEnv(physics.apply(config), seed=seed, dt=DT)
        self.sim = self._adapter.simulation
        self._observer = ObservationV2(self.sim, settings.observation, defensive_geometry=defensive_geometry,
                                       obstacle_clearance=obstacle_clearance)
        self._upgrade = upgrade_selector or (_prefer_slash if settings.upgrades == "prefer_slash" else _first_offer)
        self._clear_metrics()

    def _clear_metrics(self) -> None:
        self.ticks = self.decisions = 0
        self.termination = None
        self.hp_lost = 0.0
        self.reward_components = {"survival": 0.0, "xp": 0.0, "death": 0.0}
        if self.settings.reward.hp_potential_v1_gamma is not None:
            self.reward_components["hp_potential"] = 0.0
        self._defense = (DefenseMetrics(self.sim, self.settings.defense_hp_marks_s)
                         if self.settings.defense_metrics else None)

    def reset(self, seed: int | None = None, *, physics: EnemyPhysics | None = None) -> None:
        if physics is not None and physics != self.physics:
            self.sim.cfg = physics.apply(self._base_config)
            self.physics = physics
        self.sim.reset(seed)
        self._clear_metrics()

    def observe(self) -> dict:
        return self._observer.observe(self.decisions)

    def _advance_action(self, movement, ticks: int) -> None:
        probe = self._defense
        if probe is None or not probe.needs_sample(self.sim.t + ticks * DT):
            self._adapter.advance_ticks(movement, ticks)
            return
        # Amostre HP no fim do tick do marco, antes de resolver melhorias.
        for _ in range(ticks):
            self._adapter.advance_ticks(movement, 1)
            probe.sample_hp(self.sim)
            if self.sim.done or self.sim.pending_upgrades:
                break

    def step(self, action: Action | int) -> tuple[float, bool, bool, dict]:
        if self.termination is not None:
            raise RuntimeError("Reinicie o episódio antes de avançar")
        movement = discrete_direction(action)
        sim, settings = self.sim, self.settings
        weights = settings.reward
        gamma = weights.hp_potential_v1_gamma
        if gamma is not None:
            phi_before = hp_potential(sim.player.hp / sim.player.max_hp)
        progression = sim.progression
        start = sim.t
        first_event = len(sim.combat_events)
        first_upgrade = len(progression.selections)
        previous_xp, previous_kills = progression.collected_xp, sim.kills
        previous_effective_xp = progression.total_xp

        remaining = settings.horizon_s - start
        full_ticks = floor(min(settings.action_ticks, (remaining + HORIZON_MARGIN) / DT))
        self._advance_action(movement, full_ticks)
        remaining = settings.horizon_s - sim.t
        if full_ticks < settings.action_ticks and remaining > HORIZON_MARGIN and not sim.done and not sim.pending_upgrades:
            sim.step(movement, min(DT, remaining))
            if self._defense is not None:
                self._defense.sample_hp(sim)

        xp = progression.collected_xp - previous_xp
        xp_reward = weights.collected_reward(xp, previous_effective_xp, progression.total_xp)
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

        events = sim.combat_events[first_event:]
        hp_lost = sum(event.hp_before - event.hp_after for event in events if event.kind == "contact_damage")
        self.hp_lost += hp_lost
        if self._defense is not None:
            self._defense.record(sim, int(action), events)
        terms = {"survival": weights.survival_per_second * active, "xp": xp_reward,
                 "death": -weights.death_penalty if self.termination == "death" else 0.0}
        if gamma is not None:
            phi_next = 0.0 if terminated else hp_potential(sim.player.hp / sim.player.max_hp)
            terms["hp_potential"] = gamma * phi_next - phi_before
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
        level_times = {"1": 0.0}
        for gain in progression.levels_reached:
            level_times.update((str(level), gain["time"]) for level in range(gain["first"], gain["last"] + 1))
        result = {
            "seed": sim.seed, "time_s": sim.t, "ticks": self.ticks, "decisions": self.decisions,
            "reached_horizon": self.termination in ("horizon", "scenario_end")
            and sim.t >= self.settings.horizon_s - HORIZON_MARGIN,
            "xp_collected": progression.collected_xp, "xp_total": float(progression.total_xp), "kills": sim.kills,
            "hp_lost": self.hp_lost, "hp_remaining": player.hp, "level": player.level,
            "level_times_s": level_times,
            "upgrades": [dict(choice) for choice in progression.selections],
            "termination": self.termination, "reward_components": self.reward_components.copy(),
            "return": sum(self.reward_components.values()),
        }
        if self._defense is not None:
            result["defense"] = self._defense.metrics(sim, self.termination)
            result["defense"]["xp_per_hp_lost"] = progression.collected_xp / self.hp_lost if self.hp_lost else None
            marks = self.settings.defense_hp_marks_s
            if marks != HP_MARKS_S:
                for wave in result["defense"]["waves"]:
                    end = min(wave["end_s"], self.settings.horizon_s)
                    if wave["start_s"] < end and end in marks:
                        wave["hp_end_mark_s"] = end
        return result
