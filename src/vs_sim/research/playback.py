"""Relógio de reprodução da política para o visualizador existente."""

from typing import TYPE_CHECKING

from ..rl import ACTION_KEYS
from ..validation import DT
from .episode import Episode

if TYPE_CHECKING:
    from .checkpoint import LoadedPolicy


PLAYBACK_SPEEDS = (0.5, 1.0, 2.0, 4.0)


class Playback:
    def __init__(self, policy: "LoadedPolicy", *, seed: int, speed: float = 1.0):
        self.policy = policy
        self.seed = seed
        self.episode = Episode(policy.config, policy.experiment.environment, seed=seed)
        self._decision_ms = self.episode.settings.action_ticks * DT * 1000
        self._speed_index = PLAYBACK_SPEEDS.index(speed)
        self.restart()

    @property
    def speed(self) -> float:
        return PLAYBACK_SPEEDS[self._speed_index]

    def change_speed(self, direction: int) -> None:
        self._speed_index = max(0, min(len(PLAYBACK_SPEEDS) - 1, self._speed_index + direction))

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def restart(self) -> None:
        self.episode.reset(self.seed)
        self.paused = False
        self.credit_ms = 0.0
        self.last_action = None
        self.last_upgrade = None
        self.total_reward = 0.0

    def advance_frame(self, elapsed_ms: int) -> None:
        if self.paused or self.episode.termination is not None:
            return
        self.credit_ms += elapsed_ms * self.speed
        while self.credit_ms >= self._decision_ms - 1e-9 and self.episode.termination is None:
            action = self.policy.action_from_observation(self.episode.observe())
            reward, _, _, info = self.episode.step(action)
            self.credit_ms -= info["active_s"] * 1000
            self.last_action = action
            self.total_reward += reward
            if info["upgrades"]:
                self.last_upgrade = info["upgrades"][-1]

    def hud(self) -> list[str]:
        action = "—" if self.last_action is None else "+".join(ACTION_KEYS[self.last_action]) or "repouso"
        paused = " | pausado" if self.paused else ""
        messages = [
            f"PPO | seed {self.seed} | ação {action} | {self.speed:g}x{paused}",
            f"Retorno {self.total_reward:+.3f} | XP coletado {self.episode.sim.progression.collected_xp}",
            "Espaço: pausar | +/−: velocidade | R: reiniciar | Esc: sair",
        ]
        if self.last_upgrade is not None:
            messages.append(f"Melhoria {self.last_upgrade['equipment_id']} Nv. {self.last_upgrade['level']}")
        return messages
