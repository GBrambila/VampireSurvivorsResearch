"""Relógio de reprodução e acompanhamento de checkpoints publicados."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from zipfile import BadZipFile

from ..config import SimConfig
from ..rl import ACTION_KEYS, Action
from ..validation import DT
from .domain_randomization import EnemyPhysics, ORIGINAL_PHYSICS
from .encoder import DEFENSIVE_ENCODER_VERSION, OBSTACLE_ENCODER_VERSION
from .episode import Episode
from .monitoring import checkpoint_files_present, checkpoint_history, published_checkpoint, read_status

if TYPE_CHECKING:
    from .checkpoint import LoadedPolicy


PLAYBACK_SPEEDS = (0.5, 1.0, 2.0, 4.0)
_STATUS_TEXT = {
    "starting": "Treino iniciando",
    "training": "Treino em andamento",
    "evaluating": "Avaliando nas seeds de desenvolvimento",
    "completed": "Treino concluído",
    "interrupted": "Treino interrompido",
    "failed": "Treino encerrado com erro",
}
_ACTION_LABELS = ("Par", "L", "SE", "S", "SO", "O", "NO", "N", "NE")


class Playback:
    def __init__(self, policy: "LoadedPolicy", *, seed: int, speed: float = 1.0, config: SimConfig | None = None,
                 checkpoint: Path | None = None, physics: EnemyPhysics = ORIGINAL_PHYSICS):
        self.policy = policy
        self.seed = seed
        self.checkpoint = checkpoint.resolve() if checkpoint is not None else None
        version = getattr(policy.experiment, "encoder_version", None)
        self.episode = Episode(policy.config if config is None else config, policy.experiment.environment,
                               seed=seed, physics=physics, defensive_geometry=version == DEFENSIVE_ENCODER_VERSION,
                               obstacle_clearance=version == OBSTACLE_ENCODER_VERSION)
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
        settings = self.episode.settings
        weights = settings.reward
        messages = []
        if self.checkpoint is not None:
            label = f"Checkpoint {self.checkpoint.name}"
            if self.checkpoint.parent.name == "checkpoints":
                label = f"Run {self.checkpoint.parent.parent.name} | {label}"
            messages.append(label)
        messages.extend([
            f"PPO | horizonte {settings.horizon_s:g} s | seed {self.seed} | ação {action} | {self.speed:g}x{paused}",
            f"Recompensa | tempo +{weights.survival_per_second:g}/s | XP +{weights.raw_xp:g}/XP | morte −{weights.death_penalty:g}",
            f"Retorno {self.total_reward:+.3f} | XP coletado {self.episode.sim.progression.collected_xp}",
            "Espaço: pausar | +/−: velocidade | R: reiniciar | Esc: sair",
        ])
        if weights.xp_by_level:
            overrides = " | ".join(f"nível {level}+ → {weight:g}/XP" for level, weight in weights.xp_by_level)
            messages.append(f"XP por nível | {overrides}")
        if weights.hp_potential_v1_gamma is not None:
            hp_reward = self.episode.reward_components["hp_potential"]
            messages.append(f"Potencial de HP v1 | γ {weights.hp_potential_v1_gamma:g} | acumulado {hp_reward:+.3f}")
        if (physics := self.episode.physics) != ORIGINAL_PHYSICS:
            messages.append(f"Inimigos | velocidade ×{physics.speed_multiplier:g} | raio ×{physics.radius_multiplier:g}")
        if self.last_upgrade is not None:
            messages.append(f"Melhoria {self.last_upgrade['equipment_id']} Nv. {self.last_upgrade['level']}")
        return messages


@dataclass(frozen=True)
class _Selection:
    path: Path
    entry: dict


@dataclass(frozen=True)
class _PolicyLoad:
    path: Path
    future: Future[LoadedPolicy]


class FollowMode(StrEnum):
    LATEST = "LATEST"
    BEST = "BEST"
    HISTORICAL = "HISTORICAL"


class CheckpointFollower:
    """Lê a publicação em disco sem alterar a política do episódio em andamento."""

    def __init__(self, run: Path, *, seed: int, speed: float = 1.0, physics: EnemyPhysics = ORIGINAL_PHYSICS):
        self.run = run
        self.seed = seed
        self.speed = speed
        self.physics = physics
        self.mode = FollowMode.LATEST
        self.playback: Playback | None = None
        self.show_progress = False
        self._next_poll = 0.0
        self._state = None
        self._automatic: dict[FollowMode, _Selection] = {}
        self._historical: _Selection | None = None
        self._active: _Selection | None = None
        self._read_error = None
        self._load_error = None
        self._loader = None
        self._pending: _PolicyLoad | None = None

    @property
    def loading(self) -> bool:
        return self._pending is not None

    @property
    def _target(self) -> _Selection | None:
        return self._historical if self.mode == FollowMode.HISTORICAL else self._automatic.get(self.mode)

    def close(self) -> None:
        if self._loader is not None:
            self._loader.shutdown(wait=False, cancel_futures=True)

    def _refresh(self, *, force: bool = False) -> bool:
        now = perf_counter()
        if not force and now < self._next_poll:
            return False
        self._next_poll = now + 1.0
        try:
            state = read_status(self.run)
            automatic = {
                mode: _Selection(published_checkpoint(self.run, state, mode.lower()), state[mode.lower()])
                for mode in (FollowMode.LATEST, FollowMode.BEST) if state[mode.lower()] is not None
            }
        except FileNotFoundError:
            self._read_error = "Aguardando a primeira publicação do treino"
        except (OSError, ValueError, KeyError, TypeError):
            self._read_error = "Monitor temporariamente indisponível"
        else:
            previous = self._target
            self._state, self._automatic = state, automatic
            if self._target != previous:
                self._load_error = None
            self._read_error = None
            return True
        return False

    def _load(self, checkpoint: Path) -> "LoadedPolicy":
        from .checkpoint import load_policy

        return load_policy(checkpoint)

    def _queue_target(self) -> None:
        target = self._target
        if self.loading or target is None or (self._active is not None and target.path == self._active.path):
            return
        if self.mode != FollowMode.HISTORICAL and self._read_error is not None:
            return
        if not checkpoint_files_present(target.path):
            self._load_error = f"Aguardando arquivos de {target.path.name}"
            return
        if self._loader is None:
            self._loader = ThreadPoolExecutor(max_workers=1)
        self._pending = _PolicyLoad(target.path, self._loader.submit(self._load, target.path))

    def _finish_load(self) -> None:
        pending = self._pending
        if pending is None or not pending.future.done():
            return
        self._pending = None
        target = self._target
        if target is None or pending.path != target.path:
            return
        try:
            speed = self.playback.speed if self.playback is not None else self.speed
            self.playback = Playback(pending.future.result(), seed=self.seed, speed=speed, checkpoint=target.path,
                                     physics=self.physics)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, BadZipFile, ImportError) as exc:
            self._load_error = f"Checkpoint indisponível ({type(exc).__name__})"
            return
        self._active = target
        self._load_error = None

    def poll(self) -> None:
        refreshed = self._refresh()
        between_episodes = self.loading or self.playback is None or self.playback.episode.termination is not None
        self._finish_load()
        if between_episodes and (refreshed or self._load_error is None):
            self._queue_target()
            self._finish_load()

    def follow(self, mode: FollowMode) -> None:
        self.mode = mode
        self._historical = None
        self._load_error = None
        self.poll()

    def navigate(self, direction: int) -> None:
        self._refresh(force=True)
        anchor = self._historical or self._active or self._target
        history = checkpoint_history(self.run, self._state)
        self.mode = FollowMode.HISTORICAL
        self._historical = anchor
        self._load_error = None
        if not history:
            return
        paths = [path for path, _ in history]
        index = paths.index(anchor.path) if anchor is not None and anchor.path in paths else len(paths) - 1
        index = max(0, min(len(paths) - 1, index + direction))
        self._historical = _Selection(*history[index])
        self._finish_load()
        self._queue_target()
        self._finish_load()

    def restart(self) -> None:
        if self.playback is not None:
            self.playback.restart()
        self._refresh(force=True)
        self._finish_load()
        self._queue_target()
        self._finish_load()

    def status(self) -> str:
        if self._pending is not None:
            return f"Carregando {self._pending.path.name}"
        if self._read_error or self._load_error:
            return self._read_error or self._load_error
        text = _STATUS_TEXT.get(self._state["status"], "Treino") if self._state is not None else "Aguardando treino"
        target = self._target
        if target is None:
            return f"{text} | aguardando o primeiro checkpoint"
        if self._active is None or target.path != self._active.path:
            label = "novo melhor" if self.mode == FollowMode.BEST else "novo checkpoint"
            return f"{text} | {label} na próxima partida"
        return text

    def hud(self) -> list[str]:
        lines = [f"{self.mode} | {self.status()}"]
        if self._active is not None:
            entry = self._active.entry
            lines.append(f"{entry['timesteps']} transições | treino {entry['training_seconds']:.1f} s")
            if summary := entry.get("summary"):
                lines[-1] += f" | sobrevida {summary['time_s']['mean']:.1f} s"
                lines.append(f"Desenv. retorno médio {summary['return']['mean']:+.2f} | "
                             f"XP médio {summary['xp_collected']['mean']:.1f}")
            else:
                lines.append("Checkpoint salvo entre avaliações")
        lines.append("L último | B melhor | [ ] histórico | T métricas")
        if self.show_progress and self._state is not None and self._state["recent"] and self._state["latest"] is not None:
            lines.append("Passo   Retorno   Sobrevida   XP")
            for row in self._state["recent"]:
                stats = row["summary"]
                lines.append(f"{row['timesteps']:>5} {stats['return']['mean']:>+9.2f} "
                             f"{stats['time_s']['mean']:>9.1f}s {stats['xp_collected']['mean']:>5.1f}")
            summary = self._state["recent"][-1]["summary"]
            shares = summary["action_frequencies"]
            actions = [f"{label} {shares[action.name]:.0%}" for label, action in zip(_ACTION_LABELS, Action)]
            lines.extend(["Ações (última)  " + " | ".join(actions[:4]), " | ".join(actions[4:])])
        return lines
