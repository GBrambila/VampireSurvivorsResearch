"""Reprodução e ramificação de estados V4 para diagnóstico offline."""

from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import pickle
from unittest.mock import patch

import torch

from vs_sim.research.episode import Episode
from vs_sim.validation import DT

from .diagnose_survival import EPS, _state_hash
from .ppo_observation_panel import EPISODE_KEYS, WallProbe
from .ppo_update_trace import fingerprint


WINDOWS_S = (1, 3, 10)


def action_rng(mode, seed):
    return None if mode == "deterministic" else torch.Generator(device="cpu").manual_seed(seed)


def rng_copy(state):
    return None if state is None else torch.Generator(device="cpu").set_state(state)


@torch.inference_mode()
def choose_action(policy, vector, rng):
    if rng is None:
        result, _ = policy.predict(vector, deterministic=True)
        return int(result.item())
    # Mesma distribuição, shape e amostragem de checkpoint.stochastic_policy_action.
    distribution = policy.get_distribution(policy.obs_to_tensor(vector)[0]).distribution
    return int(torch.multinomial(distribution.probs, 1, generator=rng).item())


def make_episode(config, settings, encoder, seed):
    episode = Episode(config, settings, defensive_geometry=encoder.defensive_geometry,
                      obstacle_clearance=encoder.obstacle_clearance)
    episode.reset(seed)
    return episode


def step_with_walls(episode, action, probe):
    probe.reset()
    with patch.object(episode.sim, "_clip_player_at_walls", probe):
        _, _, _, info = episode.step(action)
    return info


@dataclass
class WallCounts:
    partial: int = 0
    full: int = 0
    decisions: int = 0

    def add(self, probe):
        self.partial += probe.partial
        self.full += probe.full
        self.decisions += bool(probe.partial or probe.full)

    def result(self, decisions):
        return {"partial_wall_steps": self.partial, "full_wall_steps": self.full,
                "blocked_decisions": self.decisions,
                "blocked_decision_fraction": self.decisions / decisions if decisions else 0.0}


def require_archive(actual, archived):
    fields = (*EPISODE_KEYS, "hp_lost", "xp_total", "level_times_s", "upgrades", "return", "reward_components")
    mismatches = [key for key in fields if actual[key] != archived[key]]
    if actual["defense"]["actions"] != archived["actions"]:
        mismatches.append("actions")
    if mismatches:
        raise ValueError(f"Replay divergiu da avaliação da seed {archived['seed']} em {mismatches}")


def state_signature(episode, rng):
    return {"episode_sha256": _state_hash(episode),
            "defense_sha256": sha256(pickle.dumps(episode._defense, protocol=5)).hexdigest(),
            "physics_rng_sha256": sha256(pickle.dumps(episode.sim.rng.getstate(), protocol=5)).hexdigest(),
            "action_rng": fingerprint(rng.get_state()) if rng is not None else None}


def clone_episode(episode):
    encounter = episode.sim.cfg.encounter
    # O deepcopy pode reordenar este frozenset de strings, alterando o hash do replay.
    memo = {id(encounter.relocation_kinds): encounter.relocation_kinds} if encounter is not None else None
    clone = deepcopy(episode, memo)
    if clone.sim is episode.sim or clone._adapter.simulation is not clone.sim or clone._observer._sim is not clone.sim:
        raise ValueError("A cópia não contém uma simulação independente ligada ao adaptador e ao observador")
    return clone


@dataclass
class ReplayProof:
    start: float
    transcript: object = field(default_factory=sha256)
    witnesses: list = field(default_factory=list)
    decisions: int = 0
    mark: int = 0

    def record(self, episode, info, probe, rng):
        elapsed = episode.sim.t - self.start
        self.transcript.update(pickle.dumps((info, probe.full, probe.partial), protocol=5))
        self.decisions += 1
        if (self.decisions == 1 or episode.termination is not None
                or elapsed >= WINDOWS_S[self.mark] - EPS):
            self.witnesses.append({"decision": episode.decisions, "elapsed_s": elapsed,
                                   **state_signature(episode, rng)})
            while self.mark < len(WINDOWS_S) and elapsed >= WINDOWS_S[self.mark] - EPS:
                self.mark += 1
        return self.mark == len(WINDOWS_S) or episode.termination is not None

    def result(self):
        return {"decisions": self.decisions, "transcript_sha256": self.transcript.hexdigest(),
                "witnesses": self.witnesses}


@dataclass
class ReplayState:
    selection: dict
    episode: Episode
    before_rng: torch.Tensor | None
    before: dict
    proof: ReplayProof
    after_first_rng: torch.Tensor | None = None


def play_episode(policy, config, settings, encoder, seed, mode, poll, *, archive=None, tape=None,
                 panel_rows=(), selected=(), on_decision=None):
    """Reaproveita a execução de origem para medir bloqueios e capturar estados."""
    episode = make_episode(config, settings, encoder, seed)
    wall, probe = WallCounts(), WallProbe(episode.sim)
    rng = action_rng(mode, seed)
    remaining = {row["decision"]: row for row in panel_rows}
    wanted = {case["row"]["decision"]: case for case in selected}
    captured, active = [], []
    while episode.termination is None:
        poll()
        decision = episode.decisions
        vector = encoder.encode(episode.observe())
        if (row := remaining.pop(decision, None)) is not None:
            if fingerprint(vector)["sha256"] != row["observation_sha256"] or episode.sim.t != row["time_s"]:
                raise ValueError(f"O estado V4 do replay divergiu na decisão {decision}")
        if (case := wanted.pop(decision, None)) is not None:
            before = state_signature(episode, rng)
            snapshot = clone_episode(episode)
            if state_signature(snapshot, rng) != before:
                raise ValueError(f"Falha de cópia do estado físico pré-ação na decisão {decision}")
            capture = ReplayState(case, snapshot, rng.get_state() if rng is not None else None,
                                  before, ReplayProof(episode.sim.t))
            captured.append(capture)
            active.append(capture)
        action = choose_action(policy, vector, rng)
        if tape is not None and (decision >= len(tape) or action != tape[decision]):
            raise ValueError(f"A ação do replay divergiu da sequência validada na decisão {decision}")
        start_s = episode.sim.t
        info = step_with_walls(episode, action, probe)
        if on_decision is not None:
            on_decision(start_s, info)
        wall.add(probe)
        for capture in active[:]:
            if not capture.proof.decisions and rng is not None:
                capture.after_first_rng = rng.get_state()
            if capture.proof.record(episode, info, probe, rng):
                active.remove(capture)
    if remaining or wanted or active or (tape is not None and len(tape) != episode.decisions):
        raise ValueError("Replay terminou sem cobrir as ações e os estados selecionados")
    metrics = info["episode_metrics"]
    if archive is not None:
        require_archive(metrics, archive)
    return {**(archive if archive is not None else metrics), **wall.result(episode.decisions)}, captured


def verify_restore(capture, policy, encoder, poll):
    branch = clone_episode(capture.episode)
    rng = rng_copy(capture.before_rng)
    probe = WallProbe(branch.sim)
    proof = ReplayProof(branch.sim.t)
    if state_signature(branch, rng) != capture.before:
        raise ValueError("Estado ou RNG inicial divergente na restauração")
    for _ in range(capture.proof.decisions):
        poll()
        vector = encoder.encode(branch.observe())
        action = choose_action(policy, vector, rng)
        info = step_with_walls(branch, action, probe)
        finished = proof.record(branch, info, probe, rng)
        if proof.decisions == 1 and rng is not None and not torch.equal(rng.get_state(), capture.after_first_rng):
            raise ValueError("RNG estocástico divergente após a primeira ação")
        if finished:
            break
    if not finished or proof.result() != capture.proof.result():
        raise ValueError(f"Restauração divergente para o estado {capture.selection['index']}")
    if state_signature(capture.episode, rng_copy(capture.before_rng)) != capture.before:
        raise ValueError("A verificação de restauração alterou a origem")
    return proof.result()


def rollout_window(capture, first_action, policy, encoder, poll):
    """Lê os marcos no relógio físico, sem encurtar decisões nem alterar o estado-fonte."""
    episode = clone_episode(capture.episode)
    sim, weights = episode.sim, episode.settings.reward
    start, decision_start = sim.t, episode.decisions
    xp_start, kills_start, damage_start = sim.progression.collected_xp, sim.kills, episode.hp_lost
    reward_start = episode.reward_components.copy()
    wall, probe = WallCounts(), WallProbe(sim)
    # A ação forçada substitui uma amostra. Os dois ramos herdam o mesmo RNG após essa amostra.
    rng = rng_copy(capture.after_first_rng)
    rows = {}

    def measure(mark, partial=None):
        elapsed = sim.t - start
        counts = WallCounts(wall.partial, wall.full, wall.decisions)
        components = {key: value - reward_start[key] for key, value in episode.reward_components.items()}
        damage = episode.hp_lost - damage_start
        decisions = episode.decisions - decision_start
        if partial is not None:
            action_time, xp_before, effective_xp, first_event = partial
            progression = sim.progression
            components["survival"] += weights.survival_per_second * (sim.t - action_time)
            components["xp"] += weights.collected_reward(progression.collected_xp - xp_before,
                                                          effective_xp, progression.total_xp)
            damage += sum(e.hp_before - e.hp_after for e in sim.combat_events[first_event:]
                          if e.kind == "contact_damage")
            counts.add(probe)
        status = "observed" if elapsed >= mark - EPS else f"{episode.termination}_before_window"
        alive = (None if status in ("horizon_before_window", "scenario_end_before_window")
                 else sim.player.hp > 0)
        return {"elapsed_s": elapsed, "status": status, "termination": episode.termination,
                "survived_to_deadline": alive, "hp": sim.player.hp, "hp_lost": damage,
                "xp_collected": sim.progression.collected_xp - xp_start, "kills": sim.kills - kills_start,
                "level": sim.player.level, "reward_components": components, "return": sum(components.values()),
                "complete_decisions": decisions, "partial_action": partial is not None,
                **counts.result(decisions + (partial is not None))}

    for mark in WINDOWS_S:
        deadline = start + mark
        while episode.termination is None and sim.t < deadline - EPS:
            poll()
            action = (first_action if episode.decisions == decision_start
                      else choose_action(policy, encoder.encode(episode.observe()), rng))
            if sim.t + episode.settings.action_ticks * DT < deadline - EPS:
                step_with_walls(episode, action, probe)
                wall.add(probe)
                continue
            tick = sim.step
            prefix = (sim.t, sim.progression.collected_xp, sim.progression.total_xp, len(sim.combat_events))

            def observe_tick(*args, **kwargs):
                result = tick(*args, **kwargs)
                if abs(sim.t - deadline) <= EPS:
                    rows[str(mark)] = measure(mark, prefix)
                return result

            with patch.object(sim, "step", observe_tick):
                step_with_walls(episode, action, probe)
            wall.add(probe)
        if sim.t <= deadline + EPS:
            # Inclui upgrades e recompensa inteira se a decisão termina no marco.
            rows[str(mark)] = measure(mark)
        elif str(mark) not in rows:
            raise ValueError(f"O marco físico de {mark} s não foi observado")
    return rows
