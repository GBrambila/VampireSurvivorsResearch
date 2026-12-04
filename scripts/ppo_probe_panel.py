"""Coleta V4 causal e rótulos físicos de uma decisão em estados testemunhados."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import pickle
from random import Random
from time import perf_counter

import numpy as np
import torch

from vs_sim.research.checkpoint import load_policy
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.observation import PHYSICAL_REFERENCE_SPEED
from vs_sim.research.obstacle_observation import OBSTACLE_DIRECTIONS, OBSTACLE_FIELDS, OBSTACLE_RANGE_U
from vs_sim.research.performance import peak_rss_bytes
from vs_sim.rl import Action
from vs_sim.validation import DT

from .diagnose_ppo import Fields, RESERVED_SEEDS
from .diagnose_ppo_update_equivalence import model_state
from .ppo_behavior_replay import (
    ReplayProof, ReplayState, action_rng, choose_action, make_episode, rng_copy, state_signature, step_with_walls,
)
from .ppo_confirmation_common import require_partitions, start_worker
from .ppo_observation_panel import WallProbe, state_context
from .ppo_representation_spatial import nine_actions
from .ppo_update_trace import fingerprint
from .representation_geometry import GEOMETRY_FIELDS, geometric_scores
from .run_ppo_selective_experiment import SEEDS as CLIPPING_SEEDS


STEPS = (12847616, 15368704, 15452672, 10502656)
SPLITS = ("train", "validation", "test")
SEEDS = tuple(range(43101, 43133))
REPRESENTATIVE = 4
ENRICHED = 12
RISK_SPACING = 8
WINDOW_DECISIONS = 15
GAP_CANDIDATE_U = 0.20
WALL_CANDIDATE_U = 0.10
ENEMY_FIELDS = ("x", "y", "distance_u", "vx", "vy", "radius_u", "body_active", "body_circle",
                "width_u", "height_u", "hp", "attack_power_raw", *GEOMETRY_FIELDS)
GLOBAL_FIELDS = ("hp", "hp_max", "hp_fraction", "player_radius_u", "vx", "vy", "invulnerable",
                 "move_speed_raw", "armor_raw", "facing_x", *(field for field, _ in OBSTACLE_FIELDS))


@dataclass(frozen=True)
class Trajectory:
    checkpoint: int
    seed: int
    mode: str
    split: str


def trajectory_plan(models):
    excluded = set((*INDEPENDENT_SEEDS, *CLIPPING_SEEDS, *RESERVED_SEEDS))
    if len(set(SEEDS)) != len(SEEDS) or excluded.intersection(SEEDS):
        raise ValueError("Seeds repetidas ou compartilhadas com uma bateria anterior")
    require_partitions(models, SEEDS)
    by_source = ("train",) * 4 + ("validation",) * 2 + ("test",) * 2
    return [Trajectory(step, SEEDS[8 * group + position], ("deterministic", "stochastic")[position % 2],
                       by_source[position])
            for group, step in enumerate(STEPS) for position in range(8)]


def split_indices(rows):
    owners = {}
    decisions = set()
    groups = {split: [] for split in SPLITS}
    for index, row in enumerate(rows):
        seed, split, decision = row["seed"], row["split"], row["decision"]
        owner = (split, row["checkpoint"], row["mode"])
        if owners.setdefault(seed, owner) != owner or (seed, decision) in decisions:
            raise ValueError("Isolamento violado entre seeds, trajetórias ou estados repetidos")
        decisions.add((seed, decision))
        groups[split].append(index)
    if not all(groups.values()):
        raise ValueError("A bancada exige ajuste, validação e teste separados")
    return {name: np.asarray(indices) for name, indices in groups.items()}


def _channels(rows, fields):
    available = fields.valid(rows)
    present = rows[..., -1:] > 0
    return np.concatenate((np.where(present & available, rows[..., fields.columns], 0),
                           present & available, present), axis=-1)


class GeometryView:
    """Somente colunas publicadas do tensor V4, com suas máscaras."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.spec = encoder.specification()["groups"]
        state, enemy = self.spec["global"], self.spec["common"]
        self.enemies = Fields(enemy, ENEMY_FIELDS)
        self.player = Fields(state, GLOBAL_FIELDS)
        self.gap = Fields(enemy, ("clearance_u",))
        self.shield = Fields(state, ("invulnerable",))
        self.walls = Fields(state, tuple(field for field, _ in OBSTACLE_FIELDS))
        self.speed = Fields(state, ("move_speed_raw",))
        self.wall_cut = WALL_CANDIDATE_U / (WALL_CANDIDATE_U + OBSTACLE_RANGE_U)

    def inputs(self, vectors):
        groups = [_channels(self.encoder.view(vectors, group), fields).reshape(len(vectors), -1)
                  for group, fields in (("common", self.enemies), ("priority", self.enemies), ("global", self.player))]
        return np.concatenate(groups, axis=1)

    def candidate_ranks(self, vector, context):
        shielded = self.shield.valid(context)[0] and context[self.shield.columns[0]] > 0
        wall_values = context[list(self.walls.columns)]
        near_wall = (wall_values < self.wall_cut) & self.walls.valid(context)
        ranks = {}
        if near_wall.any():
            ranks["wall"] = -float(wall_values[near_wall].min())
        if shielded:
            return ranks
        cutoff = GAP_CANDIDATE_U / (GAP_CANDIDATE_U + self.gap.scales[0])
        column = self.gap.columns[0]
        for group in ("common", "priority"):
            pins = self.encoder.view(vector, group)
            if np.any((pins[:, -1] > 0) & self.gap.valid(pins)[:, 0] & (pins[:, column] < cutoff)):
                _, path_gap = geometric_scores(vector, self.encoder, self.spec)
                if path_gap is not None:
                    # Valor positivo quando a projeção encontra folgas dos dois sinais.
                    ranks["enemy"] = min(float(path_gap.max()), -float(path_gap.min()))
                break
        return ranks

    def references(self, vectors):
        risk, gaps, wall_scores = [], [], []
        for vector in vectors:
            score, gap = geometric_scores(vector, self.encoder, self.spec)
            risk.append(score)
            gaps.append(gap if gap is not None else np.full(len(Action), np.nan))
            state = self.encoder.view(vector, "global")[0]
            clearance = np.where(self.walls.valid(state), self.walls.raw(state), OBSTACLE_RANGE_U)
            distance = clearance.reshape(-1, len(OBSTACLE_DIRECTIONS)).min(axis=0)
            speed = self.speed.raw(state)[0] if self.speed.valid(state)[0] else 1.0
            score = np.zeros(len(Action), dtype=np.float64)
            score[list(OBSTACLE_DIRECTIONS)] = PHYSICAL_REFERENCE_SPEED * speed * 4 * DT - distance
            wall_scores.append(score)
        return np.asarray(risk), np.asarray(gaps), np.asarray(wall_scores)


@dataclass
class Witness:
    row: dict
    before: dict
    before_rng: torch.Tensor | None
    after_rng: torch.Tensor | None
    proof: ReplayProof


def select_targets(representative, windows):
    selected = {item.row["decision"]: (item, "representative", "reservoir") for item in representative.values()}
    ranked = {key: sorted((value for (kind, _), value in windows.items() if kind == key),
                          key=lambda pair: (-pair[0], pair[1].row["decision"])) for key in ("enemy", "wall")}
    risk = []

    def eligible(item):
        decision = item.row["decision"]
        return decision not in selected and all(abs(decision - previous) >= RISK_SPACING for previous in risk)

    def add(item, reason):
        decision = item.row["decision"]
        selected[decision] = item, "risk", reason
        risk.append(decision)

    for kind, quota in (("wall", 2), ("enemy", 8)):
        for _, item in ranked[kind]:
            if eligible(item):
                add(item, kind)
                quota -= 1
                if not quota:
                    break
    waves = Counter(selected[key][0].row["wave"] for key in risk)
    while len(risk) < ENRICHED:
        spare = [(waves[item.row["wave"]], kind != "enemy", -score, item.row["decision"], kind, item)
                 for kind, pairs in ranked.items() for score, item in pairs if eligible(item)]
        if not spare:
            break
        *_, kind, item = min(spare, key=lambda x: x[:-1])
        add(item, f"coverage/{kind}")
        waves[item.row["wave"]] += 1
    return selected


def record_trajectory(loaded, task, settings, poll):
    encoder = loaded.checkpoint.encoder
    policy = loaded.model.policy
    wave_starts = [wave.start for wave in loaded.config.waves]
    geometry = GeometryView(encoder)
    episode = make_episode(loaded.config, settings, encoder, task.seed)
    rng, sampling = action_rng(task.mode, task.seed), Random(task.seed + 584009)
    actions, representatives, windows = [], {}, {}
    transcript = sha256()
    probe = WallProbe(episode.sim)
    while episode.termination is None:
        poll()
        decision = episode.decisions
        observation = episode.observe()
        vector = encoder.encode(observation)
        ranks = geometry.candidate_ranks(vector, encoder.view(vector, "global")[0])
        priorities = {(kind, decision // WINDOW_DECISIONS): score for kind, score in ranks.items()}
        better = {key: score for key, score in priorities.items() if key not in windows or score > windows[key][0]}
        slot = decision if decision < REPRESENTATIVE else sampling.randrange(decision + 1)
        kept = slot < REPRESENTATIVE or bool(better)
        if kept:
            start = episode.sim.t
            before, before_rng = state_signature(episode, rng), rng.get_state() if rng is not None else None
            row = {**state_context(episode, observation, wave_starts), "observation": fingerprint(vector),
                   "seed": task.seed, "checkpoint": task.checkpoint, "mode": task.mode, "split": task.split}
        action = choose_action(policy, vector, rng)
        actions.append(action)
        if kept:
            info = step_with_walls(episode, action, probe)
            proof = ReplayProof(start)
            proof.record(episode, info, probe, rng)
            item = Witness({**row, "action": action}, before, before_rng,
                           rng.get_state() if rng is not None else None, proof)
            if slot < REPRESENTATIVE:
                representatives[slot] = item
            windows.update({key: (score, item) for key, score in better.items()})
        else:
            _, _, _, info = episode.step(action)
        transcript.update(pickle.dumps(info, protocol=5))
    selected = select_targets(representatives, windows)
    return (actions, selected, info["episode_metrics"], transcript.hexdigest(), state_signature(episode, None),
            dict(Counter(kind for kind, _ in windows)))


def replay_labels(loaded, task, settings, actions, targets, transcript, terminal, poll):
    encoder = loaded.checkpoint.encoder
    episode = make_episode(loaded.config, settings, encoder, task.seed)
    witness_hash = sha256()
    rows, vectors = [], []
    for decision, action in enumerate(actions):
        poll()
        if decision in targets:
            item, sample, reason = targets[decision]
            vector = encoder.encode(episode.observe())
            rng = rng_copy(item.before_rng)
            if item.row["observation"] != fingerprint(vector) or state_signature(episode, rng) != item.before:
                raise ValueError(f"Replay pré-ação divergente na seed {task.seed}, decisão {decision}")
            if choose_action(loaded.model.policy, vector, rng) != action or (
                rng is not None and not torch.equal(rng.get_state(), item.after_rng)
            ):
                raise ValueError("Ação ou RNG da política divergente na restauração")
            capture = ReplayState({"row": item.row}, episode, item.before_rng, item.before, item.proof, item.after_rng)
            outcomes = nine_actions(episode, poll, capture)
            if state_signature(episode, rng_copy(item.before_rng)) != item.before:
                raise ValueError("Uma das nove ações contaminou a trajetória-fonte")
            rows.append({**item.row, "sample": sample, "selected_for": reason, "outcomes": outcomes,
                         "restoration": {"before": item.before, "reproduced": item.proof.witnesses[0]}})
            vectors.append(vector)
        _, _, _, info = episode.step(action)
        witness_hash.update(pickle.dumps(info, protocol=5))
    if (len(rows) != len(targets) or not episode.termination or witness_hash.hexdigest() != transcript
            or state_signature(episode, None) != terminal):
        raise ValueError("O replay não reproduziu integralmente a trajetória-fonte")
    return rows, np.stack(vectors)


def init_collection(run, settings, stop):
    global _RUN, _SETTINGS, _STOP, _POLICIES
    start_worker()
    _RUN, _SETTINGS, _STOP, _POLICIES = Path(run), EpisodeSettings.from_dict(settings), stop, {}


def collect_trajectory(task):
    def poll():
        if _STOP.is_set():
            raise InterruptedError("Coleta interrompida pela bancada")

    poll()
    if task.checkpoint not in _POLICIES:
        loaded = load_policy(_RUN / "checkpoints" / f"step-{task.checkpoint}")
        loaded.model.policy.set_training_mode(False)
        loaded.model.policy.requires_grad_(False)
        _POLICIES[task.checkpoint] = loaded
    loaded = _POLICIES[task.checkpoint]
    started = perf_counter()
    frozen = model_state(loaded.model)
    actions, targets, metrics, transcript, terminal, candidates = record_trajectory(loaded, task, _SETTINGS, poll)
    recorded = perf_counter()
    rows, vectors = replay_labels(loaded, task, _SETTINGS, actions, targets, transcript, terminal, poll)
    if frozen != model_state(loaded.model):
        raise ValueError("A coleta modificou parâmetros ou Adam")
    return {"seed": task.seed, "rows": rows, "vectors": vectors, "metrics": metrics, "actions": actions,
            "terminal": terminal, "transcript_sha256": transcript, "windows_by_criterion": candidates,
            "generation_s": recorded - started, "replay_and_labels_s": perf_counter() - recorded,
            "worker_peak_rss_bytes": peak_rss_bytes()}
