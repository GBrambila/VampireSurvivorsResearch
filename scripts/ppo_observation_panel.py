"""Seleção histórica e captura de um painel pré-ação V4 em partidas reproduzidas."""

from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, replace
from itertools import cycle
import json
from math import hypot
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from vs_sim.research.checkpoint import _file_digest
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import Episode, RewardWeights
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.obstacle_observation import OBSTACLE_LAYERS

from .ppo_update_trace import fingerprint


REFERENCE, REGRESSION, FINAL = 15368704, 15452672, 15464960
TARGETS = (REFERENCE, REGRESSION, FINAL)
SITUATIONS = ("wall_block", "xp_collected", "surrounded", "combat", "near_obstacle", "near_xp")
EPISODE_KEYS = ("time_s", "termination", "ticks", "decisions", "xp_collected", "kills", "hp_remaining", "level")


def load_history(directory, run):
    history = {}
    protocol = None
    for file in sorted(directory.glob("step-*.json")):
        step = int(file.stem.removeprefix("step-"))
        data = json.loads(file.read_bytes())
        model = run / "checkpoints" / file.stem
        manifest = json.loads((model / "manifest.json").read_bytes())
        current = (data["settings"], data["scenario_sha256"], manifest["encoder"], manifest["actions"])
        if (data["split"] != "independent" or data["inference"] != "both"
                or data["stochastic_seed_source"] != "episode_seed" or tuple(data["seeds"]) != INDEPENDENT_SEEDS
                or data["scenario_sha256"] != manifest["scenario_sha256"]
                or Path(data["checkpoint"]).name != model.name
                or manifest["timesteps"] != step or data["checkpoint_model_sha256"] != manifest["model_sha256"]
                or data["checkpoint_manifest_sha256"] != _file_digest(model / "manifest.json")
                or (protocol is not None and current != protocol)):
            raise ValueError(f"Avaliação independente incompatível com o protocolo ou checkpoint em {file}")
        protocol = current
        policies = {}
        for mode, key in INFERENCE_KEYS.items():
            rows = data["policies"][key]["episodes"]
            if tuple(row["seed"] for row in rows) != INDEPENDENT_SEEDS:
                raise ValueError(f"Seeds ausentes ou fora de ordem em {file}")
            policies[mode] = {row["seed"]: row for row in rows}
        history[step] = {"policies": policies, "path": str(file), "sha256": _file_digest(file)}
    if not set(TARGETS) <= history.keys():
        raise ValueError("Faltam avaliações independentes dos checkpoints prioritários")
    return history, protocol[0]


def historical_pair(history, before, after):
    result = {}
    for mode in INFERENCE_KEYS:
        left, right = (history[step]["policies"][mode] for step in (before, after))
        result[mode] = {}
        for key in ("time_s", "xp_collected"):
            changes = {seed: right[seed][key] - left[seed][key] for seed in left}
            result[mode][key] = {"before_mean": mean(e[key] for e in left.values()),
                                 "after_mean": mean(e[key] for e in right.values()),
                                 "mean_delta": mean(changes.values()), "mean_abs_paired_delta": mean(map(abs, changes.values())),
                                 "seeds_with_drop": sum(value < 0 for value in changes.values()), "paired_delta": changes}
    return result


def select_control(history):
    ordered = sorted(history)
    links = {}
    for before, after in zip(ordered, ordered[1:]):
        pair = historical_pair(history, before, after)
        links[before, after] = mean(abs(row["time_s"]["mean_delta"]) for row in pair.values())
    windows = ((a, b, c) for a, b, c in zip(ordered, ordered[1:], ordered[2:]) if not set((a, b, c)) & set(TARGETS))
    score, window = min((mean((links[a, b], links[b, c])), (a, b, c)) for a, b, c in windows)
    return window, score


def choose_replays(history, wave_starts):
    pairs = []
    for mode in INFERENCE_KEYS:
        good, bad = (history[step]["policies"][mode] for step in (REFERENCE, REGRESSION))
        losers = [seed for seed in good if good[seed]["time_s"] > bad[seed]["time_s"]]

        def key(seed):
            loss = good[seed]["time_s"] - bad[seed]["time_s"]
            wave = bisect_right(wave_starts, good[seed]["time_s"])
            return (wave if mode == "deterministic" else 0, loss, -seed)

        seed = max(losers, key=key)
        pairs.extend((step, mode, rows[seed]) for step, rows in ((REFERENCE, good), (REGRESSION, bad)))
    return pairs


class WallProbe:
    """Conta cortes reais de parede por chamada física durante uma única decisão."""

    def __init__(self, sim):
        self.sim = sim
        self.clip = sim._clip_player_at_walls
        self.reset()

    def reset(self):
        self.partial = self.full = 0

    def __call__(self, x, y, movement):
        resolved = self.clip(x, y, movement)
        if movement != (0.0, 0.0) and self.sim.wall_blocked_sides:
            if abs(self.sim.player.x - x) <= 1e-10 and abs(self.sim.player.y - y) <= 1e-10:
                self.full += 1
            else:
                self.partial += 1
        return resolved


def state_context(episode, observation, wave_starts):
    sim, player = episode.sim, episode.sim.player
    spatial = observation["perception"]
    regions = spatial["regions"]
    nearest = min((r["nearest_u"] for r in regions if r["nearest_u"] is not None), default=None)
    sectors = sum(r["index"] < 8 and r["enemy_count"] > 0 for r in regions)
    gems = spatial["resources"]["gems"]["pins"]
    closest_xp = min((hypot(*gem["xy_u"]) for gem in gems), default=None)
    free = {layer: min(observation["obstacle_clearance"][layer]) for layer in OBSTACLE_LAYERS}
    return {"wave": bisect_right(wave_starts, sim.t), "time_s": sim.t, "decision": episode.decisions,
            "hp_fraction": player.hp / player.max_hp, "player_xy_u": list(observation["perception"]["origin_world_u"]),
            "level": player.level, "nearest_enemy_u": nearest, "occupied_inner_sectors": sectors,
            "nearest_xp_u": closest_xp, "min_free_u": free, "whip_active": bool(sim.slash.attacks)}


def situation_labels(state, transition):
    return [tag for tag, matches in (
        ("wall_block", state["partial_wall_steps"] + state["full_wall_steps"] > 0),
        ("xp_collected", transition["xp_collected"] > 0),
        ("surrounded", state["occupied_inner_sectors"] >= 4),
        ("combat", state["whip_active"] or transition["hp_lost"] > 0 or transition["kills"] > 0),
        ("near_obstacle", min(state["min_free_u"].values()) <= 0.45),
        ("near_xp", state["nearest_xp_u"] is not None and state["nearest_xp_u"] <= 0.85),
    ) if matches]


def sample_enriched(buckets, count, seed):
    rng = Random(seed)
    queues = []
    for tag in SITUATIONS:
        candidates = list(buckets[tag].values())
        rng.shuffle(candidates)
        queues.append((tag, candidates))
    selected = {}
    for tag, candidates in cycle(queues):
        if len(selected) >= count or not any(rows for _, rows in queues):
            break
        while candidates:
            row, vector = candidates.pop()
            if row["decision"] not in selected:
                selected[row["decision"]] = ({**row, "sample": "enriched", "selected_for": tag}, vector)
                break
    return list(selected.values())


def capture_trajectory(loaded, step, mode, expected, eval_settings, wave_starts, poll, *, quota=64):
    encoder, seed = loaded.checkpoint.encoder, expected["seed"]
    base = loaded.experiment.environment
    settings = replace(base, horizon_s=eval_settings["horizon_s"], reward=RewardWeights(**eval_settings["reward"]),
                       defense_metrics=eval_settings["defense_metrics"], defense_hp_marks_s=eval_settings["defense_hp_marks_s"])
    if json.loads(json.dumps(asdict(settings))) != eval_settings:
        raise ValueError("Configuração do replay diverge da avaliação arquivada")
    episode = Episode(loaded.config, settings, defensive_geometry=encoder.defensive_geometry,
                      obstacle_clearance=encoder.obstacle_clearance)
    episode.reset(seed)
    probe = WallProbe(episode.sim)
    episode.sim._clip_player_at_walls = probe
    select = loaded.action if mode == "deterministic" else loaded.stochastic_action(seed)
    regular = set(np.linspace(0, expected["decisions"] - 1, min(quota, expected["decisions"]), dtype=int))
    actions, representative, exposure = [], [], Counter()
    buckets = {tag: {} for tag in SITUATIONS}
    name = f"{step}/{mode}/{seed}"
    while episode.termination is None:
        poll()
        obs = episode.observe()
        vector = encoder.encode(obs)
        row = state_context(episode, obs, wave_starts)
        action = select(vector)
        actions.append(action)
        probe.reset()
        _, _, _, info = episode.step(action)
        row.update(trajectory=name, checkpoint=step, mode=mode, seed=seed, action=action,
                   hp_lost=info["hp_lost"], xp=info["xp_collected"], kills=info["kills"],
                   partial_wall_steps=probe.partial, full_wall_steps=probe.full)
        labels = situation_labels(row, info)
        row["situations"] = labels
        exposure.update(labels)
        second = int(row["time_s"])
        if row["decision"] in regular:
            representative.append(({**row, "sample": "representative"}, vector))
        else:
            for tag in labels:
                buckets[tag].setdefault(second, (row, vector))
    actual = info["episode_metrics"]
    if any(actual[key] != expected[key] for key in EPISODE_KEYS) or actual["defense"]["actions"] != expected["actions"]:
        raise ValueError(f"Replay divergiu da avaliação arquivada em {name}")
    sampled = representative + sample_enriched(buckets, quota, seed)
    rows, vectors = zip(*sorted(sampled, key=lambda item: item[0]["decision"]), strict=True)
    rows = [{**row, "observation_sha256": fingerprint(vector)["sha256"]} for row, vector in zip(rows, vectors, strict=True)]
    return rows, np.stack(vectors), {"id": name, "actions": actions, "full_episode": {k: actual[k] for k in EPISODE_KEYS},
                                      "observed_decisions_by_situation": dict(exposure), "matched_archive": True}
