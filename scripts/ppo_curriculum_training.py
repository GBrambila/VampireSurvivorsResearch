"""Reset de episódios autênticos e métricas do piloto de currículo PPO V4."""

from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from itertools import accumulate
import json
from random import Random
from time import perf_counter

import numpy as np

from vs_sim.research.defense import TIME_EPS
from vs_sim.research.training_env import TrainingSeeds

from .ppo_clipping_updates import ClippingObserver
from .ppo_curriculum_bank import DOMAINS, MIXTURE, QUOTAS, digest_pickle, load_episode, observation_sha256, open_bank
from .ppo_progressive_training import ContinuationEnv, ProgressiveLog, json_value


KINDS = ("natural", "restored")
CUTOFFS = tuple(accumulate(MIXTURE.values()))


class ResetSelection:
    def __init__(self, stream, rank):
        def independent_rng(purpose):
            secret = sha256(f"vs-sim/authentic-curriculum/v1/{stream}/{rank}/{purpose}".encode()).digest()
            return Random(int.from_bytes(secret, "big"))

        self.mixture_rng = independent_rng("mix")
        self.state_rng = independent_rng("state")
        self.remaining = {}

    def band(self):
        return tuple(MIXTURE)[bisect_right(CUTOFFS, self.mixture_rng.randrange(CUTOFFS[-1]))]

    def choose(self, band, choices):
        remaining = self.remaining.get(band)
        if not remaining:
            remaining = self.remaining[band] = list(choices)
            self.state_rng.shuffle(remaining)
        return remaining.pop()


def start_suffix(env, episode, row):
    sim = episode.sim
    if (episode.settings != env.episode.settings or episode._base_config != env.episode._base_config
            or sim.cfg != episode.physics.apply(episode._base_config)
            or (sim.seed, sim.t) != (row["seed"], row["t_s"]) or sim.done or sim.pending_upgrades
            or episode.termination is not None or sim.player.hp <= 0
            or digest_pickle((sim.rng.getstate(), sim.progression.rng.getstate())) != row["physics_and_upgrade_rng_sha256"]):
        raise ValueError(f"Episódio incompatível com o ambiente de destino em {row['id']}")
    episode._clear_metrics()
    if (defense := episode._defense) is not None:
        defense.mark = bisect_left(defense.marks, sim.t - TIME_EPS)
        defense.sample_hp(sim)
    observation = env.encoder.encode(episode.observe())
    if observation_sha256(observation) != row["obs_sha256"]:
        raise ValueError(f"Observação V4 do sufixo divergiu em {row['id']}")
    env.episode = episode
    return observation


def suffix_metrics(metrics, episode, start, baseline):
    progression = episode.sim.progression
    absolute_end = metrics["time_s"]
    elapsed = absolute_end - start["absolute_start_s"]
    xp = metrics["xp_collected"] - start["historical_xp"]
    kills = metrics["kills"] - start["historical_kills"]
    effective_xp, levels, upgrades = baseline
    metrics.update(time_s=elapsed, absolute_time_s=absolute_end, xp_collected=xp, kills=kills,
                   xp_total=metrics["xp_total"] - effective_xp, xp_accumulated=metrics["xp_collected"],
                   kills_accumulated=metrics["kills"], level_times_s={
                       str(level): gain["time"] for gain in progression.levels_reached[levels:]
                       for level in range(gain["first"], gain["last"] + 1)},
                   upgrades=metrics["upgrades"][upgrades:], curriculum=dict(start),
                   xp_per_minute=60 * xp / elapsed if elapsed else None,
                   kills_per_minute=60 * kills / elapsed if elapsed else None)
    if (defense := metrics.get("defense")) is not None:
        start_s = start["absolute_start_s"]
        for mark, value in defense["hp_marks"].items():
            if float(mark) < start_s - TIME_EPS:
                value.update(status="unavailable_before_reset", hp=None, max_hp=None, time_s=None, unconditional_hp=None)
        for wave in defense["waves"]:
            wave["exposure_s"] = max(0.0, min(absolute_end, wave["end_s"]) - max(start_s, wave["start_s"]))
            if wave["end_s"] <= start_s:
                wave["exposure_s"] = None
                for key in ("hp_lost", "contacts", "physical_contacts"):
                    if key in wave:
                        wave[key] = None
        defense["xp_per_hp_lost"] = xp / episode.hp_lost if episode.hp_lost else None
    return metrics


class CurriculumSeeds(TrainingSeeds):
    """A fila natural avança apenas num reset natural. O banco tem seu próprio estado."""

    def __init__(self, natural, directory, digest, stream):
        super().__init__(natural.env, natural.plan, natural.partition, natural.cursor, domain=natural.domain,
                         origin=natural.origin, rank=natural.rank, track_episodes=natural.track_episodes)
        if self.domain is None or not self.track_episodes:
            raise ValueError("O currículo V4 exige DR e identificação de episódios na coleta")
        self.directory, self.digest, self.stream = directory, digest, stream
        self.selection = ResetSelection(stream, self.rank)
        self.history, self.pending = [], []
        self.current = None
        self.baseline = None
        self.restored_counts = {domain: {"started": 0, "completed": 0, "transitions": 0} for domain in DOMAINS}

    def reset(self, *, seed=None, options=None):
        started = perf_counter()
        band = self.selection.band()
        source = None
        if band == "natural":
            observation, info = super().reset(seed=seed, options=options)
            episode = self.env.episode
            domain = "nominal" if self.domain_episode["original"] else "randomized"
        else:
            _, train, bands = open_bank(self.directory, self.digest)
            source = train[self.selection.choose(band, bands[band])]
            domain = source["domain"]
            episode = load_episode(self.directory, source)
            observation = start_suffix(self.env, episode, source)
            self.restored_counts[domain]["started"] += 1
            info = {"seed": episode.sim.seed}
        sim = episode.sim
        progression = sim.progression
        self.baseline = (progression.total_xp, len(progression.levels_reached), len(progression.selections))
        self.current = {"worker": self.rank, "reset": len(self.history) + 1, "band": band, "domain": domain,
                        "seed": sim.seed, "absolute_start_s": sim.t, "hp_initial": sim.player.hp,
                        "historical_xp": progression.collected_xp, "historical_kills": sim.kills,
                        "enemy_physics": [episode.physics.speed_multiplier, episode.physics.radius_multiplier],
                        "state": None if source is None else source["id"],
                        "source_arm": None if source is None else source["arm"],
                        "source_trajectory": None if source is None else source["episode_identity"]}
        self.history.append(self.current)
        self.pending.append({**self.current, "seconds": perf_counter() - started})
        return observation, {**info, "curriculum": self.current}

    def step(self, action):
        start = self.current
        restored = start["state"] is not None
        if not restored:
            observation, reward, terminated, truncated, info = super().step(action)
        else:
            observation, reward, terminated, truncated, info = self.env.step(action)
            domain = start["domain"]
            nominal = domain == "nominal"
            # O cursor e o último sorteio natural de DR continuam no protocolo histórico.
            # As transições de DR abrangem toda a mistura, discriminada abaixo por origem.
            self.domain_counts["original" if nominal else "varied"]["transitions"] += 1
            counts = self.restored_counts[domain]
            counts["transitions"] += 1
            info["training_episode"] = (-start["reset"], nominal)
            if terminated or truncated:
                counts["completed"] += 1
                suffix_metrics(info["episode_metrics"], self.env.episode, start, self.baseline)
        info["curriculum_restored"] = restored
        info["curriculum_reset"] = start["reset"]
        if "episode_metrics" in info and not restored:
            info["episode_metrics"]["curriculum"] = start
        return observation, reward, terminated, truncated, info

    @property
    def curriculum_progress(self):
        restored = [row for row in self.history if row["state"] is not None]
        return {"bank_sha256": self.digest, "worker": self.rank, "assigned": len(self.history),
                "natural_resets": len(self.history) - len(restored),
                "restored": self.restored_counts, "state_counts": dict(Counter(row["state"] for row in restored)),
                "seed_counts": {str(k): v for k, v in Counter(row["seed"] for row in restored).items()},
                "history_sha256": sha256(json.dumps(self.history, sort_keys=True).encode()).hexdigest(),
                "current": self.current}


class CurriculumWorker(ContinuationEnv):
    def curriculum_resets(self):
        seeded = self.env.env
        pending, seeded.pending = seeded.pending, []
        return pending

    def restore_continuation(self, payload):
        current = self.env.env
        observation = super().restore_continuation(payload)
        restored = self.env.env
        if not isinstance(restored, CurriculumSeeds) or (restored.directory, restored.digest, restored.stream) != (
                current.directory, current.digest, current.stream):
            raise ValueError("Banco ou stream incompatível com a continuidade do currículo")
        _, train, bands = open_bank(current.directory, current.digest)
        if (any(key not in train for key in restored.curriculum_progress["state_counts"])
                or any(len(set(queued)) != len(queued) or not set(queued).issubset(bands[band])
                       for band, queued in restored.selection.remaining.items())):
            raise ValueError("Seleções do banco incompatíveis com a continuidade")
        return observation


def curriculum_worker(env, *, directory=None, digest=None, stream=None):
    if directory is None:
        return ContinuationEnv(env)
    env.env = CurriculumSeeds(env.env, directory, digest, stream)
    return CurriculumWorker(env)


def rollout_curriculum(rows, raw_advantages, waves, context, resets, completed, collection_s, instrumentation_s):
    """Agrega o rollout na sua ordem original (tempo, worker), sem reamostrar."""
    if rows.shape[:2] != raw_advantages.shape or rows.shape[:2] != context.shape[:2]:
        raise ValueError("Telemetria do currículo desalinhada com o rollout")
    restored, ids, end, elapsed, xp, kills, damage = (rows[:, :, i] for i in range(rows.shape[2]))
    start, varied, wave_ids = end - elapsed, context[:, :, -1], context[:, :, 0]
    strata = {}
    for kind, was_restored in zip(KINDS, (0, 1), strict=True):
        for code, domain in enumerate(DOMAINS):
            match = (restored == was_restored) & (varied == code)
            for i, wave in enumerate(waves):
                chosen = match & (wave_ids == i)
                n = int(chosen.sum())
                seconds = float(np.maximum(0, np.minimum(end[match], wave.end) -
                                           np.maximum(start[match], wave.start)).sum())
                if not n and not seconds:
                    continue
                advantage = raw_advantages[chosen]
                histories = {f"{rank}/{int(key)}" for rank in range(ids.shape[1]) for key in ids[chosen[:, rank], rank]}
                strata[f"{kind}/{domain}/{i + 1}"] = {
                    "decisions": n, "exposure_s": seconds, "episodes": len(histories),
                    "advantage": {"mean": float(advantage.mean()), "std": float(advantage.std()),
                                  "p05_p50_p95": np.quantile(advantage, (.05, .5, .95)).tolist(),
                                  "positive_fraction": float((advantage > 0).mean())} if n else None,
                    "xp": float(xp[chosen].sum()), "kills": int(kills[chosen].sum()), "hp_lost": float(damage[chosen].sum())}
    if sum(row["decisions"] for row in strata.values()) != rows.shape[0] * rows.shape[1]:
        raise ValueError("A exposição por onda deixou decisões sem contabilização")
    return {"decisions": int(restored.size), "restored_decisions": int(restored.sum()),
            "restored_fraction": float(restored.mean()), "mixture_percent": MIXTURE,
            "reset_counts": {kind: sum((event["state"] is not None) == bool(index) for event in resets)
                             for index, kind in enumerate(KINDS)},
            "reset_counts_by_band": dict(Counter(r["band"] for r in resets)), "resets": resets,
            "completions": completed, "strata": strata, "collection_seconds": collection_s,
            "collection_decisions_per_second": int(restored.size) / collection_s,
            "instrumentation_seconds": instrumentation_s}


class CurriculumObserver(ClippingObserver):
    @contextmanager
    def _batch_scope(self):
        buffer = self.model.rollout_buffer
        if buffer.generator_ready:
            raise ValueError("O diagnóstico do currículo exige o rollout completo antes do embaralhamento")
        rows, waves, resets, completions, seconds, record_s = self.curriculum_context
        started = perf_counter()
        self.curriculum = rollout_curriculum(rows, buffer.advantages, waves, self.rollout_context,
                                             resets, completions, seconds, record_s)
        self.curriculum["instrumentation_seconds"] += perf_counter() - started
        with super()._batch_scope():
            yield

    def _rollout_details(self, before):
        return {**super()._rollout_details(before), "curriculum": self.curriculum}


class CurriculumLog(ProgressiveLog):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.collection_started = perf_counter()
        self.instrumentation_seconds = 0.0
        self.curriculum_rows = []
        self.episode_offset = len(self.episodes)

    def _on_step(self):
        started = perf_counter()
        self.curriculum_rows.append([(row["curriculum_restored"], row["curriculum_reset"], row["time_s"],
                                      row["active_s"], row["xp_collected"], row["kills"], row["hp_lost"])
                                     for row in self.locals["infos"]])
        self.instrumentation_seconds += perf_counter() - started
        return super()._on_step()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        started = perf_counter()
        completed = self.episodes[self.episode_offset:]
        completions = []
        for row in completed:
            start = row["curriculum"]["absolute_start_s"]
            end = row.get("absolute_time_s", row["time_s"])
            completions.append({"reset": row["curriculum"], "time_s": row["time_s"], "absolute_time_s": end,
                                "reach": {str(t): (end >= t - TIME_EPS if t >= start - TIME_EPS else None)
                                          for t in (180, 240, 300, 315, 360, 420, 487)},
                                **{key: row[key] for key in ("termination", "hp_lost", "hp_remaining", "xp_collected",
                                                            "kills", "return", "reward_components")},
                                "xp_per_minute": 60 * row["xp_collected"] / row["time_s"] if row["time_s"] else None,
                                "kills_per_minute": 60 * row["kills"] / row["time_s"] if row["time_s"] else None})
        resets = [row for worker in self.vec.env_method("curriculum_resets") for row in worker]
        self.model.observer.curriculum_context = (np.asarray(self.curriculum_rows, dtype=np.float64),
                                                  self.windows.waves, resets, completions,
                                                  started - self.collection_started,
                                                  self.instrumentation_seconds + perf_counter() - started)

    def execution(self, model):
        return {**super().execution(model),
                "curriculum": json_value({"workers": self.vec.get_attr("curriculum_progress")})}
