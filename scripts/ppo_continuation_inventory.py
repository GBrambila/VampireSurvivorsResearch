"""Inventário somente para leitura das fronteiras PPO arquivadas."""

from base64 import b64decode
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import pickle
from random import Random
from zipfile import ZipFile
import json
import zlib

import numpy as np
import torch

from vs_sim.research.checkpoint import CONTINUATION_FILE
from vs_sim.research.training_env import WorkerSeeds

from .diagnose_ppo_late_weighting import digest_pickle, rng_signature, worker_signature
from .ppo_learning_experience import stats
from .ppo_progressive_training import ContinuationEnv, restore_rng, rng_state


BANDS = ((0, 120), (120, 180), (180, 240), (240, 300), (300, 360), (360, 487))


def band_of(time_s):
    for start, end in BANDS:
        if start <= time_s < end:
            return f"{start}-{end}"
    raise ValueError(f"Relógio de um episódio ativo fora do horizonte: {time_s}")


def boundary_arrays(checkpoint, count):
    # Somente os dois arrays de fronteira. Pesos e Adam ficam no ZIP.
    with ZipFile(checkpoint.model_path) as archive:
        data = json.loads(archive.read("data"))
    obs, starts = (pickle.loads(b64decode(data[key][":serialized:"], validate=True))
                   for key in ("_last_obs", "_last_episode_starts"))
    if (data["num_timesteps"] != checkpoint.manifest["timesteps"] or data["n_envs"] != count
            or obs.shape != (count, *checkpoint.manifest["encoder"]["shape"]) or obs.dtype != np.float32
            or starts.shape != (count,) or starts.dtype != np.bool_ or not np.isfinite(obs).all()):
        raise ValueError("Fronteira gravada no modelo inválida")
    return obs, starts


def verify_rng(state):
    # Provas locais de decodificação. Nenhum sorteio nem mudança no RNG do analisador.
    python, numpy, torch_cpu = state
    Random(0).setstate(python)
    np.random.RandomState(0).set_state(numpy)
    torch.Generator(device="cpu").set_state(torch.from_numpy(torch_cpu))


def round_trip(payload, observation):
    source, saved_rng = pickle.loads(payload)
    # A mesma identidade lógica de worker, em um objeto independente.
    fresh, _ = pickle.loads(payload)
    sandbox = ContinuationEnv(fresh)
    original_rng = rng_state()
    try:
        restored = sandbox.restore_continuation(payload)
        if (sandbox.env is fresh or sandbox.unwrapped.episode.sim is source.unwrapped.episode.sim
                or not np.array_equal(restored, observation)
                or rng_signature(rng_state()) != rng_signature(saved_rng)
                or worker_signature(sandbox.continuation_state()) != worker_signature(payload)):
            raise ValueError("A restauração isolada divergiu do estado arquivado")
    finally:
        restore_rng(original_rng)
    return {
        "physics_and_rng_equal": True, "observations_equal": True,
        "analyzer_rng_restored": rng_signature(rng_state()) == rng_signature(original_rng),
    }


def read_boundary(checkpoint, arm, progress, plan_digest, witnesses):
    """Confere e lê um checkpoint local já autenticado pelo leitor oficial."""
    manifest = checkpoint.manifest
    step = manifest["timesteps"]
    identity = str(checkpoint.directory)
    payload = (checkpoint.directory / CONTINUATION_FILE).read_bytes()
    if sha256(payload).hexdigest() != manifest["continuation_sha256"]:
        raise ValueError(f"Continuidade alterada em {identity}")
    state = pickle.loads(zlib.decompress(payload))
    workers = checkpoint.experiment.ppo.n_envs
    window = state["windows"]
    execution = manifest["training_execution"]
    if ((state["version"], state["plan_sha256"], state["arm"], state["step"]) != (1, plan_digest, arm, step)
            or len(state["workers"]) != workers or len(state["reset_infos"]) != workers
            or window.cursor != manifest["new_transitions"] or len(window.active) != workers
            or json.loads(json.dumps(window.publication())) != manifest["training_progress"]["collection_windows"]):
        raise ValueError(f"Metadados de continuidade inválidos em {identity}")
    verify_rng(state["rng"])
    if (state["action_rng"] is None) != (manifest["experiment_run"]["intervention"]["stream"] == 7123):
        raise ValueError(f"Metadados do stream de ação incompatíveis em {identity}")
    if state["action_rng"] is not None:
        torch.Generator(device="cpu").set_state(torch.from_numpy(state["action_rng"]))
    obs, starts = boundary_arrays(checkpoint, workers)
    seeds = WorkerSeeds.restore(workers, manifest)
    seed_plan = checkpoint.experiment.seeds
    partitions = seeds.partitions(seed_plan.train_count)
    dr_episodes = execution["domain_randomization"]["worker_episodes"]
    rows = []
    for rank, data in enumerate(state["workers"]):
        monitor, worker_rng = pickle.loads(data)
        verify_rng(worker_rng)
        seeded, env = monitor.env, monitor.unwrapped
        episode = env.episode
        sim, player = episode.sim, episode.sim.player
        dr = dr_episodes[rank]
        names = [i for part in partitions[rank] for i in part]
        scenario_seed = seed_plan.training_seed(names[(seeds.cursors[rank] - 1) % len(names)])
        domain = "nominal" if dr["original"] else "randomized"
        active = window.active[rank]
        rngs = (sim.rng.getstate(), sim.progression.rng.getstate())
        for rng in rngs:
            Random(0).setstate(rng)
        if env._np_random is not None:
            gym_rng = env._np_random.bit_generator.state
            type(env._np_random.bit_generator)(0).state = gym_rng
        if (seeded.rank != rank or seeded.origin != seeds.origin or seeded.cursor != seeds.cursors[rank]
                or seeded.partition != partitions[rank] or seeded.plan != seed_plan
                or seeded.domain != checkpoint.experiment.domain_randomization or seeded.domain_episode != dr
                or sim.seed != scenario_seed or dr["scenario_seed"] != scenario_seed
                or asdict(episode.physics) != dr["physics"] or episode._base_config != checkpoint.config
                or episode.physics.apply(checkpoint.config) != sim.cfg or episode.settings != checkpoint.experiment.environment
                or episode._adapter.simulation is not sim or episode._observer._sim is not sim
                or monitor.needs_reset or monitor.results_writer is not None or sim.done or player.hp <= 0
                or episode.termination is not None or sim.pending_upgrades
                or env.encoder.version != checkpoint.encoder.version or len(monitor.rewards) != episode.decisions
                or bool(starts[rank]) != (episode.decisions == 0) or (active is None) != (episode.decisions == 0)
                or (active is not None and (active.cursor, active.domain) != (dr["episode_cursor"], domain))):
            raise ValueError(f"Invariantes do worker {rank} divergiram em {identity}")
        measured = env.encoder.encode(episode.observe())
        if not np.array_equal(measured, obs[rank]):
            raise ValueError(f"O tensor V4 do worker {rank} divergiu em {identity}")
        band = band_of(sim.t)
        vector_hash = sha256(measured.tobytes()).hexdigest()
        physics_rng_hash = digest_pickle(rngs)
        episode_id = [rank, seeds.origin, dr["episode_cursor"], scenario_seed]
        if (arm, band) not in witnesses:
            proof = round_trip(data, obs[rank])
            witnesses[arm, band] = {"rollout": progress["rollout"], "worker": rank, **proof}
        rows.append({
            "arm": arm, "rollout": progress["rollout"], "step": step, "worker": rank, "band": band,
            "seed": scenario_seed, "episode_identity": episode_id, "t_s": sim.t,
            "domain": domain, **dr["physics"], "hp": player.hp, "max_hp": player.max_hp,
            "xp_collected": sim.progression.collected_xp, "level": player.level,
            "whip_level": sim.progression.inventory["HorizontalSlash"].level, "enemies": len(sim.enemies),
            "enemies_within_1u": sum((e.x - player.x)**2 + (e.y - player.y)**2 <= 1 for e in sim.enemies),
            "obs_sha256": vector_hash, "physics_and_upgrade_rng_sha256": physics_rng_hash,
            "worker_blob_sha256": sha256(data).hexdigest(),
        })
    return rows


def inventory_stats(rows):
    episode_counts = Counter((row["arm"], *row["episode_identity"]) for row in rows)
    related = {tuple(row["episode_identity"]) for row in rows}
    conditions = {(row["seed"], row["speed_multiplier"], row["radius_multiplier"]) for row in rows}
    equivalent = {(row["t_s"], tuple(row["episode_identity"]), row["obs_sha256"],
                   row["physics_and_upgrade_rng_sha256"]) for row in rows}
    return {
        "snapshots": len(rows), "arm_episodes": len(episode_counts), "related_episode_groups": len(related),
        "scenario_seeds": len({row["seed"] for row in rows}), "seed_physics_conditions": len(conditions),
        "distinct_time_observation_episode_rng_signatures": len(equivalent),
        "repeated_snapshots_within_episode": len(rows) - len(episode_counts),
        "max_snapshots_per_episode": max(episode_counts.values(), default=0),
        "domains": dict(Counter(row["domain"] for row in rows)),
        "whip_levels": dict(Counter(row["whip_level"] for row in rows)),
        "diversity": {key: stats([row[key] for row in rows])
                      for key in ("t_s", "hp", "xp_collected", "level", "enemies", "enemies_within_1u",
                                  "speed_multiplier", "radius_multiplier")},
        "hp_fraction": stats([row["hp"] / row["max_hp"] for row in rows]),
    }


def summarize_inventory(rows, witnesses):
    bands = [f"{start}-{end}" for start, end in BANDS]
    arms = sorted({row["arm"] for row in rows})
    by_band = {}
    for band in bands:
        sampled = [row for row in rows if row["band"] == band]
        by_band[band] = {
            **inventory_stats(sampled),
            "by_domain": {domain: inventory_stats([row for row in sampled if row["domain"] == domain])
                          for domain in ("nominal", "randomized")},
            "by_arm": {arm: inventory_stats([row for row in sampled if row["arm"] == arm]) for arm in arms},
        }
    by_episode = {}
    for row in rows:
        by_episode.setdefault((row["arm"], *row["episode_identity"]), []).append(row["t_s"])
    gaps = [b - a for timeline in by_episode.values() for a, b in zip(timeline, timeline[1:])]
    return {"total": inventory_stats(rows), "bands": by_band,
            "candidate_total_ge_120": inventory_stats([row for row in rows if row["t_s"] >= 120]),
            "same_episode_gap_s": stats(gaps), "round_trip_witnesses": {"/".join(key): value for key, value in witnesses.items()},
            "states": rows}
