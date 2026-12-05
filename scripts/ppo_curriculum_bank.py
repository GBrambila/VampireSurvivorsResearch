"""Congela episódios autênticos provenientes das fronteiras verificadas do PPO V4."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import pickle
from random import Random
from tempfile import TemporaryDirectory
import zlib

import numpy as np

from vs_sim.research.checkpoint import CONTINUATION_FILE, _file_digest, _publish_directory, read_checkpoint, runtime_versions
from vs_sim.research.monitoring import atomic_json

from .ppo_continuation_inventory import BANDS, band_of, boundary_arrays, digest_pickle, inventory_stats


REPORT = Path("reports/ppo-policy-diagnostics/authentic-curriculum-v4")
INVENTORY = REPORT.parent / "late-weighting-analysis-v4/results.json"
INVENTORY_SHA256 = "a55626572ad464f890e8d896aed35414cd20705d2f863d399bfbd199e060ca99"
MIXTURE = dict(zip(("natural", *(f"{a}-{b}" for a, b in BANDS[1:])), (80, 4, 4, 5, 5, 2), strict=True))
QUOTAS = dict(zip(tuple(MIXTURE)[1:], (12, 12, 12, 8, 7), strict=True))  # Por faixa e domínio.
DOMAINS = ("nominal", "randomized")
MAX_PER_SEED = 2
BANK_SEED = 20261205
DOMAINS_PER_BAND = {(band, domain) for band in QUOTAS for domain in DOMAINS}


def observation_sha256(vector):
    return sha256(vector.tobytes()).hexdigest()


def state_id(row):
    return f"{row['arm']}-r{row['rollout']:03d}-w{row['worker']}"


def tie_break(row):
    return sha256(f"authentic-v4/{BANK_SEED}/{state_id(row)}".encode("ascii")).hexdigest()


def state_signature(row):
    # Assinatura validada no inventário, incluindo os dois RNGs do episódio.
    return (row["seed"], row["t_s"], row["speed_multiplier"], row["radius_multiplier"],
            row["obs_sha256"], row["physics_and_upgrade_rng_sha256"])


def choose_bank(rows, train_seeds, excluded):
    eligible = sorted((row for row in rows if row["band"] in QUOTAS and row["seed"] in train_seeds
                       and row["seed"] not in excluded), key=tie_break)
    unique = {state_signature(row): row for row in reversed(eligible)}
    groups = defaultdict(list)
    for row in unique.values():
        groups[row["band"], row["domain"]].append(row)

    held, holdout = set(), []
    later = set()
    for band in reversed(QUOTAS):
        for domain in DOMAINS:
            available = [r for r in groups[band, domain] if r["seed"] not in held]
            if not available:
                raise ValueError(f"Sem seed independente de sufixo em {band}/{domain}")
            row = min(available, key=lambda r: (r["seed"] in later, tie_break(r)))
            holdout.append(row)
            held.add(row["seed"])
        later.update(row["seed"] for domain in DOMAINS for row in groups[band, domain])

    train, seeds, episodes, source_arms = [], Counter(), set(), Counter()
    for band in reversed(QUOTAS):
        used_seeds, per_band, bins = set(), Counter(), Counter()
        features = {domain: {state_id(row): (row["hp"] / row["max_hp"], row["xp_collected"], row["whip_level"],
                                             row["level"], row["enemies"], row["enemies_within_1u"])
                             for row in groups[band, domain]} for domain in DOMAINS}
        cuts = {domain: np.quantile(list(values.values()), [1/3, 2/3], axis=0)
                for domain, values in features.items()}

        def strata(row):
            domain = row["domain"]
            values = features[domain][state_id(row)]
            return tuple((domain, column, int(np.searchsorted(cuts[domain][:, column], value, side="left")))
                         for column, value in enumerate(values))

        for _ in range(QUOTAS[band]):
            for domain in DOMAINS:
                candidates = [r for r in groups[band, domain] if r["seed"] not in held | used_seeds
                              and seeds[r["seed"]] < MAX_PER_SEED and tuple(r["episode_identity"]) not in episodes]
                if not candidates:
                    raise ValueError(f"Cota sem diversidade suficiente em {band}/{domain}")
                row = min(candidates, key=lambda r: (per_band[r["arm"]], seeds[r["seed"]],
                                                      sum(bins[k] for k in strata(r)), source_arms[r["arm"]],
                                                      tie_break(r)))
                train.append(row)
                seeds[row["seed"]] += 1
                used_seeds.add(row["seed"])
                episodes.add(tuple(row["episode_identity"]))
                per_band[row["arm"]] += 1
                source_arms[row["arm"]] += 1
                bins.update(strata(row))
    return train, holdout, {"candidates": len(eligible), "distinct": len(unique),
                           "excluded_candidates": sum(r["band"] in QUOTAS for r in rows) - len(eligible)}


def _extract(checkpoint, reference, selected, encoder, destination):
    manifest = checkpoint.manifest
    found = {key: manifest[key] for key in ("timesteps", "model_sha256", "continuation_sha256")}
    if (found != {"timesteps": reference["step"], "model_sha256": reference["model_sha256"],
                  "continuation_sha256": reference["continuation_sha256"]}
            or _file_digest(checkpoint.directory / "manifest.json") != reference["manifest_sha256"]):
        raise ValueError(f"Checkpoint do inventário alterado em {checkpoint.directory}")
    raw = (checkpoint.directory / CONTINUATION_FILE).read_bytes()
    if sha256(raw).hexdigest() != found["continuation_sha256"]:
        raise ValueError("Hash da continuidade mudou entre a validação e a leitura")
    saved = pickle.loads(zlib.decompress(raw))
    obs, episode_starts = boundary_arrays(checkpoint, checkpoint.experiment.ppo.n_envs)
    if (saved["version"], saved["step"], saved["arm"]) != (1, reference["step"], selected[0][1]["arm"]):
        raise ValueError("Identidade da fronteira do currículo inválida")
    records = []
    for split, row in selected:
        rank = row["worker"]
        blob = saved["workers"][rank]
        if sha256(blob).hexdigest() != row["worker_blob_sha256"] or episode_starts[rank]:
            raise ValueError("Worker fora da fronteira inventariada")
        # Descartar o Monitor, TrainingSeeds e o RNG de processo do worker de origem.
        monitor, _ = pickle.loads(blob)
        episode = monitor.unwrapped.episode
        sim = episode.sim
        vector = encoder.encode(episode.observe())
        if (sim.done or episode.termination is not None or sim.pending_upgrades
                or (sim.seed, sim.t, band_of(sim.t)) != (row["seed"], row["t_s"], row["band"])
                or episode._base_config != checkpoint.config or episode.settings != checkpoint.experiment.environment
                or episode.physics.apply(episode._base_config) != sim.cfg
                or (episode.physics.speed_multiplier, episode.physics.radius_multiplier) !=
                (row["speed_multiplier"], row["radius_multiplier"])
                or digest_pickle((sim.rng.getstate(), sim.progression.rng.getstate())) != row["physics_and_upgrade_rng_sha256"]
                or not np.array_equal(vector, obs[rank]) or observation_sha256(vector) != row["obs_sha256"]):
            raise ValueError(f"Estado de origem incompatível em {state_id(row)}")
        # A observação do início de sufixo deve ser idêntica mesmo com métricas novas.
        episode._clear_metrics()
        if not np.array_equal(encoder.encode(episode.observe()), obs[rank]):
            raise ValueError(f"Zerar os contadores do episódio alterou a observação em {state_id(row)}")
        # O arquivo contém o Episode completo, com o RNG físico e de upgrades.
        data = zlib.compress(pickle.dumps(episode, protocol=5), level=1)
        key = state_id(row)
        (destination / f"{key}.pkl.zlib").write_bytes(data)
        records.append({**row, "id": key, "split": split, "checkpoint": reference["path"],
                        "checkpoint_manifest_sha256": reference["manifest_sha256"],
                        "checkpoint_continuation_sha256": reference["continuation_sha256"],
                        "payload_sha256": sha256(data).hexdigest(), "bytes": len(data)})
    return records


def freeze_bank(directory, origin, excluded, poll):
    if directory.exists():
        raise FileExistsError(f"Banco já congelado em {directory}")
    raw = INVENTORY.read_bytes()
    if sha256(raw).hexdigest() != INVENTORY_SHA256:
        raise ValueError("O inventário local diverge da análise aprovada em 69cc1d8")
    inventory = json.loads(raw)
    if not inventory["sources_unchanged"] or inventory["scenario_sha256"] != origin.manifest["scenario_sha256"]:
        raise ValueError("Inventário de estados incompatível com a origem")
    seeds = origin.experiment.seeds
    train_seeds = range(seeds.train_start, seeds.train_start + seeds.train_count)
    excluded = set(excluded) | set(seeds.development) | set(seeds.evaluation)
    indexed = inventory["inventory"]
    train, holdout, selection = choose_bank(indexed["states"], train_seeds, excluded)
    picks = defaultdict(list)
    for split, rows in (("train", train), ("suffix_holdout", holdout)):
        for row in rows:
            picks[row["arm"], str(row["rollout"])].append((split, row))
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".curriculum-", dir=directory.parent, ignore_cleanup_errors=True) as tmp:
        staging = Path(tmp) / "bank"
        staging.mkdir()
        exported = []
        for (arm, rollout), rows in sorted(picks.items()):
            poll()
            reference = indexed["checkpoints"][arm][rollout]
            checkpoint = read_checkpoint(Path(reference["path"]))
            if (checkpoint.manifest["scenario_sha256"] != origin.manifest["scenario_sha256"]
                    or checkpoint.manifest["encoder"] != origin.manifest["encoder"]
                    or checkpoint.manifest["actions"] != origin.manifest["actions"]
                    or checkpoint.experiment.environment != origin.experiment.environment
                    or checkpoint.experiment.domain_randomization != origin.experiment.domain_randomization
                    or checkpoint.experiment.seeds != origin.experiment.seeds):
                raise ValueError(f"Ambiente de origem do currículo incompatível em {checkpoint.directory}")
            exported.extend(_extract(checkpoint, reference, rows, origin.encoder, staging))
        sources = {INVENTORY.as_posix(): INVENTORY_SHA256}
        for arm, rollout in sorted(picks):
            reference = indexed["checkpoints"][arm][rollout]
            path = Path(reference["path"])
            sources.update({(path / name).as_posix(): reference[field] for name, field in
                            (("manifest.json", "manifest_sha256"), ("model.zip", "model_sha256"),
                             (CONTINUATION_FILE, "continuation_sha256"))})
        manifest = {"format_version": 1, "runtime": runtime_versions(), "mixture_percent": list(MIXTURE.items()),
                    "inventory": INVENTORY.as_posix(), "inventory_sha256": INVENTORY_SHA256,
                    "scenario_sha256": origin.manifest["scenario_sha256"], "encoder": origin.manifest["encoder"],
                    "environment": origin.manifest["experiment"]["environment"],
                    "domain_randomization": origin.manifest["experiment"]["domain_randomization"],
                    "selection": {**selection, "seed": BANK_SEED, "max_states_per_seed": MAX_PER_SEED,
                                  "max_states_per_related_trajectory": 1, "per_domain": QUOTAS},
                    "excluded_seeds": sorted(excluded), "suffix_holdout_seeds": sorted({r["seed"] for r in holdout}),
                    "coverage": {name: {band: inventory_stats([row for row in rows if row["band"] == band])
                                        for band in QUOTAS}
                                 for name, rows in (("train", train), ("suffix_holdout", holdout))},
                    "source_sha256": sources, "states": sorted(exported, key=lambda row: row["id"])}
        atomic_json(staging / "manifest.json", manifest)
        validate_bank(staging, _file_digest(staging / "manifest.json"), origin, excluded, poll)
        _publish_directory(staging, directory)
    return _file_digest(directory / "manifest.json")


@lru_cache(maxsize=4)
def open_bank(directory, digest):
    data = (directory / "manifest.json").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Manifesto do banco alterado")
    manifest = json.loads(data)
    train = {row["id"]: row for row in manifest["states"] if row["split"] == "train"}
    bands = {band: tuple(key for key, row in train.items() if row["band"] == band) for band in QUOTAS}
    return manifest, train, bands


def validate_bank(directory, digest, origin, excluded, poll):
    manifest, train, _ = open_bank(directory, digest)
    if (_file_digest(directory / "manifest.json") != digest or manifest["format_version"] != 1
            or manifest["runtime"] != runtime_versions() or manifest["inventory_sha256"] != INVENTORY_SHA256
            or manifest["mixture_percent"] != [list(item) for item in MIXTURE.items()]
            or manifest["scenario_sha256"] != origin.manifest["scenario_sha256"]
            or manifest["encoder"] != origin.manifest["encoder"]
            or any(manifest[key] != origin.manifest["experiment"][key]
                   for key in ("environment", "domain_randomization"))):
        raise ValueError("Banco congelado incompatível com a origem ou configuração experimental")
    rows = manifest["states"]
    held = [row for row in rows if row["split"] == "suffix_holdout"]
    withheld = {row["seed"] for row in held}
    seed_plan = origin.experiment.seeds
    allowed = range(seed_plan.train_start, seed_plan.train_start + seed_plan.train_count)
    excluded = set(excluded) | set(seed_plan.development) | set(seed_plan.evaluation)
    if (set(manifest["excluded_seeds"]) != excluded or withheld != set(manifest["suffix_holdout_seeds"])
            or len(withheld) != len(held) or len(train) + len(held) != len(rows)
            or len({state_signature(r) for r in rows}) != len(rows)
            or len({tuple(r["episode_identity"]) for r in rows}) != len(rows)
            or any(r["seed"] in withheld for r in train.values())
            or max(Counter(r["seed"] for r in train.values()).values(), default=0) > MAX_PER_SEED
            or len({(r["band"], r["seed"]) for r in train.values()}) != len(train)
            or Counter((r["band"], r["domain"]) for r in held) != dict.fromkeys(DOMAINS_PER_BAND, 1)
            or Counter((r["band"], r["domain"]) for r in train.values()) !=
            {(band, domain): QUOTAS[band] for band, domain in DOMAINS_PER_BAND}):
        raise ValueError("As partições ou cotas do banco congelado divergem do protocolo")
    for row in rows:
        poll()
        if (row["id"] != state_id(row) or row["seed"] not in allowed or row["seed"] in excluded
                or band_of(row["t_s"]) != row["band"]
                or _file_digest(directory / f"{row['id']}.pkl.zlib") != row["payload_sha256"]):
            raise ValueError(f"Estado do banco inválido em {row['id']}")
    return manifest


def load_episode(directory, row):
    data = (directory / f"{row['id']}.pkl.zlib").read_bytes()
    if sha256(data).hexdigest() != row["payload_sha256"]:
        raise ValueError(f"Arquivo de episódio alterado em {row['id']}")
    return pickle.loads(zlib.decompress(data))
