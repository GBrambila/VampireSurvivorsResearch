"""Leitura das publicações concluídas da Parte 3, sem executar o simulador."""

from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import pickle

import numpy as np

from vs_sim.research.checkpoint import CONTINUATION_FILE, read_checkpoint
from vs_sim.research.episode import EpisodeSettings

from . import ppo_progressive_evaluation as evaluation
from .analyze_ppo_curriculum import record_hash
from .diagnose_ppo_late_analysis import read_hashed
from .ppo_curriculum_analysis_data import curriculum_interval, standalone_episodes, validate_return
from .ppo_learning_experience import epoch_counts, stats
from .ppo_progressive_training import read_update_prefix
from .ppo_retention_protocol import APPROVED_ANALYSIS_SHA, FINAL, PAIRS, START, read_continuation
from .run_ppo_progressive import EVALUATIONS


RUNS = {
    key: Path("runs/ppo-experiments") / name for key, name in (
        ("AB", "v4-progressive-clipping-256"),
        ("C", "v4-late-experience-weighting-256"),
        ("D", "v4-authentic-curriculum-256"),
        ("E", "v4-selective-kl-retention-128"),
    )
}
ARMS = dict(zip(RUNS, ("A1 A2 B1 B2", "C1 C2", "D1 D2", "E1 E2"), strict=True))
MARKS = (128, 160, 192, 224, 256)


def checkpoint_at(arm, mark, plan, sources):
    root = RUNS["AB" if arm[0] in "AB" else arm[0]]
    step = plan["parent_timesteps"] + mark * plan["rollout_transitions"]
    folder = root / arm / "checkpoints" / f"step-{step:08d}"
    cp = read_checkpoint(folder)
    progress = cp.manifest["training_progress"]["progressive"]
    if (progress["rollout"] != mark or cp.manifest["timesteps"] != step
            or cp.manifest["scenario_sha256"] != plan["scenario_sha256"]):
        raise ValueError(f"Identidade do checkpoint incompatível em {folder}")
    record_hash(folder / "manifest.json", sources)
    record_hash(cp.model_path, sources, cp.manifest["model_sha256"])
    record_hash(folder / CONTINUATION_FILE, sources, cp.manifest["continuation_sha256"])
    return cp, progress


def evaluations(plans, approved, sources):
    base = plans["AB"]
    origin = read_checkpoint(Path(base["origin"]))
    for name, digest in base["origin_sha256"].items():
        record_hash(origin.directory / name, sources, digest)
    historical, hashes = evaluation.archived_rows(
        origin, EVALUATIONS / f"step-{base['parent_timesteps']:08d}.json", base["pilots"],
        EpisodeSettings.from_dict(base["evaluation"]["archived_settings"]),
    )
    for path, digest in hashes.items():
        record_hash(path, sources, digest)
    records, runs, selected = {}, {}, {"origin": origin.directory.as_posix()}
    for key, root in RUNS.items():
        plan = plans[key]
        folder = root / "evaluation"
        manifest = read_hashed(folder / "plan.json", sources)
        digest = sources[(folder / "plan.json").as_posix()]
        status = read_hashed(folder / "status.json", sources)
        summary = read_hashed(folder / "summary.json", sources)
        record_hash(folder / "REPORT.md", sources)
        expected = {
            id_: task for arm in ARMS[key].split() for panel, marks in plan["evaluation"]["new"].items()
            for mark in marks for id_, task in evaluation.tasks_for(panel, f"{arm}-{mark:03d}").items()
        }
        if (manifest["training_plan_sha256"] != sources[(root / "plan.json").as_posix()]
                or manifest["settings"] != base["evaluation"]["settings"] or manifest["runtime"] != base["runtime"]
                or plan["evaluation"]["physics"] != "nominal"
                or plan["evaluation"]["stochastic_seed_source"] != "episode_seed"
                or manifest.get("reset", "natural") != "natural" or manifest.get("physics", "nominal") != "nominal"
                or manifest["tasks"] != expected or status["status"] != "completed"
                or status["plan_sha256"] != digest or status["completed_new"] != len(expected)
                or summary["evaluation_plan_sha256"] != digest
                or set(manifest["selection"]) != {task["sample"] for task in expected.values()}):
            raise ValueError(f"Bateria incompatível em {folder}")
        if key == "AB":
            for archive, rows in historical.items():
                if archive != "origin":
                    arm = archive.split("-")[0]
                    proof = manifest["prefix_equivalence"][arm]
                    if not proof["equivalent"]:
                        continue
                    cp, progress = checkpoint_at(arm, 41, plan, sources)
                    if progress["prefix"] != proof or progress["state"] != proof["pilot_state"]:
                        raise ValueError(f"Reaproveitamento divergente em {archive}")
                    selected[archive] = cp.directory.as_posix()
                records.update((row["id"], row) for row in rows)
        reused = manifest["reused_sha256"]
        if not reused.keys() <= records.keys() or any(evaluation.episode_digest(records[id_]) != sha
                                                      for id_, sha in reused.items()):
            raise ValueError(f"Partidas reaproveitadas divergentes em {folder}")
        rows = evaluation.existing_episodes(folder, manifest, digest)
        if rows.keys() != expected.keys() or rows.keys() & records.keys():
            raise ValueError(f"Partidas duplicadas ou ausentes em {folder}")
        for id_ in rows:
            path = folder / "episodes" / f"{id_}.json"
            record_hash(path, sources, approved.get(path.as_posix()))
        for sample, info in manifest["selection"].items():
            arm, mark = sample.split("-")
            cp, _ = checkpoint_at(arm, int(mark), plan, sources)
            if (cp.directory.resolve() != Path(info["checkpoint"]).resolve()
                    or {Path(path).resolve() for path in info["source_sha256"]}
                    != {cp.model_path.resolve(), (cp.directory / "manifest.json").resolve()}):
                raise ValueError(f"Checkpoint da avaliação incompatível em {sample}")
            for path, sha in info["source_sha256"].items():
                record_hash(path, sources, sha)
            selected[sample] = cp.directory.as_posix()
            if key == "D" and mark == "128":
                path = root / "evaluation-complementary-128" / f"{arm}.json"
                raw = read_hashed(path, sources)
                record_hash(path, sources, approved[path.as_posix()])
                for field in ("profile", "evaluation_experiment"):
                    record_hash(raw[field], sources)
                extra, _ = standalone_episodes(raw, sample, cp, info, manifest["settings"])
                for episode in extra:
                    if episode["id"] in records:
                        raise ValueError("Partida complementar duplicada")
                    records[episode["id"]] = episode
        records.update(rows)
        runs[key] = {"new": len(rows), "reused": len(reused), "status": status,
                     "extra_complementary_128": 80 if key == "D" else 0, "results": summary.get("joint")}
    reward = base["evaluation"]["settings"]["reward"]
    for row in records.values():
        if (row["seed"] in base["evaluation"]["reserved_unused"]
                or row["seed"] not in evaluation.PANELS[row["panel"]]):
            raise ValueError("Seed não pertence ao painel publicado")
        validate_return(row, reward)
    return list(records.values()), selected, runs


def worker_clocks(cp, arm, digest):
    saved = read_continuation(cp, arm, digest)
    workers = cp.manifest["training_execution"]["curriculum"]["workers"]
    if len(saved["workers"]) != len(workers) or len(workers) != 8:
        raise ValueError("Quantidade de ambientes ativos incompatível")
    result = []
    for payload, worker in zip(saved["workers"], workers, strict=True):
        env, _ = pickle.loads(payload)
        current = worker["current"]
        sim = env.unwrapped.episode.sim
        if env.env.current != current or sim.seed != current["seed"]:
            raise ValueError(f"Identidade do episódio ativo incompatível em {cp.directory}")
        result.append((current, sim.t))
    return result


def kl_rollouts(rows, plan, arm):
    spec = plan["arms"][arm]["selective_kl"]
    result = []
    for row in rows:
        part = row["selective_kl"]
        if (part["reference_actor_sha256"] != spec["reference_actor_sha256"]
                or part["coefficient"] != .01 or part["decisions"] != 2048
                or part["eligible"] != sum(r["decisions"] for r in part["strata"].values())
                or not isclose(part["penalty_mean_full"], .01 * part["kl_mean_full_nats"], abs_tol=1e-12)):
            raise ValueError(f"Log da penalização incompatível em {arm}")
        result.append(part)
    return result


def regularization_summary(parts):
    groups = defaultdict(list)
    probes = [row["gradient_probe"] for row in parts if row["gradient_probe"] is not None]
    for row in parts:
        for label, item in row["strata"].items():
            groups[label].append(item)
    eligible = sum(row["eligible"] for row in parts)
    return {
        "eligible": eligible, "eligible_fraction": eligible / sum(row["decisions"] for row in parts),
        "penalty_mean_full": stats([row["penalty_mean_full"] for row in parts]),
        "kl_eligible_only": sum(row["kl_mean_full_nats"] * row["decisions"] for row in parts) / eligible
        if eligible else None,
        "kl_by_wave_domain": {key: {
            "decisions": sum(row["decisions"] for row in items),
            "kl": float(np.average([row["kl_mean_nats"] for row in items],
                                  weights=[row["decisions"] for row in items])),
        } for key, items in groups.items()},
        "gradient": {name: stats([row[name] for row in probes])
                     for name in ("ppo_actor_l2", "kl_actor_l2", "kl_to_ppo", "cosine")},
        "positive_cosines": sum(row["cosine"] is not None and row["cosine"] > 0 for row in probes),
        "seconds": {key: sum(row[key] for row in parts)
                    for key in ("reference_seconds", "penalty_seconds", "probe_seconds", "clock_seconds")},
    }


def training(plans, approved, sources):
    conditions, cost = {}, {}
    for key, root in RUNS.items():
        plan = plans[key]
        arms = ARMS[key].split()
        status = read_hashed(root / "training-status.json", sources)
        if status["status"] != "completed" or status["completed_arms"] != arms:
            raise ValueError(f"Treinamento incompleto em {root}")
        cost[key] = {**status, "arms": {}}
        for arm in arms:
            final, progress = checkpoint_at(arm, FINAL, plan, sources)
            folder = root / arm
            monitor = read_hashed(folder / "monitor.json", sources)
            accounting = read_hashed(folder / "training.json", sources)
            path = folder / "updates.jsonl"
            if (monitor["status"] != "completed" or monitor["stop_reason"] != "transition_budget"
                    or monitor["latest"] != progress["reference"] or accounting["latest"] != progress):
                raise ValueError(f"Publicação incompleta em {arm}")
            amount = plan["additional_transitions"] if key == "E" else plan["new_transitions"]
            elapsed = progress["reference"]["training_seconds"]
            if key == "E":
                elapsed -= plan["branches"][arm]["inherited_training_seconds"]
            cost[key]["arms"][arm] = {"seconds": elapsed, "decisions": amount, "decisions_per_s": amount / elapsed}
            raw = read_update_prefix(path, progress, plan)
            digest = record_hash(path, sources, sha256(raw).hexdigest())
            if path.as_posix() in approved and digest != approved[path.as_posix()]:
                raise ValueError(f"Log diferente da Parte 3.4 em {arm}")
            if key not in ("D", "E"):
                continue
            start, boundary = checkpoint_at(arm, START, plan, sources)
            if key == "E":
                parent = plan["branches"][arm]
                if (sha256(raw[:parent["updates_prefix_bytes"]]).hexdigest() != parent["updates_prefix_sha256"]
                        or boundary["state"] != parent["initial_state"]):
                    raise ValueError(f"Prefixo herdado divergente em {arm}")
            waves = final.manifest["scenario"]["waves"]
            rows = [json.loads(line) for line in raw.splitlines()[START:]]
            counts = np.stack([epoch_counts(row, transitions=plan["rollout_transitions"],
                                            batch_size=plan["effective_ppo"]["batch_size"], epochs=plan["epochs"],
                                            waves=len(waves))[:len(waves)] for row in rows])
            checkpoints = {START: start, FINAL: final}
            checkpoints.update({mark: checkpoint_at(arm, mark, plan, sources)[0] for mark in MARKS[1:-1]})
            clocks = {mark: worker_clocks(cp, arm, sources[(root / "plan.json").as_posix()])
                      for mark, cp in checkpoints.items()}
            segments = {}
            for label, left, right in (("all", START, FINAL), *((f"{a + 1}-{b}", a, b)
                                                                for a, b in zip(MARKS[:-1], MARKS[1:]))):
                subset = slice(left - START, right - START)
                batch = rows[subset]
                block = segments[label] = curriculum_interval(batch, counts[subset], waves, clocks[left], clocks[right])
                block["relative_parameter_update_l2"] = {
                    name: stats([row["weights_delta"][name]["relative_l2"] for row in batch])
                    for name in batch[0]["weights_delta"]}
                block["sampled_regularization"] = regularization_summary(kl_rollouts(batch, plan, arm)) if key == "E" else None
            conditions[arm] = {"intervals": segments, "rollouts": [
                {"rollout": mark, "waves": wave.tolist(),
                 "restored_fraction": row["curriculum"]["restored_fraction"], "approx_kl": row["approx_kl"],
                 "selective_kl": row.get("selective_kl")} for mark, row, wave in zip(range(START + 1, FINAL + 1),
                                                                                  rows, counts, strict=True)]}
    return conditions, cost
