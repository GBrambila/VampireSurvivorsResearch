"""Analisa os logs e inventaria os estados arquivados do experimento tardio, sem jogar."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from math import isclose, sqrt
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from vs_sim.research.checkpoint import CONTINUATION_FILE, _file_digest, read_checkpoint, runtime_versions
from vs_sim.research.monitoring import atomic_json, read_status, writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV

from . import ppo_progressive_evaluation as evaluation
from .diagnose_ppo_behavior import set_torch_runtime
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from .ppo_continuation_inventory import read_boundary, summarize_inventory
from .ppo_late_evaluation import training_chain, vectors
from .ppo_late_protocol import CONTROL_RUN, OUTPUT as LATE_RUN, PAIRS, SLICES
from .ppo_late_weighting import update_digest
from .ppo_learning_experience import INTERVALS, experience, per_minute, stats
from .ppo_progressive_training import read_update_prefix, verified_checkpoints
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import DIAGNOSTICS, HASH_SEED, RUN, require_live_csv


THRESHOLDS = (300, 315, 360)
COMPARED = ("A1", "A2", "C1", "C2")
PHASES = {label: (start, end) for label, start, end in SLICES}


def threshold_summary(wave_counts, wave_starts):
    counts = np.asarray(wave_counts, dtype=np.int64)
    total = int(counts.sum())
    result = {}
    for mark in THRESHOLDS:
        index = wave_starts.index(mark)
        grouped = counts[:, index:].sum(axis=1)
        result[str(mark)] = {
            "decisions": int(grouped.sum()), "fraction": float(grouped.sum() / total),
            "rollouts_with_decisions": int((grouped > 0).sum()),
        }
    return result


def stratum_summary(rows, decisions, epochs):
    n = sum(row["decisions"] for row in rows)
    if not n:
        return {"decisions": 0, "weight_sum": 0, "loss": None, "advantage": None}
    signs = sum(round(row["advantage"]["positive_fraction"] * row["decisions"]) for row in rows)

    def moments(key):
        mean = sum(row["decisions"] * row[key]["mean"] for row in rows) / n
        variance = sum(row["decisions"] * (row[key]["std"]**2 + (row[key]["mean"] - mean)**2)
                       for row in rows) / n
        return {"mean": mean, "std": sqrt(variance)}

    terms = {key: sum(row["actor_loss_term_sum"][key] for row in rows)
             for key in ("unit", "weighted", "absolute_weighted")}
    return {"decisions": n, "weight_sum": sum(row["weight_sum"] for row in rows),
            "advantage": {**moments("advantage"), "positive": signs, "nonpositive": n - signs,
                          "positive_fraction": signs / n},
            "normalized_advantage": moments("normalized_advantage"),
            "loss": {key: value / (decisions * epochs) for key, value in terms.items()}}


def temporal_summary(updates, wave_counts, size, epochs, late_wave_index):
    episodes, episode_weights = Counter(), Counter()
    strata = defaultdict(list)
    cursor_marks = {}
    exact_late, mismatches, active = 0, 0, 0
    domains = Counter()
    for update, waves in zip(updates, wave_counts, strict=True):
        row = update["temporal"]
        late = row["eligible"]
        weight = 1 / (1 + late / size)
        exact_late += late
        active += late > 0
        mismatches += late != sum(waves[late_wave_index:])
        seen, seen_domain = Counter(), Counter()
        seen_late, sums = 0, 0.0
        for group in row["strata"].values():
            wave, domain, is_late, n = (group[key] for key in ("wave", "domain", "eligible", "decisions"))
            if not isclose(group["weight_sum"], n * weight * (2 if is_late else 1), abs_tol=1e-8):
                raise ValueError("Soma dos pesos incompatível com a normalização por rollout")
            seen[wave] += n
            seen_domain[domain] += n if is_late else 0
            seen_late += n if is_late else 0
            domains[domain] += group["weight_sum"]
            sums += group["actor_loss_mean_contribution"]
            strata[wave, domain, is_late].append(group)
        coverage = Counter()
        for item in row["late_episodes_by_worker"]:
            key = item["worker"], item["episode_cursor"]
            n, first, last, domain = (item[k] for k in ("late_decisions", "first_late_s", "last_late_s", "domain"))
            if n <= 0 or not cursor_marks.get(key, 299) < first <= last or first < 300:
                raise ValueError("Episódio tardio fora de ordem, ou decisões duplicadas")
            cursor_marks[key] = last
            coverage[domain] += n
            episodes[key, domain] += n
            episode_weights[key, domain] += 2 * weight * n
        if (row["decisions"] != size or row["empty"] != (late == 0)
                or seen_late != late or seen_domain != coverage
                or not isclose(row["weight_mean"], 1.0, abs_tol=1e-9)
                or not isclose(row["relative_late_weight"], 2 * late * weight / size, abs_tol=1e-9)
                or [seen[i + 1] for i in range(len(waves))] != list(waves)
                or not isclose(sums, update["sb3"]["policy_gradient_loss"], abs_tol=1e-6)):
            raise ValueError("Os agregados tardios divergem da coleta ou da loss do ator")
    total = size * len(updates)
    by_stratum = {f"{wave}/{domain}/{'late' if late else 'early'}": stratum_summary(rows, total, epochs)
                  for (wave, domain, late), rows in sorted(strata.items())}
    by_phase = {label: stratum_summary([r for key, rows in strata.items() if key[2] == eligible for r in rows],
                                      total, epochs)
                for label, eligible in (("before_300", False), ("at_or_after_300", True))}
    ordered = episodes.most_common()
    by_worker = Counter()
    for ((worker, _), _), n in ordered:
        by_worker[worker] += n
    late_part = by_phase["at_or_after_300"]
    absolute = sum((item["loss"] or {}).get("absolute_weighted", 0) for item in by_phase.values())
    return {
        "eligible_decisions_exact": exact_late, "eligible_fraction_exact": exact_late / total,
        "rollouts": active, "empty_rollouts": len(updates) - active, "wave_threshold_disagreements": mismatches,
        "late_weight_share": late_part["weight_sum"] / total,
        "nominal_and_randomized_weight_share": {key: value / total for key, value in domains.items()},
        "late_absolute_loss_share": late_part["loss"]["absolute_weighted"] / absolute if exact_late else 0,
        "by_phase": by_phase, "by_wave_domain_and_eligible": by_stratum,
        "episode_concentration": {
            "episodes": len(ordered), "workers": len(by_worker), "by_worker": dict(sorted(by_worker.items())),
            "top_episode_share": ordered[0][1] / exact_late if ordered else None,
            "top_five_share": sum(n for _, n in ordered[:5]) / exact_late if ordered else None,
            "effective_episode_count_inverse_hhi": (exact_late**2 / sum(n**2 for _, n in ordered)
                                                    if ordered else None),
            "by_episode": [{"worker": worker, "cursor": cursor, "domain": domain, "decisions": n,
                            "weight_sum": episode_weights[(worker, cursor), domain]}
                           for ((worker, cursor), domain), n in ordered],
        },
    }


def optimizer_summary(updates):
    batches = [batch for row in updates for batch in row["minibatches"]]
    return {"minibatches": len(batches),
            "global_clipping_fraction": sum(row["clip_factor"] < 1 for row in batches) / len(batches),
            "global_clip_factor": stats([row["clip_factor"] for row in batches]),
            "gradient_norms": {stage: {key: stats([batch[stage][key] for batch in batches])
                                       for key in ("actor", "critic", "global")}
                               for stage in ("before", "after")},
            "actor_fraction_squared_norm_before": stats([row["before"]["actor"]**2 / row["before"]["global"]**2
                                                         for row in batches if row["before"]["global"]]),
            **{key: stats([row["sb3"][key] for row in updates]) for key in
               ("approx_kl", "entropy_loss", "clip_fraction", "value_loss", "policy_gradient_loss",
                "explained_variance")}}


def training_analysis(updates, manifests, plan, weighted):
    intervals, series = experience(updates, manifests, plan)
    size = plan["rollout_transitions"]
    epochs = plan["epochs"]
    starts = [w["start"] for w in manifests[0]["scenario"]["waves"]]
    counts = [[round(size * f) for f in row["occupation_by_wave"]] for row in series]
    for lo, hi in (*INTERVALS, (0, len(updates))):
        label = f"{lo + 1}-{hi}" if hi - lo < len(updates) else "all"
        selected, waves = updates[lo:hi], counts[lo:hi]
        section = intervals.setdefault(label, {"rollouts": hi - lo, "transitions": (hi - lo) * size})
        section["at_or_after_wave_boundary_s"] = threshold_summary(waves, starts)
        section["optimization"] = optimizer_summary(selected)
        section["temporal"] = temporal_summary(selected, waves, size, epochs, starts.index(300)) if weighted else None
    if weighted:
        for sample, update in zip(series, updates, strict=True):
            sample["eligible_decisions_exact"] = update["temporal"]["eligible"]
            sample["late_weight_share"] = update["temporal"]["relative_late_weight"]
    return {"intervals": intervals, "rollouts": series}


def training_contrasts(training):
    result = {}
    pairs = [(arm, trial) for _, arm, trial in PAIRS]
    for name in ("1-41", "42-128", "129-256", "all"):
        def coverage(arms):
            rows = [training[arm]["intervals"][name] for arm in arms]
            return {
                "decisions": sum(row["transitions"] for row in rows),
                "at_or_after_wave_boundary_s": {
                    str(mark): sum(row["at_or_after_wave_boundary_s"][str(mark)]["decisions"] for row in rows)
                    for mark in THRESHOLDS},
                "late_weight_share": sum(
                    (row["temporal"]["late_weight_share"] * row["transitions"] if row["temporal"] is not None
                     else row["at_or_after_wave_boundary_s"]["300"]["decisions"]) for row in rows)
                / sum(row["transitions"] for row in rows),
            }

        reference, weighted = (coverage(arms) for arms in zip(*pairs, strict=True))
        result[name] = {
            "control": reference, "weighted": weighted,
            "paired_deltas_pp": {
                f"{trial}-{arm}": {
                    str(mark): 100 * (
                        training[trial]["intervals"][name]["at_or_after_wave_boundary_s"][str(mark)]["fraction"]
                        - training[arm]["intervals"][name]["at_or_after_wave_boundary_s"][str(mark)]["fraction"])
                    for mark in THRESHOLDS}
                for arm, trial in pairs},
        }
    return result


def curriculum_budget(natural_fraction, resets_from_bank=.20):
    # Cenários de orçamento com durações supostas, sem simular os estados.
    natural_s = 260
    planned = 256 * 2048
    forecasts = []
    for bank_seconds, late_seconds in ((75, 30), (100, 65)):
        time_natural = (1 - resets_from_bank) * natural_s
        time_bank = resets_from_bank * bank_seconds
        estimated_episodes = planned / 15 / (time_natural + time_bank)
        forecasts.append({"suffix_mean_s_assumption": bank_seconds, "suffix_late_mean_s_assumption": late_seconds,
                          "bank_transition_fraction_approx": time_bank / (time_natural + time_bank),
                          "late_transition_fraction_approx": (time_natural * natural_fraction
                                                               + resets_from_bank * late_seconds)
                          / (time_natural + time_bank),
                          "bank_resets_per_arm_approx": estimated_episodes * resets_from_bank})
    return {"natural_reset_fraction": 1 - resets_from_bank, "authentic_reset_fraction": resets_from_bank,
            "within_bank_by_band_fraction": {"120-180": .2, "180-240": .2, "240-300": .25,
                                            "300-360": .25, "360-487": .1},
            "decisions_per_arm": planned, "natural_episode_mean_s_assumption": natural_s,
            "observed_control_late_fraction": natural_fraction, "duration_scenarios": forecasts}


def behavior_groups(rows):
    series = vectors(rows)
    series["kills_per_minute"] = 60 * series["kills"] / series["time_s"]
    for key in ("distance_u", "displacement_u", "action_change_rate"):
        series[key] = np.array([r["defense"][key] for r in rows])
    series["idle_fraction"] = np.array([r["actions"].get("IDLE", 0) / r["decisions"] for r in rows])
    targets = ("time_s", "return", "xp_collected", "kills", "xp_per_minute", "kills_per_minute",
               "reach_300", "reach_315", "reach_360", "complete_horizon",
               "death_before_60_s", "death_before_120_s", "hp_lost", "early_damage_per_minute",
               "hp_60_unconditional", "hp_120_unconditional", "distance_u", "displacement_u",
               "action_change_rate", "idle_fraction", "blocked_decisions_per_100_commands")
    summary = {key: stats(series[key]) for key in targets}
    marks, phases, waves = {}, {}, {}
    for mark in (60, 120, 180, 240, 300, 315, 360, 420, 480, 487):
        hp = [r["defense"]["hp_marks"].get(str(mark), {}) for r in rows]
        marks[str(mark)] = {
            "alive_at_mark": stats([y["hp"] for y in hp if y.get("status") == "observed_alive"]),
            "unconditional": stats([y["unconditional_hp"] for y in hp if y.get("unconditional_hp") is not None]),
            "status": dict(Counter(y.get("status", "missing") for y in hp)),
        }
    for label, (start, end) in PHASES.items():
        parts = [r.get("phase_offense", {}).get(label) for r in rows]
        count = sum(part is not None for part in parts)
        exposed = sum(float(part["exposure_s"]) for part in parts if part)
        phases[label] = {"range_s": [start, end], "rows_with_offense": count,
                         "rows_exposed_with_offense": sum(part["exposure_s"] > 0 for part in parts if part),
                         "exposure_s_all_rows": sum(max(0.0, min(r["time_s"], end) - start) for r in rows),
                         "exposure_s_with_offense": exposed if count else None}
        for key in ("xp", "kills"):
            total = sum(part[key] for part in parts if part)
            phases[label].update({f"{key}_sum": total if count else None,
                                  f"{key}_per_exposed_minute_pooled": per_minute(total, exposed),
                                  f"{key}_per_exposed_minute_by_episode": stats(series[f"{label}_{key}_per_minute"])})
    for wave in rows[0]["waves"]:
        index = wave["wave"] - 1
        records = [r["defense"]["waves"][index] for r in rows if r["waves"][index]["exposure_s"] > 0]
        exposure = sum(rec["exposure_s"] for rec in records)
        damage = sum(rec["hp_lost"] for rec in records)
        waves[str(index + 1)] = {"start_s": wave["start_s"], "end_s": wave["end_s"],
                                 "exposed_episodes": len(records), "exposure_s": exposure, "damage": damage,
                                 "damage_per_exposed_minute_pooled": per_minute(damage, exposure)}
    moves = sum(r["movement_decisions"] for r in rows)
    blocks = {key: {"sum": sum(r[key] for r in rows), "per_100_commands": 100 * sum(r[key] for r in rows) / moves}
              for key in ("blocked_decisions", "partial_wall_steps", "full_wall_steps")}
    return {**summary, "hp_marks": marks, "phases": phases, "waves": waves,
            "movement_commands": moves, "blocks": blocks}, {
                key: series[key] for key in (*targets, *(f"{label}_{key}_per_minute" for label in PHASES
                                                         for key in ("xp", "kills")))}


def behavior_analysis(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row["panel"], row["mode"], row["sample"]
        if row["seed"] in groups[key]:
            raise ValueError("Partida com seed duplicada")
        groups[key][row["seed"]] = row
    panels = {}
    for panel, seeds in evaluation.PANELS.items():
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), (BOOTSTRAP_DRAWS, len(seeds)))
        for mode in ("deterministic", "stochastic"):
            samples, series, paired = {}, {}, {}
            for mark in evaluation.ANCHORS[panel]:
                for arm in COMPARED:
                    label = f"{arm}-{mark}"
                    episodes = groups[panel, mode, label]
                    if set(episodes) != set(seeds):
                        raise ValueError(f"Painel {panel}/{mode}/{label} incompatível")
                    samples[label], series[label] = behavior_groups([episodes[seed] for seed in seeds])
                pairs = [("A1", "C1"), ("A2", "C2"), ("C1", "C2")]
                for left, right in pairs:
                    paired[f"{right}-{left}/{mark}"] = evaluation.contrast(
                        series[f"{left}-{mark}"], series[f"{right}-{mark}"], draws)
                paired[f"C-A/{mark}"] = evaluation.aggregate_contrast(
                    [(series[f"A{n}-{mark}"], series[f"C{n}-{mark}"]) for n in (1, 2)], draws)
            panels[f"{panel}/{mode}"] = {"seeds": list(seeds), "samples": samples, "paired": paired}
    return panels


def read_evaluations(root, plan, digest, hashes, checkpoint_refs, poll):
    folder = root / "evaluation"
    ev_plan, ev_status, summary = (read_hashed(folder / f"{name}.json", hashes)
                                   for name in ("plan", "status", "summary"))
    ev_hash = hashes[(folder / "plan.json").as_posix()]
    if (ev_plan["training_plan_sha256"] != digest or ev_plan["settings"] != plan["evaluation"]["settings"]
            or summary["training_plan_sha256"] != digest or summary["evaluation_plan_sha256"] != ev_hash
            or ev_status["status"] != "completed" or ev_status["plan_sha256"] != ev_hash
            or ev_status["completed_new"] != len(ev_plan["tasks"])
            or set(plan["evaluation"]["reserved_unused"]) != set(range(3001, 3011))):
        raise ValueError(f"Plano de avaliação incompatível em {root}")
    merged = []
    arms = [arm for arm in plan["arms"] if arm in COMPARED]
    for panel, anchors in evaluation.ANCHORS.items():
        for mark in anchors:
            for arm in arms:
                sample = f"{arm}-{mark}"
                checkpoint = checkpoint_refs[arm][str(mark)]
                selection = ev_plan["selection"][sample]
                if (Path(selection["checkpoint"]).resolve() != Path(checkpoint["path"]).resolve()
                        or {Path(name).resolve(): digest for name, digest in selection["source_sha256"].items()}
                        != {Path(checkpoint["path"], name).resolve(): checkpoint[key]
                            for name, key in (("manifest.json", "manifest_sha256"), ("model.zip", "model_sha256"))}):
                    raise ValueError(f"A partida não corresponde ao checkpoint {sample}")
                for key, task in evaluation.tasks_for(panel, sample).items():
                    poll()
                    if ev_plan["tasks"][key] != task:
                        raise ValueError(f"Partida fora do protocolo: {key}")
                    path = folder / "episodes" / f"{key}.json"
                    hashes[path.as_posix()] = _file_digest(path)
                    merged.append(evaluation.read_episode(path, key, task, ev_hash))
    return merged, {"status": ev_status, "consistency": summary["consistency"], "decision": summary.get("decision")}


def read_hashed(path, hashes):
    data = path.read_bytes()
    hashes[path.as_posix()] = sha256(data).hexdigest()
    return json.loads(data)


def analyze(poll):
    hashes = {}
    plans = {root: read_hashed(root / "plan.json", hashes) for root in (CONTROL_RUN, LATE_RUN)}
    control, late = plans[CONTROL_RUN], plans[LATE_RUN]
    shared = ("runtime", "origin", "origin_sha256", "experiment", "effective_ppo", "scenario_sha256",
              "rollout_transitions", "publications", "parent_timesteps")
    if (any(control[key] != late[key] for key in shared) or control["runtime"] != runtime_versions()
            or late["original_progressive_plan_sha256"] != hashes[(CONTROL_RUN / "plan.json").as_posix()]
            or control["publications"] != [0, *sorted([41, *range(8, 257, 8)])]
            or control["experiment"]["encoder_version"] != 4):
        raise ValueError("Protocolos v4 arquivados incompatíveis")
    origin = read_checkpoint(Path(control["origin"]))
    for name, digest in control["origin_sha256"].items():
        path = origin.directory / name
        if _file_digest(path) != digest:
            raise ValueError("A origem do experimento diverge do plano")
        hashes[path.as_posix()] = digest
    if origin.manifest["scenario_sha256"] != control["scenario_sha256"]:
        raise ValueError("Cenário da origem diferente da bateria")
    trajectories, inventories, updates, train, proofs, refs, eval_rows, archive = [], {}, {}, {}, {}, {}, [], {}
    for root, plan in plans.items():
        digest = hashes[(root / "plan.json").as_posix()]
        status = read_hashed(root / "training-status.json", hashes)
        if status["status"] != "completed" or set(status["completed_arms"]) != set(plan["arms"]):
            raise ValueError(f"Treinamento incompleto em {root}")
        archive[root.name] = {"training_status": status}
        for arm in plan["arms"]:
            run = root / arm
            chain = (training_chain(root, arm, plan, digest, poll, complete=True) if root == LATE_RUN
                     else verified_checkpoints(run, arm, plan, digest, poll))
            monitor = read_hashed(run / "monitor.json", hashes)
            if ([p["rollout"] for _, p in chain] != plan["publications"] or monitor != read_status(run)
                    or monitor["status"] != "completed" or monitor["stop_reason"] != "transition_budget"
                    or monitor["latest"] != chain[-1][1]["reference"]):
                raise ValueError(f"Fronteiras incompletas em {run}")
            refs[arm] = {}
            for checkpoint, progress in chain:
                poll()
                number = progress["rollout"]
                directory = checkpoint.directory
                verified = {"manifest.json": _file_digest(directory / "manifest.json"),
                            "model.zip": checkpoint.manifest["model_sha256"],
                            CONTINUATION_FILE: checkpoint.manifest["continuation_sha256"]}
                hashes.update({(directory / name).as_posix(): value for name, value in verified.items()})
                refs[arm][str(number)] = {"path": directory.as_posix(), "step": checkpoint.manifest["timesteps"],
                                         "manifest_sha256": verified["manifest.json"],
                                         "model_sha256": verified["model.zip"],
                                         "continuation_sha256": verified[CONTINUATION_FILE]}
                trajectories.extend(read_boundary(checkpoint, arm, progress, digest, proofs))
            if arm in COMPARED:
                path = run / "updates.jsonl"
                raw = read_update_prefix(path, chain[-1][1], plan)
                have = sha256(raw).hexdigest()
                if _file_digest(path) != have:
                    raise ValueError(f"O log tem cauda além da publicação final em {run}")
                hashes[path.as_posix()] = have
                updates[arm] = [json.loads(line) for line in raw.splitlines()]
                manifests = {progress["rollout"]: cp.manifest for cp, progress in chain}
                train[arm] = training_analysis(updates[arm], manifests, plan, root == LATE_RUN)
            inventories[arm] = {"published_checkpoints": len(chain), "final": monitor["latest"]}
        rows, info = read_evaluations(root, plan, digest, hashes, refs, poll)
        eval_rows.extend(rows)
        archive[root.name]["evaluation"] = info
    prefix = {}
    for _, arm, trial in PAIRS:
        verified = late["controls"][trial]
        length = verified["unit_prefix_rollouts"]
        if (any(update_digest(updates[arm][i]) != verified["unit_update_sha256"][i] for i in range(length))
                or verified["arm"] != arm):
            raise ValueError(f"Prefixo de controle incompatível em {arm}")
        first = next(i for i, row in enumerate(updates[trial], 1) if row["temporal"]["eligible"])
        prefix[trial] = {"control": arm, "weight_neutral_prefix_verified": length, "first_eligible_rollout": first,
                         "first_update_digest_divergence": next(
                             (i for i, (a, b) in enumerate(zip(updates[arm], updates[trial], strict=True), 1)
                              if update_digest(a) != update_digest(b)), None)}
    for path, digest in hashes.items():
        poll()
        if _file_digest(Path(path)) != digest:
            raise ValueError(f"A fonte mudou durante a análise: {path}")
    contrasts = training_contrasts(train)
    baseline = contrasts["all"]["control"]
    return {
        "format_version": 1, "sources_unchanged": True, "sources_sha256": hashes,
        "scope": {"weighted_rollouts": 512, "control_rollouts": 512, "transitions_per_rollout": 2048,
                  "evaluations_read": len(eval_rows), "final_seeds_unused": list(range(3001, 3011)),
                  "new_games": 0, "new_rollouts": 0, "optimizer_updates": 0},
        "archive": archive, "origin": control["origin"], "scenario_sha256": control["scenario_sha256"],
        "effective_ppo": control["effective_ppo"], "training_reward": control["experiment"]["environment"]["reward"],
        "evaluation_reward": control["evaluation"]["settings"]["reward"], "prefix_equivalence": prefix,
        "training": train, "training_exposure_contrasts": contrasts, "behavior": behavior_analysis(eval_rows),
        "inventory": {**summarize_inventory(trajectories, proofs), "by_arm": inventories, "checkpoints": refs},
        "curriculum_budget_projection": curriculum_budget(baseline["at_or_after_wave_boundary_s"]["300"]
                                                          / baseline["decisions"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Novo JSON sob reports/ppo-policy-diagnostics/")
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(DIAGNOSTICS.resolve()) or output.suffix != ".json" or output.exists():
        parser.error("Escolha um novo arquivo JSON em reports/ppo-policy-diagnostics/")
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"A análise de pickle arquivado usa PYTHONHASHSEED={HASH_SEED}")
    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    start = perf_counter()
    with ExitStack() as locks:
        for run in (Path("../../../runs/rl-fresh-training"), RUN, CONTROL_RUN, LATE_RUN):
            locks.enter_context(writer_lock(run))
        require_live_csv(thermal)
        result = analyze(thermal.poll)
        thermal.poll()
        result["offline_seconds"] = perf_counter() - start
        result["thermal"] = thermal.summary()
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(output, result)
    print(f"{result['scope']['evaluations_read']} partidas, 1.024 rollouts e "
          f"{len(result['inventory']['states'])} estados conferidos em {result['offline_seconds']:.1f} s. {output}")


if __name__ == "__main__":
    main()
