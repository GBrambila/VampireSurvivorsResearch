"""Contrastes e exposição da Parte 3.4 a partir das publicações concluídas."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from math import isclose, sqrt
from pathlib import Path
import pickle
import zlib

import numpy as np

from vs_sim.config import read_config_data
from vs_sim.research.checkpoint import CONTINUATION_FILE, _scenario_digest
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.experiment import Experiment

from . import ppo_progressive_evaluation as evaluation
from .confirm_ppo_hybrids import paired_summary
from .diagnose_ppo_late_analysis import optimizer_summary, threshold_summary
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, interval
from .ppo_continuation_inventory import boundary_arrays, verify_rng
from .ppo_learning_experience import INTERVALS, epoch_counts, per_minute, stats


TIMES = (300, 315, 360, 487)
MARKS = (15, 30, 45, 60, 90, 120, 180, 240, 300, 315, 360, 420, 456.07, 480, 487)
SAMPLES = ("origin", "D1-128", "D1-256", "D2-128", "D2-256")
EPS = 1e-8


def validate_return(row, reward):
    terms = row["reward_components"]
    expected = {"survival": reward["survival_per_second"] * row["time_s"],
                "xp": reward["raw_xp"] * row["xp_collected"],
                "death": -reward["death_penalty"] * (row["termination"] == "death")}
    if (set(terms) != {*expected, "hp_potential"} or reward["xp_by_level"]
            or any(not isclose(terms[k], v, abs_tol=EPS) for k, v in expected.items())
            or not isclose(sum(terms.values()), row["return"], abs_tol=EPS)):
        raise ValueError("Retorno episódico incompatível com a recompensa de avaliação")


def standalone_episodes(raw, sample, checkpoint, selection, settings):
    """Confere a identidade publicada e mapeia somente observações registradas."""
    manifest = checkpoint.manifest
    hashes = {Path(path).name: value for path, value in selection["source_sha256"].items()}
    expected = EpisodeSettings.from_dict(settings)
    actual = EpisodeSettings.from_dict(raw["settings"])
    override = Experiment.read(Path(raw["evaluation_experiment"])).environment
    seeds = evaluation.PANELS["complementary"]
    if (Path(raw["checkpoint"]).resolve() != checkpoint.directory.resolve()
            or raw["checkpoint_manifest_sha256"] != hashes["manifest.json"]
            or raw["checkpoint_model_sha256"] != hashes["model.zip"]
            or raw["checkpoint_model_sha256"] != manifest["model_sha256"]
            or raw["scenario_sha256"] != manifest["scenario_sha256"]
            or _scenario_digest(read_config_data(Path(raw["profile"]))) != raw["scenario_sha256"]
            or actual != replace(expected, defense_hp_marks_s=override.defense_hp_marks_s)
            or not set(actual.defense_hp_marks_s) <= set(expected.defense_hp_marks_s)
            or (override.horizon_s, override.reward, override.defense_metrics) != (
                actual.horizon_s, actual.reward, actual.defense_metrics)
            or raw["split"] != "independent" or raw["inference"] != "both" or raw["jobs"] != 4
            or raw["stochastic_seed_source"] != "episode_seed" or tuple(raw["seeds"]) != seeds
            or set(raw["policies"]) != set(INFERENCE_KEYS.values())):
        raise ValueError(f"Protocolo complementar avulso incompatível em {sample}")
    waves = [(wave.start, wave.end) for wave in checkpoint.config.waves]
    results = []
    for mode, key in INFERENCE_KEYS.items():
        episodes = raw["policies"][key]["episodes"]
        if tuple(row["seed"] for row in episodes) != seeds:
            raise ValueError(f"A lista efetiva de seeds diverge em {sample}/{mode}")
        for row in episodes:
            if (tuple(map(float, row["defense"]["hp_marks"])) != actual.defense_hp_marks_s
                    or (row["termination"] == "horizon") != row["reached_horizon"]):
                raise ValueError(f"Métricas avulsas incompatíveis em {sample}/{mode}/{row['seed']}")
            validate_return(row, settings["reward"])
            task = dict(panel="complementary", mode=mode, seed=row["seed"], sample=sample)
            results.append(evaluation.episode_row(row, task, waves, actual.horizon_s,
                                                  "standalone-128", row["wall_seconds"]))
    return results, {"settings": asdict(actual), "seeds": list(seeds), "modes": list(INFERENCE_KEYS),
                     "missing_hp_marks": sorted(set(expected.defense_hp_marks_s) - set(actual.defense_hp_marks_s)),
                     "worker_cpu_seconds": raw["worker_cpu_seconds"],
                     "worker_peak_rss_bytes_sum": raw["sum_worker_peak_rss_bytes"]}


def episode_scalars(row):
    values = evaluation.scalars(row)
    time = row["time_s"]
    defense = row.get("defense") or {}
    values.update(kills_per_minute=per_minute(row["kills"], time),
                  early_damage_per_minute=per_minute(values["wave_1_damage"] + values["wave_2_damage"], min(time, 120))
                  if defense else None)
    for mark in TIMES:
        values[f"reach_{mark}"] = time >= mark - EPS
    for mark in (60, 90, 120, 180):
        values[f"death_before_{mark}_s"] = row["termination"] == "death" and time < mark - EPS
    marks = {float(mark): hp for mark, hp in defense.get("hp_marks", {}).items()}
    for mark in MARKS:
        hp = marks.get(mark, {})
        values[f"hp_{mark}_unconditional"] = hp.get("unconditional_hp")
        values[f"hp_{mark}_survivors"] = hp.get("hp") if hp.get("status") == "observed_alive" else None
    for phase in ("early", "middle", "late"):
        part = (row.get("phase_offense") or {}).get(phase)
        for key in ("xp", "kills"):
            values[f"{phase}_{key}_per_minute"] = per_minute(part[key], part["exposure_s"]) if part else None
    return values


def paired_metrics(before, after, draws):
    metrics = {key: paired_summary(after[key] - baseline, draws) for key, baseline in before.items()}
    base, trial = before["time_s"], after["time_s"]
    for quantile in (.05, .10):
        bootstrap = np.quantile(trial[draws], quantile, axis=1) - np.quantile(base[draws], quantile, axis=1)
        metrics[f"survival_p{int(quantile * 100):02d}"] = {
            "n": len(base), "delta": float(np.quantile(trial, quantile) - np.quantile(base, quantile)),
            "ci95": interval(bootstrap)}
    return metrics


def consolidate_panels(rows, poll):
    indexed = {(row["panel"], row["mode"], row["sample"], row["seed"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Partida duplicada na consolidação")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    panels = {}
    for panel, seeds in evaluation.PANELS.items():
        panels[panel] = {}
        for mode in INFERENCE_KEYS:
            poll()
            vectors = {}
            for sample in SAMPLES:
                values = [episode_scalars(indexed[panel, mode, sample, seed]) for seed in seeds]
                vectors[sample] = {key: np.asarray([row[key] for row in values], dtype=np.float64) for key in values[0]}
            comparisons = [("origin", arm) for arm in SAMPLES[1:]]
            comparisons += [(f"{arm}-128", f"{arm}-256") for arm in ("D1", "D2")]
            comparisons += [(f"D1-{mark}", f"D2-{mark}") for mark in (128, 256)]
            draws = rng.integers(len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
            panels[panel][mode] = {
                "seeds": list(seeds), "metrics": {sample: {key: stats(value) for key, value in vec.items()}
                                                  for sample, vec in vectors.items()},
                "paired": {f"{after}_minus_{before}": paired_metrics(vectors[before], vectors[after], draws)
                           for before, after in comparisons},
            }
    return panels


def pooled_advantage(parts):
    n = sum(row["decisions"] for row in parts)
    if not n:
        return {"n": 0}
    mean = sum(row["decisions"] * row["advantage"]["mean"] for row in parts if row["decisions"]) / n
    variance, positive = 0.0, 0
    for row in parts:
        if row["decisions"]:
            adv = row["advantage"]
            variance += row["decisions"] * (adv["std"]**2 + (adv["mean"] - mean)**2)
            positive += round(row["decisions"] * adv["positive_fraction"])
    return {"n": n, "mean": mean, "std": sqrt(variance / n), "positive": positive, "nonpositive": n - positive}


def reset_key(row):
    return (row["worker"], row["reset"])


def worker_clocks(checkpoint, arm, digest):
    archived = pickle.loads(zlib.decompress((checkpoint.directory / CONTINUATION_FILE).read_bytes()))
    execution = checkpoint.manifest["training_execution"]["curriculum"]["workers"]
    if ((archived["plan_sha256"], archived["arm"], archived["step"]) !=
            (digest, arm, checkpoint.manifest["timesteps"]) or len(archived["workers"]) != len(execution)):
        raise ValueError("Fronteira de continuidade incompatível")
    verify_rng(archived["rng"])
    if (archived["action_rng"] is None) != (arm == "D1"):
        raise ValueError("Estado do RNG de ações incompatível com o stream")
    tensors, _ = boundary_arrays(checkpoint, len(execution))
    clocks = []
    for payload, published, tensor in zip(archived["workers"], execution, tensors, strict=True):
        env, rng = pickle.loads(payload)
        verify_rng(rng)
        episode = env.unwrapped.episode
        current = env.env.current
        if (env.env.curriculum_progress != published or current["seed"] != episode.sim.seed
                or not np.array_equal(checkpoint.encoder.encode(episode.observe()), tensor)):
            raise ValueError("Reset ativo, seed ou observação não coincide com a fronteira publicada")
        clocks.append((current, episode.sim.t))
    return clocks


def episode_spans(completions, before, after):
    """Interseções de durações arquivadas com o intervalo. Não reconstitui decisões."""
    starts = {reset_key(row): instant for row, instant in before}
    endings = [(row["reset"], row["absolute_time_s"]) for row in completions] + after
    if len({reset_key(row) for row, _ in endings}) != len(endings):
        raise ValueError("Términos e episódios ativos se sobrepõem")
    spans = [(row, starts.get(reset_key(row), row["absolute_start_s"]), end) for row, end in endings]
    if any(end < start - EPS for _, start, end in spans):
        raise ValueError("Relógio de episódio retrocedeu dentro da janela")
    return spans


def concentration(spans, threshold):
    parts, workers, states = {}, Counter(), Counter()
    for row, start, end in spans:
        elapsed = end - max(start, threshold)
        if elapsed > EPS:
            parts[f"{row['worker']}/{row['reset']}"] = elapsed
            workers[row["worker"]] += elapsed
            if row["state"] is not None:
                states[row["state"]] += elapsed
    ordered = sorted(parts.values(), reverse=True)
    total = sum(ordered)
    return {"episode_time_s": parts, "time_s_by_worker": dict(workers), "restored_time_s_by_state": dict(states),
            "episodes": len(parts), "exposure_s": total, "top_episode_share": ordered[0] / total if total else None,
            "top_five_share": sum(ordered[:5]) / total if total else None,
            "effective_episodes": total**2 / sum(s**2 for s in ordered) if total else None}


def curriculum_interval(rows, counts, waves, before, after):
    blocks = [row["curriculum"] for row in rows]
    resets = [row for block in blocks for row in block["resets"]]
    finished = [row for block in blocks for row in block["completions"]]
    spans = episode_spans(finished, before, after)
    groups = defaultdict(list)
    for block in blocks:
        for key, stats_row in block["strata"].items():
            groups[key].append(stats_row)
    strata = {}
    for key, parts in sorted(groups.items()):
        totals = {field: sum(row[field] for row in parts) for field in ("decisions", "exposure_s", "xp", "kills", "hp_lost")}
        strata[key] = {**totals, "advantage": pooled_advantage(parts),
                       **{f"{k}_per_minute": per_minute(totals[k], totals["exposure_s"]) for k in ("xp", "kills", "hp_lost")}}
    for kind in ("natural", "restored"):
        for domain in ("nominal", "randomized"):
            for i, wave in enumerate(waves, 1):
                by_episode = sum(max(0.0, min(end, wave["end"]) - max(start, wave["start"]))
                                 for row, start, end in spans if row["domain"] == domain
                                 and (row["state"] is not None) == (kind == "restored"))
                if not isclose(by_episode, strata.get(f"{kind}/{domain}/{i}", {}).get("exposure_s", 0), abs_tol=1e-6):
                    raise ValueError("A exposição dos episódios diverge dos segundos por onda")
    starts = [wave["start"] for wave in waves]
    thresholds = threshold_summary(counts, starts)
    for mark, info in thresholds.items():
        index = starts.index(int(mark)) + 1
        for kind in ("natural", "restored"):
            info[kind] = sum(row["decisions"] for key, row in strata.items()
                             if key.startswith(kind + "/") and int(key.rsplit("/", 1)[-1]) >= index)
        info["concentration"] = concentration(spans, int(mark))
    restore = [r for r in resets if r["state"] is not None]
    time = sum(row["exposure_s"] for row in strata.values())
    decisions = int(counts.sum())
    completion_stats = {}
    for kind in ("natural", "restored"):
        group = [r for r in finished if (r["reset"]["state"] is not None) == (kind == "restored")]
        completion_stats[kind] = {"endings": dict(Counter(r["termination"] for r in group)),
                                  **{key: stats([r[key] for r in group]) for key in (
                                      "time_s", "absolute_time_s", "xp_collected", "kills", "hp_lost", "return",
                                      "xp_per_minute", "kills_per_minute")},
                                  "hp_initial": stats([r["reset"]["hp_initial"] for r in group]),
                                  "reach": {str(t): stats([bool(r["reach"][str(t)]) for r in group
                                                            if r["reach"][str(t)] is not None]) for t in TIMES}}
    return {"rollouts": len(rows), "transitions": decisions, "exposure_s": time, "strata": strata,
            "at_or_after_wave_boundary_s": thresholds,
            "restored_decisions": sum(block["restored_decisions"] for block in blocks),
            "decisions_by_domain": {name: sum(r["decisions"] for k, r in strata.items() if k.split("/")[1] == name)
                                    for name in ("nominal", "randomized")},
            "resets": len(resets), "restored_resets": len(restore),
            "resets_by_band_and_domain": dict(Counter(f"{r['band']}/{r['domain']}" for r in resets)),
            "state_uses": dict(Counter(r["state"] for r in restore)),
            "restored_seed_uses": dict(Counter(r["seed"] for r in restore)),
            "natural_seed_uses": dict(Counter(r["seed"] for r in resets if r["state"] is None)),
            "restored_trajectory_uses": dict(Counter("/".join(map(str, r["source_trajectory"])) for r in restore)),
            "restored_resets_log": restore, "completions": completion_stats,
            "collection_seconds": sum(r["collection_seconds"] for r in blocks),
            "instrumentation_seconds": sum(r["instrumentation_seconds"] for r in blocks),
            "restoration_latency_s": stats([r["seconds"] for r in restore]),
            "optimization": optimizer_summary(rows), "normalized_advantage": None}


def curriculum_training(rows, checkpoints, arm, plan, digest, poll):
    waves = checkpoints[0].manifest["scenario"]["waves"]
    size, epochs, batch = plan["rollout_transitions"], plan["epochs"], plan["effective_ppo"]["batch_size"]
    counts = np.stack([epoch_counts(row, transitions=size, batch_size=batch, epochs=epochs, waves=len(waves))
                       for row in rows])
    series = []
    for i, (row, total) in enumerate(zip(rows, counts, strict=True), 1):
        entry = row["curriculum"]
        source = Counter()
        for key, value in entry["strata"].items():
            source[int(key.rsplit("/", 1)[-1])] += value["decisions"]
        if [source[j] for j in range(1, len(waves) + 1)] != total[:len(waves)].tolist():
            raise ValueError(f"As quatro épocas e a coleta divergem nas ondas de {arm}/{i}")
        series.append({"rollout": i, "occupation_by_wave": (total[:len(waves)] / size).tolist(),
                       "varied_fraction": float(total[-1] / size), "restored_fraction": entry["restored_fraction"],
                       "approx_kl": row["approx_kl"], "entropy": row["entropy"]})
    clocks = {i: worker_clocks(checkpoints[i], arm, digest) for i in (0, 41, 128, 256)}
    intervals = {}
    for start, end in (*INTERVALS, (0, len(rows))):
        poll()
        label = "all" if end - start == len(rows) else f"{start + 1}-{end}"
        intervals[label] = curriculum_interval(rows[start:end], counts[start:end, :len(waves)],
                                                waves, clocks[start], clocks[end])
    return {"rollouts": series, "intervals": intervals}
