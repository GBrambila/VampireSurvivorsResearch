"""Consolide as auditorias, ablações e sondagens em um resumo reproduzível."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from . import diagnose_survival as survival
from . import diagnose_survival_v2 as history
from . import representation_dataset as dataset
from . import representation_geometry as geom
from . import representation_probes as probes
from .diagnose_ppo import file_sha256, stats
from vs_sim.research.episode import Episode
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args


def _read(path):
    return json.loads(path.read_bytes())


def _statistics_across_initializations(entries):
    fields = ("auroc", "auprc", "recall", "precision", "specificity", "false_negative_rate",
              "false_omission_rate", "brier", "ece_10", "hp_mae", "hp_mae_positive",
              "safe_when_possible", "safe_when_mixed", "selected_loss_hp")
    reports = {}
    for group, results in entries[0]["metrics"].items():
        reports[group] = {"states": results["states"]}
        for target in ("damage", "contact"):
            if target not in results:
                continue
            target_reports = {}
            for name in fields:
                values = [run["metrics"][group][target].get(name) for run in entries]
                known = [value for value in values if value is not None]
                if known:
                    target_reports[name] = {"mean": float(np.mean(known)), "min": min(known), "max": max(known),
                                            "init_sd": float(np.std(known, ddof=1)) if len(known) > 1 else None}
            reports[group][target] = target_reports
    return {"parameters": entries[0]["new_parameters"], "n_initializations": len(entries), "metrics": reports,
            "latency_batch_1_median_us": stats([run["latency_us"]["1"]["median"] for run in entries]),
            "latency_batch_32_median_us": stats([run["latency_us"]["32"]["median"] for run in entries]),
            "total_fit_s": sum(run["wall_seconds"] for run in entries),
            "paired_transfer": {factor: {key: stats([run["paired_transfer"][factor][key] for run in entries
                                                      if run["paired_transfer"][factor][key] is not None])
                                         for key in values}
                                for factor, values in entries[0]["paired_transfer"].items()}}


def _measure_cost(meta, rows, arrays, poll):
    cp = meta["checkpoints"]["v2-best"]
    loaded = history._initialize_policy(Path(cp["directory"]))
    encoder, policy = loaded.checkpoint.encoder, loaded.model.policy
    sources = sorted({row["seed"] for row in rows if row["source"] == "v2-best" and row["split"] == "external"})
    results = []
    for seed in sources[:3]:
        cohort = [(i, row) for i, row in enumerate(rows) if row["source"] == "v2-best" and row["seed"] == seed]
        selection = {row["i"]: (i, row) for i, row in
                     (min(cohort, key=lambda item: abs(item[1]["time_s"] - time)) for time in (8, 24, 48, 62, 76, 90))}
        mode = cohort[0][1]["mode"]
        rng = None if mode == "deterministic" else torch.Generator(device="cpu").manual_seed(seed)
        ep = Episode(loaded.config, loaded.experiment.environment, seed=seed)
        while ep.termination is None and ep.decisions <= max(selection):
            if ep.decisions % 32 == 0:
                poll()
            observation = ep.observe()
            vector = encoder.encode(observation)
            action, _ = survival._infer(policy, vector, rng)
            if ep.decisions in selection:
                i, row = selection[ep.decisions]
                if not np.array_equal(vector, arrays["vector"][i]):
                    raise ValueError("A observação da bancada diverge do estado amostrado")
                began = perf_counter()
                outcomes, valid = dataset._measure(ep, None)
                elapsed = perf_counter() - began
                if not valid or not np.array_equal(np.array([o["hp_lost"] for o in outcomes], dtype=np.float32),
                                                   arrays["loss"][i]):
                    raise ValueError("Os rótulos da bancada divergem dos rótulos do dataset")
                repeats = 24
                began = perf_counter()
                for _ in range(repeats):
                    geom.geometry(observation, encoder)
                results.append({"key": row["key"], "wave": row["wave"], "enemy_count": row["enemies"],
                                "density_1u": row["density_1u"], "nine_actions_ms": elapsed * 1e3,
                                "geometry_us": (perf_counter() - began) * 1e6 / repeats})
            ep.step(action)
    if history._inference_hashes(loaded) != cp["in_memory"]:
        raise ValueError("O modelo da bancada foi alterado")
    return {"samples": results, "nine_actions_ms": stats([r["nine_actions_ms"] for r in results]),
            "geometry_us": stats([r["geometry_us"] for r in results]),
            "by_wave_nine_actions_ms": {str(wave): stats([r["nine_actions_ms"] for r in results if r["wave"] == wave])
                                        for wave in (1, 2)}}


def _short_summary(rows):
    table = {}
    for row in rows:
        key = f"wave{row['wave']}/{row['mode']}"
        counts = table.setdefault(key, Counter())
        immediate = {i for i, r in enumerate(row["fixed_4_ticks"]) if r["hp_lost"] <= survival.EPS and not r["death"]}
        short = {i for i, r in enumerate(row["policy_24_ticks"]) if r["hp_lost"] <= survival.EPS and not r["death"]}
        counts.update({"states": 1, "any_safe_4": bool(immediate), "any_safe_24": bool(short),
                       "safe_after_4_risky_after_24": len(immediate - short), "actions_safe_after_4": len(immediate),
                       "safe_after_4_and_24": len(immediate & short)})
    return {group: dict(values) for group, values in table.items()}


def summarize(output, thermal):
    pilot = _read(output / "pilot-metadata.json")
    meta = _read(output / "dataset-metadata.json")
    supervised = _read(output / "dataset-probes.json")
    ablations = _read(output / "dataset-ablations.json")
    audit = _read(output / "dataset-audit.json")
    for source in (pilot, meta):
        history._verify_artifacts({(output / name).as_posix(): file["sha256"] for name, file in source["files"].items()})
    rows, arrays, _ = dataset.read_panel(output / "dataset.npz")
    variants, variant_arrays, _ = dataset.read_panel(output / "dataset-transfer.npz")
    partitions = dataset.check_partitions(rows, variants)
    short = _read(output / "dataset-short.json")
    if not all(np.isfinite(array).all() for array in (*arrays.values(), *variant_arrays.values())):
        raise ValueError("Valores não finitos nos painéis")
    counterfactuals = _measure_cost(meta, rows, arrays, thermal.poll)
    history._verify_artifacts(meta["historical_hashes"])
    models = {name: _statistics_across_initializations([supervised["models"][f"{name}/{seed}"]
              for seed in supervised["init_seeds"]]) for name in probes.ARCHITECTURES}
    summary = {
        "checkpoints": meta["checkpoints"], "scenario_sha256": meta["scenario_sha256"], "seed_partitions": partitions,
        "reserved_seeds_unused": meta["seed_audit"]["reserved_unused"], "archived_states_verified": meta["archived_states"],
        "coverage_audit": {"source": audit["live_source"], "simulator_states": audit["simulator"]["states"],
                           "game_states": audit["game"]["states"]},
        "dataset": {"states": len(rows), "variants": len(variants), "uniform": meta["population_uniform"],
                    "selected": meta["selected"], "labelled_candidates_pilot": pilot["new_candidates"],
                    "new_labelled_candidates_extension": meta["new_candidates"], "exclusions": meta["exclusions"],
                    "partition_counts": {split: len(seeds) for split, seeds in partitions.items()},
                    "geometric_contact_all_nine": int(arrays["contact"].all(axis=1).sum()),
                    "geometric_contact_none": int((~arrays["contact"]).all(axis=1).sum()),
                    "loss_without_geometric_contact": int(((arrays["loss"] > survival.EPS) & ~arrays["contact"]).sum()),
                    "transfer_by_factor": dict(Counter(r["factor"] for r in variants)), "short": _short_summary(short),
                    "selection": {"maximum_source_time_s": dataset.MAX_TIME_S, "uniform_per_episode": dataset.UNIFORM_CAP,
                                  "gap_bands_u": dataset.GAP_LIMITS, "reservoir_caps_per_wave": dataset.BAND_CAPS,
                                  "density_radius_u": dataset.DENSITY_U}},
        "benchmarks": {"pilot_seconds": pilot["seconds"], "extension_seconds": meta["seconds"],
                       "ablation_seconds": ablations["ablation_seconds"], "audit_read_seconds": audit["seconds"],
                       "ablations_with_episodes_seconds": ablations["seconds"], "supervised_seconds": supervised["seconds"],
                       "pilot_parent_peak_rss_bytes": pilot["peak_rss_bytes"],
                       "extension_parent_peak_rss_bytes": meta["peak_rss_bytes"],
                       "extension_worker_peak_rss_bytes": {k: v["peak_rss_bytes"] for k, v in meta["workers"].items()},
                       "supervised_peak_rss_bytes": supervised["peak_rss_bytes"], "cost": counterfactuals,
                       "temperature": {name: value["thermal"] for name, value in
                                       (("pilot", pilot), ("extension", meta), ("ablation", ablations),
                                        ("supervised", supervised))}},
        "ablation_metrics": {label: {edit: {group: values[group] for group in ("validation", "test", "external")}
                             for edit, values in metrics.items()} for label, metrics in ablations["metrics"].items()},
        "episode_selection": ablations["selected"],
        "paired_episodes": {label: value["paired_deltas"] for label, value in ablations["paired_episodes"].items()},
        "supervised": models, "paired_supervised": supervised["comparisons"],
        "frozen": {name: {group: value["metrics"][group] for group in ("test", "external", "transfer")}
                   for name, value in supervised["frozen"].items()},
        "references": {name: {group: value[group] for group in ("test", "external", "transfer")}
                       for name, value in supervised["references"].items()},
        "historical_artifacts_unchanged": True,
        "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
                      for p in sorted(output.iterdir()) if p.is_file() and p.suffix in (".json", ".npz")
                      and p.name not in ("summary.json", "verification.json")},
    }
    history._write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=dataset.OUTPUT)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    summarize(args.output, thermal_from_args(args))


if __name__ == "__main__":
    main()
