"""Avalia manualmente checkpoints da Bateria G em seeds independentes pareadas."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

import vs_sim
from vs_sim.config import parse_config, read_config_data
from vs_sim.research.checkpoint import _file_digest, _scenario_digest, load_checkpoint_model, read_checkpoint, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS, evaluate_policy_panel
from vs_sim.research.domain_randomization import ORIGINAL_PHYSICS
from vs_sim.research.evaluate import INDEPENDENT_SEEDS, _stats, add_episode_quantiles
from vs_sim.research.experiment import emit_report
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.thermal import ThermalStop, add_thermal_arguments, thermal_from_args
from stable_baselines3 import PPO

from .run_contact_training import BATTERY_G_PLAN, DEFAULT_PLAN, PROFILE, _experiment, battery_root, plan_source
from .summarize_battery_g import CONTRASTS, HISTORIES, evaluations


BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = 47071
MODES = tuple(INFERENCE_KEYS)
MATCHED = 499_712


def _selected(run, fallback, origin, limit, *, best, battery):
    rows, _ = evaluations(run, battery=battery)
    candidates = [(path, row) for path, row in rows if row["timesteps"] - origin <= limit]
    matches = [path for path, row in candidates if row["timesteps"] == origin + limit]
    if len(matches) != 1:
        raise ValueError(f"Checkpoint avaliado ausente ou ambíguo em {fallback}. Orçamento +{limit}")
    if best:
        return max(candidates, key=lambda entry: entry[1]["summary"]["return"]["mean"])[0]
    return matches[0]


def checkpoints(project, root, common, source, selection):
    origin = source.manifest["timesteps"]
    paths = {}
    specs = {}
    if selection != "historicos":
        for name, settings in common["arms"].items():
            target = MATCHED if selection == "marco-499712" else common["new_transitions"]
            specs[name] = {**common, **settings}
            paths[name] = _selected(root / name, name, origin, target, best=selection == "bests", battery=True)
    if selection in ("historicos", "marco-499712"):
        historical = json.loads(DEFAULT_PLAN.read_bytes())
        for name, arm in zip(HISTORIES, ("rollout", HISTORIES[1]), strict=True):
            specs[name] = {**historical, **historical["arms"][arm]}
            paths[name] = _selected(project / "runs/rl-infrastructure-v2" / name, name, origin, MATCHED,
                                    best=False, battery=False)
        if selection == "historicos":
            label = HISTORIES[1] + "-best"
            specs[label] = specs[HISTORIES[1]]
            paths[label] = _selected(project / "runs/rl-infrastructure-v2" / HISTORIES[1], label, origin, MATCHED,
                                     best=True, battery=False)
    scenario = read_config_data(PROFILE, contact_base=source.manifest["scenario"])
    reference = _experiment(source, {**common, **next(iter(common["arms"].values()))}, common["new_transitions"])
    result = {"F-best": source}
    for name, path in paths.items():
        checkpoint = read_checkpoint(path)
        manifest = checkpoint.manifest
        transfer = manifest.get("contact_transfer", {})
        experiment = checkpoint.experiment
        expected = _experiment(source, specs[name], experiment.ppo.transitions)
        expected = replace(expected, ppo=replace(expected.ppo, wall_seconds=experiment.ppo.wall_seconds))
        if (experiment != expected or manifest["scenario"] != scenario
                or manifest["encoder"] != reference.encoder().specification()
                or manifest["actions"] != source.manifest["actions"]
                or transfer.get("parent_manifest_sha256") != common["source_manifest_sha256"]
                or transfer.get("parent_model_sha256") != common["source_model_sha256"]
                or transfer.get("parent_timesteps") != origin or transfer.get("optimizer") != "preserve"):
            raise ValueError(f"Configuração incompatível com a comparação. {path}")
        result[name] = checkpoint
    return result, scenario, reference


def _protocol(scenario, reference, actions):
    package = Path(vs_sim.__file__).resolve().parent
    return json.loads(json.dumps({
        "version": 1, "scenario_sha256": _scenario_digest(scenario),
        "encoder": reference.encoder().specification(), "actions": actions, "settings": asdict(reference.environment),
        "enemy_physics": asdict(ORIGINAL_PHYSICS), "seeds": INDEPENDENT_SEEDS, "inference": MODES,
        "stochastic_rng": "torch.Generator CPU seeded per episode; torch.multinomial",
        "versions": runtime_versions(),
        "simulator_code_sha256": {path.relative_to(package).as_posix(): _file_digest(path)
                                  for path in sorted(package.rglob("*.py"))},
    }))


def _identity(checkpoint):
    return {"model_sha256": checkpoint.manifest["model_sha256"],
            "manifest_sha256": _file_digest(checkpoint.directory / "manifest.json")}


def _check_panel(results):
    for mode in MODES:
        rows = results[mode]["episodes"]
        if tuple(row["seed"] for row in rows) != INDEPENDENT_SEEDS:
            raise ValueError("Episódios independentes ausentes, repetidos ou fora de ordem")


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _cached(checkpoint, protocol, cache, evaluate):
    identity = _identity(checkpoint)
    key = {"protocol": protocol, "checkpoint": identity}
    path = cache / f"{_digest(key)}.json"
    if path.is_file():
        stored = json.loads(path.read_bytes())
        results = stored["results"]
        if stored["key"] != key or stored["results_sha256"] != _digest(results):
            raise ValueError(f"Proveniência inválida na avaliação arquivada. {path}")
        _check_panel(results)
        return results, str(path), True
    results = evaluate()
    _check_panel(results)
    atomic_json(path, {"key": key, "results": results, "results_sha256": _digest(results)})
    return results, str(path), False


def _metrics(row):
    result = {name: row[name] for name in ("time_s", "return", "xp_collected", "hp_remaining", "hp_lost")}
    result["completed_horizon"] = int(row["reached_horizon"])
    for seconds in (15, 30, 60, 90, 120):
        result[f"hp_{seconds}s_unconditional"] = row["defense"]["hp_marks"][str(seconds)]["unconditional_hp"]
    for wave in row["defense"]["waves"]:
        result[f"wave_{wave['wave']}_damage"] = wave["hp_lost"]
        result[f"wave_{wave['wave']}_exposure_s"] = wave["exposure_s"]
    return result


def paired(left, right, sample_indices):
    if any(tuple(row["seed"] for row in rows) != INDEPENDENT_SEEDS for rows in (left, right)):
        raise ValueError("O bootstrap exige a mesma ordem de seeds nos dois braços")
    episodes = []
    for a, b in zip(left, right, strict=True):
        baseline, current = _metrics(a), _metrics(b)
        episodes.append({"seed": a["seed"], **{key: current[key] - value if value is not None
                         and current[key] is not None else None for key, value in baseline.items()}})
    summary = {}
    for key in (field for field in episodes[0] if field != "seed"):
        values = [row[key] for row in episodes]
        if any(value is None for value in values):
            summary[key] = {"n": sum(value is not None for value in values), "ci95_mean": None}
            continue
        data = np.asarray(values, dtype=np.float64)
        resampled_means = data[sample_indices].mean(axis=1)
        summary[key] = {**_stats(values), "n": len(values), "fraction_positive": float((data > 0).mean()),
                        "fraction_tied": float((data == 0).mean()),
                        "ci95_mean": np.quantile(resampled_means, (0.025, 0.975)).tolist()}
    return {"seed_deltas": episodes, "summary": summary}


def comparison(selected, scenario, reference, thermal, cache, jobs):
    config, encoder = parse_config(scenario), reference.encoder()
    protocol = _protocol(scenario, reference, selected["F-best"].manifest["actions"])
    cache.mkdir(parents=True, exist_ok=True)
    results, manifests = {}, {}
    wall = perf_counter()
    for name, checkpoint in selected.items():
        thermal.poll()

        def run():
            model = load_checkpoint_model(checkpoint, PPO)
            result = evaluate_policy_panel(model.policy, config, reference.environment, INDEPENDENT_SEEDS,
                                           encoder, jobs, thermal.poll, modes=MODES)
            for row in result["policies"].values():
                add_episode_quantiles(row)
            return {mode: result["policies"][key] for mode, key in INFERENCE_KEYS.items()}

        print(f"Avaliando ou conferindo cache de {name}", flush=True)
        rows, file, reused = _cached(checkpoint, protocol, cache, run)
        results[name] = rows
        manifests[name] = {**_identity(checkpoint), "checkpoint": str(checkpoint.directory),
                           "timesteps": checkpoint.manifest["timesteps"],
                           "new_transitions": checkpoint.manifest.get("new_transitions", 0),
                           "episode_file": file, "reused": reused}
    sample_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(INDEPENDENT_SEEDS), size=(BOOTSTRAP_REPETITIONS, len(INDEPENDENT_SEEDS)))
    labels = {name.split("-")[0] if name.startswith("G") else name: name for name in selected}
    contrasts = [("F-best", name) for name in selected if name != "F-best"]
    for a, b, _ in CONTRASTS:
        if a in labels and b in labels and manifests[labels[a]]["new_transitions"] == manifests[labels[b]]["new_transitions"]:
            contrasts.append((labels[a], labels[b]))
    return {"protocol": protocol, "policies": manifests, "results": results,
            "bootstrap": {"repetitions": BOOTSTRAP_REPETITIONS, "seed": BOOTSTRAP_SEED, "unit": "paired_episode_seed"},
            "contrasts": [{"left": a, "right": b, "right_minus_left": {
                mode: paired(results[a][mode]["episodes"], results[b][mode]["episodes"], sample_indices)
                for mode in MODES}} for a, b in contrasts],
            "evaluated_episodes": len(MODES) * len(INDEPENDENT_SEEDS) * sum(not row["reused"] for row in manifests.values()),
            "wall_seconds": perf_counter() - wall, "thermal": thermal.summary()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=BATTERY_G_PLAN)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--set", choices=("finais", "bests", "historicos", "marco-499712"), required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Verifica checkpoints e imprime a seleção")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.no_thermal_monitor or args.thermal_sample is not None or (not args.dry_run and args.output.exists()):
        parser.error("A avaliação exige o CSV do HWiNFO e destino novo")
    args.project = args.project.resolve()
    args.require_thermal = True
    args.hwinfo_csv = args.hwinfo_csv or args.project / "reports/rl-parallel/thermal-training.csv"
    try:
        thermal = thermal_from_args(args)
        thermal.poll()
        common = json.loads(args.plan.read_bytes())
        root = args.output_root or battery_root(common)
        if args.dry_run:
            source = plan_source(args.project, common)
            selected, _, _ = checkpoints(args.project, root, common, source, args.set)
            print(json.dumps({name: str(cp.directory) for name, cp in selected.items()}, ensure_ascii=False, indent=2))
            return
        with writer_lock(args.project / "runs/rl-fresh-training"):
            source = plan_source(args.project, common)
            selected, scenario, reference = checkpoints(args.project, root, common, source, args.set)
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            result = comparison(selected, scenario, reference, thermal, root / "independent-cache", args.jobs)
            emit_report({"selection": args.set, **result}, args.output)
    except ThermalStop as exc:
        parser.exit(2, f"Avaliação interrompida ({exc}).\n")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Avaliação interrompida. {exc}\n")


if __name__ == "__main__":
    main()
