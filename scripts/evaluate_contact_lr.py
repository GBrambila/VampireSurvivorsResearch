"""Compara F-best e os dois braços de rollout 2.048 no marco de 499.712 transições."""

import argparse
from dataclasses import replace
from itertools import combinations
from operator import itemgetter
from pathlib import Path

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from vs_sim.research.checkpoint import _file_digest, load_policy
from vs_sim.research.evaluate import INDEPENDENT_SEEDS, _stats, evaluate
from vs_sim.research.experiment import emit_report
from vs_sim.research.monitoring import writer_lock
from vs_sim.research.thermal import ThermalStop, add_thermal_arguments, thermal_from_args


SOURCE_STEP = 2_789_888
MILESTONE = 499_712
MODES = {"deterministic": "ppo", "stochastic": "ppo_stochastic"}
METRICS = ("time_s", "return", "xp_collected", "kills", "hp_lost", "level")


def _validate(source, control, reduced):
    if source.manifest["timesteps"] != SOURCE_STEP:
        raise ValueError(f"Use F-best no passo {SOURCE_STEP}: {source.directory}")
    source_hash = _file_digest(source.directory / "manifest.json")
    for checkpoint in (control, reduced):
        manifest = checkpoint.manifest
        transfer = manifest.get("contact_transfer", {})
        if (manifest["timesteps"] != SOURCE_STEP + MILESTONE or manifest.get("new_transitions") != MILESTONE
                or transfer.get("parent_model_sha256") != source.manifest["model_sha256"]
                or transfer.get("parent_manifest_sha256") != source_hash):
            raise ValueError(f"O checkpoint precisa corresponder ao marco e à origem F-best: {checkpoint.directory}")
    a, b = control.experiment, reduced.experiment
    comparable = replace(b, ppo=replace(b.ppo, transitions=a.ppo.transitions, learning_rate=a.ppo.learning_rate))
    layout = control.manifest["encoder"]
    legacy_layout = {**source.manifest["encoder"], "version": layout["version"],
                     "observation_contract": layout["observation_contract"]}
    if (not control.encoder.defensive_geometry or legacy_layout != layout or reduced.manifest["encoder"] != layout
            or control.manifest["scenario_sha256"] != reduced.manifest["scenario_sha256"]
            or a != comparable or a.ppo.learning_rate != 0.0001 or b.ppo.learning_rate != 0.00005
            or a.environment != source.experiment.environment or a.seeds != source.experiment.seeds):
        raise ValueError("Os checkpoints divergem da configuração pareada de contato e learning rate")
    seeds = a.seeds
    used = range(seeds.train_start, seeds.train_start + seeds.train_count)
    if any(seed in used or seed in (*seeds.development, *seeds.evaluation) for seed in INDEPENDENT_SEEDS):
        raise ValueError("O painel independente coincide com outra partição de seeds")


def _paired(left, right):
    left, right = (sorted(rows, key=itemgetter("seed")) for rows in (left, right))
    if any(tuple(row["seed"] for row in rows) != INDEPENDENT_SEEDS for rows in (left, right)):
        raise ValueError("Seeds independentes ausentes ou repetidas no contraste")
    episodes = [{"seed": a["seed"], **{metric: b[metric] - a[metric] for metric in METRICS}}
                for a, b in zip(left, right, strict=True)]
    return {"episodes": episodes, "summary": {metric: _stats([row[metric] for row in episodes]) for metric in METRICS}}


def compare(paths, thermal):
    thermal.poll()
    policies = {name: load_policy(path) for name, path in paths.items()}
    source = policies["F-best"].checkpoint
    control = policies["contact-v3-rollout2048"].checkpoint
    reduced = policies["contact-v3-rollout2048-lr005"].checkpoint
    _validate(source, control, reduced)
    results = {}
    for name, policy in policies.items():
        print(f"Avaliando {name}", flush=True)
        report = evaluate(control.config, control.experiment.environment, INDEPENDENT_SEEDS, references=(),
                          agent=policy.action, stochastic_agent=policy.stochastic_action, encoder=control.encoder,
                          poll=thermal.poll)
        results[name] = {mode: report["policies"][key] for mode, key in MODES.items()}
    comparisons = {}
    for left, right in combinations(results, 2):
        comparisons[f"{right}_minus_{left}"] = {
            mode: _paired(results[left][mode]["episodes"], results[right][mode]["episodes"]) for mode in MODES}
    return {"seeds": INDEPENDENT_SEEDS, "stochastic_seed_source": "episode_seed", "milestone_new_transitions": MILESTONE,
            "evaluation_scenario_sha256": control.manifest["scenario_sha256"], "encoder_version": control.encoder.version,
            "checkpoints": {name: {"path": str(policy.checkpoint.directory.resolve()), "timesteps": policy.model.num_timesteps,
                                   "model_sha256": policy.checkpoint.manifest["model_sha256"]}
                            for name, policy in policies.items()},
            "results": results, "paired_deltas": comparisons, "thermal": thermal.summary()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Checkout principal com a fila compartilhada")
    parser.add_argument("--f-best", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--lr005", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.no_thermal_monitor or args.output.exists():
        parser.error("A avaliação exige monitor térmico e arquivo de saída novo")
    if args.hwinfo_csv is None and args.thermal_sample is None:
        args.hwinfo_csv = args.project / "reports/rl-parallel/thermal-training.csv"
    args.require_thermal = True
    paths = {"F-best": args.f_best, "contact-v3-rollout2048": args.rollout, "contact-v3-rollout2048-lr005": args.lr005}
    try:
        thermal = thermal_from_args(args)
        with writer_lock(args.project / "runs/rl-fresh-training"):
            emit_report(compare(paths, thermal), args.output)
    except ThermalStop as exc:
        parser.exit(2, f"Avaliação interrompida ({exc}).\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Avaliação interrompida. {exc}\n")


if __name__ == "__main__":
    main()
