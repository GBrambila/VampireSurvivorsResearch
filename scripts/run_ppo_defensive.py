"""Preparação, treino e avaliação isolados do único braço DEF-V1."""

import argparse
from dataclasses import asdict, replace
from functools import partial
import os
from pathlib import Path
import sys

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from vs_sim.research.checkpoint import _file_digest, load_checkpoint_model, read_checkpoint, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.monitoring import atomic_json, read_status, writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop

from . import ppo_progressive_evaluation as evaluation
from .diagnose_ppo_behavior import set_torch_runtime
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, read_json
from .ppo_curriculum_analysis_data import episode_scalars, paired_metrics, validate_return
from .ppo_defensive_reward import DefensiveWorker
from .ppo_late_protocol import CONTROL_RUN, checkpoint_hashes, verify_control_code
from .ppo_learning_experience import stats
from .ppo_preference_protocol import archived_episodes, verify_sources
from .ppo_progressive_training import ProgressivePPO, has_attempt, json_value, read_update_prefix, train_arm, verified_checkpoints
from .ppo_selective_updates import training_state
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import (DIAGNOSTICS, GIB, HASH_SEED, PARENT, PREFIX, RUN, check_space,
                                  code_hashes, lock_check, require_live_csv, train_all, use_plan)
from .run_ppo_selective_experiment import checkpoint_dir, file_hashes


ARM = "DEF-V1"
OUTPUT = Path("runs/ppo-experiments/v4-def-v1")
CONFIG = Path("config/ppo-def-v1.json")
CONTROL = "A1-041"
TERMINAL = f"{ARM}-041"
MIN_RATIO = .80
METRICS = ("hp_60_unconditional", "hp_120_unconditional", "hp_lost", "death_before_60_s", "death_before_120_s",
           "time_s", "xp_per_minute", "kills_per_minute")


def prepare(poll):
    config = read_json(CONFIG)
    if config != {"format_version": 1, "name": ARM, "damage_penalty_per_hp": .05}:
        raise ValueError("Configuração incompatível com o braço DEF-V1")
    path = CONTROL_RUN / "plan.json"
    historical = read_json(path)
    digest = _file_digest(path)
    origin = read_checkpoint(checkpoint_dir(RUN, PARENT))
    ppo = origin.experiment.ppo
    budget = PREFIX * ppo.rollout_steps
    experiment = replace(origin.experiment, ppo=replace(ppo, transitions=budget))
    condition = {"stream": 7123, "clip_mode": "global", "actor_critic_limits": None}
    original_files = checkpoint_hashes(origin)
    if (budget != 83968 or origin.encoder.version != 4 or historical["arms"]["A1"] != condition
            or historical["runtime"] != runtime_versions()
            or origin.manifest["versions"] != runtime_versions()
            or origin.manifest["scenario_sha256"] != historical["scenario_sha256"]
            or {Path(name).name: value for name, value in original_files.items()} != historical["origin_sha256"]
            or json_value(asdict(replace(origin.experiment, ppo=replace(ppo, transitions=historical["new_transitions"]))))
            != historical["experiment"]):
        raise ValueError("Origem ou condição de treinamento incompatível com A1")

    code = code_hashes()
    verify_control_code(historical["code_sha256"], code)
    chain = verified_checkpoints(CONTROL_RUN / "A1", "A1", historical, digest, poll)
    control, progress = next((cp, row) for cp, row in chain if row["rollout"] == PREFIX)
    previous = historical["pilots"]["A1"]
    eval_path = CONTROL_RUN / "evaluation" / "plan.json"
    archived = read_json(eval_path)
    if (not progress["prefix"]["equivalent"] or progress["state"] != previous["final"]
            or archived["training_plan_sha256"] != digest or progress["prefix"] != archived["prefix_equivalence"]["A1"]
            or archived["settings"] != historical["evaluation"]["settings"]):
        raise ValueError("A1-41 e sua avaliação arquivada divergem do controle aprovado")
    reused, files = archived_episodes(origin, read_checkpoint(Path(previous["checkpoint"])), CONTROL,
                                      DIAGNOSTICS / "independent-clipping-confirmation/global-7123.json",
                                      historical, archived["reused_sha256"])
    sources = {**original_files, **checkpoint_hashes(control), **files, **file_hashes(CONFIG, path, eval_path)}
    code.update(file_hashes(*(Path("scripts") / name for name in ("run_ppo_defensive.py", "ppo_defensive_reward.py"))))
    plan = {**historical, "kind": "defensive_damage_penalty_v1", "new_rollouts": PREFIX, "new_transitions": budget,
            "publications": [n for n in historical["publications"] if n <= PREFIX], "pilots": {},
            "arms": {ARM: {**condition, "damage_penalty_per_hp": config["damage_penalty_per_hp"]}},
            "experiment": asdict(experiment), "sources_sha256": sources, "code_sha256": code,
            "criteria": {"offense_relative_floor": MIN_RATIO, "control": CONTROL},
            "evaluation": {"settings": historical["evaluation"]["settings"], "physics": "nominal",
                           "reset": "natural", "stochastic_seed_source": "episode_seed", "new": 40,
                           "reused_sha256": {row["id"]: evaluation.episode_digest(row) for row in reused}}}
    return origin, json_value(plan), reused


def training_chain(root, plan, digest, poll):
    run = root / ARM
    chain = verified_checkpoints(run, ARM, plan, digest, poll)
    if chain:
        read_update_prefix(run / "updates.jsonl", chain[-1][1], plan)
    return chain


def evaluate(root, plan, digest, reused, thermal):
    chain = training_chain(root, plan, digest, thermal.poll)
    if not chain or chain[-1][1]["rollout"] != PREFIX:
        raise ValueError("Conclua as 83.968 transições antes da avaliação")
    checkpoint, mark = chain[-1]
    status = read_status(root / ARM)
    if (status["status"] != "completed" or status["stop_reason"] != "transition_budget"
            or status["latest"] != mark["reference"]):
        raise ValueError("Confirme a conclusão íntegra de DEF-V1 pelo comando train")
    folder = root / "evaluation"
    tasks = evaluation.tasks_for("main", TERMINAL)
    eval_plan = {"format_version": 1, "training_plan_sha256": digest, "runtime": plan["runtime"],
                 **{key: plan["evaluation"][key] for key in ("settings", "physics", "reset", "stochastic_seed_source", "reused_sha256")},
                 "selection": {TERMINAL: {"checkpoint": str(checkpoint.directory), "source_sha256": checkpoint_hashes(checkpoint)}},
                 "tasks": tasks}
    evaluation.run_evaluation(folder, eval_plan, reused, thermal)
    eval_digest = _file_digest(folder / "plan.json")
    episodes = evaluation.existing_episodes(folder, eval_plan, eval_digest)
    indexed = {row["id"]: row for row in (*reused, *episodes.values())}
    seeds = evaluation.PANELS["main"]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
    modes = {}
    for mode in INFERENCE_KEYS:
        vectors = []
        for sample in (CONTROL, TERMINAL):
            values = []
            for seed in seeds:
                row = indexed[evaluation.task_id("main", mode, seed, sample)]
                validate_return(row, eval_plan["settings"]["reward"])
                values.append(episode_scalars(row))
            vectors.append({key: np.asarray([r[key] for r in values], dtype=float) for key in METRICS})
        left, right = vectors
        metrics = {sample: {k: stats(x) for k, x in v.items()} for sample, v in zip((CONTROL, TERMINAL), vectors, strict=True)}
        guards = {key: bool(right[key].mean() >= MIN_RATIO * left[key].mean()) for key in ("xp_per_minute", "kills_per_minute")}
        modes[mode] = {"metrics": metrics, "DEF_minus_A1": paired_metrics(left, right, draws), "offensive_guard": guards}
    atomic_json(folder / "summary.json", {"evaluation_plan_sha256": eval_digest, "seeds": seeds,
                                          "new": 40, "reused": len(reused), "modes": modes, "offense_floor": MIN_RATIO})
    print(f"Comparação pareada publicada em {folder / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "train", "evaluate"))
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    parser.add_argument("--restart-arm", choices=(ARM,))
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED or args.restart_arm and args.action != "train":
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED}. --restart-arm exige train.")
    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    root = OUTPUT.resolve()
    if root != OUTPUT.parent.resolve() / OUTPUT.name:
        raise ValueError("DEF-V1 exige um diretório independente")
    if args.action != "evaluate":
        root.mkdir(exist_ok=True)
    with (writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN), writer_lock(CONTROL_RUN),
          writer_lock(CONTROL_RUN / "A1"), writer_lock(root)):
        lock_check(root, (ARM,))
        require_live_csv(thermal)
        check_space(root, GIB if args.action != "evaluate" else 64 * 1024**2)
        origin, plan, reused = prepare(thermal.poll)
        digest = use_plan(root, plan, create=args.action != "evaluate")
        if args.action == "validate":
            model = load_checkpoint_model(origin, ProgressivePPO)
            if training_state(model) != plan["initial"]:
                raise ValueError("Os pesos iniciais ou o Adam divergem de A1")
            if not training_chain(root, plan, digest, thermal.poll) and has_attempt(root / ARM):
                raise ValueError("A tentativa existente está sem fronteira válida")
            print(f"DEF-V1 validado | 83.968 transições | plano {digest} | {thermal.current_c:.1f} °C", flush=True)
        elif args.action == "train":
            worker = partial(DefensiveWorker, coefficient=plan["arms"][ARM]["damage_penalty_per_hp"])
            train_all(root, origin, plan, digest, thermal, args.restart_arm, arms=(ARM,),
                      arm_trainer=partial(train_arm, worker_type=worker))
        else:
            evaluate(root, plan, digest, reused, thermal)
        verify_sources(plan["sources_sha256"], thermal.poll)


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        sys.exit(f"Proteção térmica PPO. Motivo {exc}. Confira o HWiNFO.")
    except (KeyboardInterrupt, InterruptedError) as exc:
        sys.exit(str(exc) or "Interrompido pelo operador.")
