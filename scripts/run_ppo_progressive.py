
"""Prepara, executa ou analisa os quatro braços PPO V4 de 256 rollouts."""

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
import os
from pathlib import Path
from shutil import disk_usage
import sys
from time import perf_counter, sleep, time_ns

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from stable_baselines3 import PPO

from vs_sim.research.checkpoint import CONTINUATION_FILE, _file_digest, load_checkpoint_model, read_checkpoint, runtime_versions
from vs_sim.research.monitoring import atomic_json, read_status, writer_lock
from vs_sim.research.stability import adam_steps, effective_ppo
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, MAX_SAMPLE_AGE_S, ThermalStop, thermal_from_args
from vs_sim.research.train import TimedPPO
from vs_sim.research.training_env import WorkerSeeds

from .diagnose_ppo_behavior import set_torch_runtime
from .diagnose_ppo_policy_comparison import EVALUATIONS, RUN
from .ppo_confirmation_common import read_json, require_partitions
from .ppo_progressive_evaluation import CRITERIA, PANELS, archived_rows, consolidate, evaluation_plan, run_evaluation
from .ppo_progressive_training import (ARMS, CADENCE, PREFIX, ROLLOUTS, has_attempt, json_value, read_update_prefix, train_arm,
                                       verified_checkpoints)
from .ppo_selective_updates import training_state
from .run_ppo_selective_experiment import checkpoint_dir, define, file_hashes


PARENT = 15_368_704
OUTPUT = Path("runs/ppo-experiments/v4-progressive-clipping-256")
DIAGNOSTICS = Path("reports/ppo-policy-diagnostics")
OLD = {arm: DIAGNOSTICS / directory / name for arm, directory, name in (
    ("A1", "selective-learning-20261203", "A"), ("A2", "clipping-by-branch-20261203", "s2-global"),
    ("B1", "clipping-actor015-20261203", "s1-intermediate"), ("B2", "clipping-actor015-20261203", "s2-intermediate"),
)}
HASH_SEED = "9"
GIB = 1024**3


def load_pilots(origin, initial, effective):
    pilots, sources = {}, {}
    ppo = origin.experiment.ppo
    budget = PREFIX * ppo.rollout_steps
    expected = replace(origin.experiment, ppo=replace(ppo, transitions=budget))
    for arm, folder in OLD.items():
        final = checkpoint_dir(folder, PARENT + budget)
        training = folder / "training.json"
        report = read_json(training)
        checkpoint = read_checkpoint(final)
        meta = checkpoint.manifest["experiment_run"]
        intervention = meta["intervention"]
        treatment = ARMS[arm]
        status = read_status(folder)
        hashes = file_hashes(final / "manifest.json", final / "model.zip")
        hashes_from_report = {Path(path).resolve(): digest for path, digest in report["checkpoint_files_sha256"].items()}
        if (report["initial"] != initial or report["execution"]["effective_ppo"] != effective
                or report["rollouts"] != PREFIX or report["frozen"]
                or checkpoint.experiment != expected or checkpoint.manifest["versions"] != runtime_versions()
                or checkpoint.manifest["timesteps"] != PARENT + budget
                or checkpoint.manifest["scenario_sha256"] != origin.manifest["scenario_sha256"]
                or meta["parent_model_sha256"] != origin.manifest["model_sha256"]
                or meta["parent_manifest_sha256"] != _file_digest(origin.directory / "manifest.json")
                or intervention["freeze"] or intervention.get("clip_mode", "global") != treatment["clip_mode"]
                or intervention.get("branch_max_norms") != treatment["actor_critic_limits"]
                or intervention.get("collection_action_seed") != (None if treatment["stream"] == 7123 else 7124)
                or status["status"] != "completed" or status["stop_reason"] != "transition_budget"
                or Path(status["latest"]["checkpoint"]) != final.relative_to(folder)
                or {Path(path).resolve(): digest for path, digest in hashes.items()} != hashes_from_report
                or report["first_rollout"] != read_json(folder / "first-rollout.json")):
            raise ValueError(f"Protocolo incompatível no piloto {arm}")
        model = load_checkpoint_model(checkpoint, PPO, force_reset=False)
        if training_state(model) != report["final"]:
            raise ValueError(f"Pesos ou Adam divergentes no piloto {arm}")
        pilots[arm] = {"checkpoint": str(final), "first_rollout": report["first_rollout"], "final": report["final"],
                       "prior_wall_seconds": report["wall_seconds"], "continuation_present": (final / CONTINUATION_FILE).exists()}
        sources.update(hashes)
        sources.update(file_hashes(training, folder / "first-rollout.json", folder / "monitor.json"))
    return pilots, sources


def code_hashes():
    # O pickle contém classes do simulador e do wrapper. A retomada fica vinculada à implementação que o produziu.
    paths = sorted(Path("src/vs_sim").rglob("*.py"))
    paths += [Path("scripts") / f"{name}.py" for name in (
        "run_ppo_progressive", "ppo_progressive_training", "ppo_progressive_evaluation", "ppo_clipping_updates",
        "ppo_selective_updates", "ppo_update_trace", "run_ppo_selective_experiment", "ppo_confirmation_common",
        "ppo_behavior_replay", "ppo_observation_panel", "confirm_ppo_hybrids", "diagnose_ppo_behavior",
        "run_ppo_clipping_experiment", "diagnose_ppo_policy_comparison",
    )]
    return file_hashes(*paths)


def prepare():
    path = checkpoint_dir(RUN, PARENT)
    origin = read_checkpoint(path)
    archive = EVALUATIONS / f"step-{PARENT:08d}.json"
    old_plan, settings = define(origin, archive)
    ppo = origin.experiment.ppo
    if (origin.manifest["versions"] != runtime_versions() or sys.version_info[:2] != (3, 12)
            or ppo.policy_seed != 7123 or ppo.n_envs != 8 or ppo.rollout_steps != 2048 or ppo.checkpoint_rollouts != 8
            or ppo.epochs != 4 or ppo.batch_size != 256 or ppo.learning_rate != 2.5e-5 or ppo.gamma != .9998
            or ppo.gae_lambda != .95 or origin.encoder.version != 4 or settings.horizon_s != 487
            or tuple(origin.experiment.seeds.evaluation) != tuple(range(3001, 3011))):
        raise ValueError("O checkpoint ou o ambiente Python divergem do protocolo V4")
    model = load_checkpoint_model(origin, TimedPPO)
    adam_steps(model, check_tensors=True)
    initial, effective = training_state(model), json_value(effective_ppo(model, ppo))
    del model
    pilots, sources = load_pilots(origin, initial, effective)
    if any(pilot["continuation_present"] for pilot in pilots.values()):
        raise ValueError("O inventário dos pilotos mudou. Revise o plano antes de treinar.")
    require_partitions({"origin": origin}, {seed for seeds in PANELS.values() for seed in seeds})
    total = ROLLOUTS * ppo.rollout_steps
    all_archived, eval_sources = archived_rows(origin, archive, pilots, settings)
    marks = set(settings.defense_hp_marks_s)
    marks.update(min(wave.end, settings.horizon_s) for wave in origin.config.waves if wave.start < settings.horizon_s)
    evaluation = replace(settings, defense_hp_marks_s=tuple(sorted(marks)))
    origin_hash = {name: _file_digest(path / name) for name in ("manifest.json", "model.zip")}
    plan = {"format_version": 1, "runtime": runtime_versions(), "python_hash_seed": HASH_SEED,
            "origin": str(path), "origin_sha256": origin_hash, "sources_sha256": {**old_plan["source_sha256"], **sources,
                                                                                 **eval_sources},
            "code_sha256": code_hashes(), "initial": initial, "effective_ppo": effective,
            "parent_timesteps": PARENT, "parent_seed_cursor": origin.manifest["training_seed_cursor"],
            "starting_worker_seeds": asdict(WorkerSeeds.restore(ppo.n_envs, origin.manifest)),
            "scenario_sha256": origin.manifest["scenario_sha256"], "new_rollouts": ROLLOUTS, "new_transitions": total,
            "rollout_transitions": ppo.rollout_steps, "epochs": ppo.epochs,
            "minibatches": ppo.epochs * ppo.rollout_steps // ppo.batch_size, "publications": CADENCE,
            "experiment": asdict(replace(origin.experiment, ppo=replace(ppo, transitions=total))),
            "pilots": pilots, "arms": ARMS, "criteria": CRITERIA,
            "evaluation": {"settings": asdict(evaluation), "archived_settings": asdict(settings), "physics": "nominal",
                                                          "stochastic_seed_source": "episode_seed", "panels": PANELS,
                                                          "new": {"main": [128, 256], "complementary": [256]},
                                                          "reserved_unused": old_plan["evaluation"]["reserved_unused"]}}
    return origin, json_value(plan), all_archived


def use_plan(root, plan, *, create=False):
    file = root / "plan.json"
    if file.is_file():
        if read_json(file) != plan:
            raise ValueError("Plano, fontes ou código alterados desde a criação do experimento")
    elif create:
        if any(path.name != ".writer.lock" for path in root.iterdir()):
            raise ValueError("O destino não está vazio e não tem um plano registrado")
        atomic_json(file, plan)
    else:
        raise ValueError("O destino ainda não tem um plano de treinamento")
    return _file_digest(file)


def lock_check(root, arms=tuple(ARMS)):
    with ExitStack() as locks:
        for arm in arms:
            path = root / arm
            if path.exists():
                locks.enter_context(writer_lock(path))


def check_space(root, minimum):
    directory = root
    while not directory.exists():
        directory = directory.parent
    free = disk_usage(directory).free
    if free < minimum:
        raise OSError(f"Espaço insuficiente em {directory}. Livres {free / GIB:.2f} GiB, exigidos {minimum / GIB:.2f} GiB.")
    return free


def require_live_csv(thermal):
    thermal.poll()
    first = thermal.last_sample_at
    deadline = perf_counter() + MAX_SAMPLE_AGE_S + .1
    while perf_counter() < deadline:
        sleep(.1)
        thermal.poll()
        if thermal.last_sample_at > first:
            return
    raise ThermalStop(None)


def archive_attempt(root, arm, plan):
    run = root / arm
    # Mesmo quando um estado de continuidade está danificado, um braço que publicou o alvo
    # precisa de inspeção separada. O executor nunca o troca por uma nova tentativa.
    final = checkpoint_dir(run, plan["parent_timesteps"] + plan["new_transitions"])
    if not run.is_dir() or final.exists() or ((run / "monitor.json").is_file()
                                             and read_status(run)["status"] == "completed"):
        raise ValueError("O reinício explícito é restrito a um braço incompleto")
    target = root / "attempts" / f"{arm}-{time_ns()}"
    if (run.resolve() != root.resolve() / arm or target.resolve() != root.resolve() / "attempts" / target.name):
        raise ValueError("Os caminhos da tentativa precisam estar dentro do destino")
    target.parent.mkdir(exist_ok=True)
    run.rename(target)
    print(f"{arm} | reinício explícito a partir da origem. Tentativa anterior em {target}", flush=True)


def train_all(root, origin, plan, digest, thermal, restart, *, arms=tuple(ARMS), arm_trainer=None):
    arm_trainer = arm_trainer or train_arm
    if restart:
        archive_attempt(root, restart, plan)
    completed, elapsed_completed = 0, 0.0
    stage = {"status": "starting", "completed_arms": []}
    execution = root / "training-status.json"
    try:
        for arm in arms:
            thermal.poll()

            def show(rollout, elapsed, published):
                stride, goal = plan["rollout_transitions"], plan["new_rollouts"]
                rate = rollout * stride / elapsed if rollout and elapsed else 0.0
                done, all_rollouts = completed * goal + rollout, len(arms) * goal
                overall_rate = done * stride / (elapsed + elapsed_completed) if done else 0.0
                eta = (all_rollouts - done) * stride / overall_rate if overall_rate else None
                arm_eta = (goal - rollout) * stride / rate if rate else None
                stage.update(status="training", arm=arm, rollout=rollout, arm_rollouts=goal, published_rollout=published,
                             arm_transitions=rollout * stride, accumulated_timesteps=plan["parent_timesteps"] + rollout * stride,
                             overall_rollout=done, overall_rollouts=all_rollouts, overall_transitions=done * stride,
                             throughput=rate, overall_throughput=overall_rate, arm_eta_seconds=arm_eta, eta_seconds=eta,
                             arm_active_seconds=elapsed, thermal=thermal.summary())
                atomic_json(execution, stage)
                temperature = stage["thermal"]["current_c"]
                temp = f"{temperature:.1f} °C" if temperature is not None else "sem leitura"
                eta_label = f"{eta / 60:.1f} min" if eta is not None else "calculando"
                arm_et = f"{arm_eta / 60:.1f} min" if arm_eta is not None else "calculando"
                print(f"{arm} | {rollout}/{goal} rollouts, +{rollout * stride:,} transições, {rate:.1f} tr/s, ETA {arm_et}"
                      f" | total {done}/{all_rollouts}, +{done * stride:,}, {overall_rate:.1f} tr/s, ETA {eta_label}"
                      f" | {temp} | publicado {published}", flush=True)

            arm_trainer(root / arm, arm, origin, plan, digest, thermal, show)
            completed += 1
            elapsed_completed += stage["arm_active_seconds"]
            stage["completed_arms"].append(arm)
            atomic_json(execution, stage)
        stage.update(status="completed", active_seconds=elapsed_completed)
    except (KeyboardInterrupt, InterruptedError, ThermalStop) as exc:
        stage.update(status="interrupted", reason=str(exc))
        raise
    except Exception as exc:
        stage.update(status="failed", reason=str(exc))
        raise
    finally:
        stage["thermal"] = thermal.summary()
        atomic_json(execution, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "train", "evaluate", "consolidate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    parser.add_argument("--restart-arm", choices=tuple(ARMS))
    args = parser.parse_args()
    if args.restart_arm is not None and args.action != "train":
        parser.error("--restart-arm só pode ser usado com train")
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED} antes de chamar o Python")
    root = args.output.resolve()
    if (not root.is_relative_to(Path("runs/ppo-experiments").resolve())
            or root == Path("runs/ppo-experiments").resolve() or root.is_relative_to(RUN.resolve())
            or RUN.resolve().is_relative_to(root)):
        parser.error("Escolha um destino próprio dentro de runs/ppo-experiments")
    if args.action == "train":
        root.mkdir(parents=True, exist_ok=True)
    elif args.action != "validate" and not root.is_dir():
        parser.error("O diretório de treinamento ainda não existe")
    set_torch_runtime()
    thermal = thermal_from_args(argparse.Namespace(require_thermal=True, hwinfo_csv=args.hwinfo_csv,
                                                  hwinfo_column="CPU (Tctl/Tdie) [°C]", hwinfo_separator=",",
                                                  hwinfo_time_format="%d.%m.%Y %H:%M:%S.%f",
                                                  no_thermal_monitor=False, thermal_sample=None))
    with writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN), (
            writer_lock(root) if root.exists() else nullcontext()):
        lock_check(root)
        free = check_space(root, (2 * GIB if args.action in ("validate", "train") else 64 * 1024**2))
        origin, plan, archives = prepare()
        require_live_csv(thermal)
        if args.action == "validate":
            if root.exists() and (root / "plan.json").exists():
                digest = use_plan(root, plan)
                for arm in ARMS:
                    chain = verified_checkpoints(root / arm, arm, plan, digest, thermal.poll)
                    if chain:
                        read_update_prefix(root / arm / "updates.jsonl", chain[-1][1], plan)
                    elif has_attempt(root / arm):
                        raise ValueError(f"{arm} está incompleto sem fronteira válida. Use --restart-arm {arm}.")
            print(f"Plano V4 válido. {len(ARMS)} × {ROLLOUTS} rollouts até {PARENT + plan['new_transitions']:,} por braço.")
            print(f"Origem {origin.directory} | destino {root} | {free / GIB:.1f} GiB livres. "
                  f"CPU {thermal.current_c:.1f} °C. Checkpoints dos pilotos verificados para comparação.", flush=True)
            return
        digest = use_plan(root, plan, create=args.action == "train")
        if args.action == "train":
            # Inspeciona todos os braços antes que qualquer coleta possa começar.
            for arm in ARMS:
                if arm == args.restart_arm:
                    continue
                run = root / arm
                chain = verified_checkpoints(run, arm, plan, digest, thermal.poll)
                if chain:
                    read_update_prefix(run / "updates.jsonl", chain[-1][1], plan)
                elif has_attempt(run):
                    raise ValueError(f"{arm} está incompleto sem fronteira válida. Use --restart-arm {arm}.")
            train_all(root, origin, plan, digest, thermal, args.restart_arm)
        else:
            eval_plan, reused = evaluation_plan(root, plan, digest, archives, thermal.poll)
            if args.action == "evaluate":
                run_evaluation(root / "evaluation", eval_plan, reused, thermal)
            else:
                consolidate(root, plan, digest, eval_plan, reused, thermal)


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        sys.exit(f"Proteção térmica PPO. Motivo {exc}. Confira o CSV do HWiNFO e a leitura atual.")
    except (KeyboardInterrupt, InterruptedError) as exc:
        sys.exit(str(exc) or "Interrompido pelo operador.")
