"""Valida, inicia ou retoma um experimento PPO a partir de uma declaração JSON."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


WORKTREE = Path(__file__).resolve().parents[1]
if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(WORKTREE / "src"))

from vs_sim.research.performance import limit_numeric_threads

if __name__ in ("__main__", "__mp_main__"):
    limit_numeric_threads()

import torch
from stable_baselines3 import PPO

from vs_sim.research.checkpoint import (
    _file_digest, _publish_directory, _scenario_digest, load_checkpoint_model, optimizer_sha256,
    read_checkpoint, runtime_versions,
)
from vs_sim.research.experiment import Experiment
from vs_sim.research.experiment_plan import (
    CURRENT_FILE, DEFINITION_FILE, FORMAT_VERSION, FROZEN_FILE, check_panel, read_json, resolve_plan, run_path,
    thermal_monitor,
)
from vs_sim.research.monitoring import STATUS_FILE, atomic_json, published_checkpoint, read_status, writer_lock
from vs_sim.research.stability import adam_steps, effective_ppo, update_counts
from vs_sim.research.thermal import ThermalStop
from vs_sim.research.train import _weights_sha256, train


def _git(worktree, *arguments):
    return subprocess.check_output(["git", *arguments], cwd=worktree, encoding="utf-8").strip()


def _model_state(checkpoint):
    model = load_checkpoint_model(checkpoint, PPO)
    effective = effective_ppo(model, checkpoint.experiment.ppo)
    step = checkpoint.manifest["timesteps"]
    run = checkpoint.manifest.get("experiment_run")
    if run is not None:
        update_counts(model, run, check_tensors=True)
    initial_reward_stage = checkpoint.manifest.get("reward_stage", {}).get("parent_timesteps") == step
    initial_transfer = (checkpoint.manifest.get("contact_transfer", {}).get("parent_timesteps") == step
                        and checkpoint.manifest["contact_transfer"]["optimizer"] == "reset")
    initial_run = run is not None and run["parent_timesteps"] == step and run["initial_adam_steps"] == 0
    return {
        "weights_sha256": _weights_sha256(model), "optimizer_sha256": optimizer_sha256(model),
        "ppo_updates": model._n_updates, "adam_steps": adam_steps(
            model, check_tensors=True, allow_empty=step == 0 or initial_reward_stage or initial_transfer or initial_run),
        "effective_ppo": effective,
    }


def _resolve(config, worktree, project):
    plan, source = resolve_plan(read_json(config), worktree, project)
    plan["versions"] = {**runtime_versions(), "git_revision": _git(worktree, "rev-parse", "HEAD")}
    if source is not None:
        plan["source"]["model_state"] = _model_state(source)
    return plan, _scenario_digest(plan), source


def _run_metadata(plan, digest):
    source = plan["source"] or {}
    return {
        **({"scenario_transfer": plan["scenario_transfer"]} if "scenario_transfer" in plan else {}),
        "format_version": FORMAT_VERSION, "plan_sha256": digest, "name": plan["name"], "mode": plan["mode"],
        "parent_checkpoint": source.get("checkpoint"), "parent_manifest_sha256": source.get("manifest_sha256"),
        "parent_model_sha256": source.get("model_sha256"), "parent_timesteps": plan["inherited_timesteps"],
        "parent_seed_cursor": source.get("training_seed_cursor", 0),
        "new_transitions_budget": plan["new_transitions"], "target_step": plan["target_step"],
        "transfer": plan["transfer"], "components": plan["components"], "operation": plan["operation"],
        "critic_target_changes": plan["critic_target_changes"],
        "development_seed_history": plan["development_seed_history"],
        "source_model_state": source.get("model_state"),
    }


def _register(plan, digest):
    output = Path(plan["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ppo-run-", dir=output.parent, ignore_cleanup_errors=True) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        atomic_json(staged / FROZEN_FILE, {"plan_sha256": digest, "plan": plan})
        _publish_directory(staged, output)


def _load_frozen(output):
    document = read_json(output / FROZEN_FILE)
    plan, digest = document["plan"], document["plan_sha256"]
    if (plan["format_version"] != FORMAT_VERSION or _scenario_digest(plan) != digest
            or Path(plan["output"]) != output or _scenario_digest(plan["scenario"]) != plan["scenario_sha256"]):
        raise ValueError("A configuração congelada diverge do experimento registrado")
    return plan, digest


def _origin(plan):
    identity = plan["source"]
    if identity is None:
        return None
    source = read_checkpoint(Path(identity["checkpoint"]))
    if (_file_digest(source.directory / "manifest.json") != identity["manifest_sha256"]
            or source.manifest["model_sha256"] != identity["model_sha256"]):
        raise ValueError("O checkpoint de origem diverge da configuração congelada")
    return source


def _resume(output):
    plan, digest = _load_frozen(output)
    experiment = Experiment.from_dict(plan["experiment"])
    if experiment.encoder().specification() != plan["encoder"]:
        raise ValueError("O encoder atual diverge da configuração congelada")
    metadata = _run_metadata(plan, digest)
    status = read_status(output) if (output / STATUS_FILE).is_file() else None
    if status is None or status["latest"] is None:
        check_panel(plan, plan["inherited_timesteps"] - 1)
        return plan, experiment, _origin(plan), metadata, plan["inherited_timesteps"]

    directory = published_checkpoint(output, status, "latest")
    if directory.resolve().parent != (output / "checkpoints").resolve():
        raise ValueError("O checkpoint mais recente precisa pertencer à run registrada")
    checkpoint = read_checkpoint(directory)
    manifest = checkpoint.manifest
    run = manifest.get("experiment_run", {})
    step = manifest["timesteps"]
    if (any(run.get(key) != value for key, value in metadata.items())
            or checkpoint.experiment != experiment or manifest["scenario_sha256"] != plan["scenario_sha256"]
            or step != status["latest"]["timesteps"] or not plan["inherited_timesteps"] <= step <= plan["target_step"]
            or (step - plan["inherited_timesteps"]) % experiment.ppo.rollout_steps):
        raise ValueError("O checkpoint publicado não corresponde à configuração congelada")
    _model_state(checkpoint)
    check_panel(plan, step)
    return plan, experiment, checkpoint, run, step


def _announce(plan, digest, thermal, action, step, checkpoint):
    reason = None
    try:
        thermal.poll()
    except ThermalStop as exc:
        reason = str(exc)
    info = {
        **plan, "plan_sha256": digest, "action": action, "published_step": step,
        "checkpoint_to_load": str(checkpoint.directory) if checkpoint is not None else None,
        "remaining_transitions": plan["target_step"] - step,
        "remaining_rollouts": (plan["target_step"] - step) // plan["experiment"]["ppo"]["rollout_steps"],
        "thermal": {**thermal.summary(), "required": True, "ready": reason is None, "stop_reason": reason},
    }
    print(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return reason


def _dispatch(action, worktree, project, *, config=None, output=None, dry_run=False):
    torch.set_num_threads(1)
    if action == "resume":
        if output is None:
            output = read_json(worktree / CURRENT_FILE)["output"]
        output = run_path(str(output), worktree)
        plan, experiment, checkpoint, metadata, step = _resume(output)
        digest = metadata["plan_sha256"]
    else:
        plan, digest, checkpoint = _resolve(config or worktree / DEFINITION_FILE, worktree, project)
        experiment = Experiment.from_dict(plan["experiment"])
        output = Path(plan["output"])
        metadata = _run_metadata(plan, digest)
        step = plan["inherited_timesteps"]

    thermal = thermal_monitor(plan)
    blocked = _announce(plan, digest, thermal, action, step, checkpoint)
    remaining = plan["target_step"] - step
    if action == "validate" or dry_run or not remaining:
        return None
    if blocked:
        raise ValueError(f"HWiNFO bloqueou o início da sessão ({blocked}). Confira {thermal.source}")
    if action == "start":
        _register(plan, digest)
    atomic_json(worktree / CURRENT_FILE, {"output": str(output)})
    experiment = replace(experiment, ppo=replace(experiment.ppo, transitions=remaining))
    panel = plan["operation"]["policy_panel"]
    return train(plan["scenario"], experiment, output, resume=checkpoint, thermal=thermal,
                 policy_panel=Path(panel) if panel is not None else None, experiment_run=metadata)


def execute(action, worktree, project, **options):
    if action == "validate" or options.get("dry_run"):
        return _dispatch(action, worktree, project, **options)
    queue = project / "runs/rl-fresh-training"
    queue.mkdir(parents=True, exist_ok=True)
    with writer_lock(queue):
        return _dispatch(action, worktree, project, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "start", "resume"))
    parser.add_argument("--config", type=Path, help=f"Declaração editável. Padrão {DEFINITION_FILE.as_posix()}")
    parser.add_argument("--run", type=Path, help="Destino registrado. O padrão é o último iniciado neste worktree.")
    parser.add_argument("--dry-run", action="store_true", help="Mostra o plano sem gravar nem treinar")
    args = parser.parse_args()
    if (args.run is not None and args.action != "resume") or (args.config is not None and args.action == "resume"):
        parser.error("Use --config com validate/start e --run com resume")
    try:
        project = Path(_git(WORKTREE, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve().parent
        config = WORKTREE / args.config if args.config is not None else None
        report = execute(args.action, WORKTREE, project, config=config, output=args.run, dry_run=args.dry_run)
        if report is not None and report["stop_reason"] in ("thermal_limit", "sensor_unavailable"):
            parser.exit(2, f"Treino interrompido pelo monitor térmico. {report['stop_reason']}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Experimento interrompido pelo operador.\n")
    except (OSError, ValueError, KeyError, RuntimeError, OverflowError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Experimento PPO. {exc}\n")


if __name__ == "__main__":
    main()
