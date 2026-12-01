"""Prepara ou executa em sequência os braços de transferência para contato corrigido."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from vs_sim.config import read_config_data
from vs_sim.research.checkpoint import _file_digest, load_policy, read_checkpoint
from vs_sim.research.contact_transfer import long_horizon_plan, transfer_plan, verify_transfer_binding
from vs_sim.research.encoder import DEFENSIVE_ENCODER_VERSION
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.experiment import Experiment
from vs_sim.research.monitoring import published_checkpoint, read_status, writer_lock
from vs_sim.research.stability import effective_ppo, update_counts
from vs_sim.research.thermal import ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.research.training_env import WorkerSeeds

from .fresh_training_queue import STOPPED, _execute


PROFILE = Path("config/forest_rl_contact_fidelity_v1.json")
DEFAULT_PLAN = Path("reports/rl-infrastructure-v2/training-configurations.json")
BATTERY_G_PLAN = Path("reports/rl-infrastructure-v2/battery-g.json")
DEFAULT_ARMS = ("long", "rollout")
COMPLETE = ("completed", "transition_budget")


def battery_root(common):
    return Path(__file__).resolve().parents[1] / "runs" / common["output_directory"]


def _experiment(source, specification, budget):
    if stage := specification.get("long_horizon"):
        configured = Experiment.read(Path(stage["experiment"]))
        return replace(configured, ppo=replace(configured.ppo, transitions=budget))
    original = source.experiment
    operational = specification["operation"]
    rollout = specification["rollout_transitions"]
    target = budget // rollout * rollout
    parent = source.manifest["timesteps"]
    marks = tuple(parent + mark // rollout * rollout
                  for mark in specification["new_transition_milestones"])
    panel = specification.get("panel_new_transitions", ())
    window = specification.get("training_window_transitions", 0)
    if target < rollout:
        raise ValueError("O orçamento solicitado deve comportar um rollout completo")
    cadence = operational["stability_every_transitions"]
    if type(cadence) is not int or cadence < rollout or cadence % rollout:
        raise ValueError("A amostragem de estabilidade precisa coincidir com rollouts completos")
    holdout = (*original.seeds.development, *original.seeds.evaluation)
    training = range(original.seeds.train_start, original.seeds.train_start + original.seeds.train_count)
    if (holdout != (*range(2001, 2006), *range(3001, 3011))
            or any(seed in training or seed in holdout for seed in INDEPENDENT_SEEDS)):
        raise ValueError("Partições de desenvolvimento ou avaliação final inesperadas")
    if window and any(mark % rollout for mark in (*specification["new_transition_milestones"], *panel)):
        raise ValueError("Os marcos da bateria devem ser múltiplos exatos do rollout")
    ppo = replace(original.ppo, transitions=target, rollout_steps=rollout, wall_seconds=operational["wall_seconds"],
                  learning_rate=specification.get("learning_rate", original.ppo.learning_rate),
                  batch_size=specification.get("batch_size", original.ppo.batch_size),
                  epochs=specification.get("epochs", original.ppo.epochs),
                  gae_lambda=specification.get("gae_lambda", original.ppo.gae_lambda))
    return replace(original, ppo=ppo, encoder_version=DEFENSIVE_ENCODER_VERSION,
                   domain_randomization=original.domain_randomization if specification["keep_domain_randomization"] else None,
                   evaluation_interval_seconds=operational["evaluation_interval_seconds"],
                   evaluation_workers=operational["evaluation_workers"],
                   save_interval_seconds=operational["save_interval_seconds"],
                   stability_every_rollouts=cadence // rollout, evaluation_timesteps=marks,
                   training_window_transitions=window, panel_timesteps=tuple(parent + mark for mark in panel))


def plan_source(project, common):
    root = project if "long_horizon" in common else project / "runs/rl-fresh-training"
    source = read_checkpoint(root / common["source"])
    if (_file_digest(source.directory / "manifest.json") != common["source_manifest_sha256"]
            or source.manifest["model_sha256"] != common["source_model_sha256"]):
        raise ValueError("O checkpoint de origem diverge dos hashes do plano")
    return source


def _latest(run, source, scenario, experiment, transfer, *, recover_failed):
    with writer_lock(run):
        status = read_status(run)
        state = status["status"], status.get("stop_reason")
        recoverable = ("failed", "training", "evaluating", "starting") if experiment.training_window_transitions else ("failed",)
        if state not in (*STOPPED, ("interrupted", "sensor_unavailable")) and not (recover_failed and state[0] in recoverable):
            raise ValueError(f"Treino ativo ou encerramento inesperado em {run}: {state}")
        if experiment.training_window_transitions and status["latest"] is None:
            verify_transfer_binding(run, transfer)
            return None, 0, state
        checkpoint_path = published_checkpoint(run, status, "latest")
        loaded = load_policy(checkpoint_path)
        cp = loaded.checkpoint
        metadata = cp.manifest.get("contact_transfer", {})
        comparable = replace(cp.experiment, ppo=replace(cp.experiment.ppo, transitions=experiment.ppo.transitions,
                                                        wall_seconds=experiment.ppo.wall_seconds))
        published = cp.manifest["timesteps"]
        added = published - source.manifest["timesteps"]
        if (any(metadata.get(key) != transfer[key] for key in (
                "parent_model_sha256", "parent_manifest_sha256", "parent_timesteps", "scenario_sha256", "optimizer"))
                or metadata.get("kind") != transfer.get("kind")
                or added < 0 or added % experiment.ppo.rollout_steps
                or published != status["latest"]["timesteps"] or cp.manifest["scenario"] != scenario
                or cp.manifest["new_transitions"] != added or comparable != experiment
                or (added and not loaded.model.policy.optimizer.state)):
            raise ValueError(f"O checkpoint publicado não corresponde ao plano: {checkpoint_path}")
        WorkerSeeds.restore(experiment.ppo.n_envs, cp.manifest).partitions(experiment.seeds.train_count)
        if experiment.training_window_transitions:
            effective_ppo(loaded.model, experiment.ppo)
            update_counts(loaded.model, metadata, check_tensors=True)
        return checkpoint_path, added, state


def _run_arm(args, name, source, common, thermal):
    specification = {**common, **common["arms"][name]}
    budget = args.until_new if args.until_new is not None else specification["new_transitions"]
    run = args.output_root / specification.get("directory", name)
    scenario = source.manifest["scenario"]
    if args.contact_profile is not None:
        scenario = read_config_data(args.contact_profile, contact_base=scenario)
    experiment = _experiment(source, specification, budget)
    existing = run.exists()
    stage = common.get("long_horizon")
    if stage:
        transfer = long_horizon_plan(scenario, experiment, source, run, allow_existing=existing)
        if transfer["scenario_sha256"] != stage["scenario_sha256"] or specification["optimizer"] != "preserve":
            raise ValueError("O cenário resolvido ou o Adam diverge do plano de horizonte longo")
    else:
        transfer = transfer_plan(scenario, experiment, source, run, specification["optimizer"], allow_existing=existing)
    cp, before = None, 0
    if existing:
        cp, before, _ = _latest(run, source, scenario, experiment, transfer, recover_failed=args.recover_failed)
    elif args.recover_failed:
        raise ValueError("A recuperação exige uma run existente")
    target = experiment.ppo.scheduled_transitions
    info = {"arm": name, "output": str(run), "source": str(source.directory), "inherited": source.manifest["timesteps"],
            "already_published": before, "target_new": target, "remaining": max(0, target - before),
            "experiment": asdict(experiment), "optimizer": specification["optimizer"],
            "scenario_sha256": transfer["scenario_sha256"], "resume": str(cp) if cp is not None else None}
    if experiment.training_window_transitions:
        ppo = experiment.ppo
        steps = ppo.epochs * (ppo.rollout_steps // ppo.batch_size)
        info["nominal_adam_steps"] = {"per_rollout": steps, "per_million_transitions": steps * 1_000_000 / ppo.rollout_steps}
        info["initial_evaluation"] = (str(args.project / common["initial_evaluation"]) if not stage else "fresh")
        info["policy_panel"] = str(args.project / common["policy_panel"])
        info["thermal"] = thermal.summary()
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    if not args.execute or before >= target:
        return
    thermal.poll()
    logs = args.output_root / "logs" / name
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.log"
    with TemporaryDirectory(prefix=".contact-plan-", dir=logs) as temp:
        snapshot = Path(temp) / "experiment.json"
        snapshot.write_text(json.dumps(asdict(experiment), allow_nan=False), encoding="utf-8")
        if cp is not None:
            arguments = ["--resume", str(cp)]
        else:
            flag = "--continue-long-horizon-from" if stage else "--transfer-contact-from"
            arguments = [flag, str(source.directory)]
            if args.contact_profile is not None:
                arguments.extend(("--contact-profile", str(args.contact_profile)))
            if not stage:
                arguments.extend(("--contact-optimizer", specification["optimizer"]))
        cmd = [sys.executable, "-B", "-m", "vs_sim.research.train", *arguments, "--experiment", str(snapshot),
               "--output", str(run), "--transitions", str(target - before), "--require-thermal"]
        if experiment.training_window_transitions:
            cmd.extend(("--policy-panel", info["policy_panel"]))
            if cp is None and not stage:
                cmd.extend(("--reuse-initial-evaluation", info["initial_evaluation"]))
            if cp is None and existing:
                cmd.append("--recover-initial-contact")
        if args.hwinfo_csv is not None:
            cmd.extend(("--hwinfo-csv", str(args.hwinfo_csv)))
        if args.thermal_sample is not None:
            cmd.extend(("--thermal-sample", str(args.thermal_sample)))
        cmd.extend(("--hwinfo-column", args.hwinfo_column, "--hwinfo-separator", args.hwinfo_separator,
                    "--hwinfo-time-format", args.hwinfo_time_format))
        print(f"Log em {log}", flush=True)
        code = _execute(cmd, log, echo=True)
    if code != 0:
        reason = read_status(run).get("stop_reason") if (run / "monitor.json").is_file() else None
        raise RuntimeError(f"{name} encerrou com código {code} ({reason or 'consulte o log'}). {log}")
    last, after, state = _latest(run, source, scenario, experiment, transfer, recover_failed=False)
    report = json.loads((run / "training.json").read_bytes())
    if (state != COMPLETE or after != target or Path(report["checkpoint"]).resolve() != last.resolve()
            or report["timesteps_before"] != before + source.manifest["timesteps"]
            or report["stop_reason"] != COMPLETE[1] or report["new_transitions"] != target):
        raise ValueError(f"O processo não concluiu o orçamento de {name}. {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Checkout principal com os braços históricos")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--arm", action="append", help="Braço do plano. Repita para definir a ordem da fila")
    parser.add_argument("--until-new", type=int, help="Meta de novas transições a partir do checkpoint herdado")
    parser.add_argument("--output-root", type=Path, help="Pasta das novas runs e dos logs")
    parser.add_argument("--contact-profile", type=Path, default=PROFILE)
    parser.add_argument("--recover-failed", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Confere e imprime o plano sem treinar")
    mode.add_argument("--execute", action="store_true", help="Executa o plano. O padrão apenas imprime")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    args.project = args.project.resolve()
    queue = args.project / "runs/rl-fresh-training"
    if args.execute and args.no_thermal_monitor:
        parser.error("A fila exige monitoramento térmico")
    if args.hwinfo_csv is None and args.thermal_sample is None:
        args.hwinfo_csv = args.project / "reports/rl-parallel/thermal-training.csv"
    try:
        common = json.loads(args.plan.read_bytes())
        battery = bool(common.get("training_window_transitions"))
        stage = common.get("long_horizon")
        if stage:
            args.contact_profile = Path(stage["profile"]) if "profile" in stage else None
        track = battery or stage is not None
        args.output_root = args.output_root or (battery_root(common) if track else args.project / "runs/rl-infrastructure-v2")
        arms = tuple(dict.fromkeys(args.arm or (tuple(common["arms"]) if track else DEFAULT_ARMS)))
        if any(arm not in common["arms"] for arm in arms):
            parser.error(f"Braços disponíveis no plano: {', '.join(common['arms'])}")
        if args.recover_failed and len(arms) != 1:
            parser.error("Selecione somente o braço que será recuperado")
        if track:
            if args.thermal_sample is not None or args.no_thermal_monitor:
                parser.error("A bateria exige o CSV do HWiNFO")
            artifacts = [("policy_panel", "dataset-metadata.json")]
            if not stage:
                artifacts.append(("initial_evaluation", "manifest.json"))
            for key, filename in artifacts:
                if _file_digest(args.project / common[key] / filename) != common[key + "_manifest_sha256"]:
                    raise ValueError(f"O manifesto de {key} diverge dos hashes do plano")
            panel = args.project / common["policy_panel"]
            files = json.loads((panel / "dataset-metadata.json").read_bytes())["files"]
            for name in ("dataset.npz", "dataset-transfer.npz"):
                if _file_digest(panel / name) != files[name]["sha256"]:
                    raise ValueError(f"O painel congelado diverge do manifesto. {name}")
            if not stage:
                read_checkpoint(args.project / common["initial_evaluation"])
        source = plan_source(args.project, common)
        args.require_thermal = True
        thermal = thermal_from_args(args)
        if track:
            thermal.poll()
        if args.execute:
            thermal.poll()
            with writer_lock(queue):
                for name in arms:
                    _run_arm(args, name, source, common, thermal)
        else:
            for name in arms:
                _run_arm(args, name, source, common, thermal)
    except KeyboardInterrupt:
        parser.exit(130, "Fila interrompida pelo operador.\n")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Fila interrompida. {exc}\n")


if __name__ == "__main__":
    main()
