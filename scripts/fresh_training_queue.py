"""Executa a fila serial de PPO, retomando apenas checkpoints publicados e validados."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from vs_sim.config import read_config_data
from vs_sim.research.checkpoint import load_policy, read_checkpoint
from vs_sim.research.domain_randomization import DomainRandomization
from vs_sim.research.experiment import Experiment
from vs_sim.research.monitoring import checkpoint_history, published_checkpoint, read_status, writer_lock
from vs_sim.research.training_env import WorkerSeeds


SCENARIO = Path("config/forest_rl_315s.json")
RUNS = Path("runs/rl-fresh-training")
ARMS = {
    "A": ("A-v2-xp10", Path("config/rl_ppo_fresh_v2_xp10.json")),
    "B": ("B-v2g-xp10", Path("config/rl_ppo_fresh_v2g_xp10.json")),
    "C": ("C-v2g-xp050", Path("config/rl_ppo_fresh_v2g_xp050.json")),
    "D": ("D-v2g-xp10-gamma999", Path("config/rl_ppo_fresh_v2g_xp10_gamma999.json")),
    "E": ("E-v2g-xp050-gamma999", Path("config/rl_ppo_fresh_v2g_xp050_gamma999.json")),
}
DEFAULT_ARMS = ("A", "B", "C")
F_RUN = "F-v2g-dr-v1"
F_CONTROLS = ("B", "C", "D", "E")
F_DOMAIN = Path("config/rl_domain_randomization_v1.json")
STOPPED = {("completed", "transition_budget"), ("completed", "wall_limit"),
           ("interrupted", "interrupt"), ("interrupted", "thermal_limit")}


@dataclass(frozen=True)
class Progress:
    step: int = 0
    checkpoint: Path | None = None
    status: str | None = None
    reason: str | None = None


def _validate_checkpoint(checkpoint, experiment, scenario):
    manifest = checkpoint.manifest
    comparable = replace(checkpoint.experiment, ppo=replace(checkpoint.experiment.ppo,
                                                            transitions=experiment.ppo.transitions))
    evaluation = manifest.get("development_evaluation", {})
    step = manifest["timesteps"]
    if (comparable != experiment or manifest["scenario"] != scenario
            or "geometry_migration" in manifest or "reward_stage" in manifest
            or evaluation.get("clock_start_step") != 0 or evaluation.get("timesteps") != step
            or tuple(evaluation.get("seeds", ())) != experiment.seeds.development
            or type(step) is not int or step < 0 or step % experiment.ppo.rollout_steps):
        raise ValueError(f"Checkpoint incompatível com o braço iniciado do zero: {checkpoint.directory}")
    return step


def inspect_run(run: Path, experiment: Experiment, scenario: dict, *, recover_failed: bool = False) -> Progress:
    if not run.exists():
        if recover_failed:
            raise ValueError(f"A recuperação exige um treino existente: {run}")
        return Progress()
    with writer_lock(run):
        status = read_status(run)
        state, reason = status["status"], status.get("stop_reason")
        recovering = state == "failed" and recover_failed
        if (state, reason) not in STOPPED and not recovering:
            raise ValueError(f"Treino ativo ou encerramento inesperado em {run}: {state}, {reason}")
        latest = published_checkpoint(run, status, "latest")
        loaded = load_policy(latest)
        step = _validate_checkpoint(loaded.checkpoint, experiment, scenario)
        if status["latest"]["timesteps"] != step or loaded.model.clip_range(1.0) != 0.2:
            raise ValueError(f"Contador do monitor ou clip PPO divergente: {latest}")
        if recovering:
            execution = loaded.checkpoint.manifest.get("training_execution", {})
            if execution.get("n_envs") != experiment.ppo.n_envs:
                raise ValueError(f"Cursores por ambiente incompatíveis com o checkpoint: {latest}")
            seeds = WorkerSeeds.restore(experiment.ppo.n_envs, loaded.checkpoint.manifest)
            seeds.partitions(experiment.seeds.train_count)
            if step and not loaded.model.policy.optimizer.state:
                raise ValueError(f"Estado do otimizador ausente no checkpoint: {latest}")
        due = {mark for mark in experiment.evaluation_timesteps if mark <= step}
        if due:
            for path, row in reversed(checkpoint_history(run, status)):
                mark = row["timesteps"]
                if mark in due:
                    item = loaded.checkpoint if path == latest else read_checkpoint(path)
                    if (_validate_checkpoint(item, experiment, scenario) == mark
                            and mark in item.manifest["development_evaluation"].get("milestones", ())):
                        due.remove(mark)
                if not due:
                    break
        if due:
            raise ValueError(f"Checkpoints avaliados ausentes para {sorted(due)} em {run}")
    return Progress(step, latest, state, reason)


def _require_finished(run, before, after, target):
    if (after.status, after.reason) != ("completed", "transition_budget"):
        raise ValueError(f"Treinamento em {run} parou com {after.status}, {after.reason}")
    report = json.loads((run / "training.json").read_bytes())
    if (after.step != target or report["stop_reason"] != after.reason
            or report["timesteps_before"] != before.step or report["timesteps_after"] != target
            or Path(report["checkpoint"]).resolve() != after.checkpoint.resolve()):
        raise ValueError(f"O relatório final não confirma {before.step} → {target} em {run}")


def _echo_log(pipe, stream):
    with pipe:
        for line in pipe:
            stream.write(line)
            stream.flush()
            print(line.decode("utf-8", errors="replace").rstrip("\r\n"), flush=True)


def _execute(arguments, log, *, echo=False):
    with log.open("xb") as stream, subprocess.Popen(arguments, stdout=subprocess.PIPE if echo else stream,
                                                    stderr=subprocess.STDOUT,
                                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as child:
        # Drena a saída mesmo quando a fila aguarda a publicação após Ctrl+C.
        with ThreadPoolExecutor(max_workers=1) if echo else nullcontext() as executor:
            relay = executor.submit(_echo_log, child.stdout, stream) if echo else None
            try:
                return child.wait()
            except KeyboardInterrupt:
                child.wait()
                raise
            finally:
                if relay is not None:
                    relay.result()


def run_queue(root, arms, nominal, *, plan_only=False, recover_failed=False, control=None, hwinfo_csv=None):
    if recover_failed and len(arms) != 1:
        raise ValueError("Use --arm junto com --recover-failed para recuperar um único braço")
    if "F" in arms:
        if tuple(arms) != ("F",) or control not in F_CONTROLS:
            raise ValueError("Execute F exclusivamente com --arm F --control B, C, D ou E")
    elif control is not None:
        raise ValueError("--control exige --arm F")
    scenario = read_config_data(SCENARIO)
    if not plan_only:
        root.mkdir(parents=True, exist_ok=True)
    with nullcontext() if plan_only else writer_lock(root):
        for arm in arms:
            name, profile = (F_RUN, ARMS[control][1]) if arm == "F" else ARMS[arm]
            run = root / name
            settings = Experiment.read(profile)
            if arm == "F":
                control_run = root / ARMS[control][0]
                original = read_checkpoint(control_run / "checkpoints" / "step-00000000")
                if _validate_checkpoint(original, settings, scenario) != 0:
                    raise ValueError(f"A inicialização do controle {control} não corresponde ao perfil {profile}")
                settings = replace(settings, domain_randomization=DomainRandomization.read(F_DOMAIN))
                print(f"Controle {control} | gamma={settings.ppo.gamma:g} | domínio {F_DOMAIN}", flush=True)
            steps = settings.ppo.rollout_steps
            target = nominal // steps * steps
            if target not in settings.evaluation_timesteps or settings.ppo.n_envs != 8:
                raise ValueError(f"Alvo ou quantidade de ambientes incompatível com {profile}")
            before = inspect_run(run, settings, scenario, recover_failed=recover_failed)
            remaining = max(0, target - before.step)
            print(f"{name} | XP={settings.environment.reward.raw_xp:g} | "
                  f"publicadas {before.step:,} | alvo {target:,} | restantes {remaining:,}", flush=True)
            if plan_only or not remaining:
                continue
            log_dir = root / "logs" / name
            log_dir.mkdir(parents=True, exist_ok=True)
            log = log_dir / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.log"
            source = (["--resume", str(before.checkpoint)] if before.checkpoint is not None
                      else ["--config", str(SCENARIO), "--experiment", str(profile)])
            if arm == "F" and before.checkpoint is None:
                source += ["--domain-randomization", str(F_DOMAIN)]
            arguments = [sys.executable, "-B", "-m", "vs_sim.research.train", *source,
                         "--output", str(run), "--n-envs", "8", "--transitions", str(remaining)]
            if hwinfo_csv is not None:
                arguments += ["--hwinfo-csv", str(hwinfo_csv)]
            print(f"Log em {log}", flush=True)
            code = _execute(arguments, log)
            if code != 0:
                reason = read_status(run).get("stop_reason") if (run / "monitor.json").is_file() else None
                raise RuntimeError(f"{name} parou com código {code} ({reason or 'consulte o log'}). {log}")
            after = inspect_run(run, settings, scenario)
            _require_finished(run, before, after, target)
            print(f"{name} encerrou normalmente em {after.step:,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int, choices=(1000000, 2000000, 3000000), default=3000000)
    parser.add_argument("--arm", choices=(*ARMS, "F"), help="Executa um braço. A fila padrão contém A, B e C.")
    parser.add_argument("--control", choices=F_CONTROLS, help="Perfil de referência obrigatório para F")
    parser.add_argument("--root", type=Path, default=RUNS, help="Diretório compartilhado dos braços e do bloqueio da fila")
    parser.add_argument("--hwinfo-csv", type=Path, help="Localização do CSV se a fila for iniciada em outro worktree")
    parser.add_argument("--recover-failed", action="store_true",
                        help="Autoriza a retomada de um braço failed a partir do checkpoint publicado")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    overrides = {name: getattr(args, name) for name in ("control", "hwinfo_csv") if getattr(args, name) is not None}
    try:
        run_queue(args.root, (args.arm,) if args.arm else DEFAULT_ARMS, args.until,
                  plan_only=args.plan, recover_failed=args.recover_failed, **overrides)
    except KeyboardInterrupt:
        parser.exit(130, "Fila interrompida pelo operador.\n")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Fila interrompida. {exc}\n")


if __name__ == "__main__":
    main()
