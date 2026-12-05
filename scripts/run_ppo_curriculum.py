"""Prepara, valida, treina ou avalia o piloto de currículo autêntico PPO V4."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from vs_sim.research.monitoring import writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop

from .diagnose_ppo_behavior import set_torch_runtime
from .ppo_curriculum_bank import freeze_bank
from .ppo_curriculum_evaluation import consolidate, evaluate, evaluation_plan
from .ppo_curriculum_protocol import ARMS, BANK, CONTROL_RUN, LATE_RUN, OUTPUT, excluded_seeds, prepare, training_chain
from .ppo_curriculum_training import CurriculumLog, CurriculumObserver, curriculum_worker
from .ppo_late_protocol import historical_plan
from .ppo_progressive_training import has_attempt, train_arm
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import GIB, HASH_SEED, RUN, check_space, lock_check, require_live_csv, train_all, use_plan


def train_curriculum_arm(run, arm, origin, plan, digest, thermal, show):
    worker = partial(curriculum_worker, directory=BANK.resolve(), digest=plan["bank"]["sha256"],
                     stream=plan["arms"][arm]["stream"])
    train_arm(run, arm, origin, plan, digest, thermal, show, worker_type=worker,
              observer_type=CurriculumObserver, log_type=CurriculumLog)
    training_chain(run.parent, arm, plan, digest, thermal.poll, complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "smoke", "validate", "train", "evaluate", "consolidate"))
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    parser.add_argument("--restart-arm", choices=tuple(ARMS))
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED} antes de chamar o Python")
    if args.restart_arm and args.action != "train":
        parser.error("--restart-arm requer train")
    root = OUTPUT.resolve()
    if root != OUTPUT.parent.resolve() / OUTPUT.name:
        parser.error("O destino do currículo precisa ser um diretório próprio")
    root.mkdir(exist_ok=True)
    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    with (writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN), writer_lock(CONTROL_RUN),
          writer_lock(LATE_RUN), writer_lock(root)):
        lock_check(root, ARMS)
        require_live_csv(thermal)
        free = check_space(root, 2 * GIB)
        if args.action == "freeze":
            origin, base, _, _, _ = historical_plan()
            bank_sha = freeze_bank(BANK, origin, excluded_seeds(base), thermal.poll)
            print(f"Banco congelado {BANK} | SHA-256 {bank_sha}", flush=True)
            return
        if args.action == "smoke":
            from .validate_ppo_curriculum import smoke

            smoke(thermal)
            return
        origin, plan, reused = prepare(thermal.poll)
        planning = args.action in ("validate", "train")
        digest = use_plan(root, plan, create=planning)
        if planning:
            for arm in ARMS:
                if arm == args.restart_arm:
                    continue
                if not training_chain(root, arm, plan, digest, thermal.poll) and has_attempt(root / arm):
                    raise ValueError(f"{arm} sem fronteira publicada. Examine a tentativa antes de --restart-arm {arm}.")
            print(f"Plano {digest} | D1 e D2, 256 rollouts por braço | {free / GIB:.1f} GiB livres | "
                  f"{thermal.current_c:.1f} °C | 320 partidas históricas validadas.", flush=True)
            if args.action == "train":
                train_all(root, origin, plan, digest, thermal, args.restart_arm, arms=tuple(ARMS),
                          arm_trainer=train_curriculum_arm)
        else:
            eval_plan = evaluation_plan(root, plan, digest, reused, thermal.poll)
            if args.action == "evaluate":
                evaluate(root / "evaluation", eval_plan, reused, thermal)
            else:
                consolidate(root, plan, digest, eval_plan, reused, thermal)


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        sys.exit(f"Proteção térmica PPO. Motivo {exc}. Confira a leitura do HWiNFO.")
    except (KeyboardInterrupt, InterruptedError) as exc:
        sys.exit(str(exc) or "Interrompido pelo operador.")
