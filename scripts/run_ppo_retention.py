"""Valida, executa e consolida em etapas a retenção seletiva PPO V4."""

import argparse
import os
from pathlib import Path
import sys

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from vs_sim.research.monitoring import writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop

from .diagnose_ppo_behavior import set_torch_runtime
from .ppo_curriculum_protocol import CONTROL_RUN, LATE_RUN
from .ppo_retention_evaluation import consolidate, evaluate, evaluation_plan
from .ppo_retention_protocol import (ARMS, CURRICULUM_RUN, OUTPUT, START, load_validation, prepare, train_branch,
                                    training_chain)
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import GIB, HASH_SEED, RUN, check_space, lock_check, require_live_csv, train_all, use_plan


def run_training(root, plan, digest, thermal):
    progress_plan = {**plan, "parent_timesteps": plan["parent_timesteps"] + START * plan["rollout_transitions"],
                     "new_rollouts": plan["additional_rollouts"], "new_transitions": plan["additional_transitions"]}

    def run_arm(run, arm, _origin, _progress_plan, _digest, guard, show):
        inherited_seconds = plan["branches"][arm]["inherited_training_seconds"]

        def progress(rollout, elapsed, published):
            show(rollout - START, max(0., elapsed - inherited_seconds), published - START)

        train_branch(run, arm, plan, digest, guard, progress)

    train_all(root, None, progress_plan, digest, thermal, None, arms=ARMS, arm_trainer=run_arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "train", "evaluate", "consolidate", "prove"))
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED} antes de chamar o Python")
    root = OUTPUT.resolve()
    if root != OUTPUT.parent.resolve() / OUTPUT.name:
        parser.error("O destino da Parte 3.5 precisa ser próprio")
    root.mkdir(exist_ok=True)
    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    with (writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN), writer_lock(CONTROL_RUN),
          writer_lock(LATE_RUN), writer_lock(CURRICULUM_RUN), writer_lock(root)):
        lock_check(CURRICULUM_RUN, ("D1", "D2"))
        lock_check(root, ARMS)
        require_live_csv(thermal)
        free = check_space(root, 2 * GIB if args.action in ("prove", "validate", "train") else 64 * 1024**2)
        plan, reused = prepare(thermal.poll)
        if args.action == "prove":
            from .validate_ppo_retention import prove

            prove(plan, thermal)
            return
        plan["validation_sha256"] = load_validation(plan)
        planning = args.action in ("validate", "train")
        digest = use_plan(root, plan, create=planning)
        if planning:
            for arm in ARMS:
                training_chain(root, arm, plan, digest, thermal.poll)
            print(f"Plano {digest} | 128 rollouts novos por braço | 160 partidas novas previstas | "
                  f"{free / GIB:.1f} GiB livres | {thermal.current_c:.1f} °C", flush=True)
            if args.action == "train":
                run_training(root, plan, digest, thermal)
        else:
            selected = evaluation_plan(root, plan, digest, reused, thermal.poll)
            if args.action == "evaluate":
                evaluate(root / "evaluation", selected, reused, thermal)
            else:
                consolidate(root, plan, digest, selected, reused, thermal)


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        sys.exit(f"Proteção térmica PPO. Motivo {exc}. Confira o HWiNFO.")
    except (KeyboardInterrupt, InterruptedError) as exc:
        sys.exit(str(exc) or "Interrompido pelo operador.")
