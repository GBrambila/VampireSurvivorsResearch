"""Prepara e executa, em operações separadas, o piloto supervisionado V4."""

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
from .ppo_preference_data import REPORT
from .ppo_preference_evaluation import consolidate, evaluate, evaluation_plan
from .ppo_preference_protocol import (ARMS, CONTROL_RUN, HASH_SEED, OUTPUT, RUN, prepare, run_arm, support,
                                      training_chain, verified_preparation, verify_sources)
from .ppo_preference_update import adjustment_batch
from .ppo_progressive_training import has_attempt
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import GIB, check_space, lock_check, require_live_csv, train_all, use_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("support", "prove", "validate", "train", "evaluate", "consolidate"))
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    parser.add_argument("--restart-arm", choices=ARMS)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED}")
    if args.restart_arm and args.action != "train":
        parser.error("--restart-arm exige train")

    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    REPORT.mkdir(exist_ok=True)
    with (writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN), writer_lock(CONTROL_RUN),
          writer_lock(REPORT)):
        require_live_csv(thermal)
        manifest, vectors, files = support()
        if args.action == "support":
            print(f"Suporte verificado. Pares congelados em {REPORT / 'pairs.json'}.", flush=True)
            return
        lock_check(CONTROL_RUN, ("A1", "A2"))
        origin, plan, reused = prepare(manifest, files, thermal.poll)
        batch_for = partial(adjustment_batch, manifest["splits"]["train"], vectors)
        if args.action == "prove":
            from .validate_ppo_preference import prove

            check_space(OUTPUT, GIB)
            prove(origin, plan, batch_for, manifest["splits"]["train"], vectors, thermal)
            return

        plan = verified_preparation(plan)
        root = OUTPUT.resolve()
        if root != OUTPUT.parent.resolve() / OUTPUT.name:
            raise ValueError("O piloto requer um diretório independente")
        planning = args.action in ("validate", "train")
        if planning:
            root.mkdir(exist_ok=True)
        with writer_lock(root):
            lock_check(root, ARMS)
            free = check_space(root, GIB if planning else 64 * 1024**2)
            digest = use_plan(root, plan, create=planning)
            if planning:
                for arm in ARMS:
                    if arm != args.restart_arm and not training_chain(root, arm, plan, digest, thermal.poll) and has_attempt(root / arm):
                        raise ValueError(f"{arm} não tem fronteira válida. Examine a tentativa antes de usar --restart-arm {arm}.")
                print(f"Plano {digest} | 41 rollouts por braço | 80 partidas novas previstas | "
                      f"{free / GIB:.1f} GiB livres | {thermal.current_c:.1f} °C", flush=True)
                if args.action == "train":
                    train_all(root, origin, plan, digest, thermal, args.restart_arm, arms=ARMS,
                              arm_trainer=partial(run_arm, batch_for=batch_for))
            else:
                selected = evaluation_plan(root, plan, digest, reused, thermal.poll)
                if args.action == "evaluate":
                    evaluate(root / "evaluation", selected, reused, thermal)
                else:
                    consolidate(root, plan, digest, selected, reused, manifest, vectors, thermal)
            verify_sources(plan["sources_sha256"], thermal.poll)


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        sys.exit(f"Proteção térmica PPO. Motivo {exc}. Confira o HWiNFO.")
    except (KeyboardInterrupt, InterruptedError) as exc:
        sys.exit(str(exc) or "Interrompido pelo operador.")
