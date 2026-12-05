"""Valida, treina sequencialmente, avalia ou consolida somente C1 e C2."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

from vs_sim.research.monitoring import writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, thermal_from_args

from .diagnose_ppo_behavior import set_torch_runtime
from .ppo_late_evaluation import consolidate, evaluate, evaluation_plan, training_chain
from .ppo_late_protocol import ARMS, CONTROL_RUN, DIAGNOSTIC, HASH_SEED, OUTPUT, prepare
from .ppo_late_weighting import LateEnv, LateLog, LateObserver, LatePPO
from .ppo_progressive_training import has_attempt, train_arm
from .run_ppo_progressive import GIB, RUN, check_space, lock_check, require_live_csv, train_all, use_plan


train_late_arm = partial(train_arm, model_type=LatePPO, observer_type=LateObserver, log_type=LateLog,
                        worker_type=LateEnv)


def strict_thermal(path):
    return thermal_from_args(argparse.Namespace(
        require_thermal=True, hwinfo_csv=path, hwinfo_column="CPU (Tctl/Tdie) [°C]",
        hwinfo_separator=",", hwinfo_time_format="%d.%m.%Y %H:%M:%S.%f",
        no_thermal_monitor=False, thermal_sample=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "train", "evaluate", "consolidate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--diagnostic", type=Path, default=DIAGNOSTIC)
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    parser.add_argument("--restart-arm", choices=tuple(ARMS))
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED} antes de chamar o Python")
    if args.restart_arm and args.action != "train":
        parser.error("--restart-arm requer train")
    root = args.output.resolve()
    if root.parent != Path("runs/ppo-experiments").resolve() or root in (RUN.resolve(), CONTROL_RUN.resolve()):
        parser.error("Escolha um novo diretório irmão dos experimentos históricos")
    planning = args.action in ("validate", "train")
    if planning:
        root.mkdir(exist_ok=True)
    elif not root.is_dir():
        parser.error("O diretório de treinamento ainda não existe")

    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    with (writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN),
          writer_lock(CONTROL_RUN), writer_lock(root)):
        lock_check(root, ARMS)
        thermal.poll()
        free = check_space(root, 2 * GIB if planning else 64 * 1024**2)
        origin, plan, reused = prepare(thermal.poll, args.diagnostic)
        require_live_csv(thermal)
        digest = use_plan(root, plan, create=planning)
        if planning:
            for arm in ARMS:
                if arm == args.restart_arm:
                    continue
                if not training_chain(root, arm, plan, digest, thermal.poll) and has_attempt(root / arm):
                    raise ValueError(f"{arm} está sem fronteira válida. Examine a tentativa e use --restart-arm {arm}.")
            print(f"Plano {digest} | C1 e C2, {plan['new_rollouts']} rollouts por braço | {free / GIB:.1f} GiB livres | "
                  f"{thermal.current_c:.1f} °C | 320 partidas históricas validadas.", flush=True)
            if args.action == "train":
                train_all(root, origin, plan, digest, thermal, args.restart_arm, arms=tuple(ARMS),
                          arm_trainer=train_late_arm)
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
