"""Proveniência e publicação da continuação seletiva de D1 e D2."""

from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import pickle
import zlib

from vs_sim.research.checkpoint import (CONTINUATION_FILE, _file_digest, load_checkpoint_model, read_checkpoint,
                                        runtime_versions, save_checkpoint)
from vs_sim.research.monitoring import RunJournal, read_status, writer_lock
from vs_sim.research.policy_panel import preserve_training_rng

from .analyze_ppo_curriculum import read_evaluations, record_hash
from .ppo_confirmation_common import read_json
from .ppo_curriculum_protocol import BANK, OUTPUT as CURRICULUM_RUN, prepare as prepare_curriculum
from .ppo_curriculum_protocol import training_chain as curriculum_chain
from .ppo_late_protocol import checkpoint_hashes
from .ppo_progressive_evaluation import CRITERIA as HISTORICAL_CRITERIA, episode_digest
from .ppo_progressive_training import (ProgressivePPO, arm_metadata, has_attempt, read_update_prefix, train_arm,
                                      verified_checkpoints)
from .ppo_retention_update import (COEFFICIENT, DIAGNOSTIC_EVERY, EARLY_S, RetentionLog, RetentionObserver,
                                  actor_digest, actor_network, retention_worker)
from .ppo_selective_updates import training_state
from .run_ppo_progressive import DIAGNOSTICS, use_plan
from .run_ppo_selective_experiment import file_hashes


OUTPUT = Path("runs/ppo-experiments/v4-selective-kl-retention-128")
VALIDATION = DIAGNOSTICS / "selective-kl-retention-v4"
START, PROOF_END, FINAL = 128, 136, 256
PAIRS = ((7123, "D1", "E1"), (7124, "D2", "E2"))
ARMS = tuple(arm for _, _, arm in PAIRS)
PREPARATORY_BUDGET = 32768
APPROVED_ANALYSIS_SHA = "dae8c0b500de5f71cb8f425afbea443fc6ae47e294b9b19a50b4e7e9c65f123a"

CRITERIA = {
    "reference": "cada E contra seu D-128 e D-256, separadamente por painel e modo",
    "retention_floor": {"hp_60_unconditional": -6, "hp_120_unconditional": -6, "survival_p10": -10},
    "early_death_ceiling": {"death_before_60_s": .05, "death_before_120_s": .05},
    "D2_direction_vs_256": "HP60, HP120 e P10 sem queda, mortes precoces sem aumento e "
                           "ganho estrito de HP120, P10 ou mortes antes de 120 s",
    "progress_floor": {"time_s": -10, "return": -2, "reach_315": -.05, "reach_360": -.05},
    "offense_relative_floor": {"xp_per_minute": -.05, "kills_per_minute": -.05,
                               "early_xp_per_minute": -.05, "early_kills_per_minute": -.05,
                               "late_xp_per_minute": -.05, "late_kills_per_minute": -.05},
    "damage_ceiling_hp_per_min": {"early_damage_per_minute": 5, "post_120_damage_per_minute": 5},
    "phase_min_paired_exposures": 10,
    "preservation": "Margens sobre estimativas pareadas. Cobertura insuficiente deixa a guarda em aberto.",
    "replication": "Priorizar E2; exigir preservação em E1. Confirmar em ambos os painéis dentro de cada modo.",
    "historical_refinement": HISTORICAL_CRITERIA["consistent_refinement"],
    "uncertainty": HISTORICAL_CRITERIA["uncertainty"],
}


def read_continuation(checkpoint, arm, digest):
    path = checkpoint.directory / CONTINUATION_FILE
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checkpoint.manifest["continuation_sha256"]:
        raise ValueError(f"Continuidade alterada em {path}")
    state = pickle.loads(zlib.decompress(raw))
    if ((state["version"], state["arm"], state["plan_sha256"], state["step"]) !=
            (1, arm, digest, checkpoint.manifest["timesteps"])):
        raise ValueError(f"Identidade de continuidade incompatível em {path}")
    return state


def checkpoint_files(checkpoint):
    return {**checkpoint_hashes(checkpoint), **file_hashes(checkpoint.directory / CONTINUATION_FILE)}


def prepare(poll):
    _, frozen, previous_episodes = prepare_curriculum(poll)
    original_digest = use_plan(CURRICULUM_RUN, frozen)
    if (frozen["runtime"] != runtime_versions() or frozen["rollout_transitions"] != 2048
            or frozen["publications"][-1] != FINAL or len(frozen["starting_worker_seeds"]["cursors"]) != 8):
        raise ValueError("Configuração de retomada diferente do currículo aprovado")
    analysis_path = DIAGNOSTICS / "curriculum-analysis-v4/results.json"
    sources = {}
    record_hash(analysis_path, sources, APPROVED_ANALYSIS_SHA)
    approved = read_json(analysis_path)["sources_sha256"]
    record_hash(CURRICULUM_RUN / "plan.json", sources, original_digest)

    selected, arms, branches = {}, {}, {}
    for stream, control, arm in PAIRS:
        chain = curriculum_chain(CURRICULUM_RUN, control, frozen, original_digest, poll, complete=True)
        marks = {progress["rollout"]: (cp, progress) for cp, progress in chain}
        for mark in (START, PROOF_END, FINAL):
            cp, progress = marks[mark]
            for path in checkpoint_files(cp):
                expected = approved.get(Path(path).as_posix())
                if mark != PROOF_END and expected is None:
                    raise ValueError(f"Fonte ausente da análise aprovada em {path}")
                record_hash(path, sources, expected)
            if mark != PROOF_END:
                selected[f"{control}-{mark}"] = cp
        path = CURRICULUM_RUN / control / "updates.jsonl"
        record_hash(path, sources, approved[path.as_posix()])
        cp, progress = marks[START]
        with preserve_training_rng():
            source = load_checkpoint_model(cp, ProgressivePPO, force_reset=False)
            if training_state(source) != progress["state"]:
                raise ValueError("Ator, crítico ou Adam divergente na fronteira 128")
            reference_sha = actor_digest(actor_network(source.policy))
        arms[arm] = {**frozen["arms"][control], "selective_kl": {
            "coefficient": COEFFICIENT, "direction": "reference_to_current", "action_count": 9,
            "eligible_before_s": EARLY_S, "clock": "sim_pre_action_absolute",
            "reduction": "whole_minibatch_mean", "reference_checkpoint": cp.directory.as_posix(),
            "reference_actor_sha256": reference_sha, "gradient_probe_every_rollouts": DIAGNOSTIC_EVERY,
            "additional_rollouts": FINAL - START,
            "additional_transitions": (FINAL - START) * frozen["rollout_transitions"]}}
        if arms[arm]["stream"] != stream:
            raise ValueError("Stream arquivado incompatível")
        branches[arm] = {"control": control, "start": str(cp.directory), "initial_state": progress["state"],
                         "boundary_136": str(marks[PROOF_END][0].directory),
                         "boundary_256": str(marks[FINAL][0].directory),
                         "updates_prefix_sha256": progress["updates_sha256"], "updates_prefix_bytes": progress["updates_bytes"],
                         "inherited_training_seconds": progress["reference"]["training_seconds"],
                         "source_plan_sha256": original_digest}

    reused, _ = read_evaluations(frozen, original_digest, selected, previous_episodes, sources, poll)
    for path, expected in sources.items():
        if path in approved and expected != approved[path]:
            raise ValueError(f"Avaliação divergente da Parte 3.4 em {path}")
    modules = ("ppo_retention_update", "ppo_retention_protocol", "validate_ppo_retention",
               "ppo_retention_evaluation", "run_ppo_retention")
    plan = {**frozen, "kind": "selective_kl_curriculum_v1",
            "publications": list(range(START, FINAL + 1, 8)), "pilots": {}, "arms": arms,
            "branch_rollout": START, "additional_rollouts": FINAL - START,
            "additional_transitions": (FINAL - START) * frozen["rollout_transitions"],
            "branches": branches, "criteria": CRITERIA, "curriculum_plan_sha256": original_digest,
            "code_sha256": {**frozen["code_sha256"], **file_hashes(*(Path("scripts") / f"{name}.py" for name in modules))},
            "sources_sha256": {**frozen["sources_sha256"], **sources},
            "evaluation": {**frozen["evaluation"], "new": {"main": [FINAL], "complementary": [FINAL]},
                           "reused_sha256": {row["id"]: episode_digest(row) for row in reused}},
            "actor_loss": "clipped_surrogate_and_selective_reference_kl"}
    return plan, reused


def fork_binding(plan):
    """Identidade da prova dinâmica, independente da renderização da avaliação."""
    keys = ("curriculum_plan_sha256", "runtime", "bank", "branches", "arms")
    sources = plan["sources_sha256"]
    files = {Path(path) for row in plan["branches"].values() for path in
             (row["start"], row["boundary_136"], row["boundary_256"])}
    paths = {p for p in sources if Path(p).parent in files}
    return {**{key: plan[key] for key in keys}, "source_sha256": {p: sources[p] for p in sorted(paths)},
            "update_code_sha256": _file_digest(Path("scripts/ppo_retention_update.py")),
            "fork_code_sha256": _file_digest(Path(__file__))}


def load_validation(plan):
    binding = fork_binding(plan)
    paths = [VALIDATION / name for name in ("neutral-equivalence.json", "mathematical-validation.json")]
    neutral, maths = map(read_json, paths)
    if (neutral["status"] != "completed" or neutral["decisions"] != PREPARATORY_BUDGET
            or neutral["binding"] != binding or not neutral["sources_unchanged"]
            or set(neutral["arms"]) != set(ARMS)
            or any(not all(row["checks"].values()) for row in neutral["arms"].values())
            or maths["status"] != "completed" or maths["binding"] != binding
            or not all(maths["checks"].values())):
        raise ValueError("A continuidade neutra e a validação matemática precisam estar aprovadas")
    return file_hashes(*paths)


def expected_boundary(plan, arm):
    start = read_checkpoint(Path(plan["branches"][arm]["start"]))
    control = plan["branches"][arm]["control"]
    archived = read_continuation(start, control, plan["curriculum_plan_sha256"])
    progress = start.manifest["training_progress"]["progressive"]
    prefix = read_update_prefix(start.directory.parents[1] / "updates.jsonl", progress, plan)
    source = checkpoint_files(start)
    if (any(plan["sources_sha256"][path.replace("\\", "/")] != value for path, value in source.items())
            or progress["rollout"] != START or progress["state"] != plan["branches"][arm]["initial_state"]):
        raise ValueError("Fronteira de origem alterada")
    return start, archived, progress, prefix


def publish_fork(run, arm, plan, digest, thermal):
    """Publica outro checkpoint oficial a partir da fronteira intacta de D."""
    run.mkdir(exist_ok=True)
    with writer_lock(run):
        if verified_checkpoints(run, arm, plan, digest, thermal.poll):
            return
        if has_attempt(run) and ({path.name for path in run.iterdir()} - {".writer.lock", "monitor.json",
                                                                          "updates.jsonl", "checkpoints"}):
            raise ValueError(f"Tentativa sem fronteira válida em {run}")
        start, archived, progress, prefix = expected_boundary(plan, arm)
        updates = run / "updates.jsonl"
        if not updates.exists():
            with updates.open("xb") as log:
                log.write(prefix)
                log.flush()
                os.fsync(log.fileno())
        if updates.read_bytes() != prefix:
            raise ValueError("O prefixo herdado no destino diverge da fronteira 128")
        journal = RunJournal(run)
        if journal.state["latest"] is not None or journal.state.get("status") not in (None, "starting"):
            raise ValueError("Monitor sem publicação compatível no destino")
        journal.set_status("starting")
        state = {**archived, "plan_sha256": digest, "arm": arm}
        path = run / progress["reference"]["checkpoint"]
        thermal.poll()
        with preserve_training_rng():
            model = load_checkpoint_model(start, ProgressivePPO, force_reset=False)
            if training_state(model) != progress["state"]:
                raise ValueError("O estado a publicar diverge dos pesos ou Adam da origem")
            save_checkpoint(path, model, start.manifest["scenario"], start.experiment,
                            start.manifest["training_seed_cursor"],
                            geometry_migration=start.manifest.get("geometry_migration"),
                            training_execution=start.manifest["training_execution"],
                            training_progress=start.manifest["training_progress"],
                            experiment_run=arm_metadata(arm, plan, digest),
                            continuation=zlib.compress(pickle.dumps(state, protocol=5), level=1))
            created, = verified_checkpoints(run, arm, plan, digest, thermal.poll)
            if created[0].manifest["training_execution"] != start.manifest["training_execution"]:
                raise ValueError("A publicação alterou a continuidade de coleta")
        journal.record_checkpoint(progress["reference"])


def training_chain(root, arm, plan, digest, poll, *, complete=False):
    chain = curriculum_chain(root, arm, plan, digest, poll, complete=complete)
    if not chain:
        return chain
    run = root / arm
    config = plan["arms"][arm]["selective_kl"]
    first, initial = chain[0]
    if (initial["rollout"] != START or initial["state"] != plan["branches"][arm]["initial_state"]
            or initial["updates_sha256"] != plan["branches"][arm]["updates_prefix_sha256"]):
        raise ValueError("A publicação inicial não corresponde à fronteira herdada")
    rows = read_update_prefix(run / "updates.jsonl", chain[-1][1], plan).splitlines()
    for line in rows[START:]:
        row = json.loads(line)["selective_kl"]
        if (row["coefficient"] != config["coefficient"]
                or row["reference_actor_sha256"] != config["reference_actor_sha256"]
                or row["eligible"] != sum(part["decisions"] for part in row["strata"].values())
                or row["decisions"] != plan["rollout_transitions"]
                or not isclose(row["eligible_fraction"] * row["decisions"], row["eligible"])):
            raise ValueError(f"Log de regularização incompatível em {run}")
    return chain


def train_branch(run, arm, plan, digest, thermal, show, *, log_type=RetentionLog):
    publish_fork(run, arm, plan, digest, thermal)
    training_chain(run.parent, arm, plan, digest, thermal.poll)
    config = plan["arms"][arm]["selective_kl"]
    initial = read_checkpoint(Path(plan["branches"][arm]["start"]))
    worker = partial(retention_worker, directory=BANK.resolve(), digest=plan["bank"]["sha256"],
                     stream=plan["arms"][arm]["stream"])
    observer = partial(RetentionObserver, coefficient=config["coefficient"], start_step=initial.manifest["timesteps"],
                       reference_checkpoint=initial.directory, reference_sha256=config["reference_actor_sha256"])
    train_arm(run, arm, initial, plan, digest, thermal, show, worker_type=worker,
              observer_type=observer, log_type=log_type)
    training_chain(run.parent, arm, plan, digest, thermal.poll, complete=True)


def neutral_plan(plan):
    trial = deepcopy(plan)
    trial["kind"] = "selective_kl_neutral_proof"
    for arm in ARMS:
        trial["arms"][arm]["selective_kl"]["coefficient"] = 0
    return trial
