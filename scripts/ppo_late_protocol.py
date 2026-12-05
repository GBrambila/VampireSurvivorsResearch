"""Valida a origem, as fronteiras e os controles arquivados da Parte 3.3."""

from pathlib import Path
from hashlib import sha256
import json
from subprocess import check_output

from vs_sim.research.checkpoint import CONTINUATION_FILE, _file_digest, runtime_versions
from vs_sim.research.monitoring import read_status

from . import ppo_progressive_evaluation as evaluation
from .ppo_confirmation_common import read_json
from .ppo_late_weighting import CONTROL_PREFIX, LATE_S, MULTIPLIER, update_digest
from .ppo_progressive_training import read_update_prefix, verified_checkpoints
from .run_ppo_progressive import DIAGNOSTICS, HASH_SEED, OUTPUT as CONTROL_RUN, prepare as prepare_progressive
from .run_ppo_selective_experiment import file_hashes


BASE_REVISION = "2701f20"
PAIRS = ((7123, "A1", "C1"), (7124, "A2", "C2"))
ARMS = {trial: {"stream": stream, "clip_mode": "global", "actor_critic_limits": None,
                "actor_temporal_weighting": {"start_s": LATE_S, "multiplier": MULTIPLIER,
                                             "normalization": "whole_rollout_mean", "scope": "clipped_surrogate_only"}}
        for stream, _, trial in PAIRS}
DIAGNOSTIC = DIAGNOSTICS / "late-experience-weighting-v4"
OUTPUT = Path("runs/ppo-experiments/v4-late-experience-weighting-256")
SLICES = (("early", 0.0, 120.0), ("middle", 120.0, LATE_S), ("late", LATE_S, 487.0))
BOUNDARIES = (("early", "A2", 0), ("late", "B2", 41))
BRIDGE_MODULES = ("ppo_behavior_replay", "ppo_progressive_training", "run_ppo_progressive",
                  "ppo_progressive_evaluation")
NEW_MODULES = ("ppo_late_protocol", "ppo_late_weighting", "ppo_late_evaluation",
               "diagnose_ppo_late_weighting", "run_ppo_late_weighting")
CRITERIA = {
    "primary_panel": "main",
    "milestones": [0, 128, 256],
    "effect": "C − A, por stream, painel e modo, com IC95% pareado por seed",
    "both_streams_strict_gain": ["reach_300", "reach_315", "time_s"],
    "both_streams_no_decline": ["reach_360", "survival_p10", "xp_per_minute", "return"],
    "both_streams_no_increase": ["death_before_60_s", "death_before_120_s", "early_damage_per_minute"],
    "early_hp_no_decline": ["hp_60_unconditional", "hp_120_unconditional"],
    "phase_offense": ("XP/min e abates/min antes de 120 s e XP/min a partir de 300 s. "
                      "Contrastes só onde houver numerador em ambos os checkpoints. "
                      "Em C, acompanhar a diferença 128–256 com cobertura pareada explícita."),
    "guard_missing_is_unverified": True,
    "consistent_refinement": evaluation.CRITERIA["consistent_refinement"],
    "uncertainty": evaluation.CRITERIA["uncertainty"],
}


def verify_control_code(archived, current):
    adapted = {str(Path("scripts") / f"{name}.py") for name in BRIDGE_MODULES}
    if archived.keys() != current.keys():
        raise ValueError("Inventário de código divergente do plano dos controles")
    for file, digest in archived.items():
        if current[file] == digest:
            continue
        if file in adapted:
            blob = check_output(["git", "cat-file", "blob", f"{BASE_REVISION}:{Path(file).as_posix()}"])
            if sha256(blob).hexdigest() == digest:
                continue
        raise ValueError(f"Código do protocolo histórico incompatível em {file}")


def historical_plan():
    origin, effective, fallback = prepare_progressive()
    path = CONTROL_RUN / "plan.json"
    plan = read_json(path)
    if {key: value for key, value in plan.items() if key != "code_sha256"} != {
            key: value for key, value in effective.items() if key != "code_sha256"}:
        raise ValueError("O plano arquivado e a configuração efetiva V4 divergem")
    verify_control_code(plan["code_sha256"], effective["code_sha256"])
    return origin, plan, _file_digest(path), effective["code_sha256"], fallback["origin"]


def checkpoints_for(arm, plan, digest, poll):
    folder = CONTROL_RUN / arm
    chain = dict((progress["rollout"], (checkpoint, progress))
                 for checkpoint, progress in verified_checkpoints(folder, arm, plan, digest, poll))
    if set(chain) != set(plan["publications"]):
        raise ValueError(f"Histórico incompleto no braço {arm}")
    status = read_status(folder)
    if (status["status"] != "completed" or status["stop_reason"] != "transition_budget"
            or status["latest"] != chain[plan["new_rollouts"]][1]["reference"]):
        raise ValueError(f"Conclusão inválida no braço {arm}")
    return chain


def checkpoint_hashes(checkpoint, *, continuation=False):
    paths = [checkpoint.directory / "manifest.json", checkpoint.model_path]
    if continuation:
        paths.append(checkpoint.directory / CONTINUATION_FILE)
    return file_hashes(*paths)


def controls_and_evaluations(plan, digest, archived_origin, poll):
    folder = CONTROL_RUN / "evaluation"
    path = folder / "plan.json"
    archived, status, eval_digest = read_json(path), read_json(folder / "status.json"), _file_digest(path)
    if (archived["training_plan_sha256"] != digest or archived["settings"] != plan["evaluation"]["settings"]
            or archived["runtime"] != runtime_versions() or status["status"] != "completed"
            or status["plan_sha256"] != eval_digest or status["completed_new"] != len(archived["tasks"])):
        raise ValueError("Bateria arquivada incompatível com o plano dos controles")
    reused = list(archived_origin)
    if any(archived["reused_sha256"][row["id"]] != evaluation.episode_digest(row) for row in archived_origin):
        raise ValueError("As partidas da origem divergem dos resultados reaproveitados")
    sources = {str(CONTROL_RUN / "plan.json"): digest,
               **file_hashes(path, folder / "status.json", folder / "summary.json")}
    controls = {}
    for stream, arm, trial in PAIRS:
        poll()
        treatment = plan["arms"][arm]
        if treatment != {"stream": stream, "clip_mode": "global", "actor_critic_limits": None}:
            raise ValueError(f"O controle {arm} não reproduz o stream e clipping esperados")
        chain = checkpoints_for(arm, plan, digest, poll)
        zero, initial = chain[0]
        eight, prefix = chain[CONTROL_PREFIX]
        last = chain[plan["new_rollouts"]][1]
        if (initial["state"] != plan["initial"] or prefix["first_rollout"] != plan["pilots"][arm]["first_rollout"]
                or not chain[41][1]["prefix"]["equivalent"]
                or chain[41][1]["prefix"] != archived["prefix_equivalence"][arm]):
            raise ValueError(f"Origem, primeira coleta ou verificação histórica divergente em {arm}")
        log = CONTROL_RUN / arm / "updates.jsonl"
        published = read_update_prefix(log, last, plan)
        if _file_digest(log) != sha256(published).hexdigest():
            raise ValueError(f"Log com cauda posterior à conclusão em {arm}")
        unit = read_update_prefix(log, prefix, plan)
        first = CONTROL_RUN / arm / "first-minibatch.json"
        controls[trial] = {"arm": arm, "stream": stream, "first_rollout": prefix["first_rollout"],
                           "first_minibatch": read_json(first)["fingerprints"],
                           "unit_update_sha256": [update_digest(json.loads(line)) for line in unit.splitlines()],
                           "unit_prefix_final": prefix["state"], "unit_prefix_rollouts": CONTROL_PREFIX}
        sources.update(file_hashes(first, log, CONTROL_RUN / arm / "monitor.json"))
        sources.update(checkpoint_hashes(zero, continuation=True))
        sources.update(checkpoint_hashes(eight, continuation=True))
        for panel, marks in evaluation.ANCHORS.items():
            for rollout in marks:
                checkpoint, _ = chain[rollout]
                sample = f"{arm}-{rollout:03d}"
                identities = checkpoint_hashes(checkpoint)
                selection = archived["selection"][sample]
                if (Path(selection["checkpoint"]).resolve() != checkpoint.directory.resolve()
                        or {Path(name).resolve(): value for name, value in selection["source_sha256"].items()}
                        != {Path(name).resolve(): value for name, value in identities.items()}):
                    raise ValueError(f"Avaliação não pertence ao checkpoint {sample}")
                sources.update(identities)
                for key, task in evaluation.tasks_for(panel, sample).items():
                    if archived["tasks"][key] != task:
                        raise ValueError(f"Partida arquivada fora do protocolo {key}")
                    file = folder / "episodes" / f"{key}.json"
                    reused.append(evaluation.read_episode(file, key, task, eval_digest))
                    sources.update(file_hashes(file))
    if len(reused) != 320 or len({row["id"] for row in reused}) != 320:
        raise ValueError("Cobertura inesperada dos controles ou da origem")
    return controls, reused, sources


def verified_diagnostic(directory, baseline_sha, controls, poll):
    file = directory / "summary.json"
    result = read_json(file)
    if (result["status"] != "completed" or result["historical_plan_sha256"] != baseline_sha
            or result["versions"] != runtime_versions() or result["decisions"] != 8192
            or set(result["rollouts"]) != {"A2/1", "A2/2", "B2/42", "B2/43"} or not result["sources_unchanged"]
            or not all(row["weights_adam_unchanged"] and row["decisions"] == 2048 for row in result["rollouts"].values())
            or not all(result["restoration"][case]["restored_exactly"] for case, _, _ in BOUNDARIES)
            or set(result["unit_controls"]) != set(controls)
            or not all(result["mixed_test"]["properties"].values())):
        raise ValueError("Conclua a coleta congelada e a validação matemática antes de preparar o experimento")
    for arm, control in controls.items():
        proof = result["unit_controls"][arm]
        if (proof["first_rollout"] != control["first_rollout"]
                or proof["first_minibatch"] != control["first_minibatch"]
                or not proof["identical"] or proof["historical_update_sha256"] != control["unit_update_sha256"][0]):
            raise ValueError(f"A equivalência com o controle arquivado permanece sem comprovação em {arm}")
    for file_name, digest in result["artifact_sha256"].items():
        if Path(file_name).name != file_name or _file_digest(directory / file_name) != digest:
            raise ValueError(f"Diagnóstico publicado incompatível em {file_name}")
    for name, digest in result["source_sha256"].items():
        poll()
        if _file_digest(Path(name)) != digest:
            raise ValueError(f"Origem do diagnóstico mudou em {name}")
    return file_hashes(file)


def prepare(poll, diagnostic=DIAGNOSTIC):
    origin, plan, digest, code, archived = historical_plan()
    controls, reused, sources = controls_and_evaluations(plan, digest, archived, poll)
    proof = verified_diagnostic(diagnostic, digest, controls, poll)
    code.update(file_hashes(*(Path("scripts") / f"{name}.py" for name in NEW_MODULES)))
    return origin, {**plan, "kind": "late_actor_weighting_v1", "arms": ARMS, "pilots": {},
                    "controls": controls, "criteria": CRITERIA, "code_sha256": code,
                    "original_progressive_plan_sha256": digest, "diagnostic_sha256": proof,
                    "sources_sha256": {**plan["sources_sha256"], **sources, **proof}}, reused
