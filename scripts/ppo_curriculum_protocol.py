"""Plano congelado e verificação das publicações da Parte 3.4."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from vs_sim.research.checkpoint import _file_digest
from vs_sim.research.monitoring import read_status

from . import ppo_progressive_evaluation as evals
from .ppo_confirmation_common import read_json
from .ppo_curriculum_bank import DOMAINS, MIXTURE, REPORT, validate_bank
from .ppo_curriculum_report_revision import REPORT_PATCH_HASHES
from .ppo_late_protocol import CONTROL_RUN, OUTPUT as LATE_RUN, controls_and_evaluations, historical_plan
from .ppo_progressive_training import read_update_prefix, verified_checkpoints
from .run_ppo_selective_experiment import file_hashes


OUTPUT = Path("runs/ppo-experiments/v4-authentic-curriculum-256")
BANK = REPORT / "bank"
VALIDATION = REPORT / "validation.json"
PAIRS = ((7123, "A1", "D1"), (7124, "A2", "D2"))
ARMS = {arm: {"stream": stream, "clip_mode": "global", "actor_critic_limits": None,
              "authentic_curriculum": {"version": 1, "reset_percent": list(MIXTURE.items()),
                                      "state_sampling": "shuffled_within_band_per_worker"}}
        for stream, _, arm in PAIRS}
CRITERIA = {
    "primary_panel": "main",
    "milestones": [0, 128, 256],
    "strict_gain_vs_control_at_256": ["reach_315", "reach_360"],
    "no_decline_vs_control_or_origin_at_256": [
        "time_s", "survival_p10", "xp_per_minute", "kills_per_minute", "return",
        "hp_60_unconditional", "hp_120_unconditional"],
    "no_increase_vs_control_or_origin_at_256": ["death_before_60_s", "death_before_120_s", "early_damage_per_minute"],
    "no_decline_128_to_256": ["reach_315", "reach_360", "xp_per_minute", "kills_per_minute"],
    "no_decline_vs_origin_at_256": ["reach_315", "reach_360"],
    "phase_guard": {"no_decline": ["early_xp_per_minute", "early_kills_per_minute"],
                    "comparisons": ["D256−A256", "D256−origem", "D256−D128"], "missing": "indisponível"},
    "replication": "Direção e guardas em ambos os streams, por modo. Confirmar nos painéis, sem agregar modos.",
    "consistent_refinement": evals.CRITERIA["consistent_refinement"],
    "uncertainty": evals.CRITERIA["uncertainty"],
}


def excluded_seeds(plan):
    return {seed for seeds in plan["evaluation"]["panels"].values() for seed in seeds} | set(
        plan["evaluation"]["reserved_unused"])


def current_code(base):
    modules = ("ppo_curriculum_bank", "ppo_curriculum_training", "ppo_curriculum_protocol", "ppo_curriculum_evaluation",
               "run_ppo_curriculum", "validate_ppo_curriculum", "ppo_continuation_inventory", "ppo_late_protocol",
               "ppo_late_evaluation", "ppo_late_weighting")
    return {**base, **file_hashes(*(Path("scripts") / f"{name}.py" for name in modules))}


def prepare_inputs(poll):
    origin, baseline, baseline_sha, code, archives = historical_plan()
    controls, reused, sources = controls_and_evaluations(baseline, baseline_sha, archives, poll)
    bank_sha = _file_digest(BANK / "manifest.json")
    bank = validate_bank(BANK, bank_sha, origin, excluded_seeds(baseline), poll)
    return origin, baseline, baseline_sha, current_code(code), controls, reused, bank_sha, bank, sources


def compatible_code(frozen, current):
    if frozen == current:
        return True
    # Aceita somente a revisão do relatório especificada pelos hashes, mantendo o plano original.
    if any(frozen.get(path) != before for path, (before, _) in REPORT_PATCH_HASHES.items()):
        return False
    return current == {**frozen, **{path: after for path, (_, after) in REPORT_PATCH_HASHES.items()}}


def prepare(poll):
    origin, baseline, baseline_sha, code, controls, reused, bank_sha, bank, sources = prepare_inputs(poll)
    proof = read_json(VALIDATION)
    if (proof["status"] != "completed" or proof["bank_sha256"] != bank_sha
            or proof["original_progressive_plan_sha256"] != baseline_sha or not compatible_code(proof["code_sha256"], code)
            or proof["decisions"] > 8192 or not proof["sources_unchanged"]
            or not all(proof["checks"].values()) or set(proof["controls"]) != {"A1", "A2"}):
        raise ValueError("A validação dinâmica do currículo está ausente ou incompatível")
    for _, control, identifier in PAIRS:
        want = controls["C" + identifier[-1]]
        got = proof["controls"][control]
        if (not all(got["checks"].values()) or got["first_rollout"] != want["first_rollout"]
                or got["first_minibatch"] != want["first_minibatch"]
                or got["first_update_sha256"] != want["unit_update_sha256"][0]):
            raise ValueError(f"A equivalência do currículo desligado não foi comprovada com {control}")
    plan = {**baseline, "kind": "authentic_curriculum_v1", "arms": ARMS, "pilots": {},
            "controls": {arm: {"arm": control, "stream": stream, "disabled_equivalence": proof["controls"][control]}
                         for stream, control, arm in PAIRS},
            "criteria": CRITERIA, "code_sha256": proof["code_sha256"], "original_progressive_plan_sha256": baseline_sha,
            "bank": {"manifest": (BANK / "manifest.json").as_posix(), "sha256": bank_sha,
                     "suffix_holdout_seeds": bank["suffix_holdout_seeds"]},
            "sources_sha256": {**baseline["sources_sha256"], **sources, **bank["source_sha256"],
                               **file_hashes(VALIDATION, BANK / "manifest.json")},
            "actor_loss": "clipped_surrogate_unit_weights"}
    return origin, json.loads(json.dumps(plan, allow_nan=False)), reused


def _check_worker(row, rank, events, tallies, initial_cursor, execution, bank_sha):
    if (row["worker"] != rank or row["bank_sha256"] != bank_sha or row["assigned"] != len(events)
            or [event["reset"] for event in events] != list(range(1, len(events) + 1))
            or row["current"] != events[-1]
            or row["history_sha256"] != sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()):
        raise ValueError("O histórico de seleção do currículo diverge da publicação")
    restored = [event for event in events if event["state"] is not None]
    natural = len(events) - len(restored)
    if (natural != row["natural_resets"] or execution["worker_episode_cursors"][rank] != initial_cursor + natural
            or Counter(event["state"] for event in restored) != row["state_counts"]
            or Counter(str(event["seed"]) for event in restored) != row["seed_counts"]
            or row["restored"] != tallies):
        raise ValueError("Cursores naturais ou contagem de estados restaurados divergem")


def training_chain(root, arm, plan, digest, poll, *, complete=False):
    run = root / arm
    chain = verified_checkpoints(run, arm, plan, digest, poll)
    if complete:
        status = read_status(run)
        if (not chain or chain[-1][1]["rollout"] != plan["new_rollouts"] or status["status"] != "completed"
                or status["stop_reason"] != "transition_budget" or status["latest"] != chain[-1][1]["reference"]):
            raise ValueError(f"Conclua e valide {arm} antes da avaliação")
    if not chain:
        return chain
    updates = [json.loads(row) for row in read_update_prefix(run / "updates.jsonl", chain[-1][1], plan).splitlines()]
    bank = read_json(Path(plan["bank"]["manifest"]))
    available = {row["id"]: row for row in bank["states"] if row["split"] == "train"}
    cursors = plan["starting_worker_seeds"]["cursors"]
    history = [[] for _ in cursors]
    # O log por rollout cobre os resets iniciais e os acionados por auto-reset do VecEnv.
    totals = [{domain: {"started": 0, "completed": 0, "transitions": 0} for domain in DOMAINS} for _ in cursors]
    domain_transitions = dict.fromkeys(DOMAINS, 0)
    previous = 0
    for checkpoint, progress in chain:
        poll()
        rollout = progress["rollout"]
        execution = checkpoint.manifest["training_execution"]
        workers = execution["curriculum"]["workers"]
        if len(workers) != len(cursors):
            raise ValueError("Quantidade de workers do currículo incompatível")
        if rollout == 0:
            for rank, row in enumerate(workers):
                _check_worker(row, rank, [row["current"]], totals[rank] if row["current"]["state"] is None else
                              {domain: {"started": int(domain == row["current"]["domain"]), "completed": 0,
                                        "transitions": 0} for domain in DOMAINS},
                              cursors[rank], execution, plan["bank"]["sha256"])
            continue
        restored_by_domain = dict.fromkeys(DOMAINS, 0)
        for index, update in enumerate(updates[previous:rollout], previous + 1):
            entry = update["curriculum"]
            if (entry["mixture_percent"] != MIXTURE or entry["decisions"] != plan["rollout_transitions"]
                    or sum(row["decisions"] for row in entry["strata"].values()) != entry["decisions"]
                    or sum(row["decisions"] for key, row in entry["strata"].items() if key.startswith("restored/"))
                    != entry["restored_decisions"]):
                raise ValueError(f"Distribuição publicada inválida no rollout {index}")
            for event in entry["resets"]:
                row = {key: value for key, value in event.items() if key != "seconds"}
                rank = row["worker"]
                history[rank].append(row)
                if row["state"] is not None:
                    source = available.get(row["state"])
                    if source is None or (row["domain"], row["band"], row["seed"], row["absolute_start_s"]) != (
                            source["domain"], source["band"], source["seed"], source["t_s"]):
                        raise ValueError("Reset com estado fora do banco de treino")
                    totals[rank][row["domain"]]["started"] += 1
            for item in entry["completions"]:
                event = item["reset"]
                if event["state"] is not None:
                    totals[event["worker"]][event["domain"]]["completed"] += 1
            for key, row in entry["strata"].items():
                kind, domain, _ = key.split("/")
                domain_transitions[domain] += row["decisions"]
                if kind == "restored":
                    restored_by_domain[domain] += row["decisions"]
        for rank, row in enumerate(workers):
            # A exposição por domínio é validada em conjunto. Os totais por worker vêm da continuidade.
            for domain in DOMAINS:
                totals[rank][domain]["transitions"] = row["restored"][domain]["transitions"]
            _check_worker(row, rank, history[rank], totals[rank], cursors[rank], execution, plan["bank"]["sha256"])
        counts = execution["domain_randomization"]["counts"]
        for domain, old in zip(DOMAINS, ("original", "varied"), strict=True):
            current = sum(row[domain]["transitions"] for row in totals)
            prior = (sum(row[domain]["transitions"] for row in last_totals) if previous else 0)
            if counts[old]["transitions"] != domain_transitions[domain] or current - prior != restored_by_domain[domain]:
                raise ValueError("Exposição nominal ou randomizada diverge da continuidade")
        last_totals = [{domain: dict(row[domain]) for domain in DOMAINS} for row in totals]
        previous = rollout
    return chain
