"""Provas limitadas em rollouts descartáveis e sondagem congelada da KL seletiva."""

from functools import partial
from dataclasses import fields, is_dataclass
import json
from pathlib import Path
import pickle
from random import Random
from shutil import rmtree
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from vs_sim.research.checkpoint import _file_digest, load_checkpoint_model, read_checkpoint
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.policy_panel import preserve_training_rng

from .analyze_ppo_curriculum import read_panel
from .diagnose_ppo_late_weighting import rng_signature, worker_signature
from .ppo_confirmation_common import descriptive, read_json
from .ppo_continuation_inventory import boundary_arrays
from .ppo_progressive_training import ProgressivePPO, read_update_prefix, restore_rng, rng_state
from .ppo_retention_protocol import (ARMS, PREPARATORY_BUDGET, PROOF_END, START, VALIDATION, expected_boundary,
                                    fork_binding, neutral_plan, read_continuation, train_branch)
from .ppo_retention_update import (COEFFICIENT, RetentionLog, RetentionObserver, actor_digest, actor_network,
                                  eligible_observations, gradient_comparison, kl_terms, log_probabilities,
                                  preserve_reset_infos)
from .ppo_selective_updates import training_state
from .ppo_update_trace import fingerprint
from .run_ppo_progressive import use_plan
from .run_ppo_selective_experiment import BUFFER_FIELDS, checkpoint_dir


class ProofReached(InterruptedError):
    """Interrompe a prova na publicação 136, mantendo os schedules de 256."""


class CaptureLog(RetentionLog):
    def __init__(self, *args, frozen, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen = frozen

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if not self.frozen:
            model = self.model
            self.frozen.update(buffer={key: getattr(model.rollout_buffer, key).copy() for key in BUFFER_FIELDS},
                               rng=rng_state(), starts=model.observer.start_times.copy(),
                               context=model.observer.rollout_context.copy(), waves=model.observer.wave_count,
                               curriculum=model.observer.curriculum_context)


def without_timing(row):
    log = {key: value for key, value in row.items() if key != "selective_kl"}
    excluded = {"collection_seconds", "collection_decisions_per_second", "instrumentation_seconds"}
    log["curriculum"] = {key: value for key, value in row["curriculum"].items() if key not in excluded}
    log["curriculum"]["resets"] = [{k: v for k, v in reset.items() if k != "seconds"}
                                  for reset in log["curriculum"]["resets"]]
    return log


def worker_parts(payload):
    monitor, _ = pickle.loads(payload)
    seeded = monitor.env
    return {"state": worker_signature(payload),
            "selection_rng": (seeded.selection.mixture_rng.getstate(), seeded.selection.state_rng.getstate()),
            "selection_queue": seeded.selection.remaining, "history": seeded.history, "pending": seeded.pending,
            "current": seeded.current, "baseline": seeded.baseline, "restored_counts": seeded.restored_counts,
            "monitor": {key: getattr(monitor, key) for key in
                        ("rewards", "needs_reset", "episode_returns", "episode_lengths", "total_steps",
                         "current_reset_info")}}


def same_episode(left, right):
    """Compara valores e ordem de iteração, independentes das referências do pickle."""
    visited = set()

    def equal(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(a, Random):
            return a.getstate() == b.getstate()
        if isinstance(a, np.ndarray):
            return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        if isinstance(a, float):
            return a.hex() == b.hex()
        if (id(a), id(b)) in visited:
            return True
        visited.add((id(a), id(b)))
        if isinstance(a, dict):
            return list(a) == list(b) and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        if is_dataclass(a):
            return all(equal(getattr(a, field.name), getattr(b, field.name)) for field in fields(a))
        if callable(a):
            return (a.__module__, a.__qualname__) == (b.__module__, b.__qualname__)
        if hasattr(a, "__dict__"):
            return list(vars(a)) == list(vars(b)) and all(equal(vars(a)[k], vars(b)[k]) for k in vars(a))
        return a == b

    return (all(ep._adapter.simulation is ep.sim and ep._observer._sim is ep.sim for ep in (left, right))
            and equal(left, right))


def continuity_checks(actual, archived):
    left, right = actual["workers"], archived["workers"]
    parts = [(worker_parts(a), worker_parts(b)) for a, b in zip(left, right, strict=True)]
    for (a, b), a_payload, b_payload in zip(parts, left, right, strict=True):
        for row in (a, b):
            del row["state"]["physics"]["episode_sha256"]
        a["physics_exact"] = same_episode(pickle.loads(a_payload)[0].unwrapped.episode,
                                          pickle.loads(b_payload)[0].unwrapped.episode)
    return {"global_rng": rng_signature(actual["rng"]) == rng_signature(archived["rng"]),
            "action_rng": fingerprint(actual["action_rng"]) == fingerprint(archived["action_rng"])
            if actual["action_rng"] is not None and archived["action_rng"] is not None else
            actual["action_rng"] is archived["action_rng"],
            "all_eight_workers": len(parts) == 8,
            "physics_rng_and_monitor": all(a["physics_exact"] and a["state"] == b["state"]
                                           and a["monitor"] == b["monitor"] for a, b in parts),
            "curriculum_rng_and_history": all(all(a[k] == b[k] for k in a if k not in ("state", "monitor", "physics_exact"))
                                              for a, b in parts),
            "reset_infos": actual["reset_infos"] == archived["reset_infos"],
            "collection_windows": (vars(actual["windows"]) == vars(archived["windows"]))}


def compare_frontier(actual, expected, arm, config, digest, poll, *, recover_reset_from=None):
    trial = read_continuation(actual, arm, digest)
    control = read_continuation(expected, config["control"], config["source_plan_sha256"])
    if recover_reset_from is not None:
        for rank, info in enumerate(trial["reset_infos"]):
            if info:
                continue
            a, b = (pickle.loads(s["workers"][rank])[0].env.history for s in (trial, recover_reset_from))
            if a != b:
                raise ValueError("Reset ausente em worker com mudança de episódio")
        trial["reset_infos"] = preserve_reset_infos(trial["reset_infos"], recover_reset_from["reset_infos"])
    checks = continuity_checks(trial, control)
    with preserve_training_rng():
        models = [load_checkpoint_model(cp, ProgressivePPO, force_reset=False) for cp in (actual, expected)]
    checks.update(weights=training_state(models[0])["weights_sha256"] == training_state(models[1])["weights_sha256"],
                  adam=training_state(models[0])["adam_sha256"] == training_state(models[1])["adam_sha256"],
                  counters=training_state(models[0]) == training_state(models[1]),
                  sb3_counters=all(getattr(models[0], key) == getattr(models[1], key) for key in
                                   ("_n_updates", "_episode_num", "_total_timesteps", "_current_progress_remaining")),
                  training_execution=actual.manifest["training_execution"] == expected.manifest["training_execution"],
                  seed_cursor=actual.manifest["training_seed_cursor"] == expected.manifest["training_seed_cursor"],
                  observation_boundary=all(np.array_equal(a, b) for a, b in zip(
                      boundary_arrays(actual, 8), boundary_arrays(expected, 8), strict=True)))
    poll()
    return checks


def neutral_trial(scratch, arm, plan, digest, thermal, frozen):
    run = scratch / arm
    started = perf_counter()

    def show(rollout, _elapsed, _published):
        print(f"Prova neutra {arm} | {rollout - START}/{PROOF_END - START} rollouts | {thermal.current_c:.1f} °C", flush=True)
        if rollout >= PROOF_END:
            raise ProofReached("Fronteira neutra 136 publicada")

    try:
        train_branch(run, arm, plan, digest, thermal, show, log_type=partial(CaptureLog, frozen=frozen))
    except ProofReached:
        pass
    with (scratch / f"{arm}-frozen.pkl").open("xb") as tape:
        pickle.dump(frozen, tape, protocol=5)
    return check_trial(run, arm, plan, digest, thermal, perf_counter() - started)


def check_trial(run, arm, plan, digest, thermal, duration, *, recover_metadata=False):
    config = plan["branches"][arm]
    start, initial_payload, start_progress, _ = expected_boundary(plan, arm)
    stride = plan["rollout_transitions"]
    initial = read_checkpoint(checkpoint_dir(run, start.manifest["timesteps"]))
    expected = read_checkpoint(Path(config["boundary_136"]))
    actual = read_checkpoint(checkpoint_dir(run, expected.manifest["timesteps"]))
    progress = actual.manifest["training_progress"]["progressive"]
    archived_progress = expected.manifest["training_progress"]["progressive"]
    new = [json.loads(line) for line in read_update_prefix(run / "updates.jsonl", progress, plan).splitlines()[START:]]
    original = Path(config["boundary_136"]).parents[1] / "updates.jsonl"
    previous = [json.loads(line) for line in read_update_prefix(original, archived_progress, plan).splitlines()[START:]]
    matches = [without_timing(a) == without_timing(b) for a, b in zip(new, previous, strict=True)]
    checks = compare_frontier(actual, expected, arm, config, digest, thermal.poll,
                              recover_reset_from=initial_payload if recover_metadata else None)
    checks.update({f"start_{key}": value for key, value in
                   compare_frontier(initial, start, arm, config, digest, thermal.poll).items()})
    checks["eight_updates_and_collection_aggregates"] = len(matches) == PROOF_END - START and all(matches)
    checks["expected_decisions"] = actual.manifest["timesteps"] - start.manifest["timesteps"] == stride * len(matches)
    return {"checks": checks, "final": progress["state"], "archived_final": archived_progress["state"],
            "initial": start_progress["state"], "rollout_matches": dict(zip(range(START + 1, PROOF_END + 1), matches)),
            "buffer_sha256": [row["selective_kl"]["neutral_buffer_sha256"] for row in new],
            "position_comparison": "O arquivo histórico contém agregados de coleta, sem fita de ações na fronteira 128–136.",
            "eligible_fraction": [row["selective_kl"]["eligible_fraction"] for row in new],
            "resets": [{k: v for k, v in reset.items() if k != "seconds"}
                       for row in new for reset in row["curriculum"]["resets"]],
            "recovered_reset_metadata_for_unchanged_workers": recover_metadata, "seconds": duration,
            "collection_seconds": sum(row["curriculum"]["collection_seconds"] for row in new)}


def archived_probe(plan, origin, final, poll):
    with preserve_training_rng():
        initial, current = [load_checkpoint_model(cp, ProgressivePPO).policy for cp in (origin, final)]
    reference, actor = actor_network(initial), actor_network(current)
    before = actor_digest(reference), actor_digest(actor)
    sources = {}
    vectors, rows = read_panel(origin, plan, sources, poll)
    ids = np.flatnonzero(eligible_observations([row["time_s"] for row in rows]))
    with torch.no_grad():
        ref, new = (log_probabilities(net(torch.from_numpy(vectors[ids]))) for net in (reference, actor))
        tv = .5 * (ref.exp() - new.exp()).abs().sum(dim=-1)
        changes = (ref.argmax(dim=1) != new.argmax(dim=1)).numpy()
    ranked = np.lexsort((ids, -tv.numpy(), ~changes))[:64]
    chosen = ids[ranked]
    logits = actor(torch.from_numpy(vectors[chosen]))
    terms, grad = kl_terms(logits.detach(), ref[ranked], torch.ones(len(chosen), dtype=torch.bool), COEFFICIENT)
    params = tuple(actor.parameters())
    penalty = torch.autograd.grad(logits, params, grad_outputs=grad)
    towards_reference = tuple(p.detach() - q.detach() for p, q in zip(reference.parameters(), params, strict=True))
    alignment = gradient_comparison(towards_reference, [-g for g in penalty])
    equal, equal_grad = kl_terms(logits.detach(), log_probabilities(logits.detach()),
                                 torch.ones(len(chosen), dtype=torch.bool), COEFFICIENT)
    if before != (actor_digest(reference), actor_digest(actor)):
        raise ValueError("Uma sondagem alterou o ator")
    return {"panel_early_observations": len(ids), "observations": len(chosen),
            "state_indices": chosen.tolist(), "argmax_disagreements": int(changes[ranked].sum()),
            "tv": descriptive(tv[ranked].tolist()), "kl_nats": descriptive(terms.tolist()),
            "coefficient_times_kl": float(COEFFICIENT * terms.mean()), **alignment,
            "reference_equals_current_exact_zero": bool(not equal.any() and not equal_grad.any()),
            "source_sha256": sources}


def frozen_update(model, plan, arm, frozen, coefficient, scratch, poll):
    source = plan["branches"][arm]
    config = plan["arms"][arm]["selective_kl"]
    model.set_logger(configure(folder=str(scratch), format_strings=[]))
    buffer = model.rollout_buffer
    buffer.reset()
    for key, value in frozen["buffer"].items():
        getattr(buffer, key)[...] = value
    buffer.full, buffer.pos = True, buffer.buffer_size
    rows = []
    model.observer = observer = RetentionObserver(
        model, poll, rows.append, mode="global", collection_seed=None, first_path=scratch / "first.json",
        coefficient=coefficient, start_step=source["initial_state"]["timesteps"],
        reference_checkpoint=Path(source["start"]), reference_sha256=config["reference_actor_sha256"])
    observer.start_times, observer.rollout_context, observer.wave_count = frozen["starts"], frozen["context"], frozen["waves"]
    observer.curriculum_context, observer.clock_seconds = frozen["curriculum"], 0.0
    observer.neutral_buffer_sha256 = None
    restore_rng(frozen["rng"])
    started = perf_counter()
    model.train()
    duration = perf_counter() - started
    observer.verify_reference()
    result, = rows
    detail = result["selective_kl"]
    for key in ("reference_seconds", "penalty_seconds", "probe_seconds"):
        detail[key] = float(detail[key])
    return result, {"state": training_state(model), "rng": rng_signature(rng_state()),
                    "first": read_json(scratch / "first.json")["fingerprints"], "seconds": duration}


def mathematical_trial(plan, arm, frozen, thermal, scratch):
    case = plan["branches"][arm]
    origin, current = [read_checkpoint(Path(case[key])) for key in ("start", "boundary_256")]
    elapsed = perf_counter()
    # Sondagens das observações arquivadas não executam optimizer.step.
    probe = archived_probe(plan, origin, current, thermal.poll)
    with preserve_training_rng():
        plain = load_checkpoint_model(current, ProgressivePPO)
        trial = load_checkpoint_model(current, ProgressivePPO)
        base_row, base = frozen_update(plain, plan, arm, frozen, 0, scratch, thermal.poll)
        row, first = frozen_update(trial, plan, arm, frozen, COEFFICIENT, scratch, thermal.poll)
        model_path = scratch / "resume.zip"
        trial.save(model_path)
        resumed = ProgressivePPO.load(model_path, device="cpu")
        before_resume = training_state(resumed)
        continued, left = frozen_update(trial, plan, arm, frozen, COEFFICIENT, scratch, thermal.poll)
        recovered, right = frozen_update(resumed, plan, arm, frozen, COEFFICIENT, scratch, thermal.poll)
    native = base_row["minibatches"][0]
    treated = row["minibatches"][0]
    critic, actor = (plain.observer.branches[branch] for branch in ("critic", "actor"))
    checks = {
        "exact_zero_at_identity": probe["reference_equals_current_exact_zero"],
        "paired_inputs": base["first"]["batch"] == first["first"]["batch"],
        "critic_pre_clip_unchanged": bool(critic) and all(base["first"]["grad_pre"][key] ==
                                                         first["first"]["grad_pre"][key] for key in critic),
        "actor_pre_clip_changed": any(base["first"]["grad_pre"][key] != first["first"]["grad_pre"][key] for key in actor),
        "reference_kl_nonzero": row["selective_kl"]["penalty_mean_full"] > 0,
        "adam_loaded_exactly": before_resume == first["state"],
        "resume_state_rng_and_step": all(left[key] == right[key] for key in ("state", "rng", "first")),
        "resume_ppo_trace": without_timing(continued) == without_timing(recovered),
        "resume_reference": (continued["selective_kl"]["reference_actor_sha256"] ==
                             recovered["selective_kl"]["reference_actor_sha256"] ==
                             plan["arms"][arm]["selective_kl"]["reference_actor_sha256"]),
    }
    return {"checks": checks, "frozen_panel_probe": probe, "on_policy_buffer_probe": row["selective_kl"],
            "same_first_minibatch": {"unregularized": native, "regularized": treated},
            "first_step_parameters_different": {
                branch: sum(base["first"]["weights_after"][name] != first["first"]["weights_after"][name]
                            for name in parameters)
                for branch, parameters in (("actor", actor), ("critic", critic))},
            "weights_sha256_different_after_rollout": base["state"]["weights_sha256"] != first["state"]["weights_sha256"],
            "unregularized_optimization_seconds": base["seconds"], "regularized_optimization_seconds": first["seconds"],
            "deterministic_resume_optimization_steps": plan["minibatches"], "seconds": perf_counter() - elapsed}


def prove(plan, thermal):
    VALIDATION.mkdir(exist_ok=True)
    proof_path = VALIDATION / "neutral-equivalence.json"
    math_path = VALIDATION / "mathematical-validation.json"
    binding = fork_binding(plan)
    neutral = {"format_version": 1, "status": "running", "decisions": 0, "reserved_decisions": 0,
               "budget": PREPARATORY_BUDGET,
               "binding": binding, "arms": {}}
    maths = {"format_version": 1, "status": "running", "binding": binding, "checks": {}, "arms": {}}
    tapes = {}
    if proof_path.exists():
        previous = read_json(proof_path)
        if previous["status"] == "completed" and read_json(math_path)["status"] == "completed":
            raise ValueError("A prova já foi concluída. Execute validate para verificar sua integridade.")
        half = PREPARATORY_BUDGET // 2
        completed = set(previous["arms"])
        if (completed not in ({"E1"}, set(ARMS))
                or previous["decisions"] != half * len(completed)
                or previous.get("reserved_decisions", previous["decisions"]) != previous["decisions"]
                or {**previous["binding"], "update_code_sha256": binding["update_code_sha256"]} != binding):
            raise ValueError("Prova anterior incompatível. O orçamento consumido não será repetido.")
        archive = Path(previous["scratch_on_failure"])
        if archive != archive.resolve() or archive.parent != VALIDATION.resolve():
            raise ValueError("Diretório da prova anterior incompatível")
        if completed == {"E1"}:
            mismatch = {"physics_rng_and_monitor", "reset_infos"}
            if {k for k, ok in previous["arms"]["E1"]["checks"].items() if not ok} != mismatch:
                raise ValueError("E1 parou por uma incompatibilidade não recuperável sem nova coleta")
            frozen_plan = read_json(archive / "plan.json")
            result = check_trial(archive / "E1", "E1", frozen_plan, _file_digest(archive / "plan.json"), thermal,
                                 previous["arms"]["E1"]["seconds"], recover_metadata=True)
            if not all(result["checks"].values()):
                raise ValueError(f"E1 continua incompatível na verificação estrutural: {result['checks']}")
            neutral["arms"]["E1"] = result
        elif all(all(row["checks"].values()) for row in previous["arms"].values()):
            neutral["arms"] = previous["arms"]
        else:
            raise ValueError("A equivalência neutra não foi demonstrada")
        receipt = previous
        while not tapes and receipt.get("scratch_on_failure"):
            folder = Path(receipt["scratch_on_failure"])
            if folder != folder.resolve() or folder.parent != VALIDATION.resolve():
                raise ValueError("Origem de buffer descartável incompatível")
            tapes.update({arm: folder / f"{arm}-frozen.pkl" for arm in completed
                          if (folder / f"{arm}-frozen.pkl").is_file()})
            prior_sha = receipt.get("reused_probe_sha256")
            prior = VALIDATION / f"neutral-attempt-{prior_sha[:12]}.json" if prior_sha else None
            if tapes or prior is None or not prior.is_file():
                break
            if _file_digest(prior) != prior_sha:
                raise ValueError("Relatório de prova reaproveitado foi alterado")
            receipt = read_json(prior)
        previous_hash = _file_digest(proof_path)
        attempt = VALIDATION / f"neutral-attempt-{previous_hash[:12]}.json"
        with attempt.open("xb") as target:
            target.write(proof_path.read_bytes())
        neutral.update(decisions=previous["decisions"], reserved_decisions=previous["decisions"],
                       reused_probe_sha256=_file_digest(attempt))
        print(f"Prova neutra {' e '.join(sorted(completed))} | fronteiras arquivadas reaproveitadas.", flush=True)
    scratch = Path(mkdtemp(prefix="neutral-", dir=VALIDATION.resolve()))
    neutral["scratch_on_failure"] = scratch.as_posix()
    atomic_json(proof_path, neutral)
    started = perf_counter()
    try:
        trial = neutral_plan(plan)
        digest = use_plan(scratch, trial, create=True)
        for arm in (arm for arm in ARMS if arm not in neutral["arms"]):
            thermal.poll()
            frozen = {}
            neutral["current_arm"] = arm
            neutral["reserved_decisions"] = neutral["decisions"] + (PROOF_END - START) * plan["rollout_transitions"]
            if neutral["reserved_decisions"] > PREPARATORY_BUDGET:
                raise ValueError("Orçamento preparatório excedido")
            atomic_json(proof_path, neutral)
            result = neutral["arms"][arm] = neutral_trial(scratch, arm, trial, digest, thermal, frozen)
            neutral["decisions"] = neutral["reserved_decisions"]
            atomic_json(proof_path, neutral)
            if not all(result["checks"].values()):
                raise ValueError(f"Continuidade neutra incompatível em {arm}: {result['checks']}")
            print(f"Prova neutra {arm} | fronteira 136 equivalente. Sondagem sem novos passos.", flush=True)
            tapes[arm] = scratch / f"{arm}-frozen.pkl"
            del frozen
        for arm in ARMS:
            # A primeira tentativa de E1 preservou somente os hashes do buffer.
            # Usa a coleta neutra de E2 também na ablação pareada em cópias de E1.
            source = arm if arm in tapes else "E2"
            with tapes[source].open("rb") as tape:
                frozen = pickle.load(tape)
            if {k: fingerprint(v) for k, v in frozen["buffer"].items()} != neutral["arms"][source]["buffer_sha256"][0]:
                raise ValueError("O buffer descartável diverge da prova publicada")
            artefact = maths["arms"][arm] = mathematical_trial(plan, arm, frozen, thermal, scratch)
            artefact["frozen_rollout_stream"] = source
            atomic_json(math_path, maths)
            del frozen
        neutral["sources_unchanged"] = all(_file_digest(Path(p)) == sha for p, sha in binding["source_sha256"].items())
        if not neutral["sources_unchanged"]:
            raise ValueError("Uma fonte histórica mudou durante a prova")
        neutral["status"] = "completed"
        maths["checks"] = {f"{arm}/{check}": ok for arm, result in maths["arms"].items()
                            for check, ok in result["checks"].items()}
        maths["status"] = "completed" if all(maths["checks"].values()) else "failed"
        if maths["status"] != "completed":
            raise ValueError(f"Validação da KL falhou: {maths['checks']}")
        if scratch != scratch.resolve() or scratch.parent != VALIDATION.resolve():
            raise ValueError("O diretório descartável saiu do destino da prova")
        try:
            rmtree(scratch)
        except OSError as exc:
            neutral["cleanup_pending"] = {"path": scratch.as_posix(), "error": str(exc)}
        neutral.pop("scratch_on_failure")
    except BaseException as exc:
        if neutral["status"] != "completed":
            neutral.update(status="interrupted_or_failed", error=repr(exc))
        maths.update(status="interrupted_or_failed", error=repr(exc))
        raise
    finally:
        neutral.update(seconds=perf_counter() - started, thermal=thermal.summary())
        atomic_json(proof_path, neutral)
        atomic_json(math_path, maths)
