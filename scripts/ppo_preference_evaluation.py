"""Avaliação natural e verificação dos critérios congelados da preferência V4."""

from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from vs_sim.research.checkpoint import _file_digest, load_policy, optimizer_sha256
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.train import _weights_sha256

from . import ppo_progressive_evaluation as evaluation
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, interval, read_json
from .ppo_curriculum_analysis_data import episode_scalars, paired_metrics, validate_return
from .ppo_late_evaluation import PhaseOffense
from .ppo_late_protocol import checkpoint_hashes
from .ppo_learning_experience import stats
from .ppo_preference_data import ACTION_NAMES
from .ppo_preference_protocol import ARMS, PAIRS, SAMPLES, training_chain
from .ppo_preference_update import PreferenceBatch, actor_network
from .ppo_progressive_training import read_update_prefix
from .run_ppo_clipping_experiment import update_summary


def evaluation_plan(root, plan, digest, reused, poll):
    selected, tasks = {}, {}
    for arm in ARMS:
        cp, _ = training_chain(root, arm, plan, digest, poll, complete=True)[-1]
        sample = f"{arm}-041"
        selected[sample] = {"checkpoint": str(cp.directory), "source_sha256": checkpoint_hashes(cp)}
        tasks.update(evaluation.tasks_for("main", sample))
    reused_hashes = {row["id"]: evaluation.episode_digest(row) for row in reused}
    if (len(tasks) != 80 or len(reused_hashes) != 120 or reused_hashes != plan["evaluation"]["reused_sha256"]
            or {task["seed"] for task in tasks.values()} != set(plan["evaluation"]["main_seeds"])):
        raise ValueError("A avaliação deve usar somente as 80 tarefas naturais do painel principal")
    return {"format_version": 1, "training_plan_sha256": digest, "runtime": plan["runtime"],
            "settings": plan["evaluation"]["settings"], "reset": "natural", "physics": "nominal",
            "selection": selected, "tasks": tasks, "reused_sha256": reused_hashes}


def evaluate(root, plan, reused, thermal):
    evaluation.run_evaluation(root, plan, reused, thermal, measure_task=partial(evaluation.measure, phase_metrics=PhaseOffense))


def episode_metrics(row):
    values = episode_scalars(row)
    values.update({f"action_fraction_{key}": row["actions"][key] / row["decisions"] for key in ACTION_NAMES})
    values["max_direction_fraction"] = max(row["actions"][key] / row["decisions"] for key in ACTION_NAMES[1:])
    return values


def summarize_episodes(rows, seeds):
    by_id = {row["id"]: row for row in rows}
    expected = {key for sample in SAMPLES for key in evaluation.tasks_for("main", sample)}
    if len(rows) != len(expected) or by_id.keys() != expected or tuple(seeds) != evaluation.PANELS["main"]:
        raise ValueError("Cobertura de episódios incompatível com a análise pareada")
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
    modes, hp = {}, {}
    for mode in INFERENCE_KEYS:
        vectors = {}
        for sample in SAMPLES:
            observed = [episode_metrics(by_id[evaluation.task_id("main", mode, seed, sample)]) for seed in seeds]
            vectors[sample] = {key: np.asarray([item[key] for item in observed], dtype=np.float64) for key in observed[0]}
        contrasts = {}
        for _, control, arm in PAIRS:
            left, right = f"{control}-041", f"{arm}-041"
            for baseline, trial in ((left, right), ("origin", left), ("origin", right)):
                contrasts[f"{trial}_minus_{baseline}"] = paired_metrics(vectors[baseline], vectors[trial], draws)
            hp[arm, mode] = vectors[right]["hp_120_unconditional"] - vectors[left]["hp_120_unconditional"]
        modes[mode] = {"metrics": {sample: {key: stats(x) for key, x in row.items()} for sample, row in vectors.items()},
                       "contrasts": contrasts}

    hp_by_stream = {}
    for _, _, arm in PAIRS:
        delta = np.stack([hp[arm, mode] for mode in INFERENCE_KEYS])
        combined = delta.mean(axis=0)
        if not np.isfinite(combined).all():
            raise ValueError("HP incondicional aos 120 s ausente em algum par")
        hp_by_stream[arm] = {"delta": float(combined.mean()), "ci95": interval(combined[draws].mean(axis=1)),
                             "n_seeds": len(seeds), "modes_weighted_equally": True}
    return modes, hp_by_stream


@torch.no_grad()
def panel_scores(model, manifest, vectors, poll):
    model.policy.set_training_mode(False)
    actor = actor_network(model.policy)
    results = {}
    for split, rows in manifest["splits"].items():
        poll()
        batch = PreferenceBatch.from_rows(rows, vectors)
        results[split] = batch.metrics(actor(batch.observations))
    return results


def frozen_scores(plan, selected, manifest, vectors, poll):
    paths = {"origin": plan["origin"],
             **{f"{row['control']}-041": row["checkpoint"] for row in plan["controls"].values()},
             **{sample: row["checkpoint"] for sample, row in selected.items()}}
    result = {}
    with preserve_training_rng():
        for sample in SAMPLES:
            poll()
            model = load_policy(Path(paths[sample])).model
            identity = _weights_sha256(model), optimizer_sha256(model)
            result[sample] = panel_scores(model, manifest, vectors, poll)
            if identity != (_weights_sha256(model), optimizer_sha256(model)):
                raise ValueError("A inferência supervisionada alterou pesos ou Adam")
    return result


def judge(criteria, modes, hp, scored):
    eps = 1e-10
    decisions = {}
    for stream, control, arm in PAIRS:
        left, right = f"{control}-041", f"{arm}-041"
        mass_delta = scored[right]["test"]["dominated_mass"] - scored[left]["test"]["dominated_mass"]
        stratified = {}
        for mode, row in modes.items():
            diff = row["contrasts"][f"{right}_minus_{left}"]
            baseline, trial = row["metrics"][left], row["metrics"][right]
            stratified[mode] = {
                "hp120_positive": diff["hp_120_unconditional"]["mean"] > criteria["hp120_min_delta_per_mode_exclusive"],
                "early_deaths": diff["death_before_120_s"]["mean"] <= criteria["death_before_120_s_max_delta"] + eps,
                "xp_per_minute": trial["xp_per_minute"]["mean"] + eps >= criteria["xp_per_minute_min_ratio"] * baseline["xp_per_minute"]["mean"],
                "kills_per_minute": trial["kills_per_minute"]["mean"] + eps >= criteria["kills_per_minute_min_ratio"] * baseline["kills_per_minute"]["mean"],
                "p10": diff["survival_p10"]["delta"] + eps >= criteria["p10_min_delta_s"],
                "reach315": diff["reach_315"]["mean"] + eps >= criteria["reach_315_min_delta"],
                "return": diff["return"]["mean"] + eps >= criteria["return_min_delta"],
            }
        checks = {"supervised_test": mass_delta <= criteria["test_dominated_mass_max_delta"] + eps,
                  "hp120_mode_mean": hp[arm]["delta"] + eps >= criteria["hp120_min_delta_mode_mean"],
                  "all_modes": all(all(item.values()) for item in stratified.values())}
        decisions[arm] = {"stream": stream, "test_dominated_mass_delta": mass_delta, "checks": checks,
                          "by_mode": stratified, "passes": all(checks.values())}
    return {"streams": decisions, "success": all(row["passes"] for row in decisions.values()),
            "automatic_expansion": False}


def optimization(root, plan, digest, poll):
    result = {}
    for arm in ARMS:
        _, mark = training_chain(root, arm, plan, digest, poll, complete=True)[-1]
        run = root / arm
        rows = [json.loads(line) for line in read_update_prefix(run / "updates.jsonl", mark, plan).splitlines()]
        measures = [step for row in rows for step in row["counterfactual_preference"]["steps"]]
        result[arm] = {"PPO": update_summary(rows), "supervised_steps": len(measures),
                       "seconds": sum(step["seconds"] for step in measures),
                       "auxiliary_to_ppo": stats([step["auxiliary_to_ppo"] for step in measures]),
                       "gradient_cosine": stats([step["cosine"] for step in measures]),
                       "relative_norm_all_steps": stats([row["counterfactual_preference"]["mean_ratio_on_all_steps"] for row in rows]),
                       "training": read_json(run / "training.json")}
    return result


def concise_report(result):
    head = ("| Braço | Modo | ΔHP120 [IC95%] | ΔP10 (s) | ΔXP/min | ΔAbates/min | ΔRetorno |\n"
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    lines = ["# Preferências contrafactuais V4", "", "Contrastes pareados no painel 2101–2120.", "", head]
    for _, control, arm in PAIRS:
        for mode, data in result["modes"].items():
            row = data["contrasts"][f"{arm}-041_minus_{control}-041"]
            hp = row["hp_120_unconditional"]
            lo, hi = hp["mean_ci95"]
            lines.append(f"| {arm} | {mode} | {hp['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                         f"{row['survival_p10']['delta']:+.2f} | {row['xp_per_minute']['mean']:+.2f} | "
                         f"{row['kills_per_minute']['mean']:+.2f} | {row['return']['mean']:+.2f} |")
    lines.extend(["", "| Braço | Δmassa dominada no teste | ΔHP120 médio dos modos | Critérios satisfeitos |",
                  "| --- | ---: | ---: | --- |"])
    for arm, row in result["decision"]["streams"].items():
        lines.append(f"| {arm} | {100 * row['test_dominated_mass_delta']:+.2f} pp | "
                     f"{result['hp120_equal_modes'][arm]['delta']:+.2f} | {'sim' if row['passes'] else 'não'} |")
    lines.extend(["", "Os IC95% reamostram seeds pareadas. Há duas trajetórias de treinamento.",
                  "HP condicionado usa somente pares vivos no marco. Métricas indisponíveis têm cobertura registrada no JSON.",
                  "", "Os critérios foram satisfeitos nos dois streams." if result["decision"]["success"] else
                  "Os critérios não foram satisfeitos nos dois streams. O piloto não sustenta ampliação.",
                  "", "[Métricas, guardas, direções e contrastes completos](summary.json)", ""])
    return "\n".join(lines)


def consolidate(root, plan, digest, eval_plan, reused, manifest, vectors, thermal):
    directory = root / "evaluation"
    plan_path = directory / "plan.json"
    status = read_json(directory / "status.json")
    if (read_json(plan_path) != eval_plan or status["status"] != "completed"
            or status["plan_sha256"] != _file_digest(plan_path) or status["completed_new"] != 80):
        raise ValueError("Conclua as 80 partidas antes de consolidar")
    completed = evaluation.existing_episodes(directory, eval_plan, status["plan_sha256"])
    if completed.keys() != eval_plan["tasks"].keys():
        raise ValueError("Avaliação com cobertura incompleta")
    rows = [*reused, *completed.values()]
    for row in rows:
        validate_return(row, eval_plan["settings"]["reward"])
    thermal.poll()
    modes, hp = summarize_episodes(rows, plan["evaluation"]["main_seeds"])
    scored = frozen_scores(plan, eval_plan["selection"], manifest, vectors, thermal.poll)
    result = {"format_version": 1, "plan_sha256": digest, "evaluation_plan_sha256": status["plan_sha256"],
              "new": len(completed), "reused": len(reused), "modes": modes, "hp120_equal_modes": hp,
              "supervision": scored, "criteria": plan["criteria"], "decision": judge(plan["criteria"], modes, hp, scored),
              "optimization": optimization(root, plan, digest, thermal.poll), "thermal": thermal.summary(),
              "source_sha256": {**plan["sources_sha256"], **{key: value for row in eval_plan["selection"].values()
                                                            for key, value in row["source_sha256"].items()}}}
    atomic_json(directory / "summary.json", result)
    (directory / "REPORT.md").write_text(concise_report(result), encoding="utf-8")
