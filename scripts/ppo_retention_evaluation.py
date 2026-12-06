"""Avaliação natural e contrastes pareados da Parte 3.5."""

import json
from pathlib import Path

import numpy as np

from vs_sim.research.checkpoint import _file_digest
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.monitoring import atomic_json

from . import ppo_progressive_evaluation as evaluation
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, descriptive, read_json
from .ppo_curriculum_analysis_data import episode_scalars, validate_return
from .ppo_late_evaluation import evaluate
from .ppo_late_protocol import checkpoint_hashes
from .ppo_progressive_training import read_update_prefix
from .ppo_retention_protocol import ARMS, CRITERIA, FINAL, PAIRS, START, training_chain
from .run_ppo_clipping_experiment import update_summary


CONTRAST = "return_refinement_128_to_256_E_minus_D"


def evaluation_plan(root, plan, digest, reused, poll):
    selected, tasks = {}, {}
    for arm in ARMS:
        cp, _ = training_chain(root, arm, plan, digest, poll, complete=True)[-1]
        sample = f"{arm}-{FINAL}"
        selected[sample] = {"checkpoint": str(cp.directory), "source_sha256": checkpoint_hashes(cp)}
        for panel in evaluation.PANELS:
            tasks.update(evaluation.tasks_for(panel, sample))
    reused_hashes = {row["id"]: evaluation.episode_digest(row) for row in reused}
    if (len(tasks) != 160 or len(reused_hashes) != 400
            or reused_hashes != plan["evaluation"]["reused_sha256"]
            or {task["seed"] for task in tasks.values()} & set(plan["evaluation"]["reserved_unused"])):
        raise ValueError("Painéis incompatíveis com a avaliação de E1 e E2")
    return {"format_version": 1, "training_plan_sha256": digest, "runtime": plan["runtime"],
            "settings": plan["evaluation"]["settings"], "selection": selected, "tasks": tasks,
            "reset": "natural", "physics": "nominal", "reused_sha256": reused_hashes}


def vectors(rows):
    values = []
    for row in rows:
        fields = episode_scalars(row)
        defense = row.get("defense")
        exposure = max(0., row["time_s"] - 120)
        fields["post_120_damage_per_minute"] = (60 * sum(wave["hp_lost"] for wave in defense["waves"][2:]) / exposure
                                               if exposure and defense else None)
        values.append(fields)
    return {key: np.asarray([row[key] for row in values], dtype=np.float64) for key in values[0]}


def shared_starts(rows):
    """Apelidos para as curvas. O ponto inicial de E é o mesmo D-128 arquivado."""
    aliases = {f"{control}-{START}": f"{arm}-{START}" for _, control, arm in PAIRS}
    result = list(rows)
    for row in rows:
        if row["sample"] in aliases:
            alias = {key: row[key] for key in ("panel", "mode", "seed")} | {"sample": aliases[row["sample"]]}
            result.append({**row, **alias, "id": evaluation.task_id(**alias)})
    return result


def check_guards(contrast, left, criteria):
    result = {}
    for name, sign, relative in (("retention_floor", 1, False), ("early_death_ceiling", -1, False),
                                 ("progress_floor", 1, False), ("offense_relative_floor", 1, True),
                                 ("damage_ceiling_hp_per_min", -1, False)):
        for key, margin in criteria[name].items():
            row = contrast["survival_p10"] if key == "survival_p10" else contrast["paired"][key]
            estimate = row.get("delta", row.get("mean"))
            n = len(left["time_s"]) if key == "survival_p10" else row["n"]
            phase_rate = key.startswith(("early_xp_", "early_kills_", "late_", "post_120_"))
            required = criteria["phase_min_paired_exposures"] if phase_rate else len(left["time_s"])
            floor = margin
            if relative and n:
                mask = np.asarray([value is not None for value in row["paired_values"]])
                floor *= float(left[key][mask].mean())
            result[key] = {"estimate": estimate, "n": n, "required_n": required, "bound": floor,
                           "sign": sign, "passes": None if n < required or estimate is None else
                           bool(sign * (estimate - floor) >= -1e-8)}
    return result


def summarize(rows, poll):
    indexed = {(row["panel"], row["mode"], row["sample"], row["seed"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Uma partida está duplicada na comparação")
    expanded = shared_starts(rows)
    panels, decision = {}, {}
    for panel, seeds in evaluation.PANELS.items():
        panels[panel], decision[panel] = {}, {}
        for mode in INFERENCE_KEYS:
            poll()
            block = panels[panel][mode] = evaluation.learning_panel(
                expanded, seeds, mode, panel, arm_pairs=PAIRS, treatment="selective_kl",
                vectorize=vectors, contrast_key=CONTRAST, poll=poll)
            rules = {}
            for stream, control, arm in PAIRS:
                comparisons = {
                    "D128": block["trajectory"][arm]["contrasts"][f"{arm}-{FINAL}_minus_{arm}-{START}"],
                    "D256": block["paired_by_stream"][f"{stream}-{FINAL}"],
                }
                rules[arm] = checks = {label: check_guards(contrast, vectors([
                    indexed[panel, mode, f"{control}-{label[1:]}", seed] for seed in seeds]), CRITERIA)
                                      for label, contrast in comparisons.items()}
                if arm == "E2":
                    data = checks["D256"]
                    retention = [data[key]["estimate"] for key in ("hp_60_unconditional", "hp_120_unconditional",
                                                                   "survival_p10")]
                    deaths = [data[f"death_before_{mark}_s"]["estimate"] for mark in (60, 120)]
                    checks["favorable_direction_vs_D256"] = (
                        None if any(value is None for value in retention + deaths) else
                        min(retention) >= -1e-8 and max(deaths) <= 1e-8 and
                        (max(retention[1:]) > 1e-8 or deaths[-1] < -1e-8))
            evaluated = [item["passes"] for cell in rules.values() for label in ("D128", "D256")
                         for item in cell[label].values()]
            decision[panel][mode] = {"streams": rules, "guard_failure": False in evaluated,
                                     "guard_missing": None in evaluated,
                                     "favorable_on_measured_outcomes": (
                                         False not in evaluated and rules["E2"]["favorable_direction_vs_D256"] is True)}
    joint = {}
    for mode in INFERENCE_KEYS:
        cells = [decision[panel][mode] for panel in evaluation.PANELS]
        joint[mode] = ("below_protocol" if not all(row["favorable_on_measured_outcomes"] for row in cells)
                       else "incomplete_coverage" if any(row["guard_missing"] for row in cells) else "criteria_met")
    return panels, decision, joint


def optimization(root, plan, digest, poll):
    results = {}
    for arm, run in [(arm, root / arm) for arm in ARMS] + [
            (control, Path(plan["branches"][arm]["boundary_256"]).parents[1]) for _, control, arm in PAIRS]:
        poll()
        if arm in ARMS:
            progress = training_chain(root, arm, plan, digest, poll, complete=True)[-1][1]
        else:
            progress = read_json(run / "checkpoints/step-15892992/manifest.json")["training_progress"]["progressive"]
        rows = [json.loads(line) for line in read_update_prefix(run / "updates.jsonl", progress, plan).splitlines()[START:]]
        results[arm] = {"segments": {"129-256": update_summary(rows)}, "rollouts": []}
        for i, row in enumerate(rows, START + 1):
            results[arm]["rollouts"].append({"rollout": i, "sb3": row["sb3"], "curriculum": row["curriculum"],
                                             "selective_kl": row.get("selective_kl"),
                                             "clip_factor": descriptive([b["clip_factor"] for b in row["minibatches"]]),
                                             "weights_delta": row["weights_delta"]})
    return results


def consolidate(root, plan, digest, eval_plan, reused, thermal):
    folder = root / "evaluation"
    path = folder / "plan.json"
    if read_json(path) != eval_plan:
        raise ValueError("Incompatibilidade com o plano da avaliação publicada")
    eval_sha = _file_digest(path)
    status = read_json(folder / "status.json")
    fresh = evaluation.existing_episodes(folder, eval_plan, eval_sha)
    if (status["status"] != "completed" or status["plan_sha256"] != eval_sha
            or fresh.keys() != eval_plan["tasks"].keys() or status["completed_new"] != len(fresh)):
        raise ValueError("Conclua e valide as 160 partidas antes de consolidar")
    rows = [*reused, *fresh.values()]
    for row in rows:
        validate_return(row, eval_plan["settings"]["reward"])
    panels, decision, joint = summarize(rows, thermal.poll)
    result = {"format_version": 1, "training_plan_sha256": digest, "evaluation_plan_sha256": eval_sha,
              "criteria": CRITERIA, "new_episodes": len(fresh), "reused_episodes": len(reused),
              "bootstrap_draws": BOOTSTRAP_DRAWS, "panels": panels, "decision": decision, "joint": joint,
              "consistency": evaluation.consistency(panels, tuple(x for _, d, e in PAIRS for x in (d, e))),
              "optimization": optimization(root, plan, digest, thermal.poll)}
    report = markdown(result)
    thermal.poll()
    evaluation.plot_curves(panels, folder / "learning-curves.png")
    atomic_json(folder / "summary.json", result)
    (folder / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Relatório consolidado em {folder / 'REPORT.md'}", flush=True)


def markdown(result):
    lines = [evaluation.markdown(result, comparison="E − D", contrast_key=CONTRAST),
             "## Retenção seletiva e guardas de progresso", "",
             "| Painel / modo | Contraste | ΔHP60 | ΔHP120 | ΔP10 (s) | ΔXP/min | ΔAbates/min | Guardas em aberto |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for panel, modes in result["decision"].items():
        for mode, block in modes.items():
            for arm, tests in block["streams"].items():
                for label in ("D128", "D256"):
                    row = tests[label]
                    estimates = [row[key]["estimate"] for key in ("hp_60_unconditional", "hp_120_unconditional",
                                                                  "survival_p10", "xp_per_minute", "kills_per_minute")]
                    cells = " | ".join("—" if x is None else f"{x:+.2f}" for x in estimates)
                    missing = sum(item["passes"] is None for item in row.values())
                    lines.append(f"| {panel} / {mode} | {arm} − {label} | {cells} | {missing} |")
    labels = {"criteria_met": "critérios atendidos nos dois painéis",
              "incomplete_coverage": "sinal favorável com guardas em aberto",
              "below_protocol": "aquém dos critérios pré-especificados"}
    lines.extend(("", *(f"- {mode}. {labels[code]}." for mode, code in result["joint"].items()), "",
                  "O JSON traz a cobertura e os IC95% por seed. Os pontos E-128 são aliases dos D-128 arquivados. "
                  "Ofensiva histórica sem decomposição por fase deixa a guarda em aberto.",
                  "", "[Curvas](learning-curves.png) · [Diferenças pareadas e otimização](summary.json)", ""))
    return "\n".join(lines)
