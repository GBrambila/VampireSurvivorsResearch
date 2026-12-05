"""Seleção incremental e consolidação dos painéis da ponderação temporal."""

from functools import partial
import json
from pathlib import Path

import numpy as np

from vs_sim.research.checkpoint import _file_digest, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.monitoring import atomic_json, read_status

from . import ppo_progressive_evaluation as evaluation
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, descriptive, read_json
from .ppo_late_protocol import ARMS, CONTROL_RUN, CRITERIA, PAIRS, SLICES, checkpoint_hashes
from .ppo_late_weighting import update_digest
from .ppo_progressive_training import read_update_prefix, verified_checkpoints
from .run_ppo_clipping_experiment import update_summary


REFINEMENT_CONTRAST = "return_refinement_128_to_256_C_minus_A"


class PhaseOffense:
    def __init__(self):
        self.totals = {label: {"xp": 0, "kills": 0} for label, _, _ in SLICES}

    def __call__(self, start_s, info):
        label = next(label for label, lower, upper in SLICES if lower <= start_s < upper)
        counts = self.totals[label]
        counts["xp"] += info["xp_collected"]
        counts["kills"] += info["kills"]

    def result(self, episode):
        if any(sum(row[name] for row in self.totals.values()) != episode[key]
               for name, key in (("xp", "xp_collected"), ("kills", "kills"))):
            raise ValueError("A decomposição temporal não cobre os totais de combate do episódio")
        return {label: {**self.totals[label], "exposure_s": max(0.0, min(episode["time_s"], end) - start)}
                for label, start, end in SLICES}


def training_chain(root, arm, plan, digest, poll, *, complete=False):
    run = root / arm
    chain = verified_checkpoints(run, arm, plan, digest, poll)
    if chain:
        read_update_prefix(run / "updates.jsonl", chain[-1][1], plan)
    if complete:
        status = read_status(run)
        if (not chain or chain[-1][1]["rollout"] != plan["new_rollouts"] or status["status"] != "completed"
                or status["stop_reason"] != "transition_budget" or status["latest"] != chain[-1][1]["reference"]):
            raise ValueError(f"Conclua e valide {arm} antes da avaliação")
    control = plan["controls"][arm]
    prefix = [progress for _, progress in chain if progress["rollout"] == control["unit_prefix_rollouts"]]
    if prefix:
        published, = prefix
        raw = read_update_prefix(run / "updates.jsonl", published, plan)
        rows = [json.loads(line) for line in raw.splitlines()]
        if (published["state"] != control["unit_prefix_final"] or published["first_rollout"] != control["first_rollout"]
                or any(row["temporal"]["eligible"] for row in rows)
                or [update_digest(row) for row in rows] != control["unit_update_sha256"]
                or read_json(run / "first-minibatch.json")["fingerprints"] != control["first_minibatch"]):
            raise ValueError(f"O prefixo sem ponderação diverge do controle de {arm}")
    return chain


def evaluation_plan(root, plan, digest, reused, poll):
    selected, proof, tasks = {}, {}, {}
    for arm in ARMS:
        chain = training_chain(root, arm, plan, digest, poll, complete=True)
        proof[arm] = {"control": plan["controls"][arm]["arm"],
                      "unit_prefix_rollouts": plan["controls"][arm]["unit_prefix_rollouts"],
                      "verified": True}
        for checkpoint, progress in chain:
            rollout = progress["rollout"]
            if rollout in evaluation.ANCHORS["main"]:
                sample = f"{arm}-{rollout:03d}"
                selected[sample] = {"checkpoint": str(checkpoint.directory),
                                    "source_sha256": checkpoint_hashes(checkpoint)}
                for panel, marks in evaluation.ANCHORS.items():
                    if rollout in marks:
                        tasks.update(evaluation.tasks_for(panel, sample))
    if len(tasks) != 240 or len(selected) != 4 or len(reused) != 320:
        raise ValueError("Plano divergente das 240 novas partidas e 320 referências históricas")
    assert not {task["seed"] for task in tasks.values()} & set(plan["evaluation"]["reserved_unused"])
    return {"format_version": 1, "training_plan_sha256": digest, "runtime": runtime_versions(),
            "settings": plan["evaluation"]["settings"], "selection": selected, "prefix_equivalence": proof,
            "tasks": tasks, "reused_sha256": {row["id"]: evaluation.episode_digest(row) for row in reused},
            "phase_offense": {"intervals": [[label, start, end] for label, start, end in SLICES],
                              "event_apportionment": "decision_start"}}


def evaluate(root, plan, reused, thermal):
    evaluation.run_evaluation(root, plan, reused, thermal,
                              measure_task=partial(evaluation.measure, phase_metrics=PhaseOffense))


def vectors(rows):
    values = evaluation.vectors(rows)
    for mark in (300, 315, 360):
        values[f"reach_{mark}"] = values["time_s"] >= mark - 1e-8
    for mark in (60, 120):
        values[f"hp_{mark}_unconditional"] = np.asarray([
            ((row.get("defense") or {}).get("hp_marks", {}).get(str(mark), {})).get("unconditional_hp") for row in rows],
            dtype=np.float64)
    damage = values["wave_1_damage"] + values["wave_2_damage"]
    values["early_damage_per_minute"] = 60 * damage / np.minimum(values["time_s"], 120)
    for label, _, _ in SLICES:
        data = [(row.get("phase_offense") or {}).get(label) for row in rows]
        for key in ("xp", "kills"):
            values[f"{label}_{key}_per_minute"] = np.asarray([
                60 * part[key] / part["exposure_s"] if part and part["exposure_s"] else np.nan for part in data])
    # Os contrastes usam diferença aritmética inclusive para indicadores de alcance.
    return {key: np.asarray(value, dtype=np.float64) for key, value in values.items()}


def decision(main_modes):
    outcomes = {}
    for mode, panel in main_modes.items():
        streams = {}
        for stream, _, trial in PAIRS:
            final = panel["paired_by_stream"][f"{stream}-256"]
            estimates = {key: row.get("mean") for key, row in final["paired"].items()}
            estimates["survival_p10"] = final["survival_p10"]["delta"]
            rules = {}
            for criterion, comparison in (
                ("both_streams_strict_gain", lambda x: x > 0),
                ("both_streams_no_decline", lambda x: x >= 0),
                ("both_streams_no_increase", lambda x: x <= 0),
                ("early_hp_no_decline", lambda x: x >= 0),
            ):
                for key in CRITERIA[criterion]:
                    val = estimates[key]
                    rules[key] = None if val is None else bool(comparison(val))
            stages = panel["trajectory"][trial]["contrasts"][f"{trial}-256_minus_{trial}-128"]["paired"]
            streams[str(stream)] = {
                "criteria_at_256": rules, "direction_and_recorded_guards_pass": all(v is True for v in rules.values()),
                "archived_phase_offense_coverage": {key: final["paired"][key]["n"]
                                                    for key in ("early_xp_per_minute", "early_kills_per_minute",
                                                                "late_xp_per_minute")},
                "within_C_phase_offense_128_to_256": {key: stages[key] for key in
                                                      ("early_xp_per_minute", "early_kills_per_minute",
                                                       "late_xp_per_minute")},
            }
        direction = all(row["direction_and_recorded_guards_pass"] for row in streams.values())
        outcomes[mode] = {"streams": streams, "concordant_with_recorded_guards": direction,
                          "phase_offense_guard_verified": all(
                              all(n == len(panel["seeds"]) for n in row["archived_phase_offense_coverage"].values())
                              for row in streams.values())}
    return outcomes


def optimization(root, plan, digest, poll):
    baseline = read_json(CONTROL_RUN / "evaluation" / "summary.json")["optimization"]
    results = {arm: baseline[arm] for _, arm, _ in PAIRS}
    for arm in ARMS:
        chain = training_chain(root, arm, plan, digest, poll, complete=True)
        raw = read_update_prefix(root / arm / "updates.jsonl", chain[-1][1], plan)
        rows = [json.loads(line) for line in raw.splitlines()]
        segments = {}
        for a, b in ((0, 41), (41, 128), (128, 256)):
            poll()
            selected = rows[a:b]
            parts = [row["temporal"] for row in selected]
            n, eligible = sum(row["decisions"] for row in parts), sum(row["eligible"] for row in parts)
            segments[f"{a + 1}-{b}"] = {**update_summary(selected), "temporal": {
                "decisions": n, "eligible": eligible, "eligible_fraction": eligible / n,
                "empty_rollouts": sum(row["empty"] for row in parts),
                "relative_late_weight": sum(row["relative_late_weight"] * row["decisions"] for row in parts) / n}}
        results[arm] = {"segments": segments, "rollouts": [
            {"rollout": i, "timesteps": row["timesteps"], "sb3": row["sb3"], "temporal": row["temporal"],
             "weights_delta": row["weights_delta"], "weights_delta_by_layer": row["weights_delta_by_layer"],
             "norms": {stage: {key: descriptive([item[stage][key] for item in row["minibatches"]])
                                for key in ("global", "actor", "critic")} for stage in ("before", "after")},
             "clip_factor": descriptive([item["clip_factor"] for item in row["minibatches"]])}
            for i, row in enumerate(rows, 1)]}
    return results


def consolidate(root, train_plan, digest, plan, reused, thermal):
    folder = root / "evaluation"
    path = folder / "plan.json"
    if read_json(path) != plan:
        raise ValueError("Plano atual não corresponde à avaliação publicada")
    eval_sha = _file_digest(path)
    status = read_json(folder / "status.json")
    rows = evaluation.existing_episodes(folder, plan, eval_sha)
    if rows.keys() != plan["tasks"].keys() or status["status"] != "completed" or status["plan_sha256"] != eval_sha:
        raise ValueError("Conclua a bateria antes da consolidação")
    episodes = [*rows.values(), *reused]
    panels = {}
    for panel, seeds in evaluation.PANELS.items():
        panels[panel] = {}
        for mode in INFERENCE_KEYS:
            thermal.poll()
            panels[panel][mode] = evaluation.learning_panel(
                episodes, seeds, mode, panel, poll=thermal.poll, arm_pairs=PAIRS, treatment="late_weighting",
                vectorize=vectors, contrast_key=REFINEMENT_CONTRAST)
    arms = (*[arm for _, arm, _ in PAIRS], *ARMS)
    results = {"format_version": 1, "training_plan_sha256": digest, "evaluation_plan_sha256": eval_sha,
               "new_episodes": len(rows), "reused_episodes": len(reused),
               "prefix_equivalence": plan["prefix_equivalence"], "criteria": CRITERIA,
               "bootstrap_draws": BOOTSTRAP_DRAWS, "panels": panels,
               "decision": decision(panels["main"]), "consistency": evaluation.consistency(panels, arms),
               "optimization": optimization(root, train_plan, digest, thermal.poll)}
    thermal.poll()
    evaluation.plot_curves(panels, folder / "learning-curves.png")
    atomic_json(folder / "summary.json", results)
    lines = [evaluation.markdown(results, comparison="C − A", contrast_key=REFINEMENT_CONTRAST),
             "## Alcance das ondas e preservação", "",
             "| Painel / modo | Checkpoint | 300 / 315 / 360 s | HP60 / HP120 | Dano <120 por min | "
             "XP/min inicial / tardio | Abates/min inicial |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for panel, modes in panels.items():
        for mode, cells in modes.items():
            for name, values in cells["metrics"].items():
                def label(key, percent=False):
                    val = values[key].get("mean")
                    return "—" if val is None else f"{val:.1%}" if percent else f"{val:.2f}"

                lines.append(f"| {panel} / {mode} | {name} | "
                             f"{' / '.join(label(f'reach_{t}', True) for t in (300, 315, 360))} | "
                             f"{' / '.join(label(f'hp_{t}_unconditional') for t in (60, 120))} | "
                             f"{label('early_damage_per_minute')} | "
                             f"{label('early_xp_per_minute')} / {label('late_xp_per_minute')} | "
                             f"{label('early_kills_per_minute')} |")
    lines.extend(("", "As avaliações arquivadas têm totais ofensivos, com decomposição temporal indisponível.",
                  "As taxas tardias de C são condicionadas à exposição e têm cobertura registrada no JSON.", ""))
    for mode, verdict in results["decision"].items():
        concordance = "atendida" if verdict["concordant_with_recorded_guards"] else "abaixo dos critérios"
        offense = "verificado" if verdict["phase_offense_guard_verified"] else "cobertura histórica insuficiente"
        lines.append(f"- {mode}. Direção e guardas medidos nos dois streams {concordance}. "
                     f"Contraste ofensivo por fase com {offense}.")
    lines.extend(("", "[Curvas de aprendizado](learning-curves.png)", ""))
    (folder / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Relatório consolidado em {folder / 'REPORT.md'}", flush=True)
