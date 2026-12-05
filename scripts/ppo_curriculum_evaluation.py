"""Avaliação em inícios naturais e consolidação dos contrastes pareados do currículo."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from vs_sim.research.checkpoint import _file_digest, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.monitoring import atomic_json

from . import ppo_progressive_evaluation as evaluation
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, descriptive, read_json
from .ppo_curriculum_protocol import ARMS, CONTROL_RUN, CRITERIA, PAIRS, training_chain
from .ppo_late_evaluation import evaluate, vectors as history_vectors  # noqa: F401
from .ppo_late_protocol import checkpoint_hashes
from .ppo_progressive_training import read_update_prefix
from .run_ppo_clipping_experiment import update_summary


REFINEMENT = "return_refinement_128_to_256_D_minus_A"


def evaluation_plan(root, plan, digest, reused, poll):
    selected, tasks = {}, {}
    for arm in ARMS:
        for checkpoint, progress in training_chain(root, arm, plan, digest, poll, complete=True):
            rollout = progress["rollout"]
            if rollout not in evaluation.ANCHORS["main"]:
                continue
            sample = f"{arm}-{rollout:03d}"
            selected[sample] = {"checkpoint": str(checkpoint.directory), "source_sha256": checkpoint_hashes(checkpoint)}
            for panel, marks in evaluation.ANCHORS.items():
                if rollout in marks:
                    tasks.update(evaluation.tasks_for(panel, sample))
    if (len(tasks) != 240 or len(selected) != 4 or len(reused) != 320
            or {task["seed"] for task in tasks.values()} & set(plan["evaluation"]["reserved_unused"])):
        raise ValueError("Plano divergente das 240 partidas novas e 320 referências")
    return {"format_version": 1, "training_plan_sha256": digest, "runtime": runtime_versions(),
            "settings": plan["evaluation"]["settings"], "selection": selected, "tasks": tasks,
            "reset": "natural", "reused_sha256": {row["id"]: evaluation.episode_digest(row) for row in reused}}


def vectors(rows):
    values = history_vectors(rows)
    values["kills_per_minute"] = 60 * values["kills"] / values["time_s"]
    return values


def _estimate(contrast, key):
    return (contrast["survival_p10"]["delta"] if key == "survival_p10" else contrast["paired"][key]["mean"])


def success(modes, consistency):
    outcomes = {}
    for mode, panel in modes.items():
        streams = {}
        for stream, _, arm in PAIRS:
            relative = panel["paired_by_stream"][f"{stream}-256"]
            trajectory = panel["trajectory"][arm]["contrasts"]
            origin = trajectory[f"{arm}-256_minus_origin"]
            sustained = trajectory[f"{arm}-256_minus_{arm}-128"]
            tests = {}
            for name, comparison, rules in (
                    ("vs_control", relative, (("strict_gain_vs_control_at_256", 1, True),
                                              ("no_decline_vs_control_or_origin_at_256", 1, False),
                                              ("no_increase_vs_control_or_origin_at_256", -1, False))),
                    ("vs_origin", origin, (("no_decline_vs_control_or_origin_at_256", 1, False),
                                          ("no_increase_vs_control_or_origin_at_256", -1, False),
                                          ("no_decline_vs_origin_at_256", 1, False))),
                    ("since_128", sustained, (("no_decline_128_to_256", 1, False),))):
                tests[name] = {}
                for criterion, sign, strict in rules:
                    for key in CRITERIA[criterion]:
                        value = _estimate(comparison, key)
                        tests[name][key] = None if value is None else (sign * value > 0 if strict else sign * value >= 0)
            phase_guard = {}
            for label, contrast in (("vs_control", relative), ("vs_origin", origin), ("since_128", sustained)):
                phase_guard[label] = {}
                for key in CRITERIA["phase_guard"]["no_decline"]:
                    row = contrast["paired"][key]
                    phase_guard[label][key] = {"n": row["n"], "passes": row["mean"] >= 0 if row["n"] else None}
            flags = [item["passes"] for comparison in phase_guard.values() for item in comparison.values()]
            streams[str(stream)] = {"tests": tests, "phase_guard": phase_guard,
                                    "phase_guard_full_coverage": all(x is not None for x in flags),
                                    "recorded_guards_and_gains": (all(v is True for r in tests.values() for v in r.values())
                                                                  and False not in flags),
                                    "historical_refinement": all(consistency[arm]["main_by_mode"][mode].values())}
        outcomes[mode] = {"streams": streams, "concordant": all(row["recorded_guards_and_gains"] and
                                                               row["historical_refinement"] for row in streams.values()),
                          "offense_phase_complete": all(row["phase_guard_full_coverage"] for row in streams.values())}
    return outcomes


def summarize_training(rows):
    totals, exposures, domains, state_counts, seed_counts, bands = (Counter() for _ in range(6))
    durations, resets_s, overhead_s, episode_rows, rollouts = [], [], [], [], []
    for index, row in enumerate(rows, 1):
        entry = row["curriculum"]
        totals["decisions"] += entry["decisions"]
        totals["restored_decisions"] += entry["restored_decisions"]
        totals.update({f"{kind}_resets": n for kind, n in entry["reset_counts"].items()})
        bands.update(entry["reset_counts_by_band"])
        episode_rows.extend(entry["completions"])
        for label, stats in entry["strata"].items():
            exposures[label] += stats["exposure_s"]
            domains[label] += stats["decisions"]
        for reset in entry["resets"]:
            if reset["state"] is not None:
                state_counts[reset["state"]] += 1
                seed_counts[str(reset["seed"])] += 1
                resets_s.append(reset["seconds"])
        durations.append(entry["collection_seconds"])
        overhead_s.append(entry["instrumentation_seconds"])
        rollouts.append({"rollout": index, "timesteps": row["timesteps"], "curriculum": entry,
                         "sb3": row["sb3"], "weights_delta": row["weights_delta"],
                         "weights_delta_by_layer": row["weights_delta_by_layer"],
                         "norms": {stage: {key: descriptive([batch[stage][key] for batch in row["minibatches"]])
                                            for key in ("global", "actor", "critic")} for stage in ("before", "after")},
                         "clip_factor": descriptive([batch["clip_factor"] for batch in row["minibatches"]])})
    restored_episodes = [item for item in episode_rows if item["reset"]["state"] is not None]
    total_resets = sum(bands.values())
    return {"totals": dict(totals), "reset_fraction": totals["restored_resets"] / total_resets if total_resets else None,
            "restored_transition_fraction": totals["restored_decisions"] / totals["decisions"],
            "by_wave_domain_origin": {key: {"exposure_s": value, "decisions": domains[key]}
                                      for key, value in exposures.items()},
            "resets_by_band": dict(bands), "state_uses": dict(state_counts), "seed_uses": dict(seed_counts),
            "suffix_duration_s": descriptive([row["time_s"] for row in restored_episodes]),
            "suffix_xp_per_minute": descriptive([row["xp_per_minute"] for row in restored_episodes
                                                 if row["xp_per_minute"] is not None]),
            "suffix_kills_per_minute": descriptive([row["kills_per_minute"] for row in restored_episodes
                                                    if row["kills_per_minute"] is not None]),
            "latency_per_restored_reset_s": descriptive(resets_s), "collection_s": sum(durations),
            "instrumentation_s": sum(overhead_s),
            "segments": {f"{a + 1}-{b}": update_summary(rows[a:b]) for a, b in ((0, 41), (41, 128), (128, 256))
                         if b <= len(rows)},
            "rollouts": rollouts}


def consolidate(root, train_plan, digest, plan, reused, thermal):
    folder = root / "evaluation"
    path = folder / "plan.json"
    if read_json(path) != plan:
        raise ValueError("O plano atual difere da avaliação publicada")
    eval_sha = _file_digest(path)
    status = read_json(folder / "status.json")
    rows = evaluation.existing_episodes(folder, plan, eval_sha)
    if (rows.keys() != plan["tasks"].keys() or status["status"] != "completed"
            or status["plan_sha256"] != eval_sha or status["completed_new"] != len(rows)):
        raise ValueError("Conclua a avaliação antes de consolidar")
    episodes = [*reused, *rows.values()]
    panels = {name: {mode: evaluation.learning_panel(
        episodes, seeds, mode, name, arm_pairs=PAIRS, treatment="curriculum",
        vectorize=vectors, contrast_key=REFINEMENT, poll=thermal.poll) for mode in INFERENCE_KEYS}
              for name, seeds in evaluation.PANELS.items()}
    controls = read_json(CONTROL_RUN / "evaluation/summary.json")["optimization"]
    optimization = {arm: controls[arm] for _, arm, _ in PAIRS}
    for arm in ARMS:
        progress = training_chain(root, arm, train_plan, digest, thermal.poll, complete=True)[-1][1]
        log = read_update_prefix(root / arm / "updates.jsonl", progress, train_plan)
        optimization[arm] = summarize_training([json.loads(row) for row in log.splitlines()])
    consistency = evaluation.consistency(panels, tuple(optimization))
    result = {"format_version": 1, "training_plan_sha256": digest, "evaluation_plan_sha256": eval_sha,
              "new_episodes": len(rows), "reused_episodes": len(reused), "criteria": CRITERIA,
              "bootstrap_draws": BOOTSTRAP_DRAWS, "panels": panels, "consistency": consistency,
              "optimization": optimization, "decision": success(panels["main"], consistency)}
    report = markdown(result)
    thermal.poll()
    evaluation.plot_curves(panels, folder / "learning-curves.png")
    atomic_json(folder / "summary.json", result)
    (folder / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Relatório consolidado em {folder / 'REPORT.md'}", flush=True)


def markdown(result):
    lines = [evaluation.markdown(result, comparison="D − A", contrast_key=REFINEMENT),
             "## Currículo e exposição", "",
             "| Braço | Resets autênticos / todos | Transições de sufixo | Estados / seeds usados | Sufixo mediano (s) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        row = result["optimization"][arm]
        counts = row["totals"]
        duration = row["suffix_duration_s"].get("median")
        label = f"{duration:.1f}" if duration is not None else "indisponível"
        lines.append(f"| {arm} | {counts.get('restored_resets', 0)} / {sum(row['resets_by_band'].values())} | "
                     f"{row['restored_transition_fraction']:.1%} | {len(row['state_uses'])} / {len(row['seed_uses'])} | {label} |")
    lines.extend(("", "O efeito de interesse foi medido nas partidas iniciadas em 0 s, em ambos os modos.", "",
                  "| Painel / modo | Checkpoint | 315 / 360 s | HP60 / HP120 | XP/min / abates/min |",
                  "| --- | --- | ---: | ---: | ---: |"))
    for panel, modes in result["panels"].items():
        for mode, block in modes.items():
            for sample, row in block["metrics"].items():
                def show(key, spec):
                    value = row[key].get("mean")
                    return "—" if value is None else format(value, spec)

                lines.append(f"| {panel} / {mode} | {sample} | {show('reach_315', '.0%')} / {show('reach_360', '.0%')} | "
                             f"{show('hp_60_unconditional', '.1f')} / {show('hp_120_unconditional', '.1f')} | "
                             f"{show('xp_per_minute', '.2f')} / {show('kills_per_minute', '.2f')} |")
    lines.extend(("", "O símbolo — indica que não há observações disponíveis para a métrica.",
                  "", "## Critérios do currículo", ""))
    for mode, verdict in result["decision"].items():
        conclusion = "atendidas nos dois streams" if verdict["concordant"] else "aquém do protocolo"
        phase = "cobertura completa" if verdict["offense_phase_complete"] else "cobertura histórica parcial"
        lines.append(f"- {mode}. Direção, guardas observadas e refinamento {conclusion}. Ofensiva por fase com {phase}.")
    lines.extend(("", "[Curvas de aprendizado](learning-curves.png) · [Contrastes pareados e cobertura](summary.json)", ""))
    return "\n".join(lines)
