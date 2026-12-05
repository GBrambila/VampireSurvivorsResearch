
"""Bateria incremental e comparação pareada dos marcos de aprendizado."""

from contextlib import closing
from hashlib import sha256
import json
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

from vs_sim.research.checkpoint import _file_digest, load_policy, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.monitoring import atomic_json, read_status
from vs_sim.research.thermal import ThermalStop
from vs_sim.rl import Action

from .confirm_ppo_hybrids import BLOCK_COUNTS, add_exposure, paired_summary
from .ppo_behavior_replay import play_episode
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, descriptive, interval, read_json, run_workers, start_worker
from .ppo_progressive_training import ARMS, PREFIX, read_update_prefix, verified_checkpoints
from .run_ppo_clipping_experiment import update_summary
from .run_ppo_selective_experiment import SEEDS, file_hashes


PANELS = {"main": INDEPENDENT_SEEDS, "complementary": SEEDS}
HISTORY = Path("reports/ppo-policy-diagnostics")
OLD_NAMES = {"A1": ("global-7123", "s1-global"), "A2": ("global-7124", "s2-global"),
             "B1": ("intermediate-7123", "s1-intermediate"), "B2": ("intermediate-7124", "s2-intermediate")}
ANCHORS = {"main": (128, 256), "complementary": (256,)}
PRIMARY = ("return", "time_s", "survival_p10", "death_before_120_s")
REFINEMENT_CONTRAST = "return_refinement_128_to_256_B_minus_A"
CRITERIA = {
    "primary_panel": "main",
    "milestones": [0, 128, 256],
    "consistent_refinement": ("Em cada stream e modo, retorno médio, sobrevivência média e P10 não caem "
                              "nos dois intervalos, mortes antes de 120 s não aumentam e o ganho final de retorno é positivo."),
    "main_contrast": "Diferença entre B e A no ganho de retorno de 128 a 256, pareada por seed.",
    "complement": "Comparação do rollout 256 com a origem no painel complementar.",
    "uncertainty": "IC95% por seed pareada, condicionado aos dois streams de treinamento.",
}


def task_id(panel, mode, seed, sample):
    return f"{panel}-{mode}-{seed}-{sample}"


def tasks_for(panel, sample):
    return {task_id(panel, mode, seed, sample): {"panel": panel, "mode": mode, "seed": seed, "sample": sample}
            for mode in INFERENCE_KEYS for seed in PANELS[panel]}


def episode_row(raw, task, waves, horizon, provenance, seconds):
    actions = raw.get("actions") or raw["defense"]["actions"]
    if sum(actions.values()) != raw["decisions"]:
        raise ValueError("Contagem de ações incompatível com o episódio")
    time_s = raw["time_s"]
    if not 0 < time_s <= horizon + 1e-8 or raw["termination"] not in ("death", "horizon"):
        raise ValueError("Tempo ou término incompatível com o protocolo")
    walls = {key: raw.get(key) for key in BLOCK_COUNTS}
    if (walls["blocked_decisions"] is not None
            and not 0 <= walls["blocked_decisions"] <= raw["decisions"] - actions[Action.IDLE.name]):
        raise ValueError("Bloqueios incompatíveis com os comandos de movimento")
    core = {key: raw[key] for key in ("return", "time_s", "xp_collected", "kills", "hp_remaining",
                                     "hp_lost", "decisions", "ticks", "termination", "reward_components")}
    exposed = add_exposure({**core, "blocked_decisions": walls["blocked_decisions"] or 0}, actions, waves, horizon)
    return {**exposed, **walls, **task, "id": task_id(**task), "defense": raw.get("defense"),
            "complete_horizon": raw["termination"] == "horizon" and time_s >= horizon - 1e-8,
            "provenance": provenance, "measurement_seconds": seconds}


def archived_rows(origin, origin_archive, pilots, settings):
    """Mapeia os dois painéis históricos com identidade de ambiente e checkpoint."""
    waves = [(wave.start, wave.end) for wave in origin.config.waves]
    archives, sources = {}, {}
    for arm in ("origin", *ARMS):
        sample = arm if arm == "origin" else f"{arm}-{PREFIX:03d}"
        cp = origin.directory if arm == "origin" else Path(pilots[arm]["checkpoint"])
        archive = origin_archive if arm == "origin" else HISTORY / "independent-clipping-confirmation" / f"{OLD_NAMES[arm][0]}.json"
        row = read_json(archive)
        hashes = file_hashes(cp / "model.zip", cp / "manifest.json")
        if (row["checkpoint_model_sha256"] != hashes[str(cp / "model.zip")]
                or row["checkpoint_manifest_sha256"] != hashes[str(cp / "manifest.json")]
                or row["scenario_sha256"] != origin.manifest["scenario_sha256"]
                or EpisodeSettings.from_dict(row["settings"]) != settings
                or tuple(row["seeds"]) != PANELS["main"] or row["split"] != "independent" or row["inference"] != "both"
                or row["stochastic_seed_source"] != "episode_seed"):
            raise ValueError(f"Avaliação histórica incompatível em {archive}")
        main = []
        for mode, key in INFERENCE_KEYS.items():
            main.extend(episode_row(episode, dict(panel="main", mode=mode, seed=episode["seed"], sample=sample),
                                    waves, settings.horizon_s, str(archive), episode["wall_seconds"])
                        for episode in row["policies"][key]["episodes"])
        if len(main) != 2 * len(PANELS["main"]) or {row["id"] for row in main} != tasks_for("main", sample).keys():
            raise ValueError(f"Avaliação histórica incompleta em {archive}")
        sources.update(file_hashes(archive))
        archives[sample] = main

    complementary = HISTORY / "clipping-actor015-20261203" / "evaluation"
    metadata, result = (read_json(complementary / name) for name in ("plan.json", "results.json"))
    if (result["status"] != "completed" or not result["sources_unchanged"]
            or metadata["runtime"] != runtime_versions() or tuple(metadata["seeds"]) != PANELS["complementary"]
            or tuple(metadata["modes"]) != tuple(INFERENCE_KEYS) or metadata["physics"] != "nominal"
            or metadata["stochastic_seed_source"] != "episode_seed" or EpisodeSettings.from_dict(metadata["settings"]) != settings
            or metadata["experiment_plan_sha256"] != _file_digest(complementary.parent / "plan.json")):
        raise ValueError("Protocolo complementar arquivado inválido")
    path = complementary / "episodes.json"
    archived = read_json(path)["episodes"]
    samples = {"origin": "origin", **{data[1]: f"{arm}-{PREFIX:03d}" for arm, data in OLD_NAMES.items()}}
    for prior, sample in samples.items():
        cp = origin.directory if prior == "origin" else Path(pilots[sample.split("-")[0]]["checkpoint"])
        absolute = {Path(key).resolve(): value for key, value in metadata["source_sha256"].items()}
        if any(absolute.get((cp / name).resolve()) != _file_digest(cp / name) for name in ("model.zip", "manifest.json")):
            raise ValueError(f"O painel complementar não corresponde a {sample}")
        rows = [episode_row(row, dict(panel="complementary", mode=row["mode"], seed=row["seed"], sample=sample),
                            waves, settings.horizon_s, str(path), row.get("measurement_seconds"))
                for row in archived if row["sample"] == prior]
        if len(rows) != 2 * len(PANELS["complementary"]) or {row["id"] for row in rows} != tasks_for("complementary", sample).keys():
            raise ValueError(f"Avaliação complementar incompleta em {sample}")
        archives[sample].extend(rows)
    sources.update(file_hashes(path, complementary / "plan.json", complementary / "results.json",
                              complementary.parent / "plan.json"))
    return archives, sources


def evaluation_plan(root, plan, digest, archives, poll):
    selected, proofs, work = {}, {}, {}
    expected = {f"{arm}-{rollout:03d}" for arm in ARMS for rollout in ANCHORS["main"]}
    reused = list(archives["origin"])
    for arm in ARMS:
        chain = verified_checkpoints(root / arm, arm, plan, digest, poll)
        if not chain or chain[-1][1]["rollout"] != plan["new_rollouts"]:
            raise ValueError(f"Conclua e valide o treinamento de {arm} antes da avaliação")
        status = read_status(root / arm)
        if (status["status"] != "completed" or status["stop_reason"] != "transition_budget"
                or status["latest"] != chain[-1][1]["reference"]):
            raise ValueError(f"Conclua e valide o treinamento de {arm} antes da avaliação")
        prefix = next(progress for _, progress in chain if progress["rollout"] == PREFIX)
        proofs[arm] = prefix["prefix"]
        if proofs[arm]["equivalent"]:
            reused.extend(archives[f"{arm}-{PREFIX:03d}"])
        for checkpoint, progress in chain:
            rollout = progress["rollout"]
            sample = f"{arm}-{rollout:03d}"
            if sample in expected:
                selected[sample] = {"checkpoint": str(checkpoint.directory),
                                    "source_sha256": file_hashes(checkpoint.model_path, checkpoint.directory / "manifest.json")}
                for panel, marks in ANCHORS.items():
                    if rollout in marks:
                        work.update(tasks_for(panel, sample))
    if set(selected) != expected or len(work) != 480:
        raise ValueError("Seleção de checkpoints não corresponde às 480 partidas prescritas")
    return {"format_version": 1, "training_plan_sha256": digest, "runtime": runtime_versions(),
            "settings": plan["evaluation"]["settings"], "selection": selected, "prefix_equivalence": proofs,
            "tasks": work, "reused_sha256": {row["id"]: episode_digest(row) for row in reused}}, reused


def episode_digest(row):
    return sha256(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_episode(path, key, task, digest):
    file = read_json(path)
    row = file["episode"]
    if (file["plan_sha256"] != digest or file["episode_sha256"] != episode_digest(row)
            or row["id"] != key or any(row[name] != value for name, value in task.items())):
        raise ValueError(f"Partida publicada incompatível em {path}")
    return row


def existing_episodes(root, plan, digest):
    rows = {}
    directory = root / "episodes"
    for path in sorted(directory.glob("*.json")):
        key = path.stem
        if key not in plan["tasks"]:
            raise ValueError(f"Partida fora do plano em {path}")
        rows[key] = read_episode(path, key, plan["tasks"][key], digest)
    return rows


_evaluation = None


def initialize(selected, settings, stop):
    global _evaluation
    start_worker()
    _evaluation = {sample: load_policy(Path(item["checkpoint"])) for sample, item in selected.items()}, settings, stop


def measure(task, *, phase_metrics=None):
    models, settings, stop = _evaluation
    model = models[task["sample"]]

    def poll():
        if stop.is_set():
            raise InterruptedError("Avaliação interrompida")

    started = perf_counter()
    phases = None if phase_metrics is None else phase_metrics()
    raw, _ = play_episode(model.model.policy, model.config, settings, model.checkpoint.encoder,
                          task["seed"], task["mode"], poll, on_decision=phases)
    waves = [(w.start, w.end) for w in model.config.waves]
    row = episode_row(raw, task, waves, settings.horizon_s, "executed", perf_counter() - started)
    return row if phases is None else {**row, "phase_offense": phases.result(row)}


def run_evaluation(root, plan, reused, thermal, *, measure_task=None):
    measure_task = measure_task or measure
    root.mkdir(exist_ok=True)
    plan_path, report = root / "plan.json", root / "status.json"
    directory = root / "episodes"
    if plan_path.is_file():
        if read_json(plan_path) != plan:
            raise ValueError("Plano da avaliação mudou")
    else:
        if any(root.iterdir()):
            raise ValueError("Avaliação existente sem plano")
        atomic_json(plan_path, plan)
    directory.mkdir(exist_ok=True)
    digest = _file_digest(plan_path)
    rows = existing_episodes(root, plan, digest)
    started = perf_counter()
    status = {"plan_sha256": digest, "planned_new": len(plan["tasks"]), "reused": len(reused), "jobs": 4}

    def progress(state, **updates):
        status.update(status=state, completed_new=len(rows), thermal=thermal.summary(),
                      session_wall_seconds=perf_counter() - started, **updates)
        atomic_json(report, status)

    progress("running")
    try:
        pending = [task for key, task in sorted(plan["tasks"].items()) if key not in rows]
        settings = EpisodeSettings.from_dict(plan["settings"])
        with closing(run_workers(pending, measure_task, initialize, (plan["selection"], settings), 4, thermal.poll)) as workers:
            for row in workers:
                key = row["id"]
                if key in rows or key not in plan["tasks"] or any(row[k] != v for k, v in plan["tasks"][key].items()):
                    raise ValueError("Resultado inesperado de um worker de avaliação")
                atomic_json(directory / f"{key}.json",
                            {"plan_sha256": digest, "episode_sha256": episode_digest(row), "episode": row})
                rows[key] = row
                progress("running")
                print(f"Avaliação | {len(rows)}/{len(plan['tasks'])} partidas novas | {thermal.current_c:.1f} °C", flush=True)
        if rows.keys() != plan["tasks"].keys():
            raise ValueError("Avaliação não cobre todas as partidas previstas")
        if any(_file_digest(Path(file)) != expected for row in plan["selection"].values()
               for file, expected in row["source_sha256"].items()):
            raise ValueError("Checkpoint avaliado mudou durante a coleta")
        progress("completed")
    except (KeyboardInterrupt, InterruptedError, ThermalStop) as exc:
        progress("interrupted", reason=str(exc))
        raise
    except Exception as exc:
        progress("failed", reason=str(exc))
        raise


def scalars(row):
    values = {key: row[key] for key in ("return", "time_s", "xp_collected", "xp_per_minute", "kills",
                                        "hp_remaining", "hp_lost", "complete_horizon", "movement_decisions", *BLOCK_COUNTS)}
    values.update({f"death_before_{time}_s": row["early_deaths"][str(time)] for time in (60, 120)})
    values.update({f"{key}_per_100_commands": 100 * row[key] / row["movement_decisions"]
                   if row[key] is not None and row["movement_decisions"] else None for key in BLOCK_COUNTS})
    defense = row["defense"]
    for wave in row["waves"]:
        label = f"wave_{wave['wave']}"
        record = defense["waves"][wave["wave"] - 1] if defense is not None else None
        exposure = wave["exposure_s"]
        values[f"{label}_exposure_s"] = exposure
        values[f"{label}_damage"] = record["hp_lost"] if record is not None else None
        values[f"{label}_damage_per_minute"] = (60 * record["hp_lost"] / exposure
                                                 if record is not None and exposure else None)
        hp = None
        if defense is not None:
            end = wave["end_s"]
            mark = next((mark for t, mark in defense["hp_marks"].items() if abs(float(t) - end) < 1e-8), None)
            hp = mark["unconditional_hp"] if mark is not None else None
        values[f"{label}_hp_unconditional"] = hp
        values[f"{label}_hp_survivors"] = hp if hp is not None and hp > 0 and wave["survived"] else None
    return values


def vectors(rows):
    metrics = [scalars(row) for row in rows]
    return {name: np.asarray([row[name] for row in metrics], dtype=np.float64) for name in metrics[0]}


def quantile_delta(x, y, draws):
    return {"delta": float(np.quantile(y, .1) - np.quantile(x, .1)),
            "ci95": interval(np.quantile(y[draws], .1, axis=1) - np.quantile(x[draws], .1, axis=1))}


def contrast(left, right, draws):
    return {"paired": {key: paired_summary(right[key] - lhs, draws) for key, lhs in left.items()},
            "survival_p10": quantile_delta(left["time_s"], right["time_s"], draws)}


def aggregate_contrast(pairs, draws):
    x, y = np.stack([left["time_s"] for left, _ in pairs]), np.stack([right["time_s"] for _, right in pairs])
    p10 = np.quantile(y, .1, axis=1) - np.quantile(x, .1, axis=1)
    samples = (np.quantile(y[:, draws], .1, axis=2) - np.quantile(x[:, draws], .1, axis=2)).mean(axis=0)
    return {"streams": len(pairs), "survival_p10": {"delta": float(p10.mean()), "ci95": interval(samples)},
            "paired": {key: paired_summary(np.mean([right[key] - left[key] for left, right in pairs], axis=0), draws)
                       for key in pairs[0][0]}}


def learning_panel(rows, seeds, mode, panel, *, poll=lambda: None,
                   arm_pairs=((7123, "A1", "B1"), (7124, "A2", "B2")), treatment="independent",
                   vectorize=vectors, contrast_key=REFINEMENT_CONTRAST):
    regimes = tuple(zip(*(pair[1:] for pair in arm_pairs), strict=True))
    arms = (*regimes[0], *regimes[1])
    table = {(row["sample"], row["seed"]): row for row in rows if row["panel"] == panel and row["mode"] == mode}
    samples = set(sample for sample, _ in table)
    ordered = {sample: vectorize([table[sample, seed] for seed in seeds]) for sample in sorted(samples)}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(seeds), (BOOTSTRAP_DRAWS, len(seeds)))
    checkpoints = {}
    for sample, fields in ordered.items():
        metrics = {key: descriptive(v[np.isfinite(v)]) for key, v in fields.items()}
        if metrics["blocked_decisions"]["n"]:
            metrics["pooled_blocks_per_100_commands"] = (100 * fields["blocked_decisions"].sum()
                                                        / fields["movement_decisions"].sum()
                                                        if fields["movement_decisions"].sum() else None)
        checkpoints[sample] = metrics
    trajectories, pairs, matched, aggregate = {}, {}, {}, {}
    for arm in arms:
        poll()
        marks = ["origin", *sorted(sample for sample in samples if sample.startswith(f"{arm}-"))]
        curves = {key: [checkpoints[sample][key]["mean"] if key != "survival_p10"
                        else checkpoints[sample]["time_s"]["percentiles"]["p10"] for sample in marks] for key in
                  (*PRIMARY, "xp_per_minute")}
        retained = {}
        for key, curve in curves.items():
            sign = -1 if key.startswith("death_before") else 1
            gains = [sign * (value - curve[0]) for value in curve]
            retained[key] = {"largest_adjacent_drop": max((max(0., sign * (a - b)) for a, b in pairwise(curve)), default=0.0),
                             "relative_to_origin": gains, "retained_final_gain": gains[-1],
                             "fraction_of_best_intermediate_gain_retained": (gains[-1] / max(gains[1:-1])
                                                                              if gains[1:-1] and max(gains[1:-1]) > 0 else None)}
        deltas = dict.fromkeys([*pairwise(marks), *(("origin", mark) for mark in marks[1:])])
        trajectories[arm] = {"checkpoints": marks, "curves": curves, "regression_and_retention": retained,
                             "contrasts": {f"{b}_minus_{a}": contrast(ordered[a], ordered[b], draws) for a, b in deltas}}
    for rollout in (PREFIX, *ANCHORS[panel]):
        poll()
        mark = f"{rollout:03d}"
        for stream, a, b in arm_pairs:
            aa, bb = f"{a}-{mark}", f"{b}-{mark}"
            if aa in samples and bb in samples:
                pair = ordered[aa], ordered[bb]
                matched.setdefault(mark, []).append(pair)
                pairs[f"{stream}-{mark}"] = contrast(*pair, draws)
        if len(matched.get(mark, [])) == 2:
            aggregate[mark] = aggregate_contrast(matched[mark], draws)
    refinement = {}
    if panel == "main":
        effects = []
        for stream, a, b in arm_pairs:
            a_gain = ordered[f"{a}-256"]["return"] - ordered[f"{a}-128"]["return"]
            b_gain = ordered[f"{b}-256"]["return"] - ordered[f"{b}-128"]["return"]
            effects.append(b_gain - a_gain)
            refinement[str(stream)] = paired_summary(effects[-1], draws)
        refinement["aggregate"] = paired_summary(np.mean(effects, axis=0), draws)
    aggregate_metrics = {}
    aggregate_evolution = {}
    for regime, arms in zip(("global", treatment), regimes, strict=True):
        poll()
        common = [mark for mark in (PREFIX, *ANCHORS[panel])
                  if all(f"{arm}-{mark:03d}" in samples for arm in arms)]
        marks = [0, *common]
        stages = [["origin" if mark == 0 else f"{arm}-{mark:03d}" for arm in arms] for mark in marks]
        differences = {}
        for i, j in dict.fromkeys([*pairwise(range(len(marks))), *((0, index) for index in range(1, len(marks)))]):
            differences[f"{marks[j]}_minus_{marks[i]}"] = aggregate_contrast(
                [(ordered[x], ordered[y]) for x, y in zip(stages[i], stages[j], strict=True)], draws)
        aggregate_evolution[regime] = differences
        for rollout in (PREFIX, *ANCHORS[panel]):
            cells = [checkpoints.get(f"{arm}-{rollout:03d}") for arm in arms]
            if all(cells):
                aggregate_metrics[f"{regime}-{rollout:03d}"] = {
                    key: {stat: float(np.mean([cell[key][stat] for cell in cells])) for stat in
                          ("minimum", "mean", "median", "maximum")} for key in cells[0]
                    if all(isinstance(cell.get(key), dict) and "mean" in cell[key] for cell in cells)}
                aggregate_metrics[f"{regime}-{rollout:03d}"]["survival_p10"] = float(np.mean(
                    [cell["time_s"]["percentiles"]["p10"] for cell in cells]))
    return {"seeds": list(seeds), "metrics": checkpoints, "trajectory": trajectories, "paired_by_stream": pairs,
            "equal_weight_two_streams": aggregate, "mean_of_stream_descriptives": aggregate_metrics,
            "aggregate_evolution": aggregate_evolution, contrast_key: refinement}


def consistency(panels, arms=tuple(ARMS)):
    results = {}
    for arm in arms:
        by_mode = {}
        for mode, panel in panels["main"].items():
            trajectory = panel["trajectory"][arm]
            indices = [trajectory["checkpoints"].index(mark) for mark in ("origin", f"{arm}-128", f"{arm}-256")]
            values = {key: [trajectory["curves"][key][i] for i in indices] for key in PRIMARY}
            flags = {key: all((new - old) * (-1 if key.startswith("death") else 1) >= 0 for old, new in pairwise(series))
                     for key, series in values.items()}
            by_mode[mode] = {**flags, "positive_final_return_gain": values["return"][-1] > values["return"][0]}
        results[arm] = {"main_by_mode": by_mode, "consistent": all(all(flags.values()) for flags in by_mode.values())}
    return results


def markdown(results, *, comparison="B − A", contrast_key=REFINEMENT_CONTRAST):
    lines = ["# Refinamento PPO V4", "", f"Foram validadas **{results['new_episodes']} partidas novas** "
             f"e reaproveitadas **{results['reused_episodes']} partidas**.", "",
             "Os IC95% são pareados por seed dentro de cada painel e modo. O agregado dá o mesmo peso aos "
             "dois streams e reamostra as mesmas seeds nos dois pares. São duas repetições de treinamento.", ""]
    header = ("| Braço e rollout | Retorno mín. / méd. / med. / máx. | Sobrev. média / P10 (s) | Mortes <60 / <120 | "
              "XP / XP/min / abates | 487 s | Bloqueios por 100 movimentos |")
    for panel, modes in results["panels"].items():
        for mode, block in modes.items():
            lines.extend((f"## {panel} / {mode}", "", header, "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"))
            for name, metrics in block["metrics"].items():
                r, s = metrics["return"], metrics["time_s"]
                n = s["n"]
                b = metrics.get("pooled_blocks_per_100_commands")
                wall = f"{b:.2f}" if b is not None else "indisponível"
                lines.append(f"| {name} | {r['minimum']:.2f} / {r['mean']:.2f} / {r['median']:.2f} / {r['maximum']:.2f} | "
                             f"{s['mean']:.2f} / {s['percentiles']['p10']:.2f} | "
                             f"{metrics['death_before_60_s']['mean'] * n:.0f} / {metrics['death_before_120_s']['mean'] * n:.0f} | "
                             f"{metrics['xp_collected']['mean']:.2f} / {metrics['xp_per_minute']['mean']:.2f} / "
                             f"{metrics['kills']['mean']:.2f} | {metrics['complete_horizon']['mean'] * n:.0f} | {wall} |")
            lines.extend(("", f"| Contraste {comparison} | Retorno médio [IC95%] | P10 sobrevivência [IC95%] |",
                          "| --- | ---: | ---: |"))
            for key, effects in (*block["paired_by_stream"].items(), *block["equal_weight_two_streams"].items()):
                pair = effects["paired"]["return"]
                p10 = effects["survival_p10"]
                lines.append(f"| {key} | {pair['mean']:+.2f} [{pair['mean_ci95'][0]:+.2f}, {pair['mean_ci95'][1]:+.2f}] | "
                             f"{p10['delta']:+.2f} [{p10['ci95'][0]:+.2f}, {p10['ci95'][1]:+.2f}] |")
            lines.extend(("", "| Braço | Retorno médio na origem e nos marcos presentes | Maior queda | Ganho final vs origem |",
                          "| --- | --- | ---: | ---: |"))
            for arm, trajectory in block["trajectory"].items():
                reg = trajectory["regression_and_retention"]["return"]
                points = ", ".join(f"{mark} {value:.2f}" for mark, value in zip(trajectory["checkpoints"],
                                                                               trajectory["curves"]["return"], strict=True))
                lines.append(f"| {arm} | {points} | {reg['largest_adjacent_drop']:.2f} | {reg['retained_final_gain']:+.2f} |")
            lines.append("")
            if (refinement := block[contrast_key]):
                result = refinement["aggregate"]
                lines.extend((f"Entre 128 e 256, a diferença {comparison} no ganho de retorno foi {result['mean']:+.2f} "
                              f"[{result['mean_ci95'][0]:+.2f}, {result['mean_ci95'][1]:+.2f}] no agregado.", ""))
    if "consistency" in results:
        lines.extend(("## Critério pré-especificado", "", CRITERIA["consistent_refinement"], ""))
        for arm, item in results["consistency"].items():
            lines.append(f"- {arm} {'atendeu' if item['consistent'] else 'ficou aquém de'} esse critério no painel principal.")
        lines.append("")
    if "optimization" in results:
        lines.extend(("## Atualizações do PPO", "", "| Braço | Intervalo | KL mediana | Entropia mediana | "
                      "L2 pré ator / crítico | L2 pós ator / crítico |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"))
        for arm, training in results["optimization"].items():
            for segment, values in training["segments"].items():
                ppo, norms = values["ppo"], values["norms"]
                pre, post = ([norms[key][branch]["median"] for branch in ("actor", "critic")]
                             for key in ("before", "after"))
                lines.append(f"| {arm} | {segment} | {ppo['approx_kl']['median']:.6f} | "
                             f"{-ppo['entropy_loss']['median']:.4f} | {pre[0]:.4f} / {pre[1]:.4f} | "
                             f"{post[0]:.4f} / {post[1]:.4f} |")
        lines.append("")
    lines.extend(("## Dados detalhados", "",
                  "HP ao fim de cada onda com e sem condicionamento à sobrevivência, dano observado, exposição, "
                  "bloqueios totais e parciais, ICs de todos os contrastes e evolução por rollout estão em "
                  "[summary.json](summary.json). Métricas ausentes nas avaliações históricas têm cobertura zero.", ""))
    return "\n".join(lines)


def plot_curves(panels, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 10), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(4, 2, sharex=True)
    for row, (panel, mode, table) in enumerate((panel, mode, table) for panel, modes in panels.items()
                                                for mode, table in modes.items()):
        for col, (metric, name) in enumerate((("return", "Retorno médio"), ("survival_p10", "P10 de sobrevivência (s)"))):
            ax = axes[row, col]
            for arm, line in table["trajectory"].items():
                marks = [0 if sample == "origin" else int(sample.split("-")[1]) for sample in line["checkpoints"]]
                ax.plot(marks, line["curves"][metric], marker="o", label=arm)
            ax.set_title(f"{panel} / {mode} · {name}")
            ax.set_xticks((0, 41, 128, 256))
            ax.grid(alpha=.25)
    axes[0, 0].legend(ncols=4)
    figure.supxlabel("Rollouts a partir da origem")
    figure.savefig(path, dpi=120)


def consolidate(root, train_plan, digest, plan, reused, thermal):
    evaluation = root / "evaluation"
    plan_path = evaluation / "plan.json"
    if read_json(plan_path) != plan:
        raise ValueError("Plano atual não corresponde à avaliação publicada")
    plan_sha = _file_digest(plan_path)
    status = read_json(evaluation / "status.json")
    rows = existing_episodes(evaluation, plan, plan_sha)
    if rows.keys() != plan["tasks"].keys() or status["status"] != "completed" or status["plan_sha256"] != plan_sha:
        raise ValueError("Conclua a bateria de avaliação antes de consolidar")
    thermal.poll()
    episodes = [*rows.values(), *reused]
    panels = {}
    for panel, seeds in PANELS.items():
        panels[panel] = {}
        for mode in INFERENCE_KEYS:
            thermal.poll()
            panels[panel][mode] = learning_panel(episodes, seeds, mode, panel, poll=thermal.poll)
    optimization = {}
    for arm in ARMS:
        chain = verified_checkpoints(root / arm, arm, train_plan, digest, thermal.poll)
        last = chain[-1][1]
        raw = read_update_prefix(root / arm / "updates.jsonl", last, train_plan)
        updates = [json.loads(line) for line in raw.splitlines()]
        segments = [(before, end) for before, end in pairwise((0, PREFIX, *ANCHORS["main"]))]
        summaries = {}
        for before, end in segments:
            thermal.poll()
            summaries[f"{before + 1}-{end}"] = update_summary(updates[before:end])
        optimization[arm] = {"segments": summaries, "rollouts": [{
            "rollout": i, "timesteps": row["timesteps"], "approx_kl": row["approx_kl"], "entropy": row["entropy"],
            "gradients": {stage: {key: descriptive([item[stage][key] for item in row["minibatches"]])
                                  for key in ("global", "actor", "critic")} for stage in ("before", "after")},
            "weight_delta_by_component": row["weights_delta"], "weight_delta_by_layer": row["weights_delta_by_layer"],
            "sb3": row["sb3"]} for i, row in enumerate(updates, 1)]}
    results = {"format_version": 1, "training_plan_sha256": digest, "evaluation_plan_sha256": plan_sha,
               "new_episodes": len(rows), "reused_episodes": len(reused), "prefix_equivalence": plan["prefix_equivalence"],
               "inference": "paired_seed_bootstrap_fixed_training_streams", "bootstrap_draws": BOOTSTRAP_DRAWS,
               "panels": panels, "optimization": optimization, "criteria": CRITERIA, "consistency": consistency(panels)}
    thermal.poll()
    plot_curves(panels, evaluation / "learning-curves.png")
    atomic_json(evaluation / "summary.json", results)
    (evaluation / "REPORT.md").write_text(markdown(results) + "\n[Curvas de aprendizado](learning-curves.png)\n",
                                          encoding="utf-8")
    print(f"Relatório consolidado em {evaluation / 'REPORT.md'}", flush=True)
