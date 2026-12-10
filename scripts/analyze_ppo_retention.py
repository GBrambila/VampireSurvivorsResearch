"""Consolida as Partes 1–3 e compara políticas em observações arquivadas."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
from time import perf_counter
import sys

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from vs_sim.research.checkpoint import _file_digest, load_policy, read_checkpoint
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.thermal import ThermalStop
from vs_sim.rl import Action

from . import ppo_progressive_evaluation as evaluation
from .analyze_ppo_curriculum import PANEL, REPORT as CURRICULUM_ANALYSIS, groups_for, read_panel, record_hash
from .diagnose_ppo_behavior import set_torch_runtime
from .diagnose_ppo_late_analysis import read_hashed
from .diagnose_ppo_policy_comparison import compare_outputs, inspect_policy, weight_drift
from .diagnose_ppo_update_equivalence import model_state
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, read_json
from .ppo_curriculum_analysis_data import episode_scalars, paired_metrics
from .ppo_learning_experience import stats
from .ppo_retention_archive import RUNS, evaluations, training
from .ppo_retention_protocol import APPROVED_ANALYSIS_SHA, PAIRS
from .ppo_selective_updates import training_state
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import DIAGNOSTICS, RUN, require_live_csv


OUTPUT = DIAGNOSTICS / "retention-analysis-v4"
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT_REPORTS = ("RL_ARCHITECTURE_REPORT.md", "RL_DEEP_SETS_V2_G.md")
PREVIOUS_REPORTS = (
    "AUDIT", "UPDATE_EQUIVALENCE", "POLICY_COMPARISON", "BEHAVIORAL_PILOT", "CONFIRMATION_AND_CRITIC",
    "SELECTIVE_LEARNING", "INDEPENDENT_CLIPPING", "INTERMEDIATE_CLIPPING", "REPRESENTATION_V4",
    "REGIONAL_MIX_V4", "DECODING_V4", "LEARNING_DYNAMICS_V4", "LATE_WEIGHTING_ANALYSIS_V4",
    "CURRICULUM_ANALYSIS_V4", "SELECTIVE_KL_RETENTION_V4",
)
TIME_BANDS = (("0-60", 0, 60), ("60-120", 60, 120), ("120-300", 120, 300), ("300+", 300, np.inf))


def contrasts_for(samples):
    for arm in sorted({sample.split("-")[0] for sample in samples} - {"origin"}):
        marks = [sample for sample in sorted(samples) if sample.startswith(arm + "-")]
        starting = [f"D{arm[1]}-128"] if arm.startswith("E") and f"D{arm[1]}-128" in samples else []
        path = ["origin", *starting, *marks]
        yield from zip(path[:-1], path[1:])
        yield from (("origin", sample) for sample in marks)
        for sample in marks:
            mark = sample.split("-")[1]
            for letter in ("AD" if arm.startswith("E") else "A"):
                control = f"{letter}{arm[1]}-{mark}"
                if control in samples and control != sample:
                    yield control, sample


def damage_rates(values):
    """Trazer também a taxa agregada evita que uma exposição breve domine a média."""
    result = {}
    for key, damage in values.items():
        if not key.startswith("wave_") or not key.endswith("_damage"):
            continue
        duration = values[key.removesuffix("_damage") + "_exposure_s"]
        observed = np.isfinite(damage) & (duration > 0)
        result[key] = {"episodes": int(observed.sum()), "exposure_s": float(duration[observed].sum()),
                       "hp_lost": float(damage[observed].sum())}
        result[key]["hp_per_minute_exposed"] = (60 * result[key]["hp_lost"] / result[key]["exposure_s"]
                                               if observed.any() else None)
    return result


def consolidate(rows):
    groups = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for panel, seeds in evaluation.PANELS.items():
        for mode in evaluation.INFERENCE_KEYS:
            index = {}
            for row in rows:
                if (row["panel"], row["mode"]) != (panel, mode):
                    continue
                by_seed = index.setdefault(row["sample"], {})
                if row["seed"] in by_seed:
                    raise ValueError("Partida duplicada dentro de um painel")
                by_seed[row["seed"]] = row
            arrays = {}
            for sample, sample_rows in sorted(index.items()):
                if set(sample_rows) != set(seeds):
                    raise ValueError(f"Cobertura parcial em {panel}/{mode}/{sample}")
                batch = [episode_scalars(sample_rows[seed]) for seed in seeds]
                arrays[sample] = {name: np.asarray([row[name] for row in batch], dtype=np.float64)
                                  for name in batch[0]}
            draws = rng.integers(len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
            paired = {}
            for before, after in sorted(set(contrasts_for(arrays))):
                comparison = paired_metrics(arrays[before], arrays[after], draws)
                paired[f"{after}_minus_{before}"] = {
                    name: {key: value for key, value in entry.items() if key != "paired_values"}
                    for name, entry in comparison.items()
                }
            groups[f"{panel}/{mode}"] = {"seeds": list(seeds), "metrics": {
                sample: {key: stats(val) for key, val in values.items()} for sample, values in arrays.items()},
                "pooled_wave_damage": {sample: damage_rates(values) for sample, values in arrays.items()},
                "paired": paired}
    return groups


def refinement(panels):
    result = {}
    for key, cell in panels.items():
        values = cell["metrics"]
        checks = result[key] = {}
        for sample in values:
            if not sample.endswith("-256"):
                continue
            arm = sample[:2]
            midpoint = f"D{arm[1]}-128" if arm.startswith("E") else arm + "-128"
            if midpoint not in values:
                checks[arm] = None
                continue
            triples = [values[name] for name in ("origin", midpoint, sample)]
            trajectory = {key: [row[key]["mean"] for row in triples]
                          for key in ("return", "time_s", "death_before_120_s")}
            trajectory["survival_p10"] = [row["time_s"]["percentiles"]["p10"] for row in triples]
            checks[arm] = {"trajectory": trajectory, "passes": bool(
                all(points[0] <= points[1] <= points[2] for name, points in trajectory.items()
                    if name != "death_before_120_s")
                and trajectory["return"][2] > trajectory["return"][0]
                and all(a >= b for a, b in zip(trajectory["death_before_120_s"][:-1],
                                               trajectory["death_before_120_s"][1:])))}
    return result


def _source_file(path):
    file = Path(path)
    if file.name in LEGACY_ROOT_REPORTS and not file.exists() and file.resolve().parent == REPOSITORY_ROOT:
        return REPOSITORY_ROOT / "experiments" / "ppo-foundations" / file.name
    return file


def verify_sources(sources, poll=lambda: None):
    for path, digest in sources.items():
        poll()
        if _file_digest(_source_file(path)) != digest:
            raise ValueError(f"Fonte alterada durante a análise em {path}")


def archive_analysis():
    started = perf_counter()
    sources = {}
    approved_path = CURRICULUM_ANALYSIS / "results.json"
    record_hash(approved_path, sources, APPROVED_ANALYSIS_SHA)
    original = read_json(approved_path)
    approved = original["sources_sha256"]
    plans = {key: read_hashed(root / "plan.json", sources) for key, root in RUNS.items()}
    baseline = plans["AB"]
    for key, plan in plans.items():
        if any(plan[name] != baseline[name] for name in
               ("origin_sha256", "scenario_sha256", "effective_ppo", "experiment", "rollout_transitions", "runtime")):
            raise ValueError(f"Protocolo incompatível em {key}")
    eplan = plans["E"]
    if (eplan["curriculum_plan_sha256"] != sources[(RUNS["D"] / "plan.json").as_posix()]
            or eplan["bank"] != plans["D"]["bank"]
            or plans["D"]["original_progressive_plan_sha256"] != sources[(RUNS["AB"] / "plan.json").as_posix()]):
        raise ValueError("Derivação do currículo incompatível")
    for path, digest in eplan["validation_sha256"].items():
        record_hash(path, sources, digest)
    for name in PREVIOUS_REPORTS:
        record_hash(DIAGNOSTICS / f"{name}.md", sources)
    for path in LEGACY_ROOT_REPORTS:
        # Keep the keys in archived SHA-256 maps when reading the new layout.
        sources[path] = record_hash(_source_file(path), {}, expected=sources.get(path))
    for path in ("../../../reports/rl-representation-diagnostics/REPORT.md",
                 "../../../reports/rl-human-benchmark-and-arm-e/FIDELITY_REPORT.md"):
        record_hash(path, sources)
    rows, checkpoints, assessment = evaluations(plans, approved, sources)
    if len(rows) != 1600:
        raise ValueError("A contagem de partidas únicas difere da Parte 3 concluída")
    print(f"{len(rows)} partidas arquivadas validadas", flush=True)
    panels = consolidate(rows)
    steps, cost = training(plans, approved, sources)
    print("512 rollouts de continuação D/E validados", flush=True)
    archived = read_frozen_D(original, sources)
    panel_rows = read_hashed(PANEL / "panel.json", sources)["rows"]
    record_hash(PANEL / "panel.json", sources, approved[(PANEL / "panel.json").as_posix()])
    historical_rows = original["retention"]["states_index"]
    rows_for_panel = [{**labeled, **metadata} for labeled, metadata in
                      zip(panel_rows, historical_rows[:512], strict=True)] + historical_rows[512:]
    if len(rows_for_panel) != 614:
        raise ValueError("O painel anterior não contém os 614 estados")
    groups = state_groups(rows_for_panel)
    archived_panel = {"groups": {key: len(idx) for key, idx in groups.items()},
                      "safety": safety(archived, rows_for_panel, groups),
                      "comparisons": {d: compare_outputs(archived[f"{d}-128"], archived[f"{d}-256"], groups)
                                      for _, d, _ in PAIRS}}
    verify_sources(sources)
    return {
        "format_version": 1, "scenarios": {"sha256": baseline["scenario_sha256"],
                                         "evaluation": baseline["evaluation"]["settings"],
                                         "training": baseline["experiment"]["environment"]},
        "runtime": baseline["runtime"], "sources_sha256": sources, "sources_unchanged": True,
        "unique_episodes": len(rows), "evaluations": assessment, "checkpoints": checkpoints,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "seed, dentro do painel e modo"},
        "held_out": {"final_seeds": baseline["evaluation"]["reserved_unused"],
                     "suffix_holdout_seeds": "Nenhum estado da reserva participa do painel ou da avaliação."},
        "panels": panels, "refinement": refinement(panels), "training": steps, "cost": cost,
        "archived_D_panel": archived_panel, "inference": {"status": "pending"},
        "seconds": {"archives": perf_counter() - started},
        "new_episodes": 0, "new_rollouts": 0, "new_counterfactuals": 0,
    }


def state_groups(rows):
    groups = groups_for(rows)
    times = np.array([row["time_s"] for row in rows])
    early = times < 120
    groups.update({f"time/{label}": np.flatnonzero((times >= start) & (times < end))
                   for label, start, end in TIME_BANDS})
    for subset in ("nominal", "randomized"):
        domain = np.array([row["domain"] == subset for row in rows])
        groups[f"time/0-120/{subset}"] = np.flatnonzero(early & domain)
    groups["time/0-120"] = np.flatnonzero(early)
    groups["enemy/unobserved"] = np.flatnonzero([row["nearest_enemy_u"] is None for row in rows])
    for layer in ("walls", "player_wall"):
        groups[f"wall/{layer}_near"] = np.flatnonzero([row["min_free_u"][layer] <= .45 for row in rows])
    return {key: index for key, index in groups.items() if index.size}


def safety(outputs, rows, groups):
    labeled = [row for row in rows if "outcomes" in row]
    if len(labeled) != 512 or rows[:len(labeled)] != labeled:
        raise ValueError("Rótulos arquivados fora da ordem esperada")
    n = len(labeled)
    def field(key):
        return np.array([[action[key] for action in row["outcomes"]] for row in labeled])

    hp = field("hp_lost")
    safe = hp <= 1e-8
    blocked = field("full_wall_ticks") + field("partial_wall_ticks") > 0
    mixed = safe.any(axis=1) & ~safe.all(axis=1)
    xp, hits = field("xp_collected"), field("hits")
    result = {}
    for sample, output in outputs.items():
        p = output["probs"][:n]
        actions = p.argmax(axis=1)
        measurements = {
            "safe_mass": (p * safe).sum(axis=1), "safe_argmax": safe[np.arange(n), actions],
            "blocked_mass": (p * blocked).sum(axis=1), "blocked_argmax": blocked[np.arange(n), actions],
            "expected_hp_lost": (p * hp).sum(axis=1), "expected_xp": (p * xp).sum(axis=1),
            "expected_hits": (p * hits).sum(axis=1),
        }
        summary = result[sample] = {}
        for group, indices in groups.items():
            with_labels = indices[indices < n]
            for suffix, idx in (("/labeled", with_labels), ("/mixed_hp", with_labels[mixed[with_labels]])):
                summary[group + suffix] = {"n": len(idx), **{name: float(val[idx].mean()) if idx.size else None
                                                           for name, val in measurements.items()}}
    return result


def read_frozen_D(original, sources):
    archive = CURRICULUM_ANALYSIS / "policy-outputs.npz"
    record_hash(archive, sources, original["outputs_sha256"][archive.name])
    result = {}
    with np.load(archive, allow_pickle=False) as stored:
        for _, d, _ in PAIRS:
            for mark in (128, 256):
                sample = f"{d}-{mark}"
                result[sample] = {field: stored[f"{sample}/{field}"]
                                  for field in ("probs", "raw_logits", "logits", "value", "entropy")}
    return result


def infer_archived(results, thermal):
    sources = results["sources_sha256"]
    plan = read_hashed(RUNS["D"] / "plan.json", sources)
    original = read_json(CURRICULUM_ANALYSIS / "results.json")
    selected = results["checkpoints"]
    reference = read_checkpoint(Path(selected["D1-128"]))
    vectors, rows = read_panel(reference, plan, sources, thermal.poll)
    historic = original["retention"]
    shared_keys = tuple(historic["states_index"][0])
    if (list(vectors.shape) != historic["shape"] or len(rows) != 614
            or [{key: row.get(key) for key in shared_keys} for row in rows] != historic["states_index"]):
        raise ValueError("Composição ou ordem do painel de 614 estados diverge")
    for path in (PANEL / "panel.json", PANEL / "panel.npz"):
        record_hash(path, sources, original["sources_sha256"][path.as_posix()])
    outputs, weights = read_frozen_D(original, sources), {}
    with preserve_training_rng():
        for _, d, e in PAIRS:
            thermal.poll()
            cp = read_checkpoint(Path(selected[f"{e}-256"]))
            loaded = load_policy(cp.directory)
            before = model_state(loaded.model)
            policy = loaded.model.policy
            policy.set_training_mode(False)
            if training_state(loaded.model) != cp.manifest["training_progress"]["progressive"]["state"]:
                raise ValueError(f"Pesos ou Adam carregados divergem em {e}")
            outputs[f"{e}-256"], _ = inspect_policy(policy, vectors, cp.encoder, thermal.poll)
            parent = load_policy(Path(selected[f"{d}-128"])).model.policy
            control = load_policy(Path(selected[f"{d}-256"])).model.policy
            weights[e] = {"E128_to_E256": weight_drift(parent, policy), "D256_to_E256": weight_drift(control, policy),
                          "D128_to_D256": weight_drift(parent, control)}
            if before != model_state(loaded.model):
                raise ValueError(f"Estado do checkpoint {e} alterado em inferência")
    for output in outputs.values():
        if (not all(np.isfinite(val).all() and len(val) == len(rows) for val in output.values())
                or output["probs"].shape != (len(rows), len(Action))
                or not np.allclose(output["probs"].sum(axis=1), 1., atol=1e-6)):
            raise ValueError("Inferência com probabilidades inválidas")
    groups = state_groups(rows)
    comparisons = {}
    for _, d, e in PAIRS:
        initial, control, trial = (outputs[s] for s in (f"{d}-128", f"{d}-256", f"{e}-256"))
        comparisons[d] = {
            "D128_to_D256": compare_outputs(initial, control, groups),
            "D128_to_E256": compare_outputs(initial, trial, groups),
            "D256_to_E256": compare_outputs(control, trial, groups),
        }
        for sample, before, after in (("D128_to_D256", initial, control), ("D128_to_E256", initial, trial),
                                      ("D256_to_E256", control, trial)):
            for key, indices in groups.items():
                comparisons[d][sample]["by_stratum"][key]["mean_probability_delta_by_action"] = (
                    after["probs"][indices] - before["probs"][indices]).mean(0).tolist()
    ids = [row.get("id") if row["source"] == "curriculum_bank" else row["observation"] for row in rows]
    summary = {"status": "completed", "action_order": [action.name for action in Action], "panel_rows": [
        {**{key: row.get(key) for key in (*shared_keys, "decision", "observation", "split", "checkpoint")},
         "original_index": i, "archived_key": id_} for i, (row, id_) in enumerate(zip(rows, ids, strict=True))],
        "groups": {name: index.tolist() for name, index in groups.items()}, "comparisons": comparisons,
        "weights": weights, "safety": safety(outputs, rows, groups),
        "reused_D_inference": True, "weights_adam_unchanged": True}
    return summary, {f"{sample}/{key}": val for sample, output in outputs.items() for key, val in output.items()}


def panel_markdown(result):
    lines = [
        "# Distância e segurança no painel comum",
        "",
        "As referências e continuações receberam a mesma sequência de 614 observações. Os valores abaixo são"
        " descritivos do painel. Cada célula D / E usa o D-128 do seu stream como referência.",
        "",
        "| Stream | Tempo, s | Estados | KL ref→atual, nats | JS, nats | TV | Troca de argmax | Entropia final | Margem final |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for control, values in result["comparisons"].items():
        left = values["D128_to_D256"]["by_stratum"]
        right = values["D128_to_E256"]["by_stratum"]
        for band in ("0-60", "60-120", "0-120", "120-300", "300+"):
            d, e = (entry[f"time/{band}"] for entry in (left, right))
            cells = [f"{d[key]['mean']:.4f} / {e[key]['mean']:.4f}"
                     for key in ("kl_before_after", "js", "tv")]
            cells.append(f"{1 - d['argmax_agreement']:.1%} / {1 - e['argmax_agreement']:.1%}")
            cells.extend(f"{d[key]['mean']:.4f} / {e[key]['mean']:.4f}"
                         for key in ("entropy_after", "margin_after"))
            lines.append(f"| {control[-1]} | {band} | {d['states']} | {' | '.join(cells)} |")
    early_deltas = [data["D128_to_E256"]["by_stratum"]["time/0-120"]["kl_before_after"]["mean"]
                    - data["D128_to_D256"]["by_stratum"]["time/0-120"]["kl_before_after"]["mean"]
                    for data in result["comparisons"].values()]
    lines += ["", f"No recorte nominal inicial, ΔKL média (E − D) foi {early_deltas[0]:+.5f} no primeiro "
                  f"stream e {early_deltas[1]:+.5f} no segundo.",
              "", "| Política | Mistos <120 s | Massa segura | Argmax seguro | HP perdido esperado |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for sample, row in result["safety"].items():
        r = row["time/0-120/mixed_hp"]
        lines.append(f"| {sample} | {r['n']} | {r['safe_mass']:.2%} | {r['safe_argmax']:.2%} | "
                     f"{r['expected_hp_lost']:.4f} |")
    lines += ["", "As nove probabilidades por estado e seus identificadores estão nos artefatos. A amostra foi"
               " enriquecida por risco. Os rótulos se referem à próxima decisão, com até quatro ticks.",
              "", "[Resultados por estrato](results.json) · [Saídas por estado e ação](policy-outputs.npz)"]
    return "\n".join(lines) + "\n"


def plot_curves(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip("ABCDE", ("#596275", "#9b5818", "#437b47", "#166577", "#8f456a"), strict=True))
    for metric, file, label in (("return", "refinamento-retorno.png", "Retorno médio"),
                                ("time_s", "refinamento-p10.png", "P10 de sobrevivência (s)")):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, layout="constrained")
        for ax, (name, cell) in zip(axes.flat, results["panels"].items(), strict=True):
            data = cell["metrics"]
            for arm in (f"{letter}{i}" for letter in "ABCDE" for i in (1, 2)):
                if arm.startswith("E"):
                    labels = [(128, "D" + arm[1] + "-128"), (256, arm + "-256")]
                else:
                    labels = [(0, "origin"), *((mark, f"{arm}-{mark:03d}") for mark in (41, 128, 256))]
                points = [(mark, data[name][metric]["mean" if metric == "return" else "percentiles"])
                          for mark, name in labels if name in data]
                ax.plot([mark for mark, _ in points],
                        [value if metric == "return" else value["p10"] for _, value in points],
                        marker="o", linewidth=1.35, markersize=3.5, label=arm, color=colors[arm[0]],
                        linestyle="-" if arm.endswith("1") else "--")
            ax.set_title(name.replace("main", "Principal").replace("complementary", "Complementar")
                         .replace("deterministic", "determinístico").replace("stochastic", "estocástico"))
            ax.set(xticks=[0, 41, 128, 256], xlabel="Rollout desde a origem", ylabel=label)
            ax.grid(alpha=.24)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncol=10, frameon=False)
        fig.savefig(output / file, dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("archives", "panel"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../../reports/rl-parallel/thermal-training.csv"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "results.json"
    if args.stage == "archives":
        started = perf_counter()
        if path.exists() and read_json(path)["inference"]["status"] == "completed":
            raise ValueError("Use um novo destino para reconstruir uma análise concluída")
        result = archive_analysis()
        plot_curves(result, args.output)
        result["seconds"]["archives_and_figures"] = perf_counter() - started
        atomic_json(path, result)
        return
    if not path.exists():
        parser.error("execute archives primeiro")
    result = read_json(path)
    if result["inference"]["status"] == "completed":
        raise ValueError("A inferência já está publicada")
    thermal = strict_thermal(args.hwinfo_csv)
    try:
        with ExitStack() as locks:
            for run in (Path("../../../runs/rl-fresh-training"), RUN, *RUNS.values(), args.output):
                locks.enter_context(writer_lock(run))
            require_live_csv(thermal)
            set_torch_runtime()
            verify_sources(result["sources_sha256"], thermal.poll)
            started = perf_counter()
            result["inference"], arrays = infer_archived(result, thermal)
            verify_sources(result["sources_sha256"], thermal.poll)
            result["seconds"]["panel_including_integrity_checks"] = perf_counter() - started
            result["thermal"] = thermal.summary()
            policy_file = args.output / "policy-outputs.npz"
            np.savez_compressed(policy_file, **arrays)
            result["inference"]["outputs_sha256"] = _file_digest(policy_file)
            report = args.output / "painel-comum.md"
            report.write_text(panel_markdown(result["inference"]), encoding="utf-8")
            atomic_json(path, result)
    except ThermalStop as stop:
        message = str(stop)
        result["inference"] = {"status": "blocked_by_thermal", "reason": message}
        atomic_json(path, result)
        sys.exit(f"Inferência interrompida pela proteção térmica: {message}")


if __name__ == "__main__":
    main()
