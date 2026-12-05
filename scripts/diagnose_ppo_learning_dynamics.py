"""Consolida exclusivamente os arquivos publicados da Parte 3 do PPO V4."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, pairwise
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from vs_sim.research.checkpoint import _file_digest, read_checkpoint
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, HWiNFOLog, ThermalMonitor

from .confirm_ppo_hybrids import paired_summary
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from .ppo_learning_experience import correlation, experience, per_minute, rollout_dynamics, stats, temporal_scales
from .ppo_progressive_evaluation import PANELS, archived_rows, episode_digest, existing_episodes, scalars
from .ppo_progressive_training import read_update_prefix


RUN = Path("runs/ppo-experiments/v4-progressive-clipping-256")
HISTORY = RUN.with_name("g5-obstacles-v4-7m")
REPORTS = Path("reports/ppo-policy-diagnostics")
INDEPENDENT = Path("reports/independent-obstacles-v4-7m")
PREFIX = 41
MARKS = (0, PREFIX, 128, 256)
COMPONENTS = ("survival", "xp", "death", "hp_potential")


def reward_pair(row, source, destination):
    """Repondera o episódio observado e preserva a soma arquivada do potencial."""
    terms = row["reward_components"]
    if (set(terms) != set(COMPONENTS) or source["xp_by_level"] or destination["xp_by_level"]
            or source["hp_potential_v1_gamma"] != destination["hp_potential_v1_gamma"]
            or row["termination"] not in ("death", "horizon", "scenario_end")):
        raise ValueError("Componentes insuficientes para reponderação destes episódios")
    linked = {"survival": row["time_s"] * source["survival_per_second"],
              "xp": row["xp_collected"] * source["raw_xp"],
              "death": -source["death_penalty"] if row["termination"] == "death" else 0.0}
    if (not np.isclose(sum(terms.values()), row["return"], rtol=0, atol=1e-8)
            or any(not np.isclose(terms[k], v, rtol=0, atol=1e-8) for k, v in linked.items())):
        raise ValueError("Retorno ou componentes incompatíveis com o protocolo registrado")
    rescaled = {"survival": row["time_s"] * destination["survival_per_second"],
                "xp": row["xp_collected"] * destination["raw_xp"],
                "death": -destination["death_penalty"] if row["termination"] == "death" else 0.0,
                "hp_potential": terms["hp_potential"]}
    return rescaled


def panel_metrics(row, evaluation, training):
    recalculated = reward_pair(row, evaluation, training)
    values = scalars(row)
    values["return_train_score"] = sum(recalculated.values())
    values["kills_per_minute"] = per_minute(row["kills"], row["time_s"])
    values["damage_per_minute"] = per_minute(row["hp_lost"], row["time_s"])
    for key in COMPONENTS:
        values[f"eval_{key}"] = row["reward_components"][key]
        values[f"train_{key}"] = recalculated[key]
    for wave in row["waves"]:
        w = wave["wave"]
        values[f"wave_{w}_entered"] = wave["reached"]
        values[f"wave_{w}_finished"] = wave["survived"]
        values[f"wave_{w}_died"] = (wave["reached"] and row["time_s"] <= wave["end_s"] + 1e-8
                                    and row["termination"] == "death")
    return values


def wave_metrics(fields, waves):
    result = []
    for i in range(1, waves + 1):
        col = f"wave_{i}_"
        reached = fields[col + "entered"]
        damage = fields[col + "damage"]
        exposure = fields[col + "exposure_s"]
        mask = np.isfinite(damage)
        result.append({
            "wave": i, "entered": int(reached.sum()), "finished": int(fields[col + "finished"].sum()),
            "death_fraction_given_entered": float(fields[col + "died"].sum() / reached.sum()) if reached.any() else None,
            "exposure_s": float(exposure.sum()), "damage_observed_n": int(mask.sum()),
            "damage_per_exposed_minute": per_minute(float(damage[mask].sum()), float(exposure[mask].sum())),
            "hp_unconditional": stats(fields[col + "hp_unconditional"]),
            "hp_survivors": stats(fields[col + "hp_survivors"]),
        })
    return result


def tradeoffs(left, right, seeds):
    dt = right["time_s"] - left["time_s"]
    dx = right["xp_collected"] - left["xp_collected"]
    dx_min = right["xp_per_minute"] - left["xp_per_minute"]
    dk_min = right["kills_per_minute"] - left["kills_per_minute"]
    de = right["return"] - left["return"]
    dr = right["return_train_score"] - left["return_train_score"]
    groups = {
        "less_time_more_xp_gains_eval_return": (dt < -1e-8) & (dx > 0) & (de > 1e-8),
        "less_time_more_xp_gains_train_return": (dt < -1e-8) & (dx > 0) & (dr > 1e-8),
        "more_time_less_total_xp": (dt > 1e-8) & (dx < 0),
        "more_time_lower_xp_and_kills_per_minute": (dt > 1e-8) & (dx_min < 0) & (dk_min < 0),
        "opposite_return_directions": (de * dr < -1e-8),
    }
    return {
        name: {"n": int(mask.sum()), "examples": [
            {"seed": seeds[i], "seconds": float(dt[i]), "xp": float(dx[i]), "xp_per_minute": float(dx_min[i]),
             "kills_per_minute": float(dk_min[i]), "return_eval": float(de[i]), "return_train": float(dr[i])}
            for i in sorted(np.flatnonzero(mask), key=lambda idx: -abs(de[idx] - dr[idx]))[:3]
        ]}
        for name, mask in groups.items()
    }


def mean_rank(metrics):
    score = {name: (row["return"]["mean"], row["return_train_score"]["mean"]) for name, row in metrics.items()}
    orders = {key: sorted(score, key=lambda name: (-score[name][i], name)) for i, key in enumerate(("eval", "train"))}
    reversals = [[a, b] for a, b in combinations(score, 2)
                 if (score[a][0] - score[b][0]) * (score[a][1] - score[b][1]) < -1e-8]
    return {"orders": orders, "reversed_pairs": reversals, "compared_pairs": len(score) * (len(score) - 1) // 2,
            "correlation_checkpoint_means": correlation(*zip(*score.values(), strict=True))}


def paired_stats(difference, draws):
    result = paired_summary(difference, draws)
    if result["n"] < 2:
        result["mean_ci95"] = None
    return result


def summarize_panel(rows, seeds, evaluation, training, waves, arms):
    samples = defaultdict(dict)
    for row in rows:
        if row["seed"] in samples[row["sample"]]:
            raise ValueError("A mesma seed apareceu duas vezes no checkpoint e modo")
        samples[row["sample"]][row["seed"]] = panel_metrics(row, evaluation, training)
    fields = {}
    for mark, episodes in sorted(samples.items()):
        if set(episodes) != set(seeds):
            raise ValueError("O painel não contém um episódio de cada seed em todos os checkpoints")
        fields[mark] = {key: np.asarray([episodes[seed][key] for seed in seeds], dtype=float) for key in episodes[seeds[0]]}
    scalar_keys = [key for key in fields["origin"] if not key.startswith("wave_")]
    metrics = {mark: {**{key: stats(series[key]) for key in scalar_keys}, "waves": wave_metrics(series, waves)}
               for mark, series in fields.items()}
    pairs = (("return", "return_train_score"), ("xp_collected", "time_s"), ("xp_collected", "xp_per_minute"),
             ("xp_collected", "hp_lost"), ("xp_collected", "kills"), ("xp_per_minute", "damage_per_minute"),
             ("xp_per_minute", "kills_per_minute"))
    correlations = {f"{a}_vs_{b}": correlation(np.concatenate([s[a] for s in fields.values()]),
                                               np.concatenate([s[b] for s in fields.values()])) for a, b in pairs}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), (BOOTSTRAP_DRAWS, len(seeds)))

    def differences(a, b):
        x, y = fields[a], fields[b]
        paired = {key: paired_stats(y[key] - x[key], draws) for key in scalar_keys}
        q = np.quantile(y["time_s"][draws], .1, axis=1) - np.quantile(x["time_s"][draws], .1, axis=1)
        paired["survival_p10"] = {"delta_mean": float(np.quantile(y["time_s"], .1) - np.quantile(x["time_s"], .1)),
                                  "ci95": np.quantile(q, [.025, .975]).tolist(), "n": len(seeds)}
        per_wave = [{k: paired_stats(y[f"wave_{i}_{k}"] - x[f"wave_{i}_{k}"], draws)
                     for k in ("entered", "finished", "hp_unconditional", "hp_survivors", "damage_per_minute")}
                    for i in range(1, waves + 1)]
        return {"paired": paired, "waves": per_wave, "tradeoffs": tradeoffs(x, y, seeds)}

    adjacent = {}
    for arm in arms:
        order = ["origin", *sorted(name for name in fields if name.startswith(f"{arm}-"))]
        comparisons = dict.fromkeys([*pairwise(order), *(("origin", sample) for sample in order[1:])])
        adjacent[arm] = {f"{b}_minus_{a}": differences(a, b) for a, b in comparisons}
    return {"metrics": metrics, "ranking": mean_rank(metrics), "correlations": correlations, "contrasts": adjacent}


def refinement_train_score(main, arms):
    result = {}
    for arm in arms:
        by_mode = {}
        for mode, panel in main.items():
            rows = [panel["metrics"][mark] for mark in ("origin", f"{arm}-128", f"{arm}-256")]
            scores = [row["return_train_score"]["mean"] for row in rows]
            requirements = {
                "return_train_nondecreasing": all(a <= b for a, b in pairwise(scores)),
                "survival_nondecreasing": all(a["time_s"]["mean"] <= b["time_s"]["mean"] for a, b in pairwise(rows)),
                "survival_p10_nondecreasing": all(a["time_s"]["percentiles"]["p10"] <= b["time_s"]["percentiles"]["p10"]
                                                   for a, b in pairwise(rows)),
                "early_deaths_nonincreasing": all(a["death_before_120_s"]["mean"] >= b["death_before_120_s"]["mean"]
                                                  for a, b in pairwise(rows)),
                "positive_final_return_gain": scores[-1] > scores[0],
            }
            by_mode[mode] = requirements
        result[arm] = {"by_mode": by_mode, "consistent": all(all(r.values()) for r in by_mode.values())}
    return result


def historical(load, origin, training, evaluation, poll):
    g5 = load(HISTORY / "training.json")
    manifests = origin.manifest
    if g5["experiment"]["environment"]["reward"] != training:
        raise ValueError("A run histórica usa outro objetivo de treino")
    domain_rows = {name: [r for r in g5["episodes"] if r["domain_episode"]["original"] == nominal]
                   for name, nominal in (("nominal", True), ("randomized", False))}
    domains = {}
    for key, rows in domain_rows.items():
        domains[key] = {
            "finished_episodes": len(rows), "endings": dict(Counter(r["termination"] for r in rows)),
            "survival": stats([r["time_s"] for r in rows]), "xp": stats([r["xp_collected"] for r in rows]),
            "xp_per_minute": stats([per_minute(r["xp_collected"], r["time_s"]) for r in rows]),
            "damage_per_minute": stats([per_minute(r["hp_lost"], r["time_s"]) for r in rows]),
            "whip_improvements": stats([sum(u["equipment_id"] == "HorizontalSlash" and not u["acquire"]
                                            for u in r["upgrades"]) for r in rows]),
            "level_at_completion": stats([r["level"] for r in rows]),
            "reaches_315": sum(r["time_s"] > 315.0 for r in rows),
            "training_execution": g5["training_execution"]["domain_randomization"]["counts"][
                "original" if key == "nominal" else "varied"],
        }
    stability = load(HISTORY / "ppo-stability.jsonl", lines=True)
    optimization = {
        name: {
            "rollouts_sampled": len(rows),
            "explained_variance": stats([r["sb3"]["train/explained_variance"] for r in rows]),
            "value_loss": stats([r["sb3"]["train/value_loss"] for r in rows]),
            "raw_advantage_std_per_rollout": stats([r["advantages"]["std"] for r in rows]),
            "raw_advantage_magnitude_mean_per_rollout": stats([abs(r["advantages"]["mean"]) for r in rows]),
        }
        for name, rows in (
            ("all", stability),
            ("15368704_to_15452672", [r for r in stability if 15368704 < r["timesteps"] <= 15452672]),
        )
    }
    dev = load(HISTORY / "development.jsonl", lines=True)
    independent = {key: {} for key in INFERENCE_KEYS}
    for path in sorted(INDEPENDENT.glob("step-*.json")):
        poll()
        record = load(path)
        if (record["scenario_sha256"] != manifests["scenario_sha256"] or record["settings"]["reward"] != evaluation
                or record["seeds"] != list(PANELS["main"]) or record["stochastic_seed_source"] != "episode_seed"
                or record["inference"] != "both"):
            raise ValueError(f"Protocolo incompatível no painel histórico {path}")
        for mode, key in INFERENCE_KEYS.items():
            rows = record["policies"][key]["episodes"]
            if sorted(r["seed"] for r in rows) != list(PANELS["main"]):
                raise ValueError(f"Seeds históricas inconsistentes em {path}")
            independent[mode][path.stem[5:]] = {
                "return": stats([r["return"] for r in rows]),
                "return_train_score": stats([sum(reward_pair(r, evaluation, training).values()) for r in rows]),
                "time_s": stats([r["time_s"] for r in rows]),
            }
    if any(row["settings"]["reward"] != training for row in dev):
        raise ValueError("Recompensa histórica de desenvolvimento inconsistente")
    dev_scores = {f"{r['timesteps']:08d}": r["summary"]["return"]["mean"] for r in dev}
    return {"completed_training_episodes_by_domain": domains, "stability": optimization,
            "development_vs_independent_eval": {
                mode: correlation([dev_scores[k] for k in dev_scores if k in panels],
                                  [panels[k]["return"]["mean"] for k in dev_scores if k in panels])
                for mode, panels in independent.items()
            },
            "rankings": {mode: mean_rank(metrics) for mode, metrics in independent.items()},
            "metrics": independent}


def analyze(thermal):
    hashes = {}
    def load(path, lines=False):
        content = path.read_bytes()
        digest = sha256(content).hexdigest()
        if hashes.setdefault(path, digest) != digest:
            raise ValueError(f"A fonte foi alterada durante a leitura: {path}")
        if lines:
            return [json.loads(line) for line in content.splitlines()]
        return json.loads(content)

    plan = load(RUN / "plan.json")
    plan_hash = hashes[RUN / "plan.json"]
    origin = read_checkpoint(Path(plan["origin"]))
    status = load(RUN / "training-status.json")
    ev_plan = load(RUN / "evaluation/plan.json")
    ev_hash = hashes[RUN / "evaluation/plan.json"]
    ev_summary = load(RUN / "evaluation/summary.json")
    ev_status = load(RUN / "evaluation/status.json")
    report_path = RUN / "evaluation/REPORT.md"
    hashes[report_path] = _file_digest(report_path)
    if (status["status"] != "completed" or ev_status["status"] != "completed"
            or ev_status["plan_sha256"] != ev_hash or ev_summary["evaluation_plan_sha256"] != ev_hash
            or ev_plan["training_plan_sha256"] != plan_hash or ev_summary["training_plan_sha256"] != plan_hash):
        raise ValueError("Planos e status da bateria não correspondem")
    for path, wanted in plan["sources_sha256"].items():
        p = Path(path)
        hashes[p] = _file_digest(p)
        if hashes[p] != wanted:
            raise ValueError(f"Fonte de checkpoint ou avaliação alterada: {p}")
    training = plan["experiment"]["environment"]["reward"]
    evaluation = ev_plan["settings"]["reward"]
    if (origin.experiment.encoder_version != 4 or origin.manifest["experiment"]["environment"]["reward"] != training
            or ev_plan["settings"] != plan["evaluation"]["settings"]):
        raise ValueError("Encoder ou recompensas divergem da referência")
    archives, archive_sources = archived_rows(origin, INDEPENDENT / f"step-{plan['parent_timesteps']:08d}.json",
                                              plan["pilots"], EpisodeSettings.from_dict(plan["evaluation"]["archived_settings"]))
    hashes.update({Path(path): digest for path, digest in archive_sources.items()})
    reused = [*archives["origin"], *(row for arm, proof in ev_plan["prefix_equivalence"].items()
                                     if proof["equivalent"] for row in archives[f"{arm}-{PREFIX:03d}"])]
    if {row["id"]: episode_digest(row) for row in reused} != ev_plan["reused_sha256"]:
        raise ValueError("O hash do conjunto de episódios reaproveitados não confere")
    executed = existing_episodes(RUN / "evaluation", ev_plan, ev_hash)
    if executed.keys() != ev_plan["tasks"].keys() or (len(executed), len(reused)) != (480, 400):
        raise ValueError("Cobertura das partidas diferente do experimento concluído")
    hashes.update({p: _file_digest(p) for p in (RUN / "evaluation/episodes").glob("*.json")})
    rows = [*executed.values(), *reused]
    if any(row["seed"] not in PANELS[row["panel"]] for row in rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Partição de seeds ou identidade de episódio inválida")
    eval_results = {}
    for panel, seeds in PANELS.items():
        eval_results[panel] = {mode: summarize_panel([r for r in rows if r["panel"] == panel and r["mode"] == mode],
                                                     list(seeds), evaluation, training, len(origin.config.waves), plan["arms"])
                               for mode in INFERENCE_KEYS}
        thermal.poll()

    collection, rollouts, first, manifests_by_arm = {}, {}, {}, {}
    for arm in plan["arms"]:
        run = RUN / arm
        manifests = {}
        for i in MARKS:
            cp = run / "checkpoints" / f"step-{plan['parent_timesteps'] + i * plan['rollout_transitions']:08d}"
            manifests[i] = load(cp / "manifest.json")
            if (manifests[i]["experiment"]["environment"]["reward"] != training
                    or manifests[i]["training_execution"]["effective_ppo"]["gamma"] != plan["effective_ppo"]["gamma"]
                    or manifests[i]["training_execution"]["effective_ppo"]["buffer_gamma"] != plan["effective_ppo"]["gamma"]
                    or manifests[i]["scenario_sha256"] != plan["scenario_sha256"]):
                raise ValueError("Publicação divergente da configuração efetiva")
        manifests_by_arm[arm] = manifests
        progress = manifests[256]["training_progress"]["progressive"]
        data = read_update_prefix(run / "updates.jsonl", progress, plan)
        hashes[run / "updates.jsonl"] = sha256(data).hexdigest()
        collection[arm], rollouts[arm] = experience([json.loads(line) for line in data.splitlines()], manifests, plan)
        first[arm] = load(run / "first-rollout.json")
        thermal.poll()

    ppo = plan["effective_ppo"]
    dt = plan["experiment"]["environment"]["action_ticks"] / 60
    temporal = temporal_scales(ppo["gamma"], ppo["gae_lambda"], ppo["n_steps"], dt)
    traces = {}
    for archive in (REPORTS / "update-equivalence-9e92f172/step-08464896",
                    REPORTS / "update-equivalence-validated-20261203/step-15368704"):
        proof = load(archive / "collection.json")
        tape = archive / Path(proof["raw_file"]["path"]).name
        hashes[tape] = _file_digest(tape)
        if hashes[tape] != proof["raw_file"]["sha256"]:
            raise ValueError(f"Arquivo de decisões alterado: {tape}")
        trace = load(archive / "updates.json")
        traces[archive.name] = rollout_dynamics(tape, proof, trace, origin.manifest["encoder"], ppo["gamma"],
                                                ppo["gae_lambda"], evaluation["raw_xp"] - training["raw_xp"])
        traces[archive.name]["matches_actual_first_rollout"] = [
            arm for arm, fp in first.items() if all(proof["fingerprints"][k] == v for k, v in fp.items())
        ]
        thermal.poll()
    history = historical(load, origin, training, evaluation, thermal.poll)
    paired_training = {}
    for mode in INFERENCE_KEYS:
        x, eval_y, train_y = [], [], []
        for arm, intervals in collection.items():
            for stage, section in zip(MARKS[1:], intervals.values(), strict=True):
                domains = section["domains"].values()
                n = sum(r["episodes_completed"] for r in domains)
                x.append(sum(r["return_sum"] for r in domains) / n)
                group = eval_results["main"][mode]["metrics"][f"{arm}-{stage:03d}"]
                eval_y.append(group["return"]["mean"])
                train_y.append(group["return_train_score"]["mean"])
        paired_training[mode] = {"recorded_training_completions_vs_eval": correlation(x, eval_y),
                                 "recorded_training_completions_vs_train_rescore": correlation(x, train_y)}

    # As oito seleções novas vinculam a avaliação aos checkpoints e hashes originais.
    for sample, selection in ev_plan["selection"].items():
        arm, mark = sample.split("-")
        if manifests_by_arm[arm][int(mark)]["timesteps"] != plan["parent_timesteps"] + int(mark) * plan["rollout_transitions"]:
            raise ValueError("Checkpoint avaliado com passo incompatível")
        for path, wanted in selection["source_sha256"].items():
            p = Path(path)
            hashes[p] = _file_digest(p)
            if hashes[p] != wanted:
                raise ValueError(f"Hash alterado na seleção de avaliação: {path}")
    for path, digest in hashes.items():
        thermal.poll()
        if _file_digest(path) != digest:
            raise ValueError(f"Fonte alterada durante a análise: {path}")
    result = {
        "format_version": 1, "source_sha256": {p.as_posix(): d for p, d in sorted(hashes.items())},
        "source_unchanged": True, "executed_episodes": len(executed), "reused_episodes": len(reused),
        "training_rollouts": status["overall_rollout"], "training_transitions": status["overall_transitions"],
        "reserved_evaluation_seeds": plan["evaluation"]["reserved_unused"],
        "refinement_original_criteria": ev_summary["consistency"],
        "refinement_using_training_reward": refinement_train_score(eval_results["main"], plan["arms"]),
        "scenario_sha256": plan["scenario_sha256"], "evaluation_settings": ev_plan["settings"],
        "domain_randomization": plan["experiment"]["domain_randomization"], "effective_ppo": ppo,
        "rewards": {"training": training, "evaluation": evaluation}, "gamma_and_gae": temporal,
        "evaluations": eval_results, "experience": collection, "per_rollout": rollouts, "rollout_traces": traces,
        "historical": history, "training_completions_vs_independent": paired_training,
        "coverage": {"discounted_independent_episode_returns": 0,
                     "part3_raw_rollouts": 1, "part3_raw_rollout_updates": ["A1-001", "B1-001"],
                     "training_windows_episode_metrics": "episódios classificados pelo momento da conclusão",
                     "part3_temporal_arrays_absent": ["demais vantagens", "resíduos TD", "ordem das ações",
                                                     "densidade", "eventos de obstáculo"],
                     "part3_join_absent": ["dano por transição e domínio", "vantagem por onda tardia",
                                          "XP por onda", "gradiente separado por domínio", "progressão do Whip"]},
    }
    episode_scores = [
        {key: row[key] for key in ("id", "panel", "mode", "sample", "seed", "time_s", "xp_collected", "termination")}
        | {"return_eval": row["return"], "terms_eval": row["reward_components"],
           "return_train": sum(terms.values()), "terms_train": terms}
        for row in sorted(rows, key=lambda r: r["id"])
        for terms in (reward_pair(row, evaluation, training),)
    ]
    return result, episode_scores


def plot(result, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 6.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    palette = dict(A1="#23539c", A2="#6a77bd", B1="#19826d", B2="#b26317")
    for col, panel in enumerate(PANELS):
        for row, mode in enumerate(INFERENCE_KEYS):
            ax = axes[row, col]
            metrics = result["evaluations"][panel][mode]["metrics"]
            for arm, color in palette.items():
                steps = [i for i in MARKS[1:] if f"{arm}-{i:03d}" in metrics]
                samples = ["origin", *(f"{arm}-{i:03d}" for i in steps)]
                for key, ls in (("return", "-"), ("return_train_score", "--")):
                    base = metrics["origin"][key]["mean"]
                    ax.plot([0, *steps], [metrics[s][key]["mean"] - base for s in samples], ls,
                            color=color, marker="o", ms=3, label=arm if key == "return" else None)
            ax.set_title(f"{'Principal' if panel == 'main' else 'Complementar'} · "
                         f"{'determinístico' if row == 0 else 'estocástico'}")
            ax.axhline(0, color="0.6", lw=.8)
            ax.set_xticks(MARKS)
    axes[0, 0].legend(ncols=2, loc="lower left", fontsize=8)
    fig.supxlabel("Rollout")
    fig.supylabel("Variação média frente à origem")
    fig.suptitle("Retorno de avaliação (sólido) e de treino (tracejado) nas mesmas partidas")
    fig.savefig(output / "reward-alignment.png", dpi=150)

    fig = Figure(figsize=(9.4, 5.9), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    labels, matrix = [], []
    for arm, chunks in result["experience"].items():
        for span, section in chunks.items():
            labels.append(f"{arm} · {span}")
            matrix.append([w["fraction"] * 100 for w in section["waves"]])
    image = ax.imshow(matrix, vmin=0, cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax, label="% das decisões do intervalo")
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            ax.text(j, i, f"{n:.1f}", ha="center", va="center", fontsize=8, color="white" if n >= 17 else "black")
    waves = next(iter(next(iter(result["experience"].values())).values()))["waves"]
    ax.set_xticks(range(len(waves)), [f"{w['start_s']}–{w['end_s']}" for w in waves], rotation=27)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Tempo da onda em segundos")
    ax.set_title("Onde ocorreram as 2.097.152 decisões de treino")
    fig.savefig(output / "training-exposure.png", dpi=150)

    fig = Figure(figsize=(8.1, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    times = np.linspace(0, 20, 301)
    scale = result["gamma_and_gae"]
    for name, label in (("gamma", "Desconto do retorno · γ"), ("gamma_lambda", "Peso explícito de resíduos TD · γλ")):
        ax.semilogy(times, scale[name]["factor"] ** (times / scale["decision_s_at_full_ticks"]), label=label)
    ax.axvline(scale["nominal_rollout_s"], color=".4", linestyle=":", label="Limite nominal do rollout")
    ax.set_xlabel("Atraso em segundos simulados")
    ax.set_ylabel("Peso relativo")
    ax.legend()
    ax.set_title("Pesos teóricos por atraso com decisões completas de quatro ticks")
    fig.savefig(output / "temporal-credit.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORTS / "learning-dynamics-v4")
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    args = parser.parse_args()
    output = args.output.resolve()
    if any(output.is_relative_to(p.resolve()) for p in (RUN.parent, INDEPENDENT)):
        parser.error("Escolha um destino separado das fontes")
    if output.exists():
        parser.error("Escolha um novo destino para preservar os resultados anteriores")
    torch.set_num_threads(1)
    thermal = ThermalMonitor(None, HWiNFOLog(args.hwinfo_csv, ",", "CPU (Tctl/Tdie) [°C]", "%d.%m.%Y %H:%M:%S.%f"))
    start = perf_counter()
    thermal.poll()
    result, scores = analyze(thermal)
    output.mkdir(parents=True, exist_ok=False)
    plot(result, output)
    thermal.poll()
    result["offline_wall_seconds"] = perf_counter() - start
    result["thermal"] = thermal.summary()
    atomic_json(output / "episode-returns.json", {"episodes": scores})
    atomic_json(output / "results.json", result)
    print(f"{len(scores)} episódios, {result['training_rollouts']} rollouts e duas fitas históricas conferidos em "
          f"{result['offline_wall_seconds']:.1f} s. Resultados em {output}")


if __name__ == "__main__":
    main()
