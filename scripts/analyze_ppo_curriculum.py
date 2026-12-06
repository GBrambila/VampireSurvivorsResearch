"""Fecha a Parte 3.4 em dados arquivados, com inferência congelada e sem partidas."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from vs_sim.research.checkpoint import CONTINUATION_FILE, _file_digest, load_policy, runtime_versions
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop
from vs_sim.rl import Action

from . import ppo_progressive_evaluation as evaluation
from .diagnose_ppo_behavior import set_torch_runtime
from .diagnose_ppo_late_analysis import read_hashed
from .diagnose_ppo_policy_comparison import activation_drift, compare_outputs, inspect_policy, weight_drift
from .diagnose_ppo_update_equivalence import model_state
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from .ppo_curriculum_analysis_data import SAMPLES, consolidate_panels, curriculum_training, standalone_episodes, validate_return
from .ppo_curriculum_bank import INVENTORY, INVENTORY_SHA256, load_episode, observation_sha256
from .ppo_curriculum_protocol import CONTROL_RUN, LATE_RUN, OUTPUT, controls_and_evaluations, historical_plan, training_chain
from .ppo_observation_panel import state_context
from .ppo_progressive_training import read_update_prefix
from .ppo_selective_updates import training_state
from .ppo_update_trace import fingerprint
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import DIAGNOSTICS, RUN, require_live_csv


REPORT = DIAGNOSTICS / "curriculum-analysis-v4"
PANEL = DIAGNOSTICS / "decoding-v4-20261204-panel"
ARMS = ("D1", "D2")
FINAL_SEEDS = tuple(range(3001, 3011))


def record_hash(path, sources, expected=None):
    file = Path(path)
    digest = _file_digest(file)
    if digest != sources.setdefault(file.as_posix(), digest) or (expected is not None and digest != expected):
        raise ValueError(f"Fonte alterada ou incompatível em {file}")
    return digest


def read_evaluations(plan, digest, checkpoints, reused, sources, poll):
    folder = OUTPUT / "evaluation"
    published = read_hashed(folder / "plan.json", sources)
    archived_sha = sources[(folder / "plan.json").as_posix()]
    status = read_hashed(folder / "status.json", sources)
    expected_tasks = {key: task for panel, marks in evaluation.ANCHORS.items() for arm in ARMS for mark in marks
                      for key, task in evaluation.tasks_for(panel, f"{arm}-{mark}").items()}
    if (published["training_plan_sha256"] != digest or published["settings"] != plan["evaluation"]["settings"]
            or published["reset"] != "natural" or published["runtime"] != plan["runtime"]
            or status["status"] != "completed" or status["plan_sha256"] != archived_sha
            or status["completed_new"] != len(expected_tasks) or published["tasks"] != expected_tasks
            or published["selection"].keys() != checkpoints.keys()
            or published["reused_sha256"] != {row["id"]: evaluation.episode_digest(row) for row in reused}):
        raise ValueError("Avaliação experimental incompatível com as publicações concluídas")
    for sample, row in published["selection"].items():
        if (Path(row["checkpoint"]).resolve() != checkpoints[sample].directory.resolve()
                or {Path(file).name for file in row["source_sha256"]} != {"model.zip", "manifest.json"}):
            raise ValueError(f"Checkpoint de avaliação incorreto em {sample}")
        for file, checksum in row["source_sha256"].items():
            if Path(file).parent.resolve() != checkpoints[sample].directory.resolve():
                raise ValueError("Hash de avaliação associado a outro diretório")
            record_hash(file, sources, checksum)
    original = evaluation.existing_episodes(folder, published, archived_sha)
    if original.keys() != expected_tasks.keys():
        raise ValueError("A avaliação experimental está incompleta")
    for key in original:
        poll()
        record_hash(folder / "episodes" / f"{key}.json", sources)
    rows = [row for row in reused if row["sample"] == "origin"] + list(original.values())
    extra = {}
    for arm in ARMS:
        poll()
        sample = f"{arm}-128"
        path = OUTPUT / "evaluation-complementary-128" / f"{arm}.json"
        raw = read_hashed(path, sources)
        for field in ("profile", "evaluation_experiment"):
            record_hash(raw[field], sources)
        addition, facts = standalone_episodes(raw, sample, checkpoints[sample], published["selection"][sample],
                                               published["settings"])
        extra[sample] = {**facts, "file": path.as_posix(), "sha256": sources[path.as_posix()],
                         "checkpoint": raw["checkpoint"], "model_sha256": raw["checkpoint_model_sha256"],
                         "manifest_sha256": raw["checkpoint_manifest_sha256"]}
        rows.extend(addition)
    for row in rows:
        validate_return(row, published["settings"]["reward"])
    if len(rows) != 400 or any(row["seed"] in FINAL_SEEDS for row in rows):
        raise ValueError("Partições ou total de partidas incompatíveis")
    return rows, {"experimental": status, "complementary_at_128": extra, "new_games": 0}


def read_panel(checkpoint, plan, sources, poll):
    encoder = checkpoint.encoder
    proof = read_hashed(PANEL / "results.json", sources)
    panel_plan = proof["panel_plan"]
    if (proof["status"] != "panel_ready" or not proof["complete_replay_verified"] or not proof["sources_unchanged"]
            or panel_plan["scenario_sha256"] != plan["scenario_sha256"]
            or panel_plan["encoder"] != encoder.specification()):
        raise ValueError("Painel de nove ações sem validação ou incompatível com a V4")
    for name in ("panel.npz", "panel.json"):
        record_hash(PANEL / name, sources, proof["artifacts"][name])
    data = read_hashed(PANEL / "panel.json", sources)
    with np.load(PANEL / "panel.npz", allow_pickle=False) as array:
        vectors = array["vectors"]
    if (fingerprint(vectors) != proof["tensor"] or len(vectors) != len(data["rows"])
            or any(fingerprint(v) != row["observation"] or
                   [action["action"] for action in row["outcomes"]] != list(Action)
                   for v, row in zip(vectors, data["rows"], strict=True))):
        raise ValueError("Observações e rótulos do painel desalinhados")
    rows = [{**row, "source": "counterfactual", "domain": "nominal"} for row in data["rows"]]
    path = Path(plan["bank"]["manifest"])
    bank = read_hashed(path, sources)
    if (sources[path.as_posix()] != plan["bank"]["sha256"] or bank["encoder"] != encoder.specification()
            or bank["scenario_sha256"] != plan["scenario_sha256"]):
        raise ValueError("Banco arquivado incompatível")
    excluded = set(FINAL_SEEDS) | set(bank["suffix_holdout_seeds"])
    if any(row["seed"] in excluded for row in rows):
        raise ValueError("Painel de retenção conflita com as seeds reservadas")
    bank_vectors = []
    wave_starts = [wave.start for wave in checkpoint.config.waves]
    for row in bank["states"]:
        if row["split"] != "train":
            continue
        poll()
        if row["seed"] in excluded:
            raise ValueError("Uma seed reservada entrou no banco de treino")
        record_hash(path.parent / f"{row['id']}.pkl.zlib", sources, row["payload_sha256"])
        episode = load_episode(path.parent, row)
        observation = episode.observe()
        encoded = encoder.encode(observation)
        if observation_sha256(encoded) != row["obs_sha256"]:
            raise ValueError("Tensor do estado autêntico diverge do manifesto congelado")
        bank_vectors.append(encoded)
        rows.append({**state_context(episode, observation, wave_starts),
                     "id": row["id"], "seed": row["seed"], "domain": row["domain"], "source": "curriculum_bank"})
    return np.concatenate((vectors, np.stack(bank_vectors))), rows


def groups_for(rows):
    groups = {"all": list(range(len(rows)))}
    for i, row in enumerate(rows):
        enemy = row["nearest_enemy_u"]
        flags = [row["source"], f"wave/{row['wave']}", f"domain/{row['domain']}",
                 f"hp/{'at_most_half' if row['hp_fraction'] <= .5 else 'above_half'}",
                 f"wall/{'near' if min(row['min_free_u'].values()) <= .45 else 'far'}",
                 f"enemy/{'near' if enemy is not None and enemy <= .5 else 'far_or_unobserved'}",
                 f"crowd/{'surrounded' if row['occupied_inner_sectors'] >= 4 else 'other'}"]
        if "outcomes" in row:
            flags.append(f"counterfactual/{row['sample']}")
        for flag in flags:
            groups.setdefault(flag, []).append(i)
    return {label: np.asarray(indices) for label, indices in groups.items()}


def immediate_outcomes(outputs, rows):
    n = len(rows)
    damage, xp, kills, blocked = (np.asarray([[operation(action) for action in row["outcomes"]] for row in rows])
                                 for operation in (lambda a: a["hp_lost"], lambda a: a["xp_collected"],
                                                   lambda a: a["kills"],
                                                   lambda a: bool(a["full_wall_ticks"] or a["partial_wall_ticks"])))
    safe = damage <= 1e-8
    mixed = safe.any(axis=1) & ~safe.all(axis=1)
    result, before = {}, {}
    for sample, output in outputs.items():
        probs = output["probs"][:n]
        chosen = probs.argmax(axis=1)
        active = {"argmax_safe": safe[np.arange(n), chosen], "safe_mass": (probs * safe).sum(axis=1),
                  "expected_hp_lost": (probs * damage).sum(axis=1), "block_mass": (probs * blocked).sum(axis=1),
                  "expected_xp": (probs * xp).sum(axis=1), "expected_kills": (probs * kills).sum(axis=1)}
        groups = {"all": np.ones(n, dtype=bool), "mixed_damage": mixed,
                  "mixed_damage_from_120_s": mixed & np.array([r["wave"] >= 3 for r in rows]),
                  "mixed_damage_from_300_s": mixed & np.array([r["wave"] >= 6 for r in rows])}
        raw = {key: {"n": int(mask.sum()), **{name: float(values[mask].mean()) if mask.any() else None
                                             for name, values in active.items()}} for key, mask in groups.items()}
        arm = sample.split("-")[0]
        if sample.endswith("128"):
            before[arm] = active["argmax_safe"]
        else:
            old, new = before[arm], active["argmax_safe"]
            raw["mixed_damage"]["argmax_became_unsafe"] = int((mixed & old & ~new).sum())
            raw["mixed_damage"]["argmax_became_safe"] = int((mixed & ~old & new).sum())
        result[sample] = raw
    return result


@torch.inference_mode()
def timed_actor(policy, vectors, poll):
    inputs = torch.from_numpy(vectors[:512])
    timings = []
    for run in range(6):
        poll()
        start = perf_counter()
        for chunk in inputs.split(256):
            policy.get_distribution(chunk).distribution.probs
        if run:
            timings.append(perf_counter() - start)
    return float(np.median(timings) * 4)  # 512 -> 2.048, mantendo o tamanho de lote.


def infer(checkpoints, plan, sources, poll):
    vectors, rows = read_panel(checkpoints["D1-128"], plan, sources, poll)
    groups = groups_for(rows)
    outcomes, representations, policies, cost = {}, {}, {}, {}
    with preserve_training_rng():
        for sample, checkpoint in checkpoints.items():
            poll()
            loaded = load_policy(checkpoint.directory)
            if training_state(loaded.model) != checkpoint.manifest["training_progress"]["progressive"]["state"]:
                raise ValueError(f"Estado carregado dos pesos ou Adam diverge da publicação em {sample}")
            before = model_state(loaded.model)
            policy = loaded.model.policy
            policy.set_training_mode(False)
            policies[sample] = policy
            outcomes[sample], activations = inspect_policy(policy, vectors, checkpoint.encoder, poll)
            representations[sample] = {key: val for key, val in activations.items() if key.endswith(
                ("/features", "/mlp_1", "/mlp_3"))}
            if sample.endswith("128"):
                cost[sample] = timed_actor(policy, vectors, poll)
            if model_state(loaded.model) != before:
                raise ValueError(f"Pesos ou Adam alterados em {sample}")
    comparisons = {}
    for arm in ARMS:
        early, late = f"{arm}-128", f"{arm}-256"
        comparison = compare_outputs(outcomes[early], outcomes[late], groups)
        comparison["mean_action_probabilities"] = {stratum: {
            sample: outcomes[sample]["probs"][indices].mean(0).tolist() for sample in (early, late)}
            for stratum, indices in groups.items()}
        comparison["activation_drift"] = activation_drift(representations[early], representations[late], groups)
        comparison["weight_drift"] = weight_drift(policies[early], policies[late])
        comparisons[arm] = comparison
    labeled = [row for row in rows if "outcomes" in row]
    state_index = [{key: row.get(key) for key in ("id", "source", "seed", "wave", "time_s", "hp_fraction", "domain",
                                                "nearest_enemy_u", "occupied_inner_sectors", "min_free_u", "sample")}
                   for row in rows]
    return {"states": len(rows), "states_with_reused_nine_action_labels": len(labeled), "states_index": state_index,
            "action_order": [action.name for action in Action], "shape": list(vectors.shape),
            "groups": {key: len(indices) for key, indices in groups.items()}, "comparisons": comparisons,
            "immediate_outcomes": immediate_outcomes(outcomes, labeled), "actor_only_seconds_per_2048_estimate": cost,
            "weights_adam_unchanged": True}, outcomes


def analyze(thermal):
    poll = thermal.poll
    started = perf_counter()
    sources = {}
    plan = read_hashed(OUTPUT / "plan.json", sources)
    digest = sources[(OUTPUT / "plan.json").as_posix()]
    origin, control, control_digest, _, archived_origin = historical_plan()
    _, reused, archives = controls_and_evaluations(control, control_digest, archived_origin, poll)
    for file, checksum in archives.items():
        record_hash(file, sources, checksum)
    status = read_hashed(OUTPUT / "training-status.json", sources)
    if (plan["original_progressive_plan_sha256"] != control_digest or plan["runtime"] != runtime_versions()
            or status["status"] != "completed" or set(status["completed_arms"]) != set(ARMS)
            or any(plan[key] != control[key] for key in ("origin", "origin_sha256", "experiment", "scenario_sha256",
                                                        "effective_ppo", "rollout_transitions", "publications"))):
        raise ValueError("Currículo e controles incompatíveis ou incompletos")
    for file, checksum in plan["origin_sha256"].items():
        record_hash(origin.directory / file, sources, checksum)
    for file in {row["provenance"] for row in archived_origin}:
        expected = {Path(key): value for key, value in plan["sources_sha256"].items()}[Path(file)]
        record_hash(file, sources, expected)
    past = read_hashed(INVENTORY, sources)
    if (sources[INVENTORY.as_posix()] != INVENTORY_SHA256 or not past["sources_unchanged"]
            or past["scenario_sha256"] != plan["scenario_sha256"] or past["effective_ppo"] != plan["effective_ppo"]):
        raise ValueError("A análise arquivada de A/C não corresponde ao protocolo")
    training = {}
    for folder, arms in ((CONTROL_RUN, ("A1", "A2")), (LATE_RUN, ("C1", "C2"))):
        path = folder / "plan.json"
        record_hash(path, sources, past["sources_sha256"][path.as_posix()])
        for arm in arms:
            path = folder / arm / "updates.jsonl"
            record_hash(path, sources, past["sources_sha256"][path.as_posix()])
            training[arm] = past["training"][arm]

    selected = {}
    for arm in ARMS:
        chain = training_chain(OUTPUT, arm, plan, digest, poll, complete=True)
        published = {progress["rollout"]: checkpoint for checkpoint, progress in chain}
        path = OUTPUT / arm / "updates.jsonl"
        raw = read_update_prefix(path, chain[-1][1], plan)
        record_hash(path, sources, sha256(raw).hexdigest())
        for rollout in (0, 41, 128, 256):
            checkpoint = published[rollout]
            base = checkpoint.directory
            record_hash(base / "manifest.json", sources)
            record_hash(base / "model.zip", sources, checkpoint.manifest["model_sha256"])
            record_hash(base / CONTINUATION_FILE, sources, checkpoint.manifest["continuation_sha256"])
            if rollout >= 128:
                selected[f"{arm}-{rollout}"] = checkpoint
        training[arm] = curriculum_training([json.loads(line) for line in raw.splitlines()], published, arm, plan, digest, poll)
        print(f"{arm} | 256 rollouts arquivados conferidos", flush=True)

    rows, evidence = read_evaluations(plan, digest, selected, reused, sources, poll)
    panels = consolidate_panels(rows, poll)
    print("Avaliação | 400 partidas arquivadas e quatro estratos pareados", flush=True)
    historical = read_hashed(OUTPUT / "evaluation/summary.json", sources)
    if historical["training_plan_sha256"] != digest:
        raise ValueError("Critérios arquivados pertencem a outro plano")
    retention, outputs = infer(selected, plan, sources, poll)
    for path, checksum in sources.items():
        poll()
        if _file_digest(Path(path)) != checksum:
            raise ValueError(f"A fonte foi alterada durante a análise: {path}")
    result = {"format_version": 1, "sources_sha256": sources, "sources_unchanged": True,
              "runtime": plan["runtime"], "scenario_sha256": plan["scenario_sha256"],
              "training_reward": plan["experiment"]["environment"]["reward"],
              "evaluation_reward": plan["evaluation"]["settings"]["reward"],
              "evaluation_validation": evidence,
              "excluded_from_retention_and_evaluation": [*FINAL_SEEDS, *plan["bank"]["suffix_holdout_seeds"]],
              "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "paired_seed_within_panel_and_mode"},
              "episodes_per_checkpoint": dict.fromkeys(SAMPLES, 80), "training_status": status,
              "training": training, "panels": panels, "retention": retention, "no_new_rollouts": True,
              "preregistered_main_decision": historical["decision"], "preregistered_criteria": historical["criteria"],
              "historical_refinement": {arm: historical["consistency"][arm] for arm in ARMS},
              "projection_share_from_300": [.073, .102], "seconds": perf_counter() - started}
    return result, outputs


def plots(output, result):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    colors = {"A1": "#708090", "A2": "#a5aab0", "C1": "#bd6018", "C2": "#df9750",
              "D1": "#18658c", "D2": "#9d3f6a"}
    curves, axs = plt.subplots(3, 4, figsize=(12.5, 7.0), sharex=True, sharey="row", layout="constrained")
    groups = [(p, m, v) for p, modes in result["panels"].items() for m, v in modes.items()]
    for i, (panel, mode, group) in enumerate(groups):
        axs[0, i].set_title(f"{'Principal' if panel == 'main' else 'Complementar'}\n"
                            f"{'Determinístico' if mode == 'deterministic' else 'Estocástico'}")
        for j, (key, label, scale) in enumerate((("time_s", "Sobrevivência média (s)", 1),
                                                ("xp_per_minute", "XP/min", 1), ("reach_315", "Alcance de 315 s (%)", 100))):
            ax = axs[j, i]
            for arm in ARMS:
                means = [group["metrics"][name][key]["mean"] * scale
                         for name in ("origin", f"{arm}-128", f"{arm}-256")]
                ax.plot((0, 128, 256), means, marker="o", color=colors[arm], label=arm)
            if not i:
                ax.set_ylabel(label)
            ax.grid(axis="y", alpha=.28)
            ax.set_xticks((0, 128, 256))
            if j == 2:
                ax.set_xlabel("Rollout")
    axs[0, -1].legend(loc="best")
    curves.savefig(output / "retention-curves.png", dpi=150)
    plt.close(curves)

    curves, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    for key, run in result["training"].items():
        series = np.array([sum(r["occupation_by_wave"][5:]) for r in run["rollouts"]])
        points = 100 * series.reshape(-1, 32).mean(1)
        axs[0].plot(np.arange(32, 257, 32) - 15.5, points, marker="o", color=colors[key], label=key)
    axs[0].axhspan(7.3, 10.2, color="#c6d8e4", alpha=.4)
    axs[0].legend(ncol=3)
    axs[0].set_title("Exposição em janelas de 32 rollouts")
    for k, arm in enumerate(ARMS):
        intervals = [result["training"][arm]["intervals"][label] for label in ("1-41", "42-128", "129-256")]
        natural, restored = ([100 * row["at_or_after_wave_boundary_s"]["300"][kind] / row["transitions"]
                             for row in intervals] for kind in ("natural", "restored"))
        points = np.arange(3) + (k - .5) * .32
        axs[1].bar(points, natural, .30, label=f"{arm} natural", color=colors[arm])
        axs[1].bar(points, restored, .30, bottom=natural, label=f"{arm} restaurado", color=colors[arm], alpha=.40)
    axs[1].set_xticks(range(3), ("1–41", "42–128", "129–256"))
    axs[1].set_title("Origem da exposição no currículo")
    axs[1].legend(ncol=2)
    axs[0].axvline(128, color="#888888", lw=.8, ls="--")
    for ax in axs:
        ax.set_xlabel("Rollouts")
    axs[0].set_ylabel("Decisões iniciadas a partir de 300 s (%)")
    curves.savefig(output / "experience-curves.png", dpi=150)
    plt.close(curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    args = parser.parse_args()
    set_torch_runtime()
    thermal = strict_thermal(args.hwinfo_csv)
    with ExitStack() as locks:
        for folder in (Path("../../../runs/rl-fresh-training"), RUN, CONTROL_RUN, LATE_RUN, OUTPUT):
            locks.enter_context(writer_lock(folder))
        require_live_csv(thermal)
        result, outputs = analyze(thermal)
        REPORT.mkdir(exist_ok=True)
        np.savez_compressed(REPORT / "policy-outputs.npz", **{
            f"{sample}/{key}": value for sample, record in outputs.items() for key, value in record.items()})
        plots(REPORT, result)
        thermal.poll()
        result["thermal"] = thermal.summary()
        result["outputs_sha256"] = {file: _file_digest(REPORT / file) for file in (
            "policy-outputs.npz", "retention-curves.png", "experience-curves.png")}
        atomic_json(REPORT / "results.json", result)
    print(f"Análise offline publicada em {REPORT}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        sys.exit(f"Proteção térmica. {exc}")
