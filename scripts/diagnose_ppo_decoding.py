"""Sondagem supervisionada de risco físico nas representações congeladas da V4."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads, peak_rss_bytes

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from vs_sim.research.checkpoint import _file_digest, load_policy, runtime_versions
from vs_sim.research.encoder import OBSTACLE_ENCODER_VERSION
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.obstacle_observation import OBSTACLE_DIRECTIONS
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.thermal import ThermalStop
from vs_sim.rl import Action
from vs_sim.validation import DT

from .diagnose_ppo_update_equivalence import assert_same_rng, model_state, rng_state
from .ppo_confirmation_common import guarded, input_hashes, parser_for, read_json, run_workers
from .ppo_observation_panel import load_history
from .ppo_probe_panel import (
    ENRICHED, GAP_CANDIDATE_U, REPRESENTATIVE, RISK_SPACING, STEPS, WALL_CANDIDATE_U, WINDOW_DECISIONS,
    collect_trajectory, init_collection, split_indices, trajectory_plan,
)
from .ppo_update_trace import fingerprint


def save_npz(path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def collect_panel(args, settings, tasks, output, poll):
    staged = output / "trajectories"
    staged.mkdir()
    results = []
    for result in run_workers(tasks, collect_trajectory, init_collection, (args.run, settings), args.jobs, poll):
        vectors = result.pop("vectors")
        stem = str(result["seed"])
        save_npz(staged / (stem + ".npz"), vectors=vectors)
        atomic_json(staged / (stem + ".json"), {**result, "tensor": fingerprint(vectors)})
        results.append((result, vectors))
        print(f"Painel V4 | seed {stem} | {len(result['rows'])} estados | {len(results)}/{len(tasks)} partidas",
              flush=True)
    ordered = sorted(results, key=lambda item: item[0]["seed"])
    return {
        "rows": [row for result, _ in ordered for row in result["rows"]],
        "trajectories": [{key: value for key, value in result.items() if key != "rows"} for result, _ in ordered],
    }, np.concatenate([vectors for _, vectors in ordered])


def validate_panel(panel, vectors, tasks, shape):
    identities = {task.seed: (task.split, task.checkpoint, task.mode) for task in tasks}
    rows = panel["rows"]
    if vectors.shape != (len(rows), *shape) or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError("Tensor V4 incompatível")
    if len(rows) > 512 or sorted(identities) != [row["seed"] for row in panel["trajectories"]]:
        raise ValueError("Painel incompleto ou maior que o orçamento")
    lookup = {row["seed"]: row["actions"] for row in panel["trajectories"]}
    counts = Counter((row["seed"], row["sample"]) for row in rows)
    if any(counts[seed, "representative"] != REPRESENTATIVE or counts[seed, "risk"] > ENRICHED for seed in identities):
        raise ValueError("As cotas de estados por trajetória foram violadas")
    for row, vector in zip(rows, vectors, strict=True):
        if ((row["split"], row["checkpoint"], row["mode"]) != identities[row["seed"]]
                or row["action"] != lookup[row["seed"]][row["decision"]] or row["observation"] != fingerprint(vector)
                or [action["action"] for action in row["outcomes"]] != list(Action)
                or any(not 1 <= action["ticks"] <= 4 for action in row["outcomes"])):
            raise ValueError("Estado, observação ou rótulos desalinhados")
    return split_indices(rows)


def run(args, thermal):
    started = perf_counter()
    poll = thermal.poll
    history_doc = args.project / "reports/rl-representation-diagnostics/REPORT.md"
    files = [history_doc]
    if args.from_panel:
        files.extend(args.from_panel / name for name in ("results.json", "panel.json", "panel.npz"))
    hashes = input_hashes(args, STEPS, files)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"format_version": 1, "status": "running", "runtime": runtime_versions(),
               "sources": hashes, "workers": args.jobs, "seconds_by_stage": {}, "artifacts": {},
               "action_order": [action.name for action in Action], "moving_actions": [int(a) for a in OBSTACLE_DIRECTIONS],
               "ppo_updates": 0, "reserved_final_seeds_used": []}
    atomic_json(args.output / "results.json", summary)

    def publish(name, data):
        path = args.output / name
        if path.suffix == ".npz":
            save_npz(path, **data)
        else:
            atomic_json(path, data)
        summary["artifacts"][name] = _file_digest(path)

    random_state = rng_state()
    try:
        with preserve_training_rng():
            models = {step: load_policy(args.run / "checkpoints" / f"step-{step}") for step in STEPS}
            reference = models[STEPS[0]].checkpoint
            encoder = reference.encoder
            manifest = reference.manifest
            for loaded in models.values():
                loaded.model.policy.set_training_mode(False)
                loaded.model.policy.requires_grad_(False)
                if any(loaded.checkpoint.manifest[key] != manifest[key] for key in
                       ("scenario_sha256", "encoder", "actions", "architecture")):
                    raise ValueError("A comparação exige o mesmo cenário, encoder, ações e arquitetura")
            initial = {step: model_state(loaded.model) for step, loaded in models.items()}
            _, settings = load_history(args.evaluations, args.run)
            if encoder.version != OBSTACLE_ENCODER_VERSION or settings["horizon_s"] != 487 or settings["action_ticks"] != 4:
                raise ValueError("Use a avaliação de referência com encoder V4, 487 s e quatro ticks")
            tasks = trajectory_plan(models)
            identity = {"scenario_sha256": manifest["scenario_sha256"], "encoder": encoder.specification(),
                        "settings": settings, "dt_s": DT, "tasks": [asdict(task) for task in tasks],
                        "sources": {p: digest for p, digest in hashes.items() if p not in {str(path) for path in files[1:]}},
                        "budget": {"representative_per_trajectory": REPRESENTATIVE, "risk_per_trajectory": ENRICHED,
                                   "risk_spacing_decisions": RISK_SPACING, "window_decisions": WINDOW_DECISIONS,
                                   "enemy_candidate_gap_u": GAP_CANDIDATE_U, "wall_candidate_u": WALL_CANDIDATE_U,
                                   "target_mixed_damage_states": 128}}
            identity = json.loads(json.dumps(identity))
            summary.update(panel_plan=identity)
            summary["seconds_by_stage"]["setup"] = perf_counter() - started
            stage = perf_counter()
            if args.from_panel:
                origin = read_json(args.from_panel / "results.json")
                if (origin["panel_plan"] != identity or any(
                        origin["artifacts"][name] != _file_digest(args.from_panel / name)
                        for name in ("panel.json", "panel.npz"))):
                    raise ValueError("Os artefatos reutilizados não correspondem ao plano congelado")
                panel = read_json(args.from_panel / "panel.json")
                with np.load(args.from_panel / "panel.npz", allow_pickle=False) as arrays:
                    vectors = arrays["vectors"]
            else:
                panel, vectors = collect_panel(args, settings, tasks, args.output, poll)
            splits = validate_panel(panel, vectors, tasks, encoder.shape)
            publish("panel.npz", {"vectors": vectors})
            publish("panel.json", panel)
            summary.update(status="panel_ready", tensor=fingerprint(vectors), reused_panel=bool(args.from_panel))
            summary["seconds_by_stage"]["panel"] = perf_counter() - stage
            atomic_json(args.output / "results.json", summary)

            if not args.collect_only:
                from .ppo_decoding_probes import analyze

                stage = perf_counter()
                report, predictions = analyze(models, panel, vectors, splits, poll)
                publish("probes.json", report)
                publish("predictions.npz", predictions)
                summary["seconds_by_stage"]["probes"] = perf_counter() - stage
            poll()
            if (initial != {step: model_state(loaded.model) for step, loaded in models.items()}
                    or any(loaded.model.policy.training or any(p.requires_grad or p.grad is not None
                                                               for p in loaded.model.policy.parameters())
                           for loaded in models.values())):
                raise ValueError("Pesos, Adam, contadores ou gradientes das políticas foram modificados")
            if summary["tensor"] != fingerprint(vectors):
                raise ValueError("O painel de entrada foi modificado")
        assert_same_rng(random_state, rng_state())
        summary.update(status="panel_ready" if args.collect_only else "completed", frozen_policies_verified=True,
                       global_rng_unchanged=True, complete_replay_verified=True)
    except (ThermalStop, KeyboardInterrupt) as exc:
        summary.update(status="interrupted", reason=str(exc))
        raise
    except Exception as exc:
        summary.update(status="failed", reason=str(exc), error=type(exc).__name__)
        raise
    finally:
        unchanged = all(Path(path).is_file() and _file_digest(Path(path)) == digest for path, digest in hashes.items())
        summary.update(sources_unchanged=unchanged, seconds=perf_counter() - started, thermal=thermal.summary(),
                       peak_rss_bytes=peak_rss_bytes())
        atomic_json(args.output / "results.json", summary)
    if not unchanged:
        raise ValueError("Uma fonte histórica mudou durante o experimento")


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--collect-only", action="store_true", help="Constrói e verifica o painel antes das sondagens")
    parser.add_argument("--from-panel", type=Path, help="Reutiliza o painel verificado em um novo destino")
    args = parser.parse_args()
    if args.from_panel and args.output.resolve().is_relative_to(args.from_panel.resolve()):
        parser.error("O destino deve ficar fora do painel original")
    with guarded(args, parser) as thermal:
        run(args, thermal)


if __name__ == "__main__":
    main()
