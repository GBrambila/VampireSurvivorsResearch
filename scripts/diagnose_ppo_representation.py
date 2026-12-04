"""Parte 2 do diagnóstico PPO. Representações, fronteiras e decisões V4 congeladas."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from vs_sim.research.checkpoint import _file_digest, load_policy, read_checkpoint, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.policy_panel import OUTPUTS, preserve_training_rng
from vs_sim.research.thermal import ThermalStop, add_thermal_arguments
from vs_sim.rl import Action

from .confirm_ppo_hybrids import paired_summary
from .diagnose_ppo_behavior import PANEL, capture_sources, read_panel
from .diagnose_ppo_policy_comparison import EVALUATIONS, RUN
from .diagnose_ppo_update_equivalence import assert_same_rng, model_state, rng_state
from .ppo_behavior_replay import rng_copy, state_signature, verify_restore
from .ppo_confirmation_common import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, PILOT, descriptive, guarded, interval, read_json, require_partitions,
)
from .ppo_observation_panel import REFERENCE, REGRESSION, load_history
from .ppo_representation_probes import boundary_inference, exposure, frozen, input_eligibility, labeled_inference
from .ppo_representation_spatial import boundary_pairs, nine_actions, roster
from .ppo_update_trace import fingerprint


STEPS = (12847616, REFERENCE, REGRESSION, 10502656)
DIAGNOSTICS = PANEL.parent
INTERMEDIATE = DIAGNOSTICS / "clipping-actor015-20261203"
CONFIRMATION = DIAGNOSTICS / "independent-clipping-confirmation"
STREAMS = (7123, 7124)
CONTROL = (
    DIAGNOSTICS / "selective-learning-20261203/A",
    DIAGNOSTICS / "clipping-by-branch-20261203/s2-global",
)
ADDITIONAL = ("damage", "near_obstacle", "open", "dense", "cap", "near_contact", "sparse", "late")


def extend_cases(rows, archived, near, omitted, predictions):
    cases = list(archived)
    used = {case["index"] for case in cases}
    if len(used) != 32 or len(cases) != 32:
        raise ValueError("A seleção exige os 32 estados já registrados no piloto")
    for trajectory in dict.fromkeys(row["trajectory"] for row in rows):
        local = [case["index"] for case in cases if case["row"]["trajectory"] == trajectory]
        for name in ADDITIONAL:
            candidates = [i for i, row in enumerate(rows) if row["trajectory"] == trajectory and i not in used]

            def rank(i):
                row = rows[i]
                fits = {"damage": row["hp_lost"] > 0, "near_obstacle": "near_obstacle" in row["situations"],
                        "open": row["sample"] == "representative" and "near_obstacle" not in row["situations"],
                        "dense": near[i] >= 8, "cap": omitted[i] > 0,
                        "near_contact": row["nearest_enemy_u"] is not None and row["nearest_enemy_u"] <= 0.30,
                        "sparse": near[i] <= 2, "late": row["wave"] >= 5}
                separated = all(abs(rows[j]["time_s"] - row["time_s"]) >= 1.0 for j in local)
                return (not fits[name], not separated, sum(rows[j]["wave"] == row["wave"] for j in local), i)

            i = min(candidates, key=rank)
            cases.append({"index": i, "target": name, "row": rows[i], "actions": predictions[i].tolist(),
                          "matched_target": not rank(i)[0]})
            local.append(i)
            used.add(i)
    if len(cases) != 64:
        raise ValueError("A seleção final deve cobrir 64 estados distintos nas quatro trajetórias")
    return cases


def clipping_addendum(files, models, controls, settings):
    rows = {}
    for key, path in files.items():
        regime, stream = key
        checkpoint = controls[stream] if regime == "global" else models[f"intermediate-{stream}"].checkpoint
        data, manifest = read_json(path), checkpoint.manifest
        if (Path(data["checkpoint"]).resolve() != checkpoint.directory.resolve()
                or data["checkpoint_model_sha256"] != manifest["model_sha256"]
                or data["checkpoint_manifest_sha256"] != _file_digest(checkpoint.directory / "manifest.json")
                or data["scenario_sha256"] != manifest["scenario_sha256"] or data["settings"] != settings
                or data["inference"] != "both" or data["split"] != "independent"
                or data["stochastic_seed_source"] != "episode_seed" or tuple(data["seeds"]) != INDEPENDENT_SEEDS):
            raise ValueError(f"Protocolo da confirmação de clipping divergente em {path}")
        for mode, label in INFERENCE_KEYS.items():
            episodes = data["policies"][label]["episodes"]
            if tuple(row["seed"] for row in episodes) != INDEPENDENT_SEEDS:
                raise ValueError(f"Partidas da confirmação fora do painel em {path}")
            rows[regime, stream, mode] = np.array([
                [r["return"], r["time_s"], r["xp_collected"], 60 * r["xp_collected"] / r["time_s"],
                 r["kills"], r["hp_remaining"], float(r["termination"] == "death" and r["time_s"] < 120)]
                for r in episodes
            ])
    keys = ("return", "time_s", "xp", "xp_per_min", "kills", "hp_remaining", "death_before_120")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(INDEPENDENT_SEEDS), size=(BOOTSTRAP_DRAWS, len(INDEPENDENT_SEEDS)))
    modes = {}
    for mode in INFERENCE_KEYS:
        before, after = (np.stack([rows[regime, stream, mode] for stream in STREAMS])
                         for regime in ("global", "intermediate"))

        def contrasts(a, b):
            # Agrega streams com o mesmo peso, reamostrando a mesma seed nos dois.
            x, y = a[..., 1], b[..., 1]
            paired = (b - a).mean(0)
            return {**{key: paired_summary(paired[:, i], draws) for i, key in enumerate(keys)},
                    **{name: {"difference": float((np.quantile(y, q, axis=1) - np.quantile(x, q, axis=1)).mean()),
                              "ci95": interval((np.quantile(y[:, draws], q, axis=2) -
                                                np.quantile(x[:, draws], q, axis=2)).mean(0))}
                       for name, q in (("survival_p10", .1), ("survival_median", .5))}}

        modes[mode] = {
            "streams": {str(stream): {
                "global": {key: descriptive(before[i, :, j]) for j, key in enumerate(keys)},
                "intermediate": {key: descriptive(after[i, :, j]) for j, key in enumerate(keys)},
                "contrasts": contrasts(before[i:i + 1], after[i:i + 1]),
            } for i, stream in enumerate(STREAMS)},
            "aggregate": contrasts(before, after),
        }
    return {"episodes": sum(len(episode) for episode in rows.values()), "seeds": list(INDEPENDENT_SEEDS),
            "training_streams": list(STREAMS), "settings": settings, "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED, "interval_unit": "paired_evaluation_seed_conditional_on_same_models",
            "modes": modes, "files": {str(path): _file_digest(path) for path in files.values()}}


def reuse_frozen(directory, report, models, vectors, encoder):
    source = read_json(directory / "results.json")
    if any(source[key] != report[key] for key in ("format_version", "versions", "panel_sha256", "sources", "encoder")):
        raise ValueError("A inferência gravada pertence a outro painel, encoder, runtime ou fontes")
    artifacts = {}
    for name in ("frozen-inference.json", "frozen-outputs.npz"):
        path = directory / name
        digest = _file_digest(path)
        if digest != source["artifacts"][name]:
            raise ValueError(f"Hash incompatível na publicação reaproveitada {path}")
        artifacts[str(path)] = digest
    eligible = input_eligibility(vectors, encoder)
    with np.load(directory / "frozen-outputs.npz", allow_pickle=False) as data:
        outputs = {name: {variant: {key: data[f"{name}/{variant}/{key}"] for key in OUTPUTS}
                          for variant in ("original", *eligible)} for name in models}
    for output in (result for variants in outputs.values() for result in variants.values()):
        for key, array in output.items():
            shape = (len(vectors),) if key in ("value", "entropy") else (len(vectors), len(Action))
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError("Saída arquivada com formato ou valores inválidos")
    return outputs, {name: eligible for name in models}, artifacts


def restore_panel(panel, cases, primary, history, settings, poll):
    policies = {"AA": primary[REFERENCE].model.policy, "BB": primary[REGRESSION].model.policy}
    captured, _ = capture_sources(panel, cases, primary, policies, history, EpisodeSettings.from_dict(settings), poll)
    return captured


def archived_witness(actual, archived):
    """Distingue a serialização do grafo local das testemunhas comparáveis entre execuções."""
    def replay_fields(proof):
        def content(signature):
            return {key: value for key, value in signature.items() if key != "episode_sha256"}

        return {**proof, "before": content(proof["before"]), "witnesses": [content(w) for w in proof["witnesses"]]}

    if replay_fields(actual) != replay_fields(archived):
        raise ValueError("A transcrição, os RNGs ou as métricas de defesa divergem da prova arquivada")
    return {"transcript_defense_and_rng_match": True, "episode_pickle_hash_match": actual == archived}


def run(args, thermal):
    started = perf_counter()
    poll = thermal.poll
    directories = {str(step): args.run / "checkpoints" / f"step-{step}" for step in STEPS}
    directories.update({f"intermediate-{stream}": args.intermediate / f"s{i}-intermediate/checkpoints/step-15452672"
                        for i, stream in enumerate(STREAMS, 1)})
    files = {(regime, stream): args.confirmation / f"{regime}-{stream}.json"
             for regime in ("global", "intermediate") for stream in STREAMS}
    control_paths = {stream: path / "checkpoints/step-15452672" for stream, path in zip(STREAMS, CONTROL, strict=True)}
    files_to_hash = [path / name for path in (*directories.values(), *control_paths.values())
                     for name in ("manifest.json", "model.zip")]
    files_to_hash += [args.panel / name for name in ("panel.json", "panel.npz", "predictions.json", "results.json")]
    files_to_hash += [args.pilot / name for name in ("branch-plan.json", "restoration.json", "results.json")]
    files_to_hash += list(files.values())
    files_to_hash += [args.evaluations / f"step-{step}.json" for step in STEPS]
    hashes = {str(path): _file_digest(path) for path in files_to_hash}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"format_version": 1, "status": "running", "versions": runtime_versions(), "sources": hashes,
              "actions": [action.name for action in Action], "seconds_by_stage": {}, "artifacts": {}}

    def publish(name, document):
        path = args.output / f"{name}.json"
        atomic_json(path, document)
        report["artifacts"][path.name] = _file_digest(path)

    try:
        with preserve_training_rng():
            models = {name: load_policy(path) for name, path in directories.items()}
            for loaded in models.values():
                # predict() do SB3 também ativa esse modo durante o replay determinístico.
                loaded.model.policy.set_training_mode(False)
            controls = {stream: read_checkpoint(path) for stream, path in control_paths.items()}
            reference = models[str(REFERENCE)].checkpoint
            encoder = reference.encoder
            for checkpoint in (*(m.checkpoint for m in models.values()), *controls.values()):
                if any(checkpoint.manifest[key] != reference.manifest[key]
                       for key in ("scenario_sha256", "encoder", "actions", "architecture")):
                    raise ValueError("As políticas não compartilham cenário, ações, arquitetura e contrato V4")
            require_partitions(models, INDEPENDENT_SEEDS)
            history, settings = load_history(args.evaluations, args.run)
            primary = {step: models[str(step)] for step in (REFERENCE, REGRESSION)}
            panel, archived_cases = read_panel(args.panel, primary, hashes, poll)
            pilot = read_json(args.pilot / "results.json")
            if pilot["status"] != "completed" or not pilot["sources_unchanged"]:
                raise ValueError("O piloto de origem não terminou com as fontes íntegras")
            if archived_cases != read_json(args.pilot / "branch-plan.json")["cases"]:
                raise ValueError("A seleção anterior não coincide com os replays verificados")
            with np.load(args.panel / "panel.npz", allow_pickle=False) as data:
                vectors = data["vectors"]
            if (vectors.shape != (512, *encoder.shape) or not np.isfinite(vectors).all()
                    or any(row["seed"] not in INDEPENDENT_SEEDS for row in panel["rows"])):
                raise ValueError("O painel V4 não corresponde ao tamanho ou às seeds acordadas")
            report.update(panel_sha256=panel["tensor"]["sha256"], encoder=encoder.specification(), physics="nominal",
                          scenario_sha256=panel["scenario_sha256"], settings=settings, policies={
                              label: {"path": str(checkpoint.checkpoint.directory),
                                      "step": checkpoint.checkpoint.manifest["timesteps"]}
                              for label, checkpoint in models.items()})
            originals = {name: model_state(m.model) for name, m in models.items()}
            modes = {name: m.model.policy.training for name, m in models.items()}
            random_before = rng_state()

            publish("clipping-addendum", clipping_addendum(files, models, controls, settings))
            report["seconds_by_stage"]["setup_and_archived_confirmation"] = perf_counter() - started

            stage = perf_counter()
            groups, coverage, near, omitted = exposure(vectors, encoder, panel["rows"])
            reused = {}
            if args.reuse_frozen is not None:
                outputs, eligible, reused = reuse_frozen(args.reuse_frozen, report, models, vectors, encoder)
                report["reused_inference"] = reused
                print(f"V4 | ablações reaproveitadas de {args.reuse_frozen}", flush=True)
            else:
                frozen_results, outputs, eligible = {}, {}, {}
                for name, loaded in models.items():
                    frozen_results[name], outputs[name], eligible[name] = frozen(
                        loaded.model.policy, vectors, encoder, groups, poll)
                    print(f"V4 | {name} | permutações e ablações em {len(vectors)} estados", flush=True)
                publish("frozen-inference", {"coverage": coverage, "policies": frozen_results})
                with (args.output / "frozen-outputs.npz").open("xb") as stream:
                    np.savez_compressed(stream, **{f"{label}/{edit}/{field}": array for label, variants in outputs.items()
                                                  for edit, metrics in variants.items() for field, array in metrics.items()})
                report["artifacts"]["frozen-outputs.npz"] = _file_digest(args.output / "frozen-outputs.npz")
            report["seconds_by_stage"]["frozen_inference"] = perf_counter() - stage

            stage = perf_counter()
            choices = np.column_stack([outputs[str(step)]["original"]["raw_logits"].argmax(1) for step in primary])
            cases = extend_cases(panel["rows"], archived_cases, near, omitted, choices)
            publish("branch-plan", {"cases": cases, "max_actions_per_case": len(Action), "action_ticks": settings["action_ticks"]})
            captured = restore_panel(panel, cases, primary, history, settings, poll)
            archived_proofs = read_json(args.pilot / "restoration.json")["verified"]
            proofs, physical, archival_checks = {}, [], {}
            for capture in captured:
                selection = capture.selection
                source = primary[selection["row"]["checkpoint"]].model.policy
                proof = verify_restore(capture, source, encoder, poll)
                key = str(selection["index"])
                proofs[key] = {"before": capture.before, **proof}
                if key in archived_proofs:
                    archival_checks[key] = archived_witness(proofs[key], archived_proofs[key])
                outcomes = nine_actions(capture.episode, poll, capture)
                if state_signature(capture.episode, rng_copy(capture.before_rng)) != capture.before:
                    raise ValueError("A medição física alterou o estado-fonte")
                detail = roster(capture.episode)[:encoder.groups["common"].rows] + roster(capture.episode, priority=True)[
                    :encoder.groups["priority"].rows]
                physical.append({**selection, "near_enemies": int(near[selection["index"]]), "pinned_ids": detail,
                                 "outcomes": outcomes})
            publish("physical-outcomes", {"cases": physical, "restorations": proofs,
                                          "archived_corroboration": archival_checks})
            quality = labeled_inference(vectors, physical, models, outputs, eligible, poll)
            publish("defensive-inference", quality)
            print(f"V4 | {len(physical)} estados restaurados | {len(physical) * len(Action)} ações", flush=True)
            report["seconds_by_stage"]["restoration_and_defense"] = perf_counter() - stage

            stage = perf_counter()
            boundary, boundary_vectors = boundary_pairs(captured, encoder, poll)
            publish("spatial-boundaries", {"cases": boundary, "pairs_by_kind": dict(Counter(r["kind"] for r in boundary)),
                                           "inference": boundary_inference(boundary, boundary_vectors, models, poll)})
            report["seconds_by_stage"]["boundaries"] = perf_counter() - stage
            assert_same_rng(random_before, rng_state())
            if originals != {name: model_state(m.model) for name, m in models.items()}:
                raise ValueError("A análise modificou os pesos ou o Adam")
            if modes != {name: m.model.policy.training for name, m in models.items()}:
                raise ValueError("A análise modificou o modo de inferência")
            if fingerprint(vectors) != panel["tensor"]:
                raise ValueError("A análise modificou o tensor congelado")
            report.update(status="completed", models_and_adam_unchanged=True, training_rng_unchanged=True,
                          archive_replays=len(panel["trajectories"]), verified_states=len(physical),
                          boundary_pairs=len(boundary), new_evaluation_episodes=0, final_seeds_used=[])
    except (KeyboardInterrupt, ThermalStop) as exc:
        report.update(status="interrupted", reason=str(exc))
        raise
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__, reason=str(exc))
        raise
    finally:
        monitored = {**hashes, **report.get("reused_inference", {})}
        report.update(sources_unchanged=all(_file_digest(Path(p)) == sha for p, sha in monitored.items()),
                      seconds=perf_counter() - started, thermal=thermal.summary())
        atomic_json(args.output / "results.json", report)
    if not report["sources_unchanged"]:
        raise ValueError("Uma fonte histórica mudou durante o diagnóstico")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("../../.."))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--evaluations", type=Path, default=EVALUATIONS)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--intermediate", type=Path, default=INTERMEDIATE)
    parser.add_argument("--confirmation", type=Path, default=CONFIRMATION)
    parser.add_argument("--reuse-frozen", type=Path, help="Reaproveita logits e ablações verificando os hashes")
    parser.add_argument("--output", type=Path, required=True)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if any(path is not None and args.output.resolve().is_relative_to(path.resolve())
           for path in (args.confirmation, args.intermediate, args.reuse_frozen, *CONTROL)):
        parser.error("Use um novo destino fora dos experimentos de clipping")
    with guarded(args, parser) as thermal:
        run(args, thermal)


if __name__ == "__main__":
    main()
