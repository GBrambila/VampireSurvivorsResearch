"""Mede a combinação residual local de embeddings regionais de políticas V4."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from vs_sim.research.checkpoint import _file_digest, load_policy, runtime_versions
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.monitoring import atomic_json
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.thermal import ThermalStop, add_thermal_arguments
from vs_sim.rl import Action

from .diagnose_ppo_behavior import PANEL, read_panel
from .diagnose_ppo_policy_comparison import EVALUATIONS, RUN, activation_drift, compare_outputs, strata
from .diagnose_ppo_representation import STEPS, archived_witness, restore_panel
from .diagnose_ppo_update_equivalence import assert_same_rng, model_state, rng_state
from .ppo_behavior_replay import rng_copy, state_signature
from .ppo_confirmation_common import guarded, input_hashes, read_json, require_partitions
from .ppo_observation_panel import REFERENCE, REGRESSION, load_history
from .ppo_regional_controls import additional_defense, boundaries, physical_controls
from .ppo_regional_probes import MIXES, angular_retention, benchmark, defense_contrasts, infer, mixing_matrix, physical_response
from .ppo_representation_probes import outcome_arrays
from .ppo_representation_spatial import nine_actions
from .ppo_update_trace import fingerprint


PART2 = PANEL.parent / "representation-v4-20261204-verified"
ARCHIVES = ("branch-plan.json", "physical-outcomes.json", "spatial-boundaries.json")
BOUNDARY_PAIRS = {"within": (0, 1), "crossing": (1, 2), "fixed_physics": (1, 3)}


def archive_parts(directory, hashes, panel):
    origin = read_json(directory / "results.json")
    if (origin["status"] != "completed" or not origin["sources_unchanged"] or origin["physics"] != "nominal"
            or origin["panel_sha256"] != panel["tensor"]["sha256"] or origin["scenario_sha256"] != panel["scenario_sha256"]
            or any(hashes[str(directory / name)] != origin["artifacts"][name] for name in ARCHIVES)):
        raise ValueError("Os rótulos da Parte 2 devem pertencer ao painel V4 nominal validado")
    sources = {Path(name): digest for name, digest in origin["sources"].items()}
    if any(Path(name) in sources and sources[Path(name)] != digest for name, digest in hashes.items()):
        raise ValueError("Uma das fontes originais diverge da Parte 2")
    plan, outcomes, boundaries = (read_json(directory / name) for name in ARCHIVES)
    rows = outcomes["cases"]
    labels = {case["index"]: case for case in rows}
    if (len(rows) != len(labels) or len(rows) != 64 or plan["action_ticks"] != 4
            or len(plan["cases"]) != len(rows) or any(
                panel["rows"][case["index"]] != case["row"]
                or labels[case["index"]]["row"] != case["row"]
                or [row["action"] for row in labels[case["index"]]["outcomes"]] != list(range(len(Action)))
                for case in plan["cases"])):
        raise ValueError("A seleção ou a ordem dos rótulos arquivados diverge do painel")
    return plan["cases"], outcomes, boundaries


def boundary_groups(rows):
    groups = {"all": np.arange(len(rows))}
    for name in dict.fromkeys(row["kind"] for row in rows):
        groups[name] = np.array([i for i, row in enumerate(rows) if row["kind"] == name and row["sample"] == "archived"])
    later = [i for i, row in enumerate(rows) if row["sample"] == "later_waves"]
    if later:
        groups["sector_later_waves"] = np.array(later)
    return groups


def pair_metrics(outputs, trace, width, pairs, groups):
    def select(values, index):
        return {key: array[index::width] for key, array in values.items()}

    return {label: {
        "outputs": compare_outputs(select(outputs, left), select(outputs, right), groups),
        "activations": activation_drift(select(trace, left), select(trace, right), groups),
    } for label, (left, right) in pairs.items()}


def verify_boundary_reference(metrics, archived):
    for current, prior in zip(BOUNDARY_PAIRS, ("control_to_before", "before_to_after", "before_to_fixed"), strict=True):
        for name, old in archived[prior]["by_stratum"].items():
            actual = metrics[current]["outputs"]["by_stratum"][name]
            if actual["states"] != old["states"] or actual["argmax_agreement"] != old["argmax_agreement"]:
                raise ValueError(f"Argmax de referência divergente no controle {name}/{current}")
            for key in ("tv", "js"):
                np.testing.assert_allclose(list(actual[key].values()), list(old[key].values()), atol=3e-6, rtol=0)


def measure(models, vectors, panel, boundary, edges, defense, controls, physical, archive, matrices, poll):
    encoder = models[REFERENCE].checkpoint.encoder
    grouped = strata(panel["rows"])
    layers_grouped = {key: indices for key, indices in grouped.items() if key == "all" or key.startswith("wave_")}
    labels = outcome_arrays([row["outcomes"] for row in defense])
    labeled_indices = np.array([row["index"] for row in defense])
    defense_groups = strata([row["row"] for row in defense])
    defense_groups.update({key: np.array([i for i, row in enumerate(defense) if row["source"] == key], dtype=int)
                           for key in ("archived", "additional")})
    edge_groups = boundary_groups(boundary)
    control_groups = {key: np.array([i for i, row in enumerate(controls) if row["objective"] == key])
                      for key in sorted({row["objective"] for row in controls})}
    preferred = [np.array([row[f"preferred_{side}"] for row in controls], dtype=bool) for side in ("before", "after")]
    frozen, crossings, skill, responses = {}, {}, {}, {}
    predictions = {"boundaries/vectors": edges, "physical/vectors": physical}
    for step, loaded in models.items():
        policy = loaded.model.policy
        output, traces = infer(policy, vectors, encoder, matrices, poll)
        frozen[step] = {name: {
            "outputs": compare_outputs(output["original"], result, grouped),
            "activations": activation_drift(traces["original"], traces[name], layers_grouped),
            "direction": angular_retention(traces["original"], traces[name], layers_grouped),
        } for name, result in output.items() if name not in ("original", "identity")}
        skill[step] = {name: defense_contrasts(output["original"]["probs"][labeled_indices],
                                              result["probs"][labeled_indices], labels, defense_groups)
                       for name, result in output.items() if name not in ("original", "identity")}
        edge_outputs, edge_trace = infer(policy, edges.reshape(-1, *encoder.shape), encoder, matrices, poll)
        crossings[step] = {name: pair_metrics(result, edge_trace[name], 4, BOUNDARY_PAIRS, edge_groups)
                           for name, result in edge_outputs.items() if name != "identity"}
        verify_boundary_reference(crossings[step]["original"], archive["inference"]["models"][str(step)])
        paired_outputs, responses[step] = {}, {}
        if controls:
            paired_outputs, paired_traces = infer(policy, physical.reshape(-1, *encoder.shape), encoder, matrices, poll)
            responses[step] = {name: {
                "response": {key: physical_response(result["probs"][::2], result["probs"][1::2], *preferred, ix)
                             for key, ix in control_groups.items()},
                **pair_metrics(result, paired_traces[name], 2, {"physical_movement": (0, 1)}, control_groups),
            } for name, result in paired_outputs.items() if name != "identity"}
        for scope, table in (("frozen", output), ("boundaries", edge_outputs), ("physical", paired_outputs)):
            predictions.update({f"{step}/{scope}/{name}/{key}": values for name, result in table.items()
                                if name != "identity" for key, values in result.items()})
        print(f"Regiões V4 | {step} | identidade exata e contrastes medidos", flush=True)
    return frozen, crossings, skill, responses, predictions


def run(args, thermal):
    started = perf_counter()
    poll = thermal.poll
    files = [args.panel / p for p in ("panel.npz", "panel.json", "predictions.json", "results.json")]
    files += [args.pilot / p for p in ("results.json", *ARCHIVES)]
    hashes = input_hashes(args, STEPS, files)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"status": "running", "format_version": 1, "sources": hashes, "mixes": MIXES, "versions": runtime_versions(),
               "checkpoints": STEPS, "actions": [action.name for action in Action], "artifacts": {}, "seconds_by_stage": {},
               "new_evaluation_episodes": 0, "final_seeds_used": []}
    atomic_json(args.output / "results.json", summary)

    def publish(name, document):
        path = args.output / (name + (".npz" if name == "predictions" else ".json"))
        if path.suffix == ".npz":
            with path.open("xb") as stream:
                np.savez_compressed(stream, **document)
        else:
            atomic_json(path, document)
        summary["artifacts"][path.name] = _file_digest(path)

    try:
        with preserve_training_rng():
            models = {step: load_policy(args.run / "checkpoints" / f"step-{step}") for step in STEPS}
            reference = models[REFERENCE].checkpoint
            encoder = reference.encoder
            for loaded in models.values():
                loaded.model.policy.set_training_mode(False)
                if any(loaded.checkpoint.manifest[key] != reference.manifest[key]
                       for key in ("scenario_sha256", "encoder", "actions", "architecture")):
                    raise ValueError("A bancada exige a mesma física, ações, encoder e arquitetura")
            initial = {step: model_state(loaded.model) for step, loaded in models.items()}
            random = rng_state()
            require_partitions(models, INDEPENDENT_SEEDS)
            panel, _ = read_panel(args.panel, models, hashes, poll)
            with np.load(args.panel / "panel.npz", allow_pickle=False) as data:
                vectors = data["vectors"]
            if vectors.shape != (512, *encoder.shape) or any(row["seed"] not in INDEPENDENT_SEEDS for row in panel["rows"]):
                raise ValueError("O painel deve manter os 512 estados V4 na partição independente de origem")
            summary.update(panel=panel["tensor"], scenario_sha256=panel["scenario_sha256"], encoder=encoder.specification(),
                           source_replays=[{"id": t["id"], "decisions": len(t["actions"])} for t in panel["trajectories"]])
            archived, archived_outcomes, archived_edges = archive_parts(args.pilot, hashes, panel)
            new_cases = additional_defense(panel["rows"], vectors, encoder, archived)
            summary["seconds_by_stage"]["setup"] = perf_counter() - started

            stage = perf_counter()
            publish("selection", {"additional": new_cases, "archived_indices": [r["index"] for r in archived]})
            history, settings = load_history(args.evaluations, args.run)
            if settings != read_json(args.pilot / "results.json")["settings"]:
                raise ValueError("As opções do replay divergem da Parte 2")
            primary = {step: models[step] for step in (REFERENCE, REGRESSION)}
            captures = {case.selection["index"]: case for case in
                        restore_panel(panel, archived + new_cases, primary, history, settings, poll)}
            summary["seconds_by_stage"]["restoration"] = perf_counter() - stage

            stage = perf_counter()
            defense = [{**record, "source": "archived"} for record in archived_outcomes["cases"]]
            for row in defense:
                index = row["index"]
                capture = captures[index]
                archived_witness({"before": capture.before, **capture.proof.result()},
                                 archived_outcomes["restorations"][str(index)])
            for row in new_cases:
                capture = captures[row["index"]]
                defense.append({**row, "source": "additional", "outcomes": nine_actions(capture.episode, poll, capture),
                                "restoration": {"before": capture.before, **capture.proof.result()}})
            boundary, edges = boundaries(archived_edges["cases"], captures, encoder, poll)
            controls, physical, coverage = physical_controls(captures, defense, vectors, encoder, poll)
            if any(state_signature(c.episode, rng_copy(c.before_rng)) != c.before for c in captures.values()):
                raise ValueError("Uma ramificação física modificou o estado-fonte")
            publish("labels", {"defense": defense, "boundaries": boundary, "physical_controls": controls, "trials": coverage})
            summary.update(defense_cases=dict(Counter(r["source"] for r in defense)),
                           boundary_cases=dict(Counter(r["sample"] for r in boundary)),
                           physical_control_cases=dict(Counter(r["objective"] for r in controls)))
            summary["seconds_by_stage"]["physical_controls"] = perf_counter() - stage

            stage = perf_counter()
            matrices = {name: None if weights is None else mixing_matrix(*weights) for name, weights in MIXES.items()}
            frozen, crossings, skill, responses, predictions = measure(
                models, vectors, panel, boundary, edges, defense, controls, physical, archived_edges, matrices, poll,
            )
            for name, product in (("frozen-panel", frozen), ("boundaries", crossings),
                                  ("defense", skill), ("physical-response", responses), ("predictions", predictions)):
                publish(name, product)
            summary["seconds_by_stage"]["inference"] = perf_counter() - stage

            stage = perf_counter()
            publish("benchmark", {"checkpoint": REFERENCE, "threads": 1,
                                  "results": benchmark(models[REFERENCE].model.policy, vectors, matrices, poll)})
            summary["seconds_by_stage"]["benchmark"] = perf_counter() - stage
            poll()
            assert_same_rng(random, rng_state())
            if initial != {step: model_state(loaded.model) for step, loaded in models.items()}:
                raise ValueError("Os pesos, Adam ou contadores em memória mudaram")
            if fingerprint(vectors) != panel["tensor"] or any(loaded.model.policy.training for loaded in models.values()):
                raise ValueError("O diagnóstico modificou as entradas originais ou o modo das políticas")
            summary.update(status="completed", exact_identity=True, originals_and_adam_unchanged=True,
                           rng_unchanged=True, archive_boundary_reference_verified=True)
    except (ThermalStop, KeyboardInterrupt) as exc:
        summary.update(status="interrupted", reason=str(exc))
        raise
    except Exception as exc:
        summary.update(status="failed", reason=str(exc), error=type(exc).__name__)
        raise
    finally:
        unchanged = all(Path(p).is_file() and _file_digest(Path(p)) == sha for p, sha in hashes.items())
        summary.update(sources_unchanged=unchanged, seconds=perf_counter() - started, thermal=thermal.summary())
        atomic_json(args.output / "results.json", summary)
    if not unchanged:
        raise ValueError("Uma fonte histórica mudou durante a bancada")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("../../.."))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--evaluations", type=Path, default=EVALUATIONS)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--representation", dest="pilot", type=Path, default=PART2)
    parser.add_argument("--output", required=True, type=Path)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    with guarded(args, parser) as thermal:
        run(args, thermal)


if __name__ == "__main__":
    main()
