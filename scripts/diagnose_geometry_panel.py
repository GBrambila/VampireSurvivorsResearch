"""Compara checkpoints de mesmo orçamento no painel geométrico arquivado."""

import argparse
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from .diagnose_ppo import file_sha256, stats
from .diagnose_representation import _effect
from .diagnose_survival import EPS
from .diagnose_survival_v2 import _inference_hashes
from .representation_dataset import check_partitions, read_panel
from .representation_geometry import GEOMETRY_FIELDS, zero_geometry
from .verify_geometry_migration import PANEL, expand_vectors, policy_outputs
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE, observation_encoder
from vs_sim.research.checkpoint import load_policy
from vs_sim.research.encoder import Encoder
from vs_sim.research.experiment import emit_report
from vs_sim.research.geometry_migration import enemy_columns


def _weights(policy, columns):
    result = {}
    names = (*GEOMETRY_FIELDS, *(f"{field}.valid" for field in GEOMETRY_FIELDS))
    for name, extractor in (("actor", policy.pi_features_extractor), ("critic", policy.vf_features_extractor)):
        weights = extractor.enemy_encoder[0].weight.detach().numpy()[:, columns].astype(np.float64)
        result[name] = {"rms": float(np.sqrt(np.mean(weights ** 2))),
                        "channel_rms": dict(zip(names, np.sqrt(np.mean(weights ** 2, axis=0)).tolist(), strict=True))}
    return result


def _effects(full, ablated, safe, groups):
    other = full if ablated is None else ablated
    logits = np.abs(full["logits"] - other["logits"])
    raw = np.abs(full["raw_logits"] - other["raw_logits"])
    return {key: {**_effect(full["probs"], other["probs"], full["value"], other["value"], safe,
                            np.ones(len(safe), dtype=bool), indices),
                  "absolute_logit_delta": stats(logits[indices].ravel()),
                  "absolute_raw_logit_delta": stats(raw[indices].ravel())}
            for key, indices in groups.items() if len(indices)}


def _recovery(action, safe, parents, groups):
    results = {}
    choices = {mode: (base[parents], variant) for mode, (base, variant) in action.items()}
    rows = np.arange(len(parents))
    needs, good = {}, {}
    for mode, (base, variant) in choices.items():
        needs[mode] = safe[0][parents, base] & ~safe[1][rows, base] & safe[1].any(axis=1)
        good[mode] = safe[1][rows, variant]
    for key, indices in groups.items():
        modes = [(mode, needs[mode], good[mode]) for mode in choices]
        if "ablated" in choices:
            modes.append(("ablated_on_full_cohort", needs["full"], good["ablated"]))
        results[key] = {mode: {"eligible": int(required[indices].sum()),
                               "recovered": int((required & selected)[indices].sum())}
                        for mode, required, selected in modes}
    return results


def _policy_drift(before, after, safe, groups):
    p, q = before["probs"], after["probs"]
    order = np.sort(q, axis=1)
    margins = order[:, -1] - order[:, -2]
    kl = (p.astype(np.float64) * (before["logits"].astype(np.float64) - after["logits"])).sum(1)
    return {name: {**row, "kl_previous_to_current": stats(kl[groups[name]]),
                   "current_top_two_probability_margin": stats(margins[groups[name]])}
            for name, row in _effects(before, after, safe, groups).items()}


def compare_panel(paths, *, poll=lambda: None, panel_dir=PANEL, ordered_drift=False):
    started = perf_counter()
    poll()
    files = (panel_dir / "dataset.npz", panel_dir / "dataset-transfer.npz")
    hashes = {str(path): file_sha256(path) for path in files}
    for path in paths.values():
        for filename in ("manifest.json", "model.zip"):
            hashes[str(path / filename)] = file_sha256(path / filename)
    panels = [read_panel(path) for path in files]
    state_rows, variant_rows = (panel[0] for panel in panels)
    if (len(state_rows), len(variant_rows)) != (4096, 557):
        raise ValueError("Tamanho dos painéis arquivados divergente")
    check_partitions(state_rows, variant_rows)
    source = {row["key"]: i for i, row in enumerate(state_rows)}
    parents = np.asarray([source[row["key"]] for row in variant_rows])
    legacy = Encoder(32)
    expanded = observation_encoder(GEOMETRY_ARCHITECTURE, 32)
    columns = enemy_columns(legacy, expanded)[1]
    setup = []
    for p, (rows, arrays, _) in enumerate(panels):
        safe = (arrays["loss"] <= EPS) & ~arrays["death"]
        risk = np.where(safe.all(1), "all_safe", np.where(safe.any(1), "mixed", "all_danger"))
        np.testing.assert_array_equal(risk, [row["risk"] for row in rows])
        waves = np.asarray([row["wave"] for row in rows])
        groups = {"all": np.arange(len(rows)), **{f"wave{w}": np.flatnonzero(waves == w) for w in (1, 2)}}
        if p:
            factors = np.asarray([row["factor"] for row in rows])
            for factor in sorted(set(factors)):
                groups[factor] = np.flatnonzero(factors == factor)
                for w in (1, 2):
                    groups[f"{factor}/wave{w}"] = np.flatnonzero((factors == factor) & (waves == w))
        base = arrays["vector"]
        full = expand_vectors(base, arrays["geometry"], legacy, expanded)
        setup.append((safe, groups, base, full, zero_geometry(full.copy(), expanded, columns)))

    result = {"source_sha256": hashes, "states": len(state_rows), "variants": len(variant_rows), "models": {}}
    previous = {}
    previous_name = None
    for name, path in paths.items():
        poll()
        loaded = load_policy(path)
        frozen = _inference_hashes(loaded)
        manifest, policy = loaded.checkpoint.manifest, loaded.model.policy
        fields = ("scenario_sha256", "actions") if ordered_drift else ("timesteps", "scenario_sha256", "actions")
        shared = {key: manifest[key] for key in fields}
        if shared != result.setdefault("comparison", shared):
            raise ValueError("O painel exige o mesmo cenário, ações e orçamento em todos os checkpoints")
        geometric = loaded.experiment.ppo.architecture == GEOMETRY_ARCHITECTURE
        layout = expanded if geometric else legacy
        if layout.specification() != loaded.checkpoint.encoder.specification():
            raise ValueError(f"Encoder incompatível com o painel: {path}")
        metrics = {"checkpoint": str(path), "architecture": loaded.experiment.ppo.architecture,
                   "gamma": loaded.experiment.ppo.gamma, "in_memory": frozen,
                   "reward": manifest["experiment"]["environment"]["reward"],
                   "weights": _weights(policy, columns) if geometric else None, "panels": {},
                   "timesteps": manifest["timesteps"]}
        if ordered_drift and previous_name is not None:
            metrics["change_from"] = {"checkpoint": previous_name, "panels": {}}
        actions = {mode: [] for mode in (("full", "ablated") if geometric else ("full",))}
        for panel, (safe, groups, base, full, ablated) in zip(("states", "transfer"), setup, strict=True):
            p = policy_outputs(policy, full if geometric else base, poll)
            q = policy_outputs(policy, ablated, poll) if geometric else None
            if any(not np.isfinite(array).all() for out in (p, q) if out is not None for array in out.values()):
                raise FloatingPointError(f"Inferência não finita: {path}")
            actions["full"].append(p["probs"].argmax(axis=1))
            if q is not None:
                actions["ablated"].append(q["probs"].argmax(axis=1))
            metrics["panels"][panel] = _effects(p, q, safe, groups)
            if ordered_drift:
                if previous_name is not None:
                    metrics["change_from"]["panels"][panel] = _policy_drift(previous[panel], p, safe, groups)
                previous[panel] = p
        metrics["recovery"] = _recovery(actions, [row[0] for row in setup], parents, setup[1][1])
        if _inference_hashes(loaded) != frozen:
            raise ValueError(f"Pesos ou Adam alterados durante a inferência: {path}")
        result["models"][name] = metrics
        previous_name = name
    if hashes != {name: file_sha256(Path(name)) for name in hashes}:
        raise ValueError("Um painel ou checkpoint mudou durante a inferência")
    return {**result, "wall_seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--panel-dir", type=Path, default=PANEL)
    parser.add_argument("--ordered-drift", action="store_true",
                        help="Compara sucessores na ordem informada, inclusive com orçamentos distintos")
    args = parser.parse_args()
    paths = {name: Path(path) for name, path in args.checkpoint}
    if len(paths) < 2 or len(paths) != len(args.checkpoint):
        parser.error("Forneça ao menos dois checkpoints, com nomes únicos")
    emit_report(compare_panel(paths, panel_dir=args.panel_dir, ordered_drift=args.ordered_drift), args.output)


if __name__ == "__main__":
    main()
