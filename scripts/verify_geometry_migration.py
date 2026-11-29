"""Valida a função inicial da V2-G no painel arquivado e em partidas pareadas."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from .diagnose_ppo import file_sha256, inference_benchmark, optimizer_sha256, outputs, stats
from .diagnose_survival import MODES, _infer, _state_hash
from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE
from vs_sim.research.checkpoint import load_policy
from vs_sim.research.episode import Episode
from vs_sim.research.experiment import emit_report
from vs_sim.research.geometry_migration import ENEMY_GROUPS, enemy_columns, expanded_adam_state, expanded_policy_state
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args


PANEL = Path("reports/rl-representation-diagnostics")
LEGACY = Path("reports/rl-deep-sets-v2-validation")
ATOL = {"probs": 1e-6, "raw_logits": 8e-6, "logits": 8e-6, "value": 2e-4, "entropy": 3e-6}
RTOL = 2e-6


def expand_vectors(source, geometry, old, new):
    """Recoloca os canais da captura histórica no novo layout, sem reconstruir a física."""
    legacy, added = enemy_columns(old, new)
    slots = sum(old.groups[group].rows for group in ENEMY_GROUPS)
    if source.shape != (len(source), *old.shape) or geometry.shape != (len(source), slots, len(added)):
        raise ValueError("Forma do dataset incompatível com a migração")
    encoded = np.zeros((len(source), *new.shape), dtype=np.float32)
    first = 0
    for group in old.groups:
        left, right = old.view(source, group), new.view(encoded, group)
        if group in ENEMY_GROUPS:
            last = first + left.shape[1]
            right[..., legacy] = left
            right[..., added] = geometry[:, first:last]
            first = last
        else:
            right[:] = left
    if not np.isfinite(encoded).all():
        raise ValueError("Valores não finitos no painel arquivado")
    return encoded


@torch.inference_mode()
def policy_outputs(policy, vectors, poll):
    policy.set_training_mode(False)
    batches = []
    for batch in np.array_split(vectors, 1 + len(vectors) // 128):
        poll()
        actor, critic = policy.extract_features(torch.from_numpy(batch))
        raw = policy.action_net(policy.mlp_extractor.forward_actor(actor))
        dist = torch.distributions.Categorical(logits=raw)
        value = policy.value_net(policy.mlp_extractor.forward_critic(critic)).squeeze(1)
        batches.append((dist.probs, raw, dist.logits, value, dist.entropy()))
    return {name: torch.cat(items).numpy() for name, items in zip(ATOL, zip(*batches, strict=True), strict=True)}


def compare(original, migrated, *, same_actions=True):
    errors = {}
    for name, atol in ATOL.items():
        base, changed = original[name], migrated[name]
        if not np.isfinite(base).all() or not np.isfinite(changed).all():
            raise ValueError(f"Inferência não finita em {name}")
        np.testing.assert_allclose(changed, base, rtol=RTOL, atol=atol, err_msg=name)
        errors[name] = float(np.max(np.abs(changed - base)))
    probs = original["probs"]
    changed = int(np.count_nonzero(probs.argmax(1) != migrated["probs"].argmax(1)))
    if same_actions and changed:
        raise ValueError(f"A equivalência quebrou em {changed} argmax")
    sorted_probs = np.sort(probs, axis=1)
    return {"states": len(probs), "max_absolute_delta": errors, "argmax_changes": changed,
            "min_first_second_probability_gap": float(np.min(sorted_probs[:, -1] - sorted_probs[:, -2]))}


def _read_panel(path, original, migrated, poll):
    with np.load(path, allow_pickle=False) as data:
        observations = data["vector"]
        expanded = expand_vectors(observations, data["geometry"], original.checkpoint.encoder, migrated.checkpoint.encoder)
        rows = [json.loads(line) for line in data["rows"]]
    before = policy_outputs(original.model.policy, observations, poll)
    after = policy_outputs(migrated.model.policy, expanded, poll)
    return observations, expanded, rows, compare(before, after)


def _permutations(migrated, vectors, poll):
    encoder = migrated.checkpoint.encoder
    sample = vectors[::max(1, len(vectors) // 256)].copy()
    empty = np.zeros((1, *encoder.shape), dtype=np.float32)
    sample = np.concatenate((sample, empty))
    altered = sample.copy()
    rng = np.random.default_rng(73022)
    for group in (*ENEMY_GROUPS, "gems"):
        view = encoder.view(altered, group)
        view[:] = view[:, rng.permutation(view.shape[1])]
    return compare(policy_outputs(migrated.model.policy, sample, poll),
                   policy_outputs(migrated.model.policy, altered, poll))


def _pair(original, migrated, seed, mode, matches, inputs, poll):
    old = Episode(original.config, original.experiment.environment, seed=seed)
    new = Episode(migrated.config, migrated.experiment.environment, seed=seed)
    old_rng, new_rng = (None, None) if mode == "deterministic" else (
        torch.Generator(device="cpu").manual_seed(seed), torch.Generator(device="cpu").manual_seed(seed))
    a, b = original.checkpoint.encoder, migrated.checkpoint.encoder
    maximum, reproduced = 0.0, 0
    while old.termination is None:
        i = old.decisions
        if i % 32 == 0:
            poll()
        raw = old.observe()
        x, y = a.encode(raw), b.encode(new.observe())
        if i % 128 == 0 and seed in original.experiment.seeds.development:
            inputs.append(raw)
        if i in matches:
            expect_x, expect_y = matches[i]
            np.testing.assert_array_equal(x, expect_x)
            np.testing.assert_array_equal(y, expect_y)
            reproduced += 1
        u, p = _infer(original.model.policy, x, old_rng)
        v, q = _infer(migrated.model.policy, y, new_rng)
        np.testing.assert_allclose(q, p, atol=ATOL["probs"], rtol=RTOL)
        maximum = max(maximum, float(np.max(np.abs(p - q))))
        if u != v:
            raise ValueError(f"Ação divergente na seed {seed}, {mode}, decisão {i}: {u} × {v}")
        old.step(u)
        new.step(v)
    if (_state_hash(old) != _state_hash(new) or old.metrics() != new.metrics()
            or reproduced != len(matches)
            or (old_rng is not None and not torch.equal(old_rng.get_state(), new_rng.get_state()))):
        raise ValueError(f"Replay divergente na seed {seed}, {mode}")
    return {"seed": seed, "mode": mode, **old.metrics(), "max_probability_delta": maximum,
            "archived_observations_verified": reproduced, "physical_state_sha256": _state_hash(old)}


def verify_parameters(original, migrated):
    source, target = original.model, migrated.model
    parent, child = original.checkpoint, migrated.checkpoint
    expected = replace(original.experiment, ppo=replace(original.experiment.ppo, architecture=GEOMETRY_ARCHITECTURE))
    if migrated.experiment != expected or any(parent.manifest.get(field) != child.manifest.get(field) for field in
                                             ("scenario", "actions", "training_seed_cursor", "training_execution")):
        raise ValueError("Condições do experimento ou cursores mudaram durante a migração")
    legacy, added = enemy_columns(parent.encoder, child.encoder)
    torch.testing.assert_close(target.policy.state_dict(), expanded_policy_state(source.policy, target.policy, legacy),
                               atol=0, rtol=0)
    actual = target.policy.optimizer.state_dict()
    expected_adam = expanded_adam_state(source.policy, target.policy, legacy)
    assert actual["param_groups"] == expected_adam["param_groups"]
    torch.testing.assert_close(actual["state"], expected_adam["state"], atol=0, rtol=0)
    fields = ("num_timesteps", "_n_updates", "seed", "n_envs", "n_steps", "batch_size", "n_epochs", "gamma",
              "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm", "normalize_advantage", "target_kl",
              "use_sde", "sde_sample_freq", "learning_rate", "_stats_window_size", "rollout_buffer_class")
    assert all(getattr(source, name) == getattr(target, name) for name in fields)
    for phase in (0, 0.5, 1):
        assert source.lr_schedule(phase) == target.lr_schedule(phase)
        assert source.clip_range(phase) == target.clip_range(phase)
        assert (None if source.clip_range_vf is None else source.clip_range_vf(phase)) == (
            None if target.clip_range_vf is None else target.clip_range_vf(phase))
    optimizer = {"parameters_with_state": len(actual["state"]),
                 "adam_steps": sorted({int(state["step"].item()) for state in actual["state"].values()}),
                 "groups": [{key: value for key, value in group.items() if key != "params"} for group in actual["param_groups"]],
                 "original_sha256": optimizer_sha256(source), "migrated_sha256": optimizer_sha256(target)}
    return {"tensors_bitwise_equal_after_remapping": True, "optimizer": optimizer,
            "old_columns_in_target": legacy, "new_columns": added, "timesteps": target.num_timesteps,
            "ppo_updates": target._n_updates}


def legacy_regression(path, poll):
    if path is None:
        return {}
    expected = json.loads((path / "before.json").read_bytes())
    with np.load(Path("reports/rl-architecture/before-complete.npz"), allow_pickle=False) as reference:
        vectors = reference["vectors"]
    report = {}
    for label, item in expected.items():
        poll()
        policy = load_policy(Path(item["path"]))
        assert policy.experiment.ppo.architecture == item["architecture"] and policy.checkpoint.encoder.version == 1
        assert optimizer_sha256(policy.model) == item["adam_sha256"]
        assert file_sha256(policy.checkpoint.model_path) == item["model_sha256"]
        assert file_sha256(policy.checkpoint.directory / "manifest.json") == item["manifest_sha256"]
        with np.load(path / f"before-{label}.npz", allow_pickle=False) as reference:
            for key, array in zip(("probs", "logits", "values"), outputs(policy.model.policy, vectors), strict=True):
                np.testing.assert_array_equal(reference[key], array)
        report[label] = {"states": len(vectors), "exact": True}
    return report


def _encoding_latency(original, migrated, inputs, poll):
    timings = {"v2": [], "v2_g": []}
    pairs = tuple(zip(timings, (original.checkpoint.encoder, migrated.checkpoint.encoder), strict=True))
    for _, encoder in pairs:
        for item in inputs:
            encoder.encode(item)
    for repeat in range(12):
        poll()
        for name, encoder in pairs[::1 if repeat % 2 == 0 else -1]:
            start = perf_counter()
            for item in inputs:
                encoder.encode(item)
            timings[name].append((perf_counter() - start) / len(inputs) * 1e6)
    return {"structured_observations": len(inputs), "us_per_observation": {k: stats(v) for k, v in timings.items()}}


def verify(source, destination, panel, legacy, thermal):
    started = perf_counter()
    original, migrated = load_policy(source), load_policy(destination)
    parameter_checks = verify_parameters(original, migrated)
    files = [p for cp in (original.checkpoint, migrated.checkpoint) for p in
             (cp.model_path, cp.directory / "manifest.json")]
    meta = json.loads((panel / "dataset-metadata.json").read_bytes())
    old_hashes = meta["historical_hashes"] | {str(path): file_sha256(path) for path in files}
    old_hashes.update({str(panel / name): item["sha256"] for name, item in meta["files"].items()})
    if any(file_sha256(Path(name)) != expected for name, expected in old_hashes.items()):
        raise ValueError("Um arquivo de referência diverge de seu inventário")

    x, y, rows, main = _read_panel(panel / "dataset.npz", original, migrated, thermal.poll)
    _, _, _, transfer = _read_panel(panel / "dataset-transfer.npz", original, migrated, thermal.poll)
    permutations = _permutations(migrated, y, thermal.poll)
    pairs, inputs = [], []
    for mode in MODES:
        available = [row for row in rows if row["source"] == "v2-latest" and row["mode"] == mode and row["split"] == "external"]
        extra = min(row["seed"] for row in available)
        for seed in (*original.experiment.seeds.development, extra):
            matches = {row["i"]: (x[i], y[i]) for i, row in enumerate(rows) if row["seed"] == seed
                       and row["mode"] == mode and row["source"] == "v2-latest"}
            pairs.append(_pair(original, migrated, seed, mode, matches, inputs, thermal.poll))
    latency = _encoding_latency(original, migrated, inputs, thermal.poll)
    inference = {name: inference_benchmark(policy, vectors, thermal.poll, batches=(1, 4, 8))
                 for name, policy, vectors in (("v2", original, x), ("v2_g", migrated, y))}
    compatible = legacy_regression(legacy, thermal.poll)
    if any(file_sha256(Path(name)) != expected for name, expected in old_hashes.items()):
        raise ValueError("Um arquivo de referência mudou durante a validação")
    return {"source": str(source), "destination": str(destination), "tolerances": {"atol": ATOL, "rtol": RTOL},
            "parameters": parameter_checks, "main_panel": main, "transfer_panel": transfer,
            "permutations_including_empty": permutations, "paired_episodes": pairs, "legacy_regression": compatible,
            "encoding_latency": latency, "inference_latency_and_parameters": inference,
            "unchanged_files": old_hashes, "thermal": thermal.summary(), "wall_seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--migrated", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--legacy-reference", type=Path, default=LEGACY if LEGACY.is_dir() else None)
    parser.add_argument("--output", type=Path, required=True)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use um arquivo novo para o relatório")
    torch.set_num_interop_threads(1)
    thermal = thermal_from_args(args)
    thermal.poll()
    emit_report(verify(args.source, args.migrated, args.panel, args.legacy_reference, thermal), args.output)


if __name__ == "__main__":
    main()
