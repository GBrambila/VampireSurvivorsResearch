"""Mede observação e inferência PPO em estados idênticos da física V2."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

limit_numeric_threads()

import numpy as np
import torch

from scripts.verify_geometry_migration import compare
from vs_sim.config import load_config
from vs_sim.research.checkpoint import _file_digest, load_policy
from vs_sim.research.episode import Episode
from vs_sim.research.evaluate import circular_action
from vs_sim.research.experiment import emit_report
from vs_sim.research.geometry_migration import expanded_adam_state, expanded_policy_state
from vs_sim.research.monitoring import writer_lock
from vs_sim.research.observation import ObservationV2
from vs_sim.research.obstacle_migration import global_columns, global_input_weights
from vs_sim.research.policy_panel import policy_outputs
from vs_sim.research.stability import adam_steps, effective_ppo
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, HWiNFOLog, ThermalMonitor
from vs_sim.validation import DT, set_controlled_hp


SEEDS = (1101, 1102, 1103)
PROFILE = Path("config/forest_rl_487s_fidelity_v2.json")


def verify(source, target):
    old, new = source.checkpoint, target.checkpoint
    assert replace(source.experiment, encoder_version=4) == target.experiment
    for name in ("scenario", "scenario_sha256", "timesteps", "training_seed_cursor", "training_execution",
                 "new_transitions", "actions", "experiment_run", "training_progress"):
        assert old.manifest.get(name) == new.manifest.get(name), name
    assert source.model.num_timesteps == target.model.num_timesteps
    assert source.model._n_updates == target.model._n_updates
    legacy, added = global_columns(old.encoder, new.encoder)
    p, q = source.model.policy, target.model.policy
    for expand, actual in ((expanded_policy_state, q.state_dict()), (expanded_adam_state, q.optimizer.state_dict())):
        torch.testing.assert_close(actual, expand(p, q, legacy, select_weights=global_input_weights), rtol=0, atol=0)
    return {
        "timesteps": source.model.num_timesteps, "training_seed_cursor": old.manifest["training_seed_cursor"],
        "ppo_updates": source.model._n_updates, "adam_steps": adam_steps(source.model, check_tensors=True),
        "parameter_counts": [sum(t.numel() for t in model.policy.parameters())
                             for model in (source.model, target.model)],
        "observation_shapes": [old.encoder.shape, new.encoder.shape],
        "global_shapes": [old.encoder.groups["global"].shape, new.encoder.groups["global"].shape],
        "expanded_columns": len(added), "ppo_original": effective_ppo(source.model, source.experiment.ppo),
        "ppo_expanded": effective_ppo(target.model, target.experiment.ppo),
    }


def trajectory(config, policies, seed, poll):
    settings = policies[0].experiment.environment
    episode = Episode(config, settings, seed=seed)
    set_controlled_hp(episode.sim)
    encoders = [loaded.checkpoint.encoder for loaded in policies]
    observers = [ObservationV2(episode.sim, settings.observation, defensive_geometry=True,
                               obstacle_clearance=encoder.obstacle_clearance) for encoder in encoders]
    timings = [dict(observe_s=0.0, encode_s=0.0, actor_s=0.0) for _ in policies]
    samples = [[], []]
    blocked = 0
    physics = 0.0
    enemies = 0
    started = perf_counter()
    while episode.termination is None:
        poll()
        i = episode.decisions
        now = episode.sim.t
        action = (1, 3, 5, 7)[int(now / 40) % 4] if now % 40 < 20 else circular_action(now)
        inferred = [None, None]
        probe = None
        for variant in (i % 2, 1 - i % 2):
            begin = perf_counter()
            raw = observers[variant].observe(i)
            observed = perf_counter()
            vector = encoders[variant].encode(raw)
            encoded = perf_counter()
            inferred[variant] = policies[variant].action(vector)
            after = perf_counter()
            row = timings[variant]
            row["observe_s"] += observed - begin
            row["encode_s"] += encoded - observed
            row["actor_s"] += after - encoded
            if i % 16 == 0:
                samples[variant].append(vector)
            if variant == 1:
                probe = raw["obstacle_clearance"]
        assert inferred[0] == inferred[1], (seed, i, inferred)
        if probe is not None:
            blocked += any(min(probe[group]) < probe["range_u"] for group in ("walls", "player_wall"))
        enemies += len(episode.sim.enemies)
        begin = perf_counter()
        episode.step(action)
        physics += perf_counter() - begin
    wall = perf_counter() - started
    decisions = episode.decisions
    output = [policy_outputs(loaded.model.policy, np.stack(sample), poll)
              for loaded, sample in zip(policies, samples, strict=True)]
    for row in timings:
        row["decisions_per_s_by_phase_sum"] = decisions / (physics + sum(row.values()))
    return {
        "seed": seed, "ticks": episode.ticks, "decisions": decisions, "simulated_s": episode.sim.t,
        "elapsed_both_s": wall, "physics_s": physics, "mean_enemies": enemies / decisions,
        "near_obstacle_decisions": blocked, "termination": episode.termination,
        "timings": dict(zip(("v3", "v4"), timings, strict=True)),
        "equivalence": compare(*output), "all_deterministic_actions_equal": True,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "migrated", "project", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Escolha um destino novo para a medição")
    project = args.project.resolve()
    hwinfo = HWiNFOLog(project / DEFAULT_HWINFO_CSV, ",", "CPU (Tctl/Tdie) [°C]", "%d.%m.%Y %H:%M:%S.%f")
    thermal = ThermalMonitor(None, hwinfo, required=True)
    files = [folder / name for folder in (args.source, args.migrated) for name in ("manifest.json", "model.zip")]
    identity = {path.as_posix(): (_file_digest(path), path.stat().st_mtime_ns) for path in files}
    with writer_lock(project / "runs/rl-fresh-training"):
        thermal.poll()
        policies = load_policy(args.source), load_policy(args.migrated)
        verification = verify(*policies)
        config = load_config(PROFILE)
        rows = []
        for seed in SEEDS:
            result = trajectory(config, policies, seed, thermal.poll)
            rows.append(result)
            print(f"Seed {seed} | {result['decisions']} decisões pareadas | {thermal.current_c:.1f} °C", flush=True)
        thermal.poll()
    assert identity == {path.as_posix(): (_file_digest(path), path.stat().st_mtime_ns) for path in files}
    emit_report({"scenario": PROFILE.as_posix(), "dt": DT, "threads": 1, "controlled_hp": True,
                 "source_files": identity, "migration": verification, "samples": rows,
                 "thermal": thermal.summary()}, args.output)


if __name__ == "__main__":
    main()
