"""Valida três rollouts da política geométrica em uma run descartável."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from .diagnose_ppo import file_sha256, optimizer_sha256
from .verify_geometry_migration import PANEL, expand_vectors, policy_outputs
from vs_sim.research.checkpoint import load_policy, read_checkpoint
from vs_sim.research.encoder import Encoder
from vs_sim.research.experiment import emit_report
from vs_sim.research.geometry_migration import ENEMY_GROUPS, enemy_columns, enemy_input_weights
from vs_sim.research.monitoring import METRICS_FILE
from vs_sim.research.playback import CheckpointFollower
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args
from vs_sim.research.train import TimedPPO, _weights_sha256, train


def _published_playback(run, seed):
    follower = CheckpointFollower(run, seed=seed)
    deadline = perf_counter() + 15
    try:
        while follower.playback is None and perf_counter() < deadline:
            follower.poll()
            sleep(0.02)
        playback = follower.playback
        if playback is None:
            raise ValueError(f"Falha na reprodução do smoke: {follower.status()}")
        playback.advance_frame(1000)
        return {"seed": seed, "checkpoint": str(playback.checkpoint), "last_action": playback.last_action,
                "game_seconds": playback.episode.sim.t, "hud": playback.hud()}
    finally:
        follower.close()


def run_smoke(validation, run, panel, thermal):
    started = perf_counter()
    start = load_policy(Path(validation["destination"]))
    cp = start.checkpoint
    if not validation["parameters"]["tensors_bitwise_equal_after_remapping"] or (
            cp.manifest["model_sha256"] != file_sha256(cp.model_path)):
        raise ValueError("O smoke exige a validação do checkpoint de partida")
    for name, expected in validation["unchanged_files"].items():
        if file_sha256(Path(name)) != expected:
            raise ValueError(f"Arquivo alterado desde a validação: {name}")
    old = Encoder(cp.experiment.environment.observation.common_limit)
    _, added = enemy_columns(old, cp.encoder)
    records, gradients = [], {}
    original_train = TimedPPO.train

    def remember(name, gradient):
        peak = gradient[:, added].detach().abs().amax(dim=0)
        if not torch.isfinite(peak).all():
            raise ValueError(f"Gradiente não finito em {name}")
        gradients[name] = torch.maximum(gradients.get(name, torch.zeros_like(peak)), peak)

    def instrument(model):
        records.append({"weights": _weights_sha256(model), "adam": optimizer_sha256(model), "updates": model._n_updates})
        with ExitStack() as hooks:
            for name, parameter in enemy_input_weights(model.policy).items():
                hooks.callback(parameter.register_hook(lambda g, name=name: remember(name, g)).remove)
            original_train(model)

    initial = start.model.num_timesteps
    roll = cp.experiment.ppo.rollout_steps
    milestones = tuple(initial + i * roll for i in (1, 2, 3))
    experiment = replace(cp.experiment, evaluation_timesteps=milestones,
                         ppo=replace(cp.experiment.ppo, transitions=2 * roll, wall_seconds=120))
    with patch.object(TimedPPO, "train", instrument):
        first = train(cp.manifest["scenario"], experiment, run, resume=cp, thermal=thermal)
        saved = load_policy(Path(first["checkpoint"]))
        follow = replace(experiment, ppo=replace(experiment.ppo, transitions=roll))
        second = train(cp.manifest["scenario"], follow, run, resume=saved.checkpoint, thermal=thermal)
        restored = load_policy(Path(second["checkpoint"]))
    for slot, item in ((0, start), (2, saved)):
        assert records[slot] == {"weights": _weights_sha256(item.model), "adam": optimizer_sha256(item.model),
                                 "updates": item.model._n_updates}
    assert len(records) == 3 and restored.model.num_timesteps == milestones[-1]
    assert restored.model._n_updates == start.model._n_updates + 3 * experiment.ppo.epochs
    weights = {name: weight[:, added].detach().abs().amax(dim=0)
               for name, weight in enemy_input_weights(restored.model.policy).items()}
    assert len(gradients) == len(weights) == 2
    assert all(torch.isfinite(row).all() and torch.all(row > 0) for row in (*gradients.values(), *weights.values()))
    states = restored.model.policy.optimizer.state_dict()["state"]
    before_states = start.model.policy.optimizer.state_dict()["state"]
    expected_steps = 3 * (roll // experiment.ppo.batch_size) * experiment.ppo.epochs
    assert all(states[key]["step"].item() == state["step"].item() + expected_steps for key, state in before_states.items())
    phases = [json.loads(line) for line in (run / METRICS_FILE).read_bytes().splitlines()]
    assert [(entry["timesteps"], entry["phase"], entry.get("milestones")) for entry in phases] == [
        (initial, "initial", None), (milestones[0], "periodic", [milestones[0]]),
        (milestones[1], "final", [milestones[1]]), (milestones[2], "final", [milestones[2]])]
    with np.load(panel / "dataset.npz", allow_pickle=False) as data:
        vectors = expand_vectors(data["vector"], data["geometry"], old, cp.encoder)
    erased = vectors.copy()
    for group in ENEMY_GROUPS:
        cp.encoder.view(erased, group)[..., added] = 0.0
    model = restored.model.policy
    real = policy_outputs(model, vectors, thermal.poll)
    missing = policy_outputs(model, erased, thermal.poll)
    delta = {name: float(np.max(np.abs(real[name] - missing[name]))) for name in real}
    changes = int(np.count_nonzero(real["probs"].argmax(1) != missing["probs"].argmax(1)))
    assert delta["probs"] > 1e-6 and delta["value"] > 1e-5
    playback = _published_playback(run, experiment.seeds.development[0])
    assert playback["game_seconds"] > 0 and playback["last_action"] is not None
    for name, expected in validation["unchanged_files"].items():
        assert file_sha256(Path(name)) == expected
    return {"checkpoint_start": str(cp.directory), "run": str(run), "first_session": first["session_report"],
            "second_session": second["session_report"], "weights_and_adam_match_at_session_start": True,
            "adams_steps_added_per_tensor": expected_steps, "gradient_max_per_added_column": {
                name: values.tolist() for name, values in gradients.items()},
            "weight_max_per_added_column": {name: values.tolist() for name, values in weights.items()},
            "removing_geometry_after_updates": {"states": len(real["probs"]), "argmax_changes": changes,
                                                "max_absolute_delta": delta},
            "development_steps": [row["timesteps"] for row in phases], "headless_playback": playback,
            "thermal": thermal.summary(), "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--output", type=Path, required=True)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.run.exists() or args.output.exists():
        parser.error("Use uma run e um relatório novos para o smoke")
    torch.set_num_interop_threads(1)
    result = run_smoke(json.loads(args.validation.read_bytes()), args.run, args.panel, thermal_from_args(args))
    emit_report(result, args.output)


if __name__ == "__main__":
    main()
