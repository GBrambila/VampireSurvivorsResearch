import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

import torch

from vs_sim.research.checkpoint import _file_digest, load_policy
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import Episode
from vs_sim.research.transfer import MovementPolicy, defensive_observation
from vs_sim.rl import ACTION_KEYS, Action, discrete_direction


def test_contact_is_separate_from_transform_and_masks_unknown_fields():
    body = {"active": True, "shape": "circle", "radius_u": 0.6, "size_u": [1.2, 1.2]}
    player = {"body": body, "velocity_u_s": [0.5, 0.25]}
    pin = {"xy_u": [3, 4], "distance_u": 5, "body": body, "velocity_u_s": [-0.5, 0.25], "hp": 0}
    observation = {"kind": "ai_observation", "schema_version": 2, "base": {},
                   "perception": {"enemies": [pin, pin], "priority_enemies": [pin], "context": player}}
    contact = {"version": 1, "player": [[10, 20], [0.1, 0.1]],
               "enemies": [[[10.25, 20], [0.2, 0.2]], [[10, 20], [0.2, 0.2]]],
               "priority": [[[10, 20.25], [0.1, 0.2]]]}

    def values(vector, group, row=0):
        fields = encoder.specification()["groups"][group]["fields"]
        names = [entry["name"] for entry in fields]
        vals = encoder.view(vector, group)[row]
        return dict(zip(names, vals[:len(names)])), dict(zip(names, vals[len(names):-1]))

    encoder = Encoder(version=3)
    converted = defensive_observation(observation, contact)
    assert observation["perception"]["context"]["body"]["radius_u"] == 0.6
    assert converted["defensive_xy_u"] == {"enemies": [[0.25, 0], [0, 0]], "priority_enemies": [[0, 0.25]]}
    result = encoder.encode(converted)
    fields, mask = values(result, "common")
    assert fields["x"] == pytest.approx(3 / 7.65)
    assert fields["clearance_u"] == pytest.approx(-1 / 3)
    assert fields["relative_vx"] == -0.5 and fields["relative_vy"] == 0
    assert fields["closing_u_s"] == 0.5
    assert mask["hp"] == mask["relative_vy"] == 1
    _, coincident = values(result, "common", 1)
    assert coincident["closing_u_s"] == 0 and coincident["clearance_u"] == 1
    _, anisotropic = values(result, "priority")
    assert anisotropic["clearance_u"] == anisotropic["radius_u"] == 0
    assert anisotropic["closing_u_s"] == anisotropic["width_u"] == 1
    _, legacy = values(encoder.encode(defensive_observation(observation, None)), "common")
    assert legacy["clearance_u"] == legacy["closing_u_s"] == 0
    assert legacy["relative_vx"] == legacy["radius_u"] == 1

    contact["enemies"] = []
    with pytest.raises(ValueError, match="desalinhadas"):
        defensive_observation(observation, contact)


def test_box_clearance_uses_phaser_half_axes():
    circle = {"active": True, "shape": "circle", "radius_u": 0.1}
    box = {"active": True, "shape": "box", "size_u": [10, 10]}
    pin = {"xy_u": [5, 6], "body": box}
    observation = {"kind": "ai_observation", "schema_version": 2, "base": {},
                   "perception": {"enemies": [pin], "priority_enemies": [], "context": {"body": circle}}}
    contact = {"version": 1, "player": [[0, 0], [0.1, 0.1]],
               "enemies": [[[0.6, 0], [0.3, 0.2]]], "priority": []}
    encoder = Encoder(version=3)
    vector = encoder.encode(defensive_observation(observation, contact))
    names = [entry["name"] for entry in encoder.specification()["groups"]["common"]["fields"]]
    values = encoder.view(vector, "common")[0]
    assert values[names.index("clearance_u")] == pytest.approx(2 / 3)
    assert values[names.index("relative_vx") + len(names)] == 0


def test_action_ids_and_world_directions_match_wasd():
    directions = ((0, 0), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))
    keys = ((), ("D",), ("D", "S"), ("S",), ("S", "A"), ("A",), ("A", "W"), ("W",), ("W", "D"))
    for i, (x, y) in enumerate(directions):
        action = Action(i)
        assert discrete_direction(action) == (x, -y)
        assert MovementPolicy.action_keys[action] == keys[i]


def test_real_checkpoint_matches_official_inference(tmp_path):
    source = os.environ.get("VS_SIM_TRANSFER_TEST_CHECKPOINT")
    if not source:
        pytest.skip("defina VS_SIM_TRANSFER_TEST_CHECKPOINT para um checkpoint defensivo publicado")
    directory = Path(source)
    files = [directory / name for name in ("manifest.json", "model.zip")]
    before = [(_file_digest(path), path.stat().st_mtime_ns) for path in files]
    reference = load_policy(directory)
    runner = MovementPolicy.load(directory)
    random = MovementPolicy.load(directory, stochastic=True, seed=971)
    official_sampler = reference.stochastic_action(971)
    assert runner.policy.device.type == "cpu" and not runner.policy.training
    assert not any(parameter.requires_grad for parameter in runner.policy.parameters())
    assert runner.action_keys == ACTION_KEYS and len(Action) == 9
    episode = Episode(reference.config, reference.experiment.environment, seed=2001,
                      defensive_geometry=True, obstacle_clearance=reference.checkpoint.encoder.obstacle_clearance)
    visited = set()
    for _ in range(100):
        simulated = episode.observe()
        vector = reference.checkpoint.encoder.encode(simulated)
        actor = runner.decide(vector)
        assert actor.action == reference.action_from_observation(simulated)
        assert random.decide(vector).action == official_sampler(vector)
        with torch.inference_mode():
            tensor, _ = reference.model.policy.obs_to_tensor(vector)
            expected = reference.model.policy.get_distribution(tensor).distribution.probs[0].tolist()
        assert actor.probabilities == expected
        visited.add(actor.action)
        episode.step(actor.action)
    assert len(visited) > 1
    assert [(_file_digest(path), path.stat().st_mtime_ns) for path in files] == before

    corrupt = json.loads(files[0].read_bytes())
    corrupt["encoder"]["groups"]["common"]["fields"][0]["scale"] *= 2
    (tmp_path / "manifest.json").write_text(json.dumps(corrupt), encoding="utf-8")
    with pytest.raises(ValueError, match="Layout"):
        MovementPolicy.load(tmp_path)
