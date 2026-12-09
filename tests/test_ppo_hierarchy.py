import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import diagnose_ppo_hierarchy as pilot


def test_continuation_counts_actions_from_the_tested_policy(monkeypatch):
    capture = SimpleNamespace(episode=object(), before={})
    policy = SimpleNamespace(predict=lambda obs, deterministic: (np.array(obs), None))

    def replay(state, first, recorded, encoder, poll):
        assert first == 2
        assert pilot.choose_action(recorded, 0, None) == 0
        return {"1": {"complete_decisions": 1, "partial_action": True, "blocked_decisions": 1,
                      "survived_to_deadline": True, "termination": None}}

    monkeypatch.setattr(pilot, "rollout_window", replay)
    monkeypatch.setattr(pilot, "state_signature", lambda *args: {})
    assert pilot.window(capture, 2, policy, None, lambda: None)["1"]["blocked_per_move"] == 1


def test_resumes_verified_publications_without_repeating(tmp_path):
    case = {"id": "bank-1", "obs_sha256": "tensor"}
    binding = {"plan_sha256": "plan", "selection_sha256": "selection"}
    calls = []

    def run(state, name):
        calls.append(name)
        if len(calls) == 2:
            raise InterruptedError
        return dict.fromkeys(("1", "3", "10"), {"hp": 1}), {"physics": "same"}

    plan = {"windows_s": [1, 3, 10]}
    with pytest.raises(InterruptedError):
        pilot.partition_results([case], plan, binding, runner=run, directory=tmp_path)
    result = pilot.partition_results([case], plan, binding, runner=run, directory=tmp_path)
    assert set(result[case["id"]]) == set(pilot.CHECKPOINTS)
    assert calls.count("origin") == 1
    path = tmp_path / "bank-1--origin.json"
    record = json.loads(path.read_bytes())
    record["marks"]["1"]["hp"] = 4
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Publicação incompatível"):
        pilot.partition_results([case], plan, binding, directory=tmp_path)


def test_development_fit_and_paired_verification():
    cases, rows = [], {}
    for i, context in enumerate(pilot.CONTEXTS * 4):
        state = f"state-{i}"
        cases.append({"id": state, "seed": i, "context": context})
        rows[state] = {}
        for policy in pilot.CHECKPOINTS:
            defense, farm = policy == "D1-128", policy == "F2-41"
            damage = 0 if defense or context == "farm" else 5
            experience = 4 if farm and context == "farm" else 0
            value = -damage + experience
            stats = {**dict.fromkeys(pilot.KEYS, 0), "hp_lost": damage, "hp": 100 - damage,
                     "xp_collected": experience, "return": value, "blocked_per_move": None}
            rows[state][policy] = dict.fromkeys(("1", "3", "10"), stats)
    fitted = pilot.fit(cases, rows)
    choice = fitted["rule"]
    assert (choice["defense"], choice["farm"], choice["fixed"]) == ("D1-128", "F2-41", "D1-128")
    assert pilot.judge(cases, rows, choice)["passes"]
    tenth = pilot.contrasts(cases, rows, choice)["10"]
    aggregate = tenth["paired"]["all"]["selector_minus_D1-128"]
    assert aggregate["return"]["mean"] == pytest.approx(4/3)
    assert aggregate["blocked_per_move"]["n"] == 0
    assert len(tenth["states"]) == 12
