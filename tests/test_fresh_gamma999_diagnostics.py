import json
from dataclasses import replace
import gzip
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("stable_baselines3")

import numpy as np
import torch

from scripts import diagnose_fresh_gamma999 as driver
from scripts import diagnose_survival as survival
from scripts import gamma_survival as analysis
from scripts.diagnose_geometry_panel import _effects
from scripts.summarize_fresh_gamma999 import decompose, shared_states, summarize_damage, summarize_episodes
from scripts.summarize_survival import _rows
from vs_sim.config import experimental_config_path, load_config
from vs_sim.research.encoder import Encoder, GEOMETRY_ENCODER_VERSION
from vs_sim.research.episode import Episode, EpisodeSettings
from vs_sim.rl import Action


class FixedDistribution:
    def __init__(self, action):
        self.probabilities = torch.full((1, len(Action)), 0.005)
        self.probabilities[0, action] = 0.96

    def obs_to_tensor(self, vector):
        return torch.as_tensor(vector).unsqueeze(0), False

    def get_distribution(self, tensor):
        return SimpleNamespace(distribution=torch.distributions.Categorical(probs=self.probabilities))


@pytest.fixture
def controlled(monkeypatch):
    config = load_config(experimental_config_path())
    settings = replace(EpisodeSettings(), horizon_s=1.5, defense_metrics=True)
    encoder = Encoder(version=GEOMETRY_ENCODER_VERSION)
    policies = {name: SimpleNamespace(config=config, experiment=SimpleNamespace(environment=settings),
                                     checkpoint=SimpleNamespace(encoder=encoder),
                                     model=SimpleNamespace(policy=FixedDistribution(action)))
                for name, action in (("B-latest", Action.EAST), ("D-latest", Action.WEST))}

    def episode(config, settings, *, seed):
        ep = Episode(config, settings, seed=seed)
        sim = ep.sim
        sim.enemies.clear()
        sim._add_enemy("FlyingEnemy01", 0, 0)
        enemy, = sim.enemies
        enemy.x = sim.player.radius + enemy.radius + 0.012
        return ep

    monkeypatch.setattr(survival, "Episode", episode)
    monkeypatch.setattr(analysis, "Episode", episode)
    monkeypatch.setattr(analysis, "load_frozen", lambda key: (policies[key], {"weights": key, "adam": key}))
    monkeypatch.setattr(analysis, "_inference_hashes", lambda loaded: next(
        {"weights": name, "adam": name} for name, policy in policies.items() if policy is loaded))
    return policies


def test_full_collection_replay_and_safe_shared_actions(tmp_path, controlled):
    source = tmp_path / "episodes.jsonl.gz"
    output = tmp_path / "branches.jsonl.gz"
    result = analysis.evaluate_batch("B-latest", False, True, (2101,), source)
    rows = _rows(source)
    assert result["episodes"] == len(rows) == 2
    for row in rows:
        standard = survival.collect_episode(controlled["B-latest"], 2101, row["mode"], capture_replays=False)[0]
        assert row["_state_hash"] == standard["_state_hash"]
        assert row["hp_lost"] == sum(w["hp_lost"] for w in row["waves"])
        assert any(c["role"] == "damage" for c in row["cases"])
        assert row["movement"]["1"]["bands"]["close"]["seconds"] > 0
    cohort = summarize_episodes(rows)
    assert cohort["time_s"]["n"] == 2 and cohort["waves"]["1"]["reached_rate"] == 1
    assert cohort["hp"]["30"]["statuses"] == {"missing": 2}

    selected = {analysis.case_key(c) for row in rows for c in row["cases"]}
    assert analysis.replay_batch({name: name for name in controlled}, "B-latest", source,
                                 selected, output)["cases"] == len(selected)
    replays = _rows(output)
    damage = [row for row in replays if row["role"] == "damage"]
    for row in damage:
        assert row["valid_original_replay"]
        assert set(row["classification_by_ticks"]) == {"4", "24", "81"}
        assert len(row["alternatives"]) == 9
        assert "damage_dealt" in row["alternatives"][0]["windows"]["81"]
        assert row["context"]["enemy"]["radius_u"] > 0
    assert summarize_damage(damage, 3)["horizons"]["4"]["valid"] == len(damage)
    general = [row for row in replays if row["role"] == "general"]
    sample = shared_states(general)
    assert sample["valid"] > 0 and "D_minus_B" in sample
    missing = [r for r in general if not r["valid_original_replay"]]
    assert missing and all(r["outcomes"][0]["status"] == "missing" and not r["mixed"] for r in missing)
    assert all(row["population"] > 0 for row in replays)


def test_ablation_edits_only_geometry_for_ordinary_episodes(tmp_path, controlled):
    model = controlled["B-latest"]
    original_infer = survival._infer
    removed_nonzero = False
    captured = []

    def infer(policy, vector, generator):
        captured.append(vector.copy())
        return original_infer(policy, vector, generator)

    encoder = model.checkpoint.encoder
    with patch.object(survival, "_infer", infer):
        full = tmp_path / "full.jsonl.gz"
        ablated = tmp_path / "ablated.jsonl.gz"
        analysis.evaluate_batch("B-latest", False, False, (2101,), full)
        before = captured.copy()
        captured.clear()
        analysis.evaluate_batch("B-latest", True, False, (2101,), ablated)
    columns = analysis.enemy_columns(Encoder(), encoder)[1]
    for a, b in zip(before, captured, strict=True):
        removed_nonzero |= not np.array_equal(a, b)
        np.testing.assert_array_equal(analysis.zero_geometry(a, encoder, columns), b)
    assert removed_nonzero
    assert [r["_state_hash"] for r in _rows(full)] == [r["_state_hash"] for r in _rows(ablated)]


def test_damage_replay_returns_to_original_policy_through_whip_cycle(controlled):
    loaded = controlled["B-latest"]
    _, _, trace, candidates = survival.collect_episode(loaded, 2101, "deterministic", on_decision=lambda *_: None)
    episode = analysis.Episode(loaded.config, loaded.experiment.environment, seed=2101)
    source = survival._state_hash(episode)
    case = {**analysis._pack(candidates[0]), "long": True, "extended": False}
    row = analysis.damage_case(episode, trace, case, loaded)
    assert row["valid_original_replay"]
    assert row["classification_by_ticks"]["81"]["classification"] != "inconclusive"
    west = row["alternatives"][Action.WEST]
    assert west["windows"]["81"]["elapsed_s"] == pytest.approx(1.35)
    assert west["following"] and set(west["following"]) == {Action.EAST}
    assert survival._state_hash(episode) == source


def test_panel_keeps_probability_and_adds_logit_metrics():
    before = {"probs": np.array([[.8, .2]]), "value": np.array([1.]),
              "logits": np.array([[-.2, -1.6]]), "raw_logits": np.array([[0., -1.4]])}
    after = {"probs": np.array([[.1, .9]]), "value": np.array([3.]),
             "logits": np.array([[-2.3, -.1]]), "raw_logits": np.array([[-2.2, 0.]])}
    row = _effects(before, after, np.array([[False, True]]), {"wave1": np.array([0])})["wave1"]
    assert row["absolute_logit_delta"]["mean"] == pytest.approx(1.8)
    assert row["absolute_value_delta"]["mean"] == 2
    assert row["tv"]["mean"] == pytest.approx(.7)
    assert row["argmax_changes"] == 1 and row["safe_mixed"] == 1


def test_decomposition_keeps_rates_and_exposure_distinct():
    left = {"time_s": 6, "bands": {band: {"seconds": 2, "hp_lost": damage}
            for band, damage in zip(analysis.BANDS, (24, 12, 0), strict=True)}}
    right = {"time_s": 6, "bands": {band: {"seconds": s, "hp_lost": loss}
             for band, s, loss in zip(analysis.BANDS, (1, 2, 3), (12, 12, 0), strict=True)}}
    result = decompose(left, right)
    assert result["within_band"] == pytest.approx(0)
    assert result["exposure_mix"] == pytest.approx(-120)
    assert result["total_delta_hp_per_min"] == pytest.approx(-120)


def test_pilot_does_not_repeat_published_cases_in_full_sample(tmp_path):
    episodes = tmp_path / "episodes"
    pilot = tmp_path / "pilot"
    episodes.mkdir()
    pilot.mkdir()
    path = episodes / "B-latest.0.jsonl.gz"
    row = {"seed": 2101, "mode": "deterministic", "wave": 1}
    cases = [{"role": role, "stratum": stratum, "hit": {**row, "i": i}}
             for i, (role, stratum) in enumerate((("damage", "effective_loss"), ("general", "near"),
                                                  ("general", "other")))]
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        survival._append(stream, ({"cases": cases},))
    driver._write(episodes / "stage.json", {"executions": {"B-latest.0": {}}})
    paths = {name: tmp_path / name for name in driver.DETAILED}
    tasks, population = driver._branch_tasks(tmp_path, paths, pilot, pilot=True)
    chosen = tasks["B-latest.0"][3]
    assert chosen == {analysis.case_key(c) for c in cases[:2]}
    with gzip.open(pilot / path.name, "wt", encoding="utf-8") as stream:
        survival._append(stream, ({**row, "condition": "B-latest", "i": i, "role": role}
                                  for _, _, i, role in chosen))
    driver._write(pilot / "stage.json", {})
    tasks, full_population = driver._branch_tasks(tmp_path, paths, tmp_path / "branches", pilot=False)
    assert tasks["B-latest.0"][3] == {analysis.case_key(cases[2])}
    assert full_population == population == {"damage": 1, "general": 2}


@pytest.mark.parametrize("direct_c", (False, True))
def test_run_refuses_active_training_before_starting_workers(tmp_path, monkeypatch, direct_c):
    output = tmp_path / "report"
    output.mkdir()
    (output / "preflight.json").write_text(json.dumps({}), encoding="utf-8")
    arm_c = tmp_path / "C-v2g-xp050"
    arm_c.mkdir()
    monkeypatch.setattr(driver, "RUNS", tmp_path)
    with driver.writer_lock(arm_c if direct_c else tmp_path):
        monkeypatch.setattr("sys.argv", ["diag", "--stage", "episodes", "--output", str(output)])
        with pytest.raises(ValueError, match="já tem um escritor"):
            driver.main()
    assert not (output / "episodes").exists()
