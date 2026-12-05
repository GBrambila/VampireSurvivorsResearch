import json
import pickle
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from scripts.diagnose_ppo_late_weighting import rng_signature
from scripts.ppo_curriculum_bank import (DOMAINS, MIXTURE, QUOTAS, load_episode, observation_sha256, open_bank,
                                         validate_bank)
from scripts.ppo_curriculum_evaluation import ARMS, CRITERIA, PAIRS, evaluation, evaluation_plan, success
from scripts.ppo_curriculum_protocol import BANK, excluded_seeds
from scripts.ppo_curriculum_training import (ResetSelection, curriculum_worker, rollout_curriculum, suffix_metrics)
from scripts.ppo_progressive_training import rng_state
from scripts.run_ppo_progressive import OUTPUT as CONTROLS, PARENT, RUN
from scripts.run_ppo_selective_experiment import checkpoint_dir
from scripts.validate_ppo_curriculum import verify_rewards_and_gae
from vs_sim.research.checkpoint import _file_digest, read_checkpoint
from vs_sim.research.episode import hp_potential
from vs_sim.research.train import CpuRolloutBuffer
from vs_sim.research.training_env import WorkerSeeds, _make_env


def test_reset_distribution_is_reproducible_and_rngs_are_separate():
    before = rng_signature(rng_state())
    sampler = ResetSelection(7123, 3)
    control = ResetSelection(7123, 3)
    distinct = ResetSelection(7123, 2)
    draws = Counter()
    for _ in range(30_000):
        choice = sampler.band()
        assert choice == control.band()
        draws[choice] += 1
        if choice != "natural":
            sampler.choose(choice, tuple(range(15)))
    assert all(abs(draws[k] / 30_000 - p / 100) < .01 for k, p in MIXTURE.items())
    assert rng_signature(rng_state()) == before
    fresh = ResetSelection(7123, 3)
    assert [fresh.band() for _ in range(32)] != [distinct.band() for _ in range(32)]


def test_state_cycles_and_selection_resume():
    selection = ResetSelection(7124, 0)
    states = tuple("abcdef")
    first = [selection.choose("120-180", states) for _ in range(3)]
    resumed = pickle.loads(pickle.dumps(selection))
    second = [resumed.choose("120-180", states) for _ in range(3)]
    assert set(first + second) == set(states)
    assert second == [selection.choose("120-180", states) for _ in range(3)]
    for _ in range(20):
        assert selection.band() == resumed.band()
        assert selection.choose("120-180", states) == resumed.choose("120-180", states)


def test_gae_boundaries_and_truncation_bootstrap():
    raw = np.asarray([[1, 1], [3, 3], [2, 4]], dtype=np.float32)
    dones = np.asarray([[True, True], [False, False], [False, True]])
    terminal = np.asarray([[np.nan, 10], [np.nan, np.nan], [np.nan, 5]])
    gamma, lam = .9998, .95
    values = np.asarray([[4, 1], [6, 20], [12, 30]], dtype=np.float32)
    rewards = raw + np.nan_to_num(gamma * terminal).astype(np.float32)
    last = np.asarray([6, 333], dtype=np.float32)
    from gymnasium.spaces import Box, Discrete

    buf = CpuRolloutBuffer(3, Box(-1., 1., (1,)), Discrete(2), device="cpu", n_envs=2,
                           gamma=gamma, gae_lambda=lam)
    for starting, reward, value in zip([[True, False], *dones[:-1]], rewards, values, strict=True):
        buf.add(np.zeros((2, 1)), np.zeros((2, 1)), reward, np.asarray(starting),
                torch.tensor(value), torch.zeros(2))
    buf.compute_returns_and_advantage(torch.tensor(last), dones[-1])
    report = verify_rewards_and_gae(buf, raw, dones, terminal, last, [True, False], gamma, lam)
    assert (report["true_terminals"], report["truncations"]) == (1, 2)
    np.testing.assert_allclose(buf.returns[0], [1, 1 + gamma * 10], rtol=2e-7)
    assert buf.returns[-1, 0] == pytest.approx(2 + gamma * last[0])
    assert buf.returns[-1, 1] == pytest.approx(4 + gamma * 5)
    buf.rewards = raw
    with pytest.raises(AssertionError):
        verify_rewards_and_gae(buf, raw, dones, terminal, last, [True, False], gamma, lam)


def test_wave_exposure_and_advantage_coverage_are_separate_from_resets():
    waves = (SimpleNamespace(start=0, end=300), SimpleNamespace(start=300, end=487))
    table = np.asarray([[[0, 1, 1, 1, 0, 0, 0], [1, 1, 300.05, .1, 1, 2, 3]],
                        [[0, 1, 2, 1, 0, 0, 0], [1, 1, 300.15, .1, 3, 2, 0]]])
    context = np.asarray([[[0, 0], [0, 1]], [[0, 0], [1, 1]]])
    resets = [{"state": "sample", "band": "240-300"}]
    rows = rollout_curriculum(table, np.asarray([[1, 2], [3, -4]]), waves, context, resets, [], .5, .01)
    assert rows["restored_fraction"] == .5
    assert rows["reset_counts"] == {"natural": 0, "restored": 1}
    assert rows["strata"]["restored/randomized/1"]["exposure_s"] == pytest.approx(.05)
    assert rows["strata"]["restored/randomized/2"]["exposure_s"] == pytest.approx(.15)
    assert rows["strata"]["restored/randomized/2"]["advantage"]["mean"] == -4
    assert rows["strata"]["natural/nominal/1"]["episodes"] == 1


def test_suffix_metrics_only_count_new_progress():
    marks = {"60": {"status": "observed_alive", "hp": 100}, "300": {"status": "observed_alive", "hp": 10}}
    episode = SimpleNamespace(sim=SimpleNamespace(progression=SimpleNamespace(
        levels_reached=[{"time": 80, "first": 2, "last": 2}, {"time": 290, "first": 3, "last": 4}])), hp_lost=10)
    total = {"time_s": 300.0, "xp_collected": 110, "xp_total": 105, "kills": 39,
             "upgrades": ["old", "new"], "defense": {"hp_marks": marks, "waves": [
                 {"start_s": 0, "end_s": 240, "hp_lost": 0, "contacts": 0},
                 {"start_s": 240, "end_s": 300, "hp_lost": 10, "contacts": 2}]}}
    row = suffix_metrics(total, episode, {"historical_xp": 100, "historical_kills": 30, "absolute_start_s": 285},
                         (100, 1, 1))
    assert (row["time_s"], row["absolute_time_s"], row["xp_accumulated"], row["xp_collected"]) == (15, 300, 110, 10)
    assert (row["kills"], row["kills_accumulated"], row["xp_per_minute"], row["kills_per_minute"]) == (9, 39, 40, 36)
    assert row["upgrades"] == ["new"] and row["level_times_s"] == {"3": 290, "4": 290}
    assert marks["60"]["unconditional_hp"] is None and marks["300"]["hp"] == 10
    assert row["defense"]["waves"][0]["exposure_s"] is None
    assert row["defense"]["waves"][1]["exposure_s"] == 15


@pytest.fixture(scope="module")
def local_bank():
    if not (BANK / "manifest.json").is_file():
        pytest.skip("Banco histórico local indisponível")
    origin = read_checkpoint(checkpoint_dir(RUN, PARENT))
    digest = _file_digest(BANK / "manifest.json")
    manifest, rows, _ = open_bank(BANK.resolve(), digest)
    return origin, digest, manifest, rows


def test_bank_is_balanced_deduplicated_and_suffix_seeds_are_held_out(local_bank):
    origin, digest, manifest, rows = local_bank
    baseline = json.loads((CONTROLS / "plan.json").read_bytes())
    validate_bank(BANK.resolve(), digest, origin, excluded_seeds(baseline), lambda: None)
    assert set(row["arm"] for row in rows.values()) == {"A1", "A2", "B1", "B2", "C1", "C2"}
    assert not {row["seed"] for row in rows.values()} & set(manifest["suffix_holdout_seeds"])
    for band, quota in QUOTAS.items():
        assert Counter(row["domain"] for row in rows.values() if row["band"] == band) == dict.fromkeys(DOMAINS, quota)


def make_test_worker(origin, rank, wrapper):
    # O teste de instância usa os cursores e a partição de oito workers, sem criar subprocesso.
    from dataclasses import replace

    seeds = WorkerSeeds.restore(8, origin.manifest)
    experiment = replace(origin.experiment, ppo=replace(origin.experiment.ppo, n_envs=1))
    return _make_env(origin.config, experiment, seeds.partitions(experiment.seeds.train_count)[rank],
                     seeds.cursors[rank], False, seeds.origin, rank, wrapper)


def test_fresh_authentic_copies_preserve_rewards_and_natural_seed_cursor(local_bank, monkeypatch):
    origin, digest, _, rows = local_bank
    source = next(row for row in rows.values() if row["hp"] > 20)
    payload = BANK / f"{source['id']}.pkl.zlib"
    before = _file_digest(payload)

    def factory(env):
        return curriculum_worker(env, directory=BANK.resolve(), digest=digest, stream=7123)

    workers = [make_test_worker(origin, rank, factory) for rank in (0, 6)]
    for worker in workers:
        selector = worker.env.env.selection
        monkeypatch.setattr(selector, "band", lambda: source["band"])
        monkeypatch.setattr(selector, "choose", lambda band, available: source["id"])
    cursor = workers[0].env.env.cursor
    shadow = make_test_worker(origin, 0, curriculum_worker)
    rng = rng_signature(rng_state())
    for worker in workers:
        obs, info = worker.reset()
        assert observation_sha256(obs) == source["obs_sha256"]
        assert info["curriculum"]["historical_xp"] == source["xp_collected"]
    assert workers[0].unwrapped.episode.sim is not workers[1].unwrapped.episode.sim
    assert workers[0].env.env.cursor == cursor and rng_signature(rng_state()) == rng
    episode = workers[0].unwrapped.episode
    player = episode.sim.player
    old_phi = hp_potential(player.hp / player.max_hp)
    _, reward, done, truncated, info = workers[0].step(0)
    phi = 0 if done else hp_potential(player.hp / player.max_hp)
    gamma = origin.experiment.ppo.gamma
    assert info["reward_components"]["hp_potential"] == pytest.approx(gamma * phi - old_phi)
    assert reward == pytest.approx(sum(info["reward_components"].values()))
    assert episode.sim.t > source["t_s"] and workers[1].unwrapped.episode.sim.t == source["t_s"]
    assert _file_digest(payload) == before
    assert load_episode(BANK, source).sim.t == source["t_s"]
    monkeypatch.setattr(workers[0].env.env.selection, "band", lambda: "natural")
    trial_obs, trial_info = workers[0].reset()
    natural_obs, natural_info = shadow.reset()
    np.testing.assert_array_equal(trial_obs, natural_obs)
    assert trial_info["domain_episode"] == natural_info["domain_episode"]
    assert workers[0].env.env.cursor == shadow.env.env.cursor == cursor + 1


def test_evaluation_uses_only_natural_starts_and_whole_panels(tmp_path, monkeypatch):
    import scripts.ppo_curriculum_evaluation as module

    directory = tmp_path / "dummy"
    directory.mkdir()
    for name in ("model.zip", "manifest.json"):
        (directory / name).write_bytes(b"fixture")
    checkpoint = SimpleNamespace(directory=directory, model_path=directory / "model.zip")
    monkeypatch.setattr(module, "training_chain",
                        lambda *a, **kw: [(checkpoint, {"rollout": i}) for i in (0, 128, 256)])
    reused = [{"id": f"row{i}"} for i in range(320)]
    plan = evaluation_plan(tmp_path, {"evaluation": {"reserved_unused": list(range(3001, 3011)), "settings": {}}},
                           "a" * 64, reused, lambda: None)
    assert plan["reset"] == "natural" and len(plan["tasks"]) == 240
    assert len(plan["reused_sha256"]) == 320
    assert set(plan["selection"]) == {f"{arm}-{mark}" for arm in ARMS for mark in (128, 256)}
    assert {task["seed"] for task in plan["tasks"].values()} == set(evaluation.PANELS["main"] + evaluation.PANELS["complementary"])


def test_success_requires_offense_and_accepts_missing_phase_only_as_missing():
    keys = {k for name, rule in CRITERIA.items() if isinstance(rule, list) and "decline" in name or
            isinstance(rule, list) and ("gain" in name or "increase" in name) for k in rule}
    mode = "stochastic"
    contrasts = {"paired": {key: {"mean": 0, "n": 20} for key in keys}, "survival_p10": {"delta": 0}}
    contrasts["paired"].update({key: {"mean": 1, "n": 20} for key in ("reach_315", "reach_360")})
    contrasts["paired"].update({key: {"mean": None, "n": 0} for key in CRITERIA["phase_guard"]["no_decline"]})
    panel = {"paired_by_stream": {f"{stream}-256": contrasts for stream, _, _ in PAIRS},
             "trajectory": {arm: {"contrasts": {f"{arm}-256_minus_origin": contrasts,
                                               f"{arm}-256_minus_{arm}-128": contrasts}} for arm in ARMS}}
    consistent = {arm: {"main_by_mode": {mode: {"pass": True}}} for arm in ARMS}
    verdict = success({mode: panel}, consistent)[mode]
    assert verdict["concordant"] and not verdict["offense_phase_complete"]
    contrasts["paired"]["xp_per_minute"]["mean"] = -1
    assert not success({mode: panel}, consistent)[mode]["concordant"]


def test_paired_consolidation_without_running_episodes():
    from scripts.ppo_curriculum_evaluation import REFINEMENT, vectors

    panel, mode = "main", "deterministic"
    seeds = evaluation.PANELS[panel]
    samples = {"origin": 284, "A1-128": 290, "A2-128": 290, "A1-256": 301, "A2-256": 301,
               "D1-128": 311, "D2-128": 311, "D1-256": 368, "D2-256": 368}
    rows = []
    for seed in seeds:
        for sample, seconds in samples.items():
            raw = {"time_s": seconds, "return": seconds / 5, "kills": seconds, "xp_collected": seconds,
                   "hp_remaining": 20, "hp_lost": 40, "termination": "death", "ticks": seconds * 60,
                   "decisions": seconds * 15, "reward_components": {}, "actions": {"IDLE": 0, "UP": seconds * 15},
                   "full_wall_steps": 10, "partial_wall_steps": 20, "blocked_decisions": 30,
                   "defense": {"waves": [{"hp_lost": 10}] * 2, "hp_marks": {"60": {"unconditional_hp": 80},
                                               "120": {"unconditional_hp": 70}}}}
            task = dict(panel=panel, mode=mode, seed=seed, sample=sample)
            row = evaluation.episode_row(raw, task, [(0, 60), (60, 487)], 487, "fixture", .1)
            if sample.startswith("D"):
                row["phase_offense"] = {"early": {"xp": 12, "kills": 20, "exposure_s": 120}}
            rows.append(row)
    summary = evaluation.learning_panel(rows, seeds, mode, panel, arm_pairs=PAIRS, treatment="curriculum",
                                        contrast_key=REFINEMENT, vectorize=vectors)
    delta = summary["paired_by_stream"]["7123-256"]["paired"]
    assert delta["time_s"]["mean_ci95"] == [67.0, 67.0]
    assert delta["reach_360"]["mean"] == 1 and delta["early_xp_per_minute"]["n"] == 0
    consistency = evaluation.consistency({panel: {mode: summary}}, ("A1", "A2", "D1", "D2"))
    assert consistency["D1"]["consistent"]
    assert not success({mode: summary}, consistency)[mode]["offense_phase_complete"]


def test_report_displays_missing_hp_and_suffix_duration(monkeypatch):
    from scripts.ppo_confirmation_common import descriptive
    from scripts.ppo_curriculum_evaluation import markdown

    monkeypatch.setattr(evaluation, "markdown", lambda *args, **kwargs: "")
    metrics = {
        "reach_315": descriptive([0.5]), "reach_360": descriptive([0.25]),
        "hp_60_unconditional": descriptive([]), "hp_120_unconditional": descriptive([0]),
        "xp_per_minute": descriptive([16.5]), "kills_per_minute": descriptive([20]),
    }
    training = {"totals": {"restored_resets": 0}, "suffix_duration_s": descriptive([]),
                "resets_by_band": {"natural": 8}, "restored_transition_fraction": 0,
                "state_uses": {}, "seed_uses": {}}
    result = {"optimization": dict.fromkeys(ARMS, training), "decision": {},
              "panels": {"complementary": {"stochastic": {"metrics": {"origin": metrics}}}}}
    report = markdown(result)
    assert "| complementary / stochastic | origin | 50% / 25% | — / 0.0 | 16.50 / 20.00 |" in report
    assert "| D1 | 0 / 8 | 0.0% | 0 / 0 | indisponível |" in report


def test_code_compatibility_keeps_other_protocol_hashes_frozen():
    from scripts.ppo_curriculum_protocol import compatible_code
    from scripts.ppo_curriculum_report_revision import REPORT_PATCH_HASHES

    approved = "scripts/ppo_curriculum_training.py"
    frozen = {approved: "original", **{path: before for path, (before, _) in REPORT_PATCH_HASHES.items()}}
    patched = {**frozen, **{path: after for path, (_, after) in REPORT_PATCH_HASHES.items()}}
    assert compatible_code(frozen, frozen)
    assert compatible_code(frozen, patched)
    assert not compatible_code(frozen, {**patched, approved: "unrelated_change"})
    assert not compatible_code(frozen, {**patched, next(iter(REPORT_PATCH_HASHES)): "unknown_report_revision"})


def test_authentic_terminals_live(local_bank, monkeypatch):
    """Prova opt-in de até 256 decisões, incluída no orçamento da validação local."""
    import os
    from pathlib import Path

    from scripts.diagnose_ppo_behavior import set_torch_runtime
    from scripts.ppo_curriculum_bank import REPORT
    from scripts.ppo_curriculum_protocol import LATE_RUN, OUTPUT
    from scripts.ppo_progressive_training import ProgressivePPO
    from scripts.run_ppo_late_weighting import strict_thermal
    from scripts.run_ppo_progressive import require_live_csv
    from scripts.validate_ppo_curriculum import RolloutAudit
    from vs_sim.research.checkpoint import load_checkpoint_model
    from vs_sim.research.monitoring import atomic_json, writer_lock
    from vs_sim.research.thermal import DEFAULT_HWINFO_CSV

    if os.environ.get("PPO_CURRICULUM_TERMINAL_PROOF") != "1":
        pytest.skip("Prova térmica de terminais executada separadamente")
    origin, digest, _, rows = local_bank
    proof = REPORT / "terminal-smoke.json"
    assert not proof.exists()
    source = max(rows.values(), key=lambda row: row["t_s"])
    fragile = min((row for row in rows.values() if row["band"] == "300-360"), key=lambda row: row["hp"])
    set_torch_runtime()
    thermal = strict_thermal(Path("../../..") / DEFAULT_HWINFO_CSV)

    def make(rank, row):
        def wrapper(env):
            return curriculum_worker(env, directory=BANK.resolve(), digest=digest, stream=7123)

        instance = make_test_worker(origin, rank, wrapper)
        seeded = instance.env.env
        original_band, original_choose = seeded.selection.band, seeded.selection.choose
        monkeypatch.setattr(seeded.selection, "band", lambda: row["band"] if not seeded.history else original_band())
        monkeypatch.setattr(seeded.selection, "choose",
                            lambda band, options: row["id"] if not seeded.history else original_choose(band, options))
        return instance

    with (writer_lock(Path("../../../runs/rl-fresh-training")), writer_lock(RUN), writer_lock(CONTROLS),
          writer_lock(LATE_RUN), writer_lock(OUTPUT)):
        require_live_csv(thermal)
        vec = DummyVecEnv([lambda: make(0, source), lambda: make(1, fragile)])
        try:
            model = load_checkpoint_model(origin, ProgressivePPO, env=vec)
            model.rollout_buffer = CpuRolloutBuffer(128, model.observation_space, model.action_space, device="cpu",
                                                    gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=2)
            _, callback = model._setup_learn(256, RolloutAudit(thermal.poll), reset_num_timesteps=False)
            assert model.collect_rollouts(vec, callback, model.rollout_buffer, 128)
            atomic_json(proof, {"decisions": 256, "bank_sha256": digest, "initial_states": [source["id"], fragile["id"]],
                                "audit": callback.report, "thermal": thermal.summary()})
            assert callback.report["true_terminals"] + callback.report["truncations"] >= 1
        finally:
            vec.close()
