
import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import zlib
import pickle

import numpy as np
import pytest
from stable_baselines3 import PPO

from scripts import ppo_progressive_evaluation as evaluation, ppo_progressive_training as training
from scripts import run_ppo_progressive as entry
from scripts.ppo_confirmation_common import read_json
from scripts.ppo_selective_updates import training_state
from test_ppo_selective_experiment import fixture  # noqa: F401
from vs_sim.research.checkpoint import CONTINUATION_FILE, load_checkpoint_model, read_checkpoint
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.monitoring import atomic_json, read_status, writer_lock
from vs_sim.research.thermal import ThermalStop


def smoke_plan(origin, initial, prior):
    ppo = origin.experiment.ppo
    experiment = prior["source_experiment"]
    return training.json_value({
        "origin": str(origin.directory), "parent_timesteps": origin.manifest["timesteps"],
        "parent_seed_cursor": origin.manifest["training_seed_cursor"], "initial": initial,
        "origin_sha256": {name: entry._file_digest(origin.directory / name) for name in ("manifest.json", "model.zip")},
        "scenario_sha256": origin.manifest["scenario_sha256"], "new_rollouts": 2, "rollout_transitions": ppo.rollout_steps,
        "new_transitions": 2 * ppo.rollout_steps, "epochs": ppo.epochs, "minibatches": 4,
        "effective_ppo": entry.effective_ppo(load_checkpoint_model(origin, training.ProgressivePPO), ppo),
        "experiment": {**experiment, "ppo": {**experiment["ppo"], "transitions": 16}},
        "arms": training.ARMS, "pilots": {}, "publications": [0, 1, 2],
    })


@pytest.mark.parametrize("arm", ["A1", "B2"])
def test_interruption_and_exact_continuation(fixture, tmp_path, arm):
    origin, prior, initial, thermal = fixture
    plan = smoke_plan(origin, initial, prior)
    digest = "a" * 64
    direct, split = tmp_path / "direct", tmp_path / "split"
    train = training.train_arm
    train(direct, arm, origin, plan, digest, thermal, lambda *args: None)

    def pause(*_):
        raise InterruptedError("pausa depois da primeira publicação")

    with pytest.raises(InterruptedError, match="primeira publicação"):
        train(split, arm, origin, plan, digest, thermal, pause)
    assert read_status(split)["status"] == "interrupted"
    frontier = training.verified_checkpoints(split, arm, plan, digest, thermal.poll)
    cp, first = frontier[-1]
    assert first["rollout"] == 1
    assert read_json(split / "first-rollout.json") == first["first_rollout"]
    assert read_status(split)["latest"] == first["reference"]
    wrapper = pickle.loads(zlib.decompress((cp.directory / CONTINUATION_FILE).read_bytes()))
    assert wrapper["windows"].cursor == 8
    assert (wrapper["action_rng"] is not None) == (arm == "B2")

    # Uma queda pode deixar a cauda do log e atrasar a atualização atômica do monitor.
    with (split / "updates.jsonl").open("ab") as stream:
        stream.write(b"incomplete")
    status = read_status(split)
    status["latest"] = frontier[0][1]["reference"]
    atomic_json(split / "monitor.json", status)
    train(split, arm, origin, plan, digest, thermal, lambda *args: None)
    assert read_status(split)["status"] == "completed"
    assert next(split.glob("updates-unpublished-*.jsonl")).read_bytes() == b"incomplete"
    assert (split / "updates.jsonl").read_bytes() == (direct / "updates.jsonl").read_bytes()

    expected = training.verified_checkpoints(direct, arm, plan, digest, thermal.poll)[-1]
    got = training.verified_checkpoints(split, arm, plan, digest, thermal.poll)[-1]
    assert expected[1]["state"] == got[1]["state"]
    assert got[1]["state"]["adam_steps_by_component"] == {key: n + 8 for key, n in initial["adam_steps_by_component"].items()}
    a, b = [load_checkpoint_model(item[0], PPO, force_reset=False) for item in (expected, got)]
    assert training_state(a) == training_state(b)
    np.testing.assert_array_equal(a._last_obs, b._last_obs)
    np.testing.assert_array_equal(a._last_episode_starts, b._last_episode_starts)
    assert training_state(load_checkpoint_model(origin, PPO)) == initial
    pilot = {"checkpoint": str(expected[0].directory), "final": expected[1]["state"],
             "first_rollout": first["first_rollout"]}
    proof = training.verify_prefix(pilot, b, got[0].manifest["training_execution"], first["first_rollout"], thermal)
    assert proof["equivalent"] and all(proof["checks"].values())
    assert not training.verify_prefix(pilot, b, got[0].manifest["training_execution"], {}, thermal)["equivalent"]

    raw = training.read_update_prefix(split / "updates.jsonl", got[1], plan)
    batches = [batch for line in raw.splitlines() for batch in json.loads(line)["minibatches"]]
    cap = .5 if arm == "A1" else np.hypot(.15, .5)
    assert all(row["after"]["global"] <= cap + 1e-6 for row in batches)
    if arm == "B2":
        assert all(row["after"]["actor"] <= .15 + 1e-6 and row["after"]["critic"] <= .5 + 1e-6 for row in batches)

    train(split, arm, origin, plan, digest, thermal, lambda *args: None)
    assert (split / "updates.jsonl").read_bytes() == raw
    cp, _ = got
    with (cp.directory / CONTINUATION_FILE).open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="continuidade ausente ou divergente"):
        read_checkpoint(cp.directory)


def test_two_spawn_workers_restore_observations_rng_and_next_reset(fixture):
    origin, _, _, thermal = fixture
    exp = origin.experiment
    dual = replace(origin, experiment=replace(exp, ppo=replace(exp.ppo, n_envs=2)))
    actions = np.array([0, 1], dtype=np.int64)
    with training.resumed_workers(dual, thermal.poll) as (_, workers, env):
        obs = env.reset()
        for _ in range(4):
            obs, _, done, _ = env.step(actions)
            assert not done.any()
        saved = workers.env_method("continuation_state")
        expected = env.step(actions)
        assert expected[2].all()
        cursor = workers.get_attr("cursor")
        domains = workers.get_attr("domain_episode")
    with training.resumed_workers(dual, thermal.poll) as (_, workers, env):
        restored = [workers.env_method("restore_continuation", value, indices=index)[0]
                    for index, value in enumerate(saved)]
        np.testing.assert_array_equal(restored, obs)
        actual = env.step(actions)
        for left, right in zip(expected[:3], actual[:3], strict=True):
            np.testing.assert_array_equal(left, right)
        assert [row["episode_metrics"] for row in actual[3]] == [row["episode_metrics"] for row in expected[3]]
        assert workers.get_attr("cursor") == cursor
        assert workers.get_attr("domain_episode") == domains


def test_hp_mark_does_not_change_evaluation_trajectory(fixture, monkeypatch):
    origin, _, _, _ = fixture
    monkeypatch.setattr(evaluation, "start_worker", lambda: None)
    selected = {"example": {"checkpoint": str(origin.directory)}}
    task = dict(panel="main", sample="example", mode="stochastic", seed=2101)
    settings = EpisodeSettings(horizon_s=.3, defense_metrics=True, defense_hp_marks_s=(.3,))
    try:
        evaluation.initialize(selected, settings, Event())
        prior = evaluation.measure(task)
        evaluation.initialize(selected, replace(settings, defense_hp_marks_s=(.07, .3)), Event())
        actual = evaluation.measure(task)
        assert actual["defense"]["hp_marks"].keys() > prior["defense"]["hp_marks"].keys()
        for key in ("return", "reward_components", "actions", "full_wall_steps", "partial_wall_steps", "decisions",
                    "xp_collected", "kills", "hp_remaining", "hp_lost", "time_s", "termination"):
            assert actual[key] == prior[key]
    finally:
        evaluation._evaluation = None


def test_stop_never_starts_following_arm(tmp_path, monkeypatch):
    called = []
    thermal = SimpleNamespace(poll=lambda: None, summary=lambda: {"current_c": 90.0})

    def run(path, arm, *args):
        called.append(arm)
        raise ThermalStop(90.0)

    monkeypatch.setattr(entry, "train_arm", run)
    with pytest.raises(ThermalStop):
        entry.train_all(tmp_path, None, None, None, thermal, None)
    assert called == ["A1"]
    state = read_json(tmp_path / "training-status.json")
    assert state["status"] == "interrupted" and state["reason"] == "thermal_limit"


@pytest.mark.parametrize("live", [True, False])
def test_preflight_requires_an_advancing_sensor(monkeypatch, live):
    now = 0.0
    thermal = SimpleNamespace(last_sample_at=1.0)

    def delay(seconds):
        nonlocal now
        now += seconds

    def poll():
        if live and now >= 5.0:
            thermal.last_sample_at = 6.0

    thermal.poll = poll
    monkeypatch.setattr(entry, "perf_counter", lambda: now)
    monkeypatch.setattr(entry, "sleep", delay)
    if live:
        entry.require_live_csv(thermal)
        assert now >= 5.0
    else:
        with pytest.raises(ThermalStop, match="sensor_unavailable"):
            entry.require_live_csv(thermal)


def test_lock_and_explicit_restart_preserve_attempt(tmp_path):
    run = tmp_path / "A1"
    run.mkdir()
    (run / "data").write_bytes(b"unchanged")
    with writer_lock(run), pytest.raises(ValueError, match="escritor"):
        entry.lock_check(tmp_path)
    plan = dict(parent_timesteps=1, new_transitions=2)
    entry.archive_attempt(tmp_path, "A1", plan)
    assert not run.exists()
    assert next((tmp_path / "attempts").glob("A1-*/data")).read_bytes() == b"unchanged"
    training.checkpoint_dir(run, 3).mkdir(parents=True)
    with pytest.raises(ValueError, match="incompleto"):
        entry.archive_attempt(tmp_path, "A1", plan)


def example_episode(task, offset=0.0):
    base = {"return": 1 + offset, "time_s": 10 + offset, "xp_collected": 2, "kills": 1,
            "hp_remaining": 0.0, "hp_lost": 10.0, "decisions": 20, "ticks": 80, "termination": "death",
            "reward_components": {}, "actions": {"IDLE": 5, "UP": 15},
            "full_wall_steps": 2, "partial_wall_steps": 1, "blocked_decisions": 2,
            "defense": {"waves": [{"hp_lost": 10.0}], "hp_marks": {"60": {"unconditional_hp": 0.0}}}}
    return evaluation.episode_row(base, task, [(0, 60)], 487, "fixture", .1)


def test_evaluation_restarts_after_thermal_stop_without_repeating(tmp_path, monkeypatch):
    tasks = dict(list(evaluation.tasks_for("main", "A1-128").items())[:2])
    plan = {"tasks": tasks, "selection": {}, "settings": {}}
    ran = []
    thermal = SimpleNamespace(poll=lambda: None, current_c=55.0, summary=lambda: {"current_c": 55.0})

    def workers(pending, measure, initialize, params, jobs, poll):
        assert jobs == 4
        for task in pending:
            assert task not in ran
            ran.append(task)
            yield example_episode(task)
            if len(ran) == 1:
                raise ThermalStop(90.0)

    monkeypatch.setattr(evaluation, "run_workers", workers)
    with pytest.raises(ThermalStop):
        evaluation.run_evaluation(tmp_path, plan, (), thermal)
    assert len(ran) == read_json(tmp_path / "status.json")["completed_new"] == 1
    evaluation.run_evaluation(tmp_path, plan, (), thermal)
    assert len(ran) == 2
    evaluation.run_evaluation(tmp_path, plan, (), thermal)
    assert len(ran) == 2
    path = next((tmp_path / "episodes").glob("*.json"))
    file = read_json(path)
    file["episode"]["return"] += 1
    atomic_json(path, file)
    with pytest.raises(ValueError, match="Partida publicada incompatível"):
        evaluation.run_evaluation(tmp_path, plan, (), thermal)


def test_evaluation_selection_and_archived_prefix_gate(tmp_path, monkeypatch):
    manifest, model = tmp_path / "manifest.json", tmp_path / "model.zip"
    manifest.write_bytes(b"manifest")
    model.write_bytes(b"model")
    checkpoint = SimpleNamespace(model_path=model, directory=tmp_path)

    def checkpoints(run, arm, *args):
        return [(checkpoint, {"rollout": 41, "prefix": {"equivalent": arm != "B2"}}),
                (checkpoint, {"rollout": 128}), (checkpoint, {"rollout": 256, "reference": {"timesteps": 123}})]

    monkeypatch.setattr(evaluation, "verified_checkpoints", checkpoints)
    monkeypatch.setattr(evaluation, "read_status", lambda _: {"status": "completed", "stop_reason": "transition_budget",
                                                             "latest": {"timesteps": 123}})
    samples = ("origin", *(f"{arm}-041" for arm in training.ARMS))
    archives = {sample: [example_episode(next(iter(evaluation.tasks_for("main", sample).values())))]
                for sample in samples}
    plan, reused = evaluation.evaluation_plan(tmp_path, {"new_rollouts": 256, "evaluation": {"settings": {}}},
                                              "a" * 64, archives, lambda: None)
    tasks = list(plan["tasks"].values())
    assert len(tasks) == 480 and len(plan["selection"]) == 8
    assert sum(t["panel"] == "complementary" for t in tasks) == 160
    assert not {t["seed"] for t in tasks} & set(range(3001, 3011))
    assert [row["sample"] for row in reused] == list(samples[:-1])
    assert all(key == f"{row['panel']}-{row['mode']}-{row['seed']}-{row['sample']}"
               for key, row in plan["tasks"].items())
    assert plan["reused_sha256"] == {row["id"]: evaluation.episode_digest(row) for row in reused}


def test_summary_paired_retention_and_two_stream_aggregation(tmp_path):
    seeds, mode, panel = (2101, 2102), "deterministic", "main"
    offsets = {"origin": 0, "A1-128": 3, "A1-256": 2, "A2-128": 2, "A2-256": 1,
               "B1-128": 3, "B1-256": 4, "B2-128": 2, "B2-256": 5}
    rows = [example_episode(dict(seed=seed, mode=mode, panel=panel, sample=sample), n)
            for seed in seeds for sample, n in offsets.items()]
    report = evaluation.learning_panel(rows, seeds, mode, panel)
    assert report["trajectory"]["A1"]["regression_and_retention"]["return"]["largest_adjacent_drop"] == 1
    assert report["trajectory"]["A1"]["regression_and_retention"]["return"]["fraction_of_best_intermediate_gain_retained"] == 2/3
    assert report["equal_weight_two_streams"]["256"]["paired"]["return"]["mean_ci95"] == [3, 3]
    assert report["equal_weight_two_streams"]["256"]["streams"] == 2
    assert report["paired_by_stream"]["7124-256"]["survival_p10"]["delta"] == 4
    metrics = report["metrics"]["origin"]
    assert metrics["wave_1_damage"]["mean"] == 10
    assert metrics["wave_1_hp_unconditional"]["mean"] == 0
    assert metrics["wave_1_hp_survivors"]["n"] == 0
    assert metrics["pooled_blocks_per_100_commands"] == pytest.approx(13.333333333)
    assert "Retorno médio" in evaluation.markdown({"panels": {panel: {mode: report}}, "new_episodes": 16,
                                                    "reused_episodes": 2})
    path = tmp_path / "curves.png"
    modes = {inference: report for inference in evaluation.INFERENCE_KEYS}
    evaluation.plot_curves({"main": modes, "complementary": modes}, path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_consolidation_writes_report_curves_and_optimizer_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "PANELS", {"main": (2101,), "complementary": (42001,)})
    monkeypatch.setattr(evaluation, "BOOTSTRAP_DRAWS", 20)
    thermal = SimpleNamespace(poll=lambda: None)
    directory = tmp_path / "evaluation"
    (directory / "episodes").mkdir(parents=True)
    tasks, reused = {}, []
    for panel, anchors in evaluation.ANCHORS.items():
        reused.extend(example_episode(task) for task in evaluation.tasks_for(panel, "origin").values())
        for number in anchors:
            for arm in training.ARMS:
                tasks.update(evaluation.tasks_for(panel, f"{arm}-{number:03d}"))
    plan = {"tasks": tasks, "prefix_equivalence": {}}
    atomic_json(directory / "plan.json", plan)
    digest = entry._file_digest(directory / "plan.json")
    for key, task in tasks.items():
        row = example_episode(task, 2 if task["sample"].startswith("B") else 1)
        atomic_json(directory / "episodes" / f"{key}.json",
                    {"plan_sha256": digest, "episode_sha256": evaluation.episode_digest(row), "episode": row})
    atomic_json(directory / "status.json", {"status": "completed", "plan_sha256": digest})
    norms = {"actor": .4, "critic": .3, "global": .5}
    updates = {"sb3": {"approx_kl": .001, "entropy_loss": -1.1, "policy_gradient_loss": -.2,
                       "value_loss": .3, "clip_fraction": .01, "explained_variance": .3},
               "timesteps": 42, "approx_kl": .001, "entropy": 1.1,
               "minibatches": [{"before": norms, "after": norms, "clip_factors": {"actor": 1, "critic": 1}}],
               "weights_delta": {"actor_action_net": {"l2": .01}}, "weights_delta_by_layer": {}}
    monkeypatch.setattr(evaluation, "verified_checkpoints", lambda *args: [(None, {})])
    monkeypatch.setattr(evaluation, "read_update_prefix", lambda *args: (json.dumps(updates) + "\n").encode() * 256)
    evaluation.consolidate(tmp_path, {}, "x" * 64, plan, reused, thermal)
    summary = read_json(directory / "summary.json")
    assert summary["new_episodes"] == 24 and summary["reused_episodes"] == 4
    assert summary["consistency"]["A1"]["consistent"]
    assert summary["optimization"]["A1"]["segments"]["129-256"]["minibatches"] == 128
    assert summary["optimization"]["B2"]["rollouts"][-1]["weight_delta_by_component"]["actor_action_net"]["l2"] == .01
    assert "Atualizações do PPO" in (directory / "REPORT.md").read_text(encoding="utf-8")
    assert (directory / "learning-curves.png").is_file()
