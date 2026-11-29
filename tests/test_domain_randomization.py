from dataclasses import asdict, replace
from itertools import combinations, product
import json
from math import hypot, pi
import os
from pathlib import Path
from statistics import correlation
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vs_sim.attacks import Attack, AttackRectangle
from vs_sim.config import load_config
from vs_sim.research.domain_randomization import (
    DomainRandomization, EnemyPhysics, ORIGINAL_PHYSICS, domain_progress, empty_counts, validate_domain_progress,
)
from vs_sim.research.episode import Episode, EpisodeSettings
from vs_sim.research.geometry import EnemyGeometry
from vs_sim.rl import Action
from vs_sim.spatial import separate_enemies
from vs_sim.validation import DT


ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "config" / "forest_rl_315s.json"
DOMAIN = ROOT / "config" / "rl_domain_randomization_v1.json"


@pytest.fixture
def base():
    return load_config(SCENARIO)


@pytest.fixture
def domain():
    return DomainRandomization.read(DOMAIN)


def test_domain_draws_independent_bounded_and_reproducible_when_reusing_a_seed(domain):
    samples = [domain.sample(1000, 0, 0, i * 125) for i in range(4096)]
    assert samples == [domain.sample(1000, 0, 0, i * 125) for i in range(4096)]
    original = [episode.physics for episode in samples if episode.original]
    varied = [episode.physics for episode in samples if not episode.original]
    assert .47 < len(original) / len(samples) < .53
    assert set(original) == {ORIGINAL_PHYSICS}
    assert len(set(varied)) == len(varied)
    speed, radius = ([getattr(physics, field) for physics in varied]
                     for field in ("speed_multiplier", "radius_multiplier"))
    for values in (speed, radius):
        assert .8 <= min(values) < .802
        assert 1.198 < max(values) <= 1.2
    assert abs(correlation(speed, radius)) < .075
    assert domain.sample(1000, 0, 0, 0) != domain.sample(1000, 32, 0, 0)


@pytest.mark.parametrize("invalid", [
    {"original_probability": float("nan")}, {"speed_range": (1., .8)},
    {"radius_range": (.8, float("inf"))}, {"seed": True}, {"version": 2},
])
def test_domain_rejects_invalid_profiles(domain, invalid):
    with pytest.raises(ValueError):
        replace(domain, **invalid)


def test_disabled_and_original_draw_use_identical_physics_rng_and_observation(base, domain):
    np = pytest.importorskip("numpy")
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE, observation_encoder
    from vs_sim.research.env import ResearchEnv
    from vs_sim.research.experiment import SeedPlan
    from vs_sim.research.training_env import TrainingSeeds

    plan = SeedPlan(1000, 10, (2001,), (3001,))
    settings = EpisodeSettings(horizon_s=8, defense_metrics=True)
    encoder = observation_encoder(GEOMETRY_ARCHITECTURE, 32)
    plain = ResearchEnv(base, settings, encoder=encoder)
    varied = ResearchEnv(base, settings, encoder=encoder)
    wrapped = TrainingSeeds(varied, plan, (range(10),), 0, domain=replace(domain, original_probability=1))
    varied.reset(seed=1000, options={"enemy_physics": EnemyPhysics(.8, 1.2)})
    assert varied.episode.sim.cfg is not base
    varied.reset(seed=1000)
    assert varied.episode.sim.cfg is base
    for seed in (1000, 1001):
        obs, info = wrapped.reset()
        assert info["domain_episode"]["physics"] == asdict(ORIGINAL_PHYSICS)
        assert info["seed"] == seed
        np.testing.assert_array_equal(plain.reset(seed=seed)[0], obs)
        assert plain.episode.sim.cfg is varied.episode.sim.cfg is base
        for i in range(120):
            action = int((i // 20) % len(Action))
            x, reward, done, limit, info = plain.step(action)
            y, other, ended, horizon, logged = wrapped.step(action)
            np.testing.assert_array_equal(x, y)
            assert (reward, done, limit) == (other, ended, horizon)
            assert "domain_episode" not in varied.episode.observe()
            if done or limit:
                assert logged["episode_metrics"].pop("domain_episode")["original"]
                assert info == logged
                break
        a, b = plain.episode.sim, varied.episode.sim
        assert a.snapshot() == b.snapshot()
        assert a.rng.getstate() == b.rng.getstate()
        assert a.progression.rng.getstate() == b.progression.rng.getstate()
        assert a.combat_events == b.combat_events


@pytest.mark.parametrize("speed,radius", product((.8, 1.2), repeat=2))
def test_extremes_scale_spawned_properties_and_keep_existing_rules(base, domain, speed, radius):
    sample = replace(domain, original_probability=0, speed_range=(speed,) * 2,
                     radius_range=(radius,) * 2).sample(1000, 0, 0, 0)
    physics = EnemyPhysics(speed, radius)
    assert not sample.original and sample.physics == physics
    control = Episode(base, EpisodeSettings(), seed=24)
    adjusted = Episode(base, EpisodeSettings(), seed=24, physics=physics)
    a, b = control.sim, adjusted.sim
    assert replace(b.cfg, enemy_types=base.enemy_types) == base
    assert a.player == b.player
    assert a.progression.spec is b.progression.spec
    assert a.progression.inventory.keys() == b.progression.inventory.keys()
    for kind, spec in base.enemy_types.items():
        a._add_enemy(kind, 3., 0.)
        b._add_enemy(kind, 3., 0.)
        expected, actual = a.enemies[-1], b.enemies[-1]
        assert actual.hp == expected.hp
        assert actual.contact_damage == expected.contact_damage
        assert actual.xp == expected.xp
        assert actual.behavior == spec.behavior
        assert actual.speed == pytest.approx(expected.speed * speed)
        assert actual.radius == pytest.approx(expected.radius * radius)
    assert a.rng.getstate() == b.rng.getstate()

    adjusted.reset(24, physics=ORIGINAL_PHYSICS)
    assert adjusted.sim.cfg is base
    assert (adjusted.sim.t, adjusted.sim.player) == (0, control.sim.player)
    adjusted.reset(24, physics=physics)
    control.reset(24)
    births = []
    add_enemy = b._add_enemy

    def record_birth(*args, **kwargs):
        add_enemy(*args, **kwargs)
        enemy = b.enemies[-1]
        births.append((enemy.x, enemy.y, enemy.radius))

    with patch.object(b, "_add_enemy", record_birth):
        for _ in range(4):
            control.step(Action.IDLE)
            adjusted.step(Action.IDLE)
    assert a.encounter.counts() == b.encounter.counts()
    assert a.rng.getstate() == b.rng.getstate()
    assert len(births) == b.encounter.regular_spawned == base.encounter.starting_spawns
    view = b.cfg.viewport
    assert all(abs(x) >= view.width / 2 + r or abs(y) >= view.height / 2 + r for x, y, r in births)

    for event in (event for event in base.encounter.events if event.formation in ("swarm", "encirclement")):
        for ep in (control, adjusted):
            ep.reset(24)
            ep.sim.t = event.time
            ep.sim.encounter.spawn_special(ep.sim, event)
        assert [(e.x, e.y, e.behavior, e._heading, e.removable_at, e.expires_at) for e in a.enemies] == [
            (e.x, e.y, e.behavior, e._heading, e.removable_at, e.expires_at) for e in b.enemies]
        assert len(b.enemies) == event.count

        def penetrations(enemies):
            return [max(0., first.radius + second.radius - hypot(first.x - second.x, first.y - second.y))
                    for first, second in combinations(enemies, 2)]

        initial = sum(penetrations(b.enemies))
        b._update_enemies(DT, (0., 0.), len(b.enemies), 0.)
        assert sum(penetrations(b.enemies)) <= initial + 1e-12
        # O solver distribui sobreposições vizinhas em vez de limitar o pior par a cada iteração.
        for _ in range(29):
            b._update_enemies(DT, (0., 0.), len(b.enemies), 0.)
        assert max(penetrations(b.enemies)) < .006
        assert len({(e.x, e.y) for e in b.enemies}) == event.count


def test_physical_collision_separation_and_weapon_use_effective_radius(base):
    kind = "FastEnemy01"
    radius = base.enemy_types[kind].radius
    outcomes = []
    for multiplier in (.8, 1.2):
        ep = Episode(base, EpisodeSettings(), physics=EnemyPhysics(1., multiplier))
        sim = ep.sim
        sim._add_enemy(kind, sim.player.radius + radius, 0)
        sim.enemies[0].speed = 0  # Isole a geometria do movimento.
        sim._update_enemies(DT, (0., 0.), 1, 0.)
        contact = sim.player.hp < sim.player.max_hp
        ep.reset()
        sim._add_enemy(kind, 3., 0.)
        sim._add_enemy(kind, 3. + 2 * radius, 0.)
        separate_enemies(sim.enemies, sim.player, sim.cfg.separation)
        distance = sim.enemies[1].x - sim.enemies[0].x
        ep.reset()
        sim._add_enemy(kind, 3. + radius, 0.)
        attack = Attack(1, 1, 0., 1., (0., 0.), 1, 1., AttackRectangle(2.5, 0., 1., .2))
        sim.progression.inventory["HorizontalSlash"].runtime._hit(sim, attack, DT)
        outcomes.append((contact, distance, sim.kills))
    assert outcomes[0] == (False, pytest.approx(2 * radius), 0)
    assert outcomes[1][0] and outcomes[1][1] > outcomes[0][1] and outcomes[1][2] == 1


@pytest.mark.parametrize("speed,radius", [(0.8, 0.8), (1.2, 1.2)])
def test_effective_movement_observation_and_geometry_encoding(base, speed, radius):
    np = pytest.importorskip("numpy")
    from vs_sim.research.architecture import GEOMETRY_ARCHITECTURE, observation_encoder

    ep = Episode(base, EpisodeSettings(), physics=EnemyPhysics(speed, radius))
    sim = ep.sim
    sim._add_enemy("FastEnemy01", 2., 0.)
    sim._add_enemy("EliteEnemy02", -2., 0.)
    added = ep.observe()
    ep.step(Action.IDLE)
    after = ep.observe()
    common, = after["perception"]["enemies"]
    priority, = after["perception"]["priority_enemies"]
    for pin, enemy in zip((common, priority), sim.enemies, strict=True):
        assert pin["xy_u"] == [enemy.x, -enemy.y]
        assert pin["body"]["radius_u"] == enemy.radius
        assert pin["velocity_u_s"] == pytest.approx([enemy.desired_velocity[0], -enemy.desired_velocity[1]])
        assert hypot(*pin["velocity_u_s"]) == pytest.approx(base.enemy_types[enemy.kind].speed * speed)
        assert abs(enemy.x) == pytest.approx(2. - enemy.speed * 4 * DT)
    for region in after["perception"]["regions"]:
        enemy = sim.enemies[0 if region["boss_count"] == 0 else 1]
        assert region["speed_u_s"]["mean"] == pytest.approx(enemy.speed, abs=1e-6)
        assert region["footprint_u2"]["mean"] == pytest.approx(pi * enemy.radius ** 2, abs=1e-6)
    encoder = observation_encoder(GEOMETRY_ARCHITECTURE, 32)
    before, vector = encoder.encode(added), encoder.encode(after)
    assert encoder.shape == (6200,)
    assert np.isfinite(vector).all()
    geo = EnemyGeometry(after["perception"]["context"])
    for group, pin in (("common", common), ("priority", priority)):
        initial, row = encoder.view(before, group)[0], encoder.view(vector, group)[0]
        fields = encoder.groups[group].fields
        geometry = geo.values(pin)
        assert geometry[0] == pytest.approx(pin["distance_u"] - sim.player.radius - pin["body"]["radius_u"])
        assert geometry[-1] == pytest.approx(hypot(*pin["velocity_u_s"]))
        for index, ((name, scale), value) in enumerate(zip(fields[-4:], geometry, strict=True), len(fields) - 4):
            assert row[index] == pytest.approx(value / (abs(value) + scale))
            assert row[index + len(fields)] == 1
            assert initial[index + len(fields)] == (name == "clearance_u")
        assert row[-1] == 1 and encoder.view(vector, group)[1, -1] == 0


def test_domain_progress_rejects_divergent_cursors_or_draws(domain):
    counts = empty_counts()
    active = domain.sample(1000, 0, 0, 0)
    kind = "original" if active.original else "varied"
    counts[kind].update(episodes_started=1, transitions=3)
    progress = domain_progress(counts, [asdict(active)])
    execution = dict(n_envs=1, seed_origin_cursor=0, worker_episode_cursors=[1], domain_randomization=progress)
    validate_domain_progress(domain, execution, 1, 3)
    with pytest.raises(ValueError, match="checkpoint"):
        validate_domain_progress(domain, execution, 1, 4)
    progress["worker_episodes"][0]["physics"]["radius_multiplier"] = 999
    with pytest.raises(ValueError, match="checkpoint"):
        validate_domain_progress(domain, execution, 1, 3)


def test_f_is_opt_in_and_inherits_only_the_selected_control(tmp_path, monkeypatch, domain):
    pytest.importorskip("stable_baselines3")
    from scripts import fresh_training_queue as queue
    from vs_sim.config import read_config_data
    from vs_sim.research.experiment import Experiment

    assert queue.DEFAULT_ARMS == ("A", "B", "C")
    assert queue.F_CONTROLS == ("B", "C", "D", "E")
    for control in queue.F_CONTROLS:
        experiment = Experiment.read(queue.ARMS[control][1])
        assert experiment.domain_randomization is None
        assert experiment.ppo.n_envs == 8 and experiment.ppo.policy_seed == 7123
        scenario = read_config_data(SCENARIO)

        def original(path):
            assert path == tmp_path / "runs" / queue.ARMS[control][0] / "checkpoints" / "step-00000000"
            return SimpleNamespace(directory=path, experiment=experiment, manifest={"scenario": scenario,
                "timesteps": 0, "development_evaluation": {"clock_start_step": 0, "timesteps": 0,
                                                          "seeds": experiment.seeds.development}})

        def inspect(path, configured, raw, *, recover_failed):
            assert path == tmp_path / "runs" / queue.F_RUN and raw == scenario and not recover_failed
            assert configured == replace(experiment, domain_randomization=domain)
            return queue.Progress()

        monkeypatch.setattr(queue, "read_checkpoint", original)
        monkeypatch.setattr(queue, "inspect_run", inspect)
        queue.run_queue(tmp_path / "runs", ("F",), 3_000_000, control=control, plan_only=True)
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ValueError, match="exclusivamente"):
        queue.run_queue(tmp_path, ("F",), 3_000_000, plan_only=True)


def test_frozen_panel_is_paired_and_preserves_final_seeds():
    pytest.importorskip("stable_baselines3")
    from scripts.evaluate_domain_randomization import CONDITIONS, plan

    report = plan(tuple(CONDITIONS), ("deterministic", "stochastic"))
    assert len(report["conditions"]) == 13
    assert report["episodes_per_policy"] == 520
    assert report["independent_seeds"] == tuple(range(2101, 2121))
    assert not set(report["reserved_unused"]) & set(report["independent_seeds"])
    assert len(set(CONDITIONS.values())) == 13


def test_playback_restarts_with_same_frozen_physics(base):
    from vs_sim.research.playback import Playback

    policy = SimpleNamespace(config=base, experiment=SimpleNamespace(environment=EpisodeSettings()),
                             action_from_observation=lambda _: Action.EAST)
    playback = Playback(policy, seed=2101, physics=EnemyPhysics(.8, 1.2))
    playback.advance_frame(500)
    snapshot = playback.episode.sim.snapshot()
    playback.restart()
    playback.advance_frame(500)
    assert playback.episode.sim.snapshot() == snapshot
    assert any("velocidade ×0.8 | raio ×1.2" in line for line in playback.hud())


def test_eight_workers_publish_and_resume_domain_counts(tmp_path, domain):
    pytest.importorskip("stable_baselines3")
    from scripts.evaluate_domain_randomization import _episode, _summarize
    from vs_sim.config import read_config_data
    from vs_sim.research.checkpoint import load_policy, read_checkpoint
    from vs_sim.research.experiment import Experiment
    from vs_sim.research.monitoring import read_status
    from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, HWiNFOLog, ThermalMonitor
    from vs_sim.research.train import train
    from vs_sim.research.training_env import WorkerSeeds

    settings = Experiment.read(ROOT / "config" / "rl_ppo_fresh_v2g_xp050_gamma999.json")
    experiment = replace(settings, ppo=replace(settings.ppo, transitions=512),
                         environment=replace(settings.environment, horizon_s=1.),
                         domain_randomization=domain, evaluation_timesteps=(512, 1024))
    run = tmp_path / "dr-smoke"
    scenario = read_config_data(SCENARIO)
    # Usa o mesmo CSV da fila ativa quando o teste roda em um worktree separado.
    csv = Path(os.environ.get("VS_SIM_TEST_HWINFO_CSV", DEFAULT_HWINFO_CSV))
    thermal = ThermalMonitor(None, HWiNFOLog(csv, ",", "CPU (Tctl/Tdie) [°C]", "%d.%m.%Y %H:%M:%S.%f"))
    first = train(scenario, experiment, run, thermal=thermal)
    cp1 = read_checkpoint(Path(first["checkpoint"]))
    second = train(scenario, experiment, run, resume=cp1, thermal=thermal)
    cp2 = read_checkpoint(Path(second["checkpoint"]))
    assert first["stop_reason"] == second["stop_reason"] == "transition_budget"
    assert first["weights_changed"] and second["weights_changed"]
    assert second["policy_sha256_before"] == first["policy_sha256_after"]
    assert (first["timesteps_before"], first["timesteps_after"], second["timesteps_after"]) == (0, 512, 1024)
    cursor = WorkerSeeds.restore(8, cp1.manifest)
    for rank, partition in enumerate(cursor.partitions(experiment.seeds.train_count)):
        indices = [i for block in partition for i in block]
        ordinal = cursor.cursors[rank]
        seed = experiment.seeds.training_seed(indices[ordinal % len(indices)])
        row = next(row for row in second["episodes"] if row["domain_episode"]["worker"] == rank)
        assert row["domain_episode"] == asdict(domain.sample(seed, cursor.origin, rank, ordinal))
    monitor = read_status(run)
    logged = json.loads((run / "development.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    progress = cp2.manifest["training_execution"]["domain_randomization"]
    assert monitor["latest"]["domain_randomization"] == logged["domain_randomization"] == progress
    assert len(progress["worker_episodes"]) == 8
    assert 0 < progress["varied_fraction"]["transitions"] < 1
    assert sum(value["transitions"] for value in progress["counts"].values()) == 1024
    assert all(cp["development_evaluation"]["settings"] == logged["settings"] for cp in (cp1.manifest, cp2.manifest))
    assert all("domain_episode" not in row for row in logged["episodes"])
    loaded = load_policy(cp2.directory)
    assert loaded.model.policy.optimizer.state
    row = _episode(loaded, 2101, "stochastic", EnemyPhysics(.8, 1.2))
    assert row == {**_episode(loaded, 2101, "stochastic", EnemyPhysics(.8, 1.2)),
                   "wall_seconds": row["wall_seconds"]}
    assert _summarize([row])["n"] == 1
