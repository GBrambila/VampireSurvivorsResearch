from types import SimpleNamespace

import pytest

pytest.importorskip("stable_baselines3")

import torch

from scripts import diagnose_survival as survival
from scripts.diagnose_fresh_kiting import KitingProbe, _group_motion, _motion
from scripts.summarize_fresh_kiting import _standardized_change, _wave
from vs_sim.attacks import CombatEvent
from vs_sim.config import experimental_config_path, load_config
from vs_sim.gems import GemDrop
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import Episode, EpisodeSettings
from vs_sim.rl import Action


@pytest.fixture
def episode():
    return Episode(load_config(experimental_config_path()), EpisodeSettings(horizon_s=1.5), seed=2101)


def test_probes_preserve_trajectory_and_account_for_all_xp_and_attacks(episode, monkeypatch):
    def reset(config, settings, *, seed):
        ep = Episode(config, settings, seed=seed)
        ep.sim.progression.gems.drop(.02, 0., GemDrop(1, "BlueGem"))
        ep.sim._add_enemy("FlyingEnemy01", .30, 0.)
        return ep

    probabilities = torch.zeros(1, len(Action))
    probabilities[0, Action.EAST] = 1.
    policy = SimpleNamespace(obs_to_tensor=lambda _: (None, False), get_distribution=lambda _: SimpleNamespace(
        distribution=torch.distributions.Categorical(probs=probabilities)))
    loaded = SimpleNamespace(config=episode.sim.cfg, experiment=SimpleNamespace(environment=episode.settings),
                             model=SimpleNamespace(policy=policy), checkpoint=SimpleNamespace(encoder=Encoder()))
    monkeypatch.setattr(survival, "Episode", reset)
    plain = survival.collect_episode(loaded, 2101, "deterministic", capture_replays=False)[0]
    probe = KitingProbe(2101, "deterministic")
    measured, _, trace, candidates = survival.collect_episode(
        loaded, 2101, "deterministic", capture_replays=False, before_decision=probe.before,
        on_decision=probe.after, after_tick=probe.tick)
    assert not candidates and not probe.general
    assert measured["_state_hash"] == plain["_state_hash"]
    measured["kiting"] = probe.result(measured, trace)
    wave = _wave([measured], 1)
    assert wave["xp"] == measured["xp_collected"] > 0
    assert wave["xp_per_min"] == pytest.approx(60 * wave["xp"] / measured["time_s"])
    assert sum(m["attacks"] for m in wave["offense"].values()) == measured["attacks"] > 0
    assert wave["moves"]["approach"]["decisions"] > 0


def test_delayed_attack_uses_motion_and_wave_at_emission(episode):
    sim = episode.sim
    first, second = sim.cfg.waves[:2]
    probe = KitingProbe(2101, "deterministic")
    probe.wave_ids = {first.start: 1, second.start: 2}
    probe.dense = True
    probe.motion = "approach"
    sim.progression.collected_xp = 2
    sim.combat_events.append(CombatEvent("attack_created", 60., attack_id=4))
    probe.tick(sim, 1/60, first)
    probe.motion = "retreat"
    sim.progression.collected_xp = 5
    sim.combat_events.extend((CombatEvent("damage", 60.01, attack_id=4, hp_before=1.5, hp_after=.5),
                              CombatEvent("damage", 60.01, attack_id=4, hp_before=.5, hp_after=0.),
                              CombatEvent("enemy_died", 60.01, attack_id=4)))
    probe.tick(sim, 1/60, second)
    assert probe.offense == {(1, "approach"): {"attacks": 1, "damage": 1.5, "attacks_hitting": 1, "hits": 2, "kills": 1}}
    assert [probe.ticks[wave]["xp"] for wave in (1, 2)] == [2, 3]
    assert dict(probe.dense_runs) == {1: [1/60], 2: [1/60]}


def test_common_entity_ids_and_fixed_centroid_geometry():
    points = {1: (-.5, 0.), 2: (.5, 0.), 3: (0., 0.), 4: (8., 0.)}
    contracted = {1: (-.25, 0.), 2: (.25, 0.), 3: (0., 0.), 5: (-8., 0.)}
    record = _group_motion((0., (1., 0.), points), (1., (0., 1.), contracted))
    assert record["common_enemies"] == 3
    assert record["radius_after_u"] == pytest.approx(record["radius_before_u"] / 2)
    assert record["fixed_centroid_radius_change_u"] == 0.
    assert record["fixed_centroid_turn_deg"] == pytest.approx(90.)
    assert _group_motion((0., (1., 0.), points), (1., (0., 1.), {3: (0., 0.)})) is None
    assert _motion(Action.EAST, True, -.5) == "retreat"
    assert _motion(Action.NORTH, True, .2) == "lateral"
    assert _motion(Action.EAST, False, .9) == "no_local_enemy"


def test_revisit_counts_same_gem_only_once(episode):
    sim = episode.sim
    sim.progression.gems.drop(.4, 0., GemDrop(1, "BlueGem"))
    probe = KitingProbe(2101, "deterministic")

    def move(start, time, x, collected=0):
        row = {"action": Action.EAST, "wave": 1, "start_s": start, "time_s": time, "xp_collected": collected}
        probe.before(episode, row, {})
        sim.player.x = x
        if collected:
            sim.progression.gems.entities.clear()
        probe.after(episode, row, None, None, None, None)

    move(0., .05, 1.01)
    move(1.2, 1.25, .99, collected=1)
    move(1.25, 1.3, .94)
    event, = probe.gem_returns
    assert event["old_gems_available"] == event["old_gems_collected"] == event["xp_in_window"] == 1


def test_standardization_uses_common_support_and_reports_coverage():
    row = lambda seconds, approach: {"seconds": seconds, "approach": approach * seconds,
        "approach_share": approach, "retreat": 0., "retreat_share": 0.}
    first = {"density": {"low": row(90, .5), "high": row(10, .1)}, "kind": {"A": row(100, .5)}}
    last = {"density": {"low": row(10, .5), "high": row(90, .1)}, "kind": {"A": row(40, .5), "B": row(60, .1)}}
    result = _standardized_change(first, last)
    assert result["density"]["approach"]["raw_delta_on_common_support"] == pytest.approx(-.32)
    assert result["density"]["approach"]["standardized_delta"] == 0
    assert result["kind"]["wave2_coverage"] == pytest.approx(.4)
