from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("stable_baselines3")

from scripts import diagnose_survival
from scripts.diagnose_survival_v2 import ELITE, EliteTrace
from scripts.summarize_survival_v2 import _tail, _wave_pair
from scripts.survival_counterfactuals import IMMEDIATE, _classify, _rollout, _scenarios, _segment_clearance
from scripts.survival_interventions import VARIANTS, WaveTrial
from vs_sim.config import experimental_config_path, load_config
from vs_sim.gems import GemDrop
from vs_sim.research.episode import Episode, EpisodeSettings
from vs_sim.rl import Action
from vs_sim.validation import DT


@pytest.fixture
def episode():
    return Episode(load_config(experimental_config_path()), EpisodeSettings(), seed=2101)


def _at_sixty(episode):
    sim = episode.sim
    sim.t = 60
    sim.encounter.starting_pending = False
    sim.encounter.boundary(sim.cfg.waves[1], 120)
    return sim


def test_elite_trace_discriminates_spatial_removal_and_combat(episode):
    sim = _at_sixty(episode)
    control = deepcopy(episode)
    tracked = EliteTrace()
    with tracked.scope(episode):
        sim.encounter.advance(sim, sim.cfg.waves[1])
        elite, = sim.enemies
        sim.player.y = elite.y + sim.encounter.spec.removal.height / 2 + 0.001
        sim.t += DT
        sim.encounter.advance(sim, sim.cfg.waves[1])
    assert elite.kind == ELITE
    assert tracked.result()["status"] == "removed"
    life, = tracked.result()["lives"]
    assert life["spawn"]["time_s"] == 60 and life["last"]["outside_removal"]
    assert life["last"]["hp"] == life["spawn"]["hp"] and life["combat_events"] == []

    original = control.sim
    original.encounter.advance(original, original.cfg.waves[1])
    original.player.y = sim.player.y
    original.t += DT
    original.encounter.advance(original, original.cfg.waves[1])
    assert diagnose_survival._state_hash(control) == diagnose_survival._state_hash(episode)

    combat = Episode(episode.sim.cfg, episode.settings, seed=2101)
    sim = _at_sixty(combat)
    tracked = EliteTrace()
    with tracked.scope(combat):
        sim.encounter.advance(sim, sim.cfg.waves[1])
        elite, = sim.enemies
        attack = SimpleNamespace(id=123, damage=100)
        assert sim.progression.inventory["HorizontalSlash"].runtime._damage(sim, attack, elite, sim.t + DT)
        sim._kill_enemy(elite)
        sim.t += DT
        sim.encounter.advance(sim, sim.cfg.waves[1])
    life, = tracked.result()["lives"]
    assert life["status"] == "killed"
    assert [event["kind"] for event in life["combat_events"]] == ["damage", "enemy_died"]
    assert life["last"]["hp"] == 0


def test_wave_trials_share_boundary_and_apply_only_prescribed_intervention(episode):
    sim = _at_sixty(episode)
    for i in range(15):
        sim._add_enemy("FlyingEnemy03", 3, -2 + i * 0.25)
    sim.player.hp = 52
    source_hash = diagnose_survival._state_hash(episode)
    results = {}
    for name in VARIANTS:
        branch = deepcopy(episode)
        sim = branch.sim
        trial = WaveTrial(branch, name)
        with trial.scope():
            sim.encounter.advance(sim, sim.cfg.waves[1])
            elite = next((e for e in sim.enemies if e.kind == ELITE), None)
            assert (elite is None) == (name == "no_elite")
            if elite is not None:
                assert (elite.removable_at > 315) == (name == "protect_elite")
                assert elite.behavior == "chase"
            assert sim.player.hp == (sim.player.max_hp if name == "restore_hp" else 52)
            for time in (61, 62):
                sim.t = time
                sim.encounter.advance(sim, sim.cfg.waves[1])
        results[name] = trial
    a = results["original"]
    assert all(trial.boundary == a.boundary for trial in results.values())
    assert a.births[0]["kinds"] == {"FlyingEnemy01": 9, "GroundEnemy01": 9}
    assert results["wave1_composition"].births[0]["kinds"] == {"FlyingEnemy03": 18}
    assert [row["kinds"] for row in results["wave1_density"].births] == [{"FlyingEnemy01": 1}, {"GroundEnemy01": 1}]
    assert diagnose_survival._state_hash(episode) == source_hash


def test_window_uses_full_active_time_across_upgrade_and_effective_loss(episode):
    gems = episode.sim.progression.gems
    gems.drop(0, 0, GemDrop(5, "BlueGem"))
    source = diagnose_survival._state_hash(episode)
    row, _ = _rollout(episode, Action.IDLE, (IMMEDIATE, 24), None)
    assert row["first"]["active_s"] == pytest.approx(DT)
    assert row["first"]["upgrades"]
    assert row["windows"]["4"]["elapsed_s"] == pytest.approx(4 * DT)
    assert row["windows"]["4"]["levels_gained"] == 1 and row["windows"]["24"]["xp_collected"] == 5
    assert diagnose_survival._state_hash(episode) == source

    episode.sim.player.hp = 3
    episode.sim._add_enemy("FlyingEnemy01", 0, 0)
    enemy, = episode.sim.enemies
    row, _ = _rollout(episode, Action.IDLE, (IMMEDIATE,), enemy.id)
    metrics = row["windows"]["4"]
    assert metrics["status"] == "earlier_death" and metrics["hp_lost"] == 3
    assert metrics["elapsed_s"] == pytest.approx(DT)
    assert metrics["min_target_gap_u"] < 0
    assert _segment_clearance(-2, 0, 2, 0, 0.5) == -0.5


def test_type_signal_is_separate_from_physics_and_variants_do_not_touch_source(episode):
    sim = episode.sim
    sim._add_enemy("FlyingEnemy01", sim.player.radius + 0.075, 0)
    target, = sim.enemies
    original = diagnose_survival._state_hash(episode)
    scenarios = {name: (factor, variant, excluded) for name, factor, variant, excluded in _scenarios(episode, target.id)}
    assert scenarios["radius_0.136"][2] == "new_overlap"
    factor, variant, _ = scenarios["type_GroundEnemy01"]
    assert factor == "identity_only" and variant.sim.enemies[0].kind == target.kind
    identity = variant.sim.enemies[0]
    assert identity.experimental_id == 7
    assert {k: v for k, v in vars(identity).items() if k != "experimental_id"} == {
        k: v for k, v in vars(target).items() if k != "experimental_id"}
    assert variant.observe()["perception"]["enemies"][0]["type_raw"] == 7
    for action in Action:
        base, _ = _rollout(episode, action, (IMMEDIATE,), target.id)
        altered, _ = _rollout(variant, action, (IMMEDIATE,), target.id)
        assert altered["windows"] == base["windows"]
    assert diagnose_survival._state_hash(episode) == original


def test_counterfactual_reports_xp_tradeoff_and_excludes_invalid_windows():
    costly = {"status": "observed", "hp_lost": 4, "kills": 1, "levels_gained": 1, "xp_collected": 5, "death": False}
    safe = {"status": "observed", "hp_lost": 0, "kills": 0, "levels_gained": 0, "xp_collected": 0,
            "death": False, "min_gap_u": 0.1}
    rows = [{"windows": {"4": costly}}, {"windows": {"4": safe}}]
    outcome = _classify(rows, 0, 4, [0.7, 0.3], True)
    assert outcome["classification"] == "potential_xp_or_level_tradeoff" and outcome["safe_mass"] == 0.3
    assert _classify(rows, 0, 4, [0.7, 0.3], False)["classification"] == "inconclusive"
    assert _wave_pair([{"valid": False}], "no_elite")["n"] == 0
    assert _tail(range(1, 26))["worst10_mean"] == 1.8
