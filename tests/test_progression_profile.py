from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from vs_sim import Simulation, load_config, viewer
from vs_sim.config import calibrated_315s_config_path, progression_config_path
from vs_sim.dev import DevelopmentSession
from vs_sim.gems import GemDrop, Gems
from vs_sim.progression import choose_automatic_upgrades, xp_threshold
from vs_sim.rl import Action, SimulationEnv
from vs_sim.validation import DT


@pytest.fixture(scope="module")
def config():
    return load_config(progression_config_path())


def sandbox(config):
    return Simulation(replace(config, waves=(), encounter=None))


@pytest.mark.parametrize("level,xp", [(1, 0), (2, 5), (3, 20), (4, 45), (5, 80), (10, 405), (14, 845)])
def test_cumulative_threshold(level, xp):
    assert xp_threshold(level) == xp


def test_base_parameters_and_level_one_attack_are_preserved(config):
    legacy = load_config(calibrated_315s_config_path())
    assert replace(config, progression=None) == legacy
    original = sandbox(legacy)
    progressed = sandbox(config)
    for sim in (original, progressed):
        sim.step((-1, 0))
    assert progressed.slash.snapshot() == original.slash.snapshot()
    assert progressed.result() == original.result()


def test_one_collection_queues_multiple_choices_and_preserves_overflow(config):
    sim = sandbox(config)
    sim.progression.gems.drop(0, 0, GemDrop(48, "RedGem"))
    sim.step()
    assert sim.t == DT and sim.player.level == 1 and sim.pending_upgrades
    snapshot = sim.snapshot()
    events = sim.combat_events.copy()
    sim.step((1, 1), dt=10)
    assert sim.snapshot() == snapshot and events == sim.combat_events
    with pytest.raises(ValueError, match="indisponível"):
        sim.choose_upgrade("DirectionalProjectile")
    assert sim.snapshot() == snapshot
    choose_automatic_upgrades(sim)
    assert (sim.player.level, sim.player.xp, sim.player.xp_to_next) == (4, 3, 35)
    assert sim.progression.total_xp == sim.progression.collected_xp == 48
    assert sim.progression.granted_xp == sim.progression.gems.available_xp == 0
    assert [entry["level"] for entry in sim.progression.offers] == [2, 3, 4]
    assert all(entry["time"] == DT for entry in sim.progression.selections)
    sim.step()
    assert sim.t == 2 * DT


def test_magnet_starts_attraction_then_moves_then_collects(config):
    sim = sandbox(config)
    gems = sim.progression.gems
    gems.drop(0.31, 0, GemDrop(1, "BlueGem"), (7, "FlyingEnemy03"))
    gem = gems.entities[1]
    sim.step()
    assert not gem.attracted and gem.x == 0.31
    sim.step((1, 0))
    assert gem.attracted and gem.x == 0.31 and gem.origin == (7, "FlyingEnemy03")
    sim.step()
    assert 0 < gem.speed < gems.spec.max_speed and gem.x < 0.31
    assert sim.progression.collected_xp == 0
    sim.advance_ticks((0, 0), 60)
    assert not gems.entities and sim.progression.collected_xp == 1


@pytest.mark.parametrize("policy,chosen", [("oldest", 1), ("nearest", 2)])
def test_consolidation_conserves_xp_independently_of_appearance(config, policy, chosen):
    gems = Gems(replace(config.progression.gems, cap=2, blood_cap=1, consolidation=policy))
    gems.drop(0, 0, GemDrop(1, "BlueGem"))
    gems.drop(3, 0, GemDrop(2, "BlueGem"))
    gems.drop(2.9, 0, GemDrop(26, "RedGem"))
    assert list(gems.entities) == [1, 2]
    assert gems.entities[chosen].appearance == "RedGem"
    assert gems.consolidated == 1
    assert sum(g.xp for g in gems.entities.values()) == gems.generated_xp == gems.available_xp == 29


def test_blood_limit_consolidates_without_discarding_experience(config):
    gems = Gems(replace(config.progression.gems, blood_cap=1))
    gems.drop(0, 0, GemDrop(1, "BloodGem"))
    gems.drop(1, 1, GemDrop(2, "BloodGem"))
    assert len(gems.entities) == 1 and gems.blood_count == 1
    assert gems.entities[1].xp == 3 and gems.entities[1].appearance == "BloodGem"


def test_combat_death_uses_drop_table_and_spatial_removal_does_not(config):
    sim = Simulation(config)
    sim._add_enemy("GroundEnemy02", 0.9, -0.16)
    sim.enemies[0].hp = 0.5
    sim._add_enemy("GroundEnemy02", 30, 0)
    sim.step()
    assert sim.kills == sim.encounter.removed == 1
    gem, = sim.progression.gems.entities.values()
    assert (gem.xp, gem.appearance, gem.origin) == (2, "BlueGem", (1, "GroundEnemy02"))
    assert sim.progression.gems.generated_xp == 2


def test_offers_respect_requirements_caps_and_implemented_equipment(config):
    items = tuple(replace(item, requires=("HorizontalSlash",)) if item.category == "passive" else item
                  for item in config.progression.equipment)
    spec = replace(config.progression, equipment=items, starting_equipment=(), passive_limit=1)
    sim = sandbox(replace(config, progression=spec))
    assert sim.slash is None
    sim.step()
    sim.grant_xp(20)
    option, = sim.pending_upgrades
    assert option.equipment_id == "HorizontalSlash" and option.acquire
    sim.choose_upgrade("HorizontalSlash")
    sim.choose_upgrade("DamageCharm")
    assert sim.slash is sim.progression.inventory["HorizontalSlash"].runtime
    sim.grant_xp(825)
    assert {option.equipment_id for option in sim.pending_upgrades} == {"HorizontalSlash", "DamageCharm"}
    choose_automatic_upgrades(sim)
    assert sim.player.level == 14 and not sim.pending_upgrades
    assert [item.level for item in sim.progression.inventory.values()] == [4, 3]
    assert sim.progression.granted_xp == 845 and sim.progression.collected_xp == 0


def test_upgrade_keeps_in_flight_attack_and_changes_following_attacks(config):
    sim = sandbox(config)
    sim.step()
    attack, = sim.slash.attacks
    timer = sim.slash.next_fire_at
    sim.grant_xp(5)
    sim.choose_upgrade("HorizontalSlash")
    assert sim.slash.attacks == [attack] and attack.damage == 1 and attack.level == 1
    assert sim.slash.next_fire_at == timer
    sim.advance_ticks((0, 0), 81)
    new, = sim.slash.attacks
    assert new.damage == pytest.approx(1.15) and new.level == 2


def test_seeded_options_and_dev_automatic_policy_are_reproducible(config):
    a, b = sandbox(config), sandbox(config)
    for sim in (a, b):
        dev = DevelopmentSession(sim, progression_config_path())
        dev.toggle_auto_upgrades()
        dev.add_xp()
        assert sim.player.level == 2 and not sim.pending_upgrades
        report = dev.report()["samples"][-1]["progression"]
        assert report["xp_granted"] == 5 and report["xp_generated"] == 0
        assert len(report["offers"]) == len(report["selections"]) == 1
    assert a.snapshot() == b.snapshot()
    assert a.rng.getstate() == b.rng.getstate()


def test_agent_adapter_can_observe_gems_and_choose_without_consuming_a_tick(config, monkeypatch):
    sim = sandbox(config)
    monkeypatch.setattr("vs_sim.rl.Simulation", lambda *args, **kwargs: sim)
    env = SimulationEnv(config)
    sim.progression.gems.drop(0, 0, GemDrop(5, "RedGem"))
    assert env.observe().orbs[0].xp == 5
    assert env.step(Action.IDLE).result.time == DT
    assert env.pending_upgrades
    result = env.choose_upgrade(env.pending_upgrades[0].equipment_id).result
    assert (result.time, result.level) == (DT, 2) and not env.pending_upgrades


@pytest.mark.parametrize("input_kind", ["keyboard", "mouse"])
def test_viewer_selects_an_upgrade_and_freezes_frames_while_menu_is_open(config, input_kind, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    sim = sandbox(config)
    sim.grant_xp(5)
    first = sim.pending_upgrades[0]
    monkeypatch.setattr(sys, "argv", ["viewer", "--config", str(progression_config_path())])
    monkeypatch.setattr(viewer, "Simulation", lambda *args, **kwargs: sim)
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda _: 100))
    original = viewer._draw_upgrade_choices
    buttons = []

    def record(*args):
        buttons[:] = original(*args)
        return buttons

    monkeypatch.setattr(viewer, "_draw_upgrade_choices", record)
    frames = iter((0, 1))

    def events():
        if next(frames) == 0:
            return []
        event = (pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1) if input_kind == "keyboard"
                 else pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=buttons[0][0].center))
        return [event, pygame.event.Event(pygame.QUIT)]

    monkeypatch.setattr(pygame.event, "get", events)
    try:
        viewer.main()
    finally:
        pygame.quit()
    assert not sim.pending_upgrades and sim.t == 0
    assert sim.progression.inventory[first.equipment_id].level == first.level
