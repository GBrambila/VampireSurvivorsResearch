from dataclasses import replace
import json
from pathlib import Path

import pytest

from vs_sim.config import attributes_config_path, experimental_config_path, load_config
from vs_sim.sim import Simulation


def test_experimental_profile_isolates_equipment_and_preserves_mechanics():
    base = load_config(attributes_config_path())
    cfg = load_config(experimental_config_path())
    assert replace(cfg, progression=base.progression) == base
    assert cfg.duration == 315
    sim = Simulation(cfg, seed=4)
    assert sim.player.hp == 120
    assert sim.player.speed == 0.9075
    assert (cfg.viewport.width, cfg.viewport.height) == (8.10, 4.56)
    progression = sim.progression
    assert tuple(progression.inventory) == ("HorizontalSlash",)
    assert progression.spec.active_limit == 1
    assert progression.catalog["HorizontalSlash"].max_level == 8
    assert replace(progression.catalog["HorizontalSlash"].definition, initial_fire_delay=None) == (
        base.progression.equipment[0].definition
    )
    assert set(progression.catalog) == {"HorizontalSlash", "AmountCharm", "ArmorCharm"}
    old = Simulation(base).progression
    assert {"OrbitalProjectile", "DamageAura", "BouncingProjectile"} <= old.catalog.keys()
    for _ in range(7):
        sim.grant_xp(sim.player.xp_to_next)
        assert {option.equipment_id for option in sim.pending_upgrades} == set(progression.catalog)
        sim.choose_upgrade("HorizontalSlash")
    assert progression.inventory["HorizontalSlash"].level == 8
    sim.grant_xp(sim.player.xp_to_next)
    assert {option.equipment_id for option in sim.pending_upgrades} == {"AmountCharm", "ArmorCharm"}


def test_profile_passives_can_be_disabled_and_invalid_names_fail(tmp_path):
    base = attributes_config_path()
    (tmp_path / base.name).write_bytes(base.read_bytes())
    profile = tmp_path / "experiment.json"
    options = {"base_profile": base.name, "eligible_passives": [], "initial_fire_delay_s": 1.35}
    profile.write_text(json.dumps({"experimental_rl": options}), encoding="utf-8")
    assert [item.id for item in load_config(profile).progression.equipment] == ["HorizontalSlash"]
    options["eligible_passives"] = ["OrbitalProjectile"]
    profile.write_text(json.dumps({"experimental_rl": options}), encoding="utf-8")
    with pytest.raises(ValueError, match="eligible_passives"):
        load_config(profile)


def test_packaged_experiment_matches_checkout():
    config = experimental_config_path()
    packaged = config.parent.parent / "src/vs_sim/data" / config.name
    assert json.loads(config.read_bytes()) == json.loads(packaged.read_bytes())


def test_experimental_first_fire_and_upgrade_rearm_use_separate_rules():
    sim = Simulation(load_config(experimental_config_path()))
    sim.advance_ticks((0, 0), 80)
    assert sim.slash.attacks == []
    sim.advance_ticks((0, 0), 1)
    first, = sim.slash.attacks
    assert first.created_at == pytest.approx(1.35)
    assert first.expires_at - first.created_at == pytest.approx(0.216)
    assert sim.slash.next_fire_at == pytest.approx(2.7)
    sim.grant_xp(5)
    sim.choose_upgrade("HorizontalSlash")
    assert sim.slash.next_fire_at is None
    sim.advance_ticks((-1, 0), 1)
    upgraded = [attack for attack in sim.slash.attacks if attack.level == 2]
    assert [(attack.created_at, attack.side) for attack in upgraded] == [(sim.t, -1)]
    assert sim.slash.next_fire_at == pytest.approx(sim.t + 1.35)


def test_controlled_rl_episode_covers_all_waves_and_terminates_at_315s():
    np = pytest.importorskip("numpy")
    pytest.importorskip("jsonschema")
    from vs_sim.research.audit import _validator
    from vs_sim.research.encoder import Encoder
    from vs_sim.research.episode import Episode
    from vs_sim.research.evaluate import circular_action
    from vs_sim.research.experiment import Experiment
    from vs_sim.validation import set_controlled_hp

    config = load_config(experimental_config_path())
    experiment = Experiment.read(Path(__file__).resolve().parents[1] / "config/rl_ppo_315s_xp050.json")
    episode = Episode(config, experiment.environment, seed=2001)
    sim = episode.sim
    assert sim.player.hp == 120
    set_controlled_hp(sim)
    encoder = Encoder(episode.settings.observation.common_limit)
    validator = _validator(Path(__file__).parent / "fixtures/observation_contract")
    boundaries = sorted({0, config.duration, *(wave.start for wave in config.waves),
                         *(event.time for event in config.encounter.events)})
    waves = set()
    while True:
        if (wave := sim.wave_at()) is not None:
            waves.add(wave.start)
        if boundaries and sim.t >= boundaries[0] - 1e-9:
            boundary = boundaries.pop(0)
            observation = episode.observe()
            validator.validate(observation)
            encoded = encoder.encode(observation)
            assert encoded.shape == (5816,) and np.isfinite(encoded).all()
            assert observation["base"]["time"]["phase_s"] == boundary
            assert observation["base"]["player"]["xp"] == sim.progression.total_xp
            assert observation["base"]["player"]["level"] == sim.player.level
            slash = sim.progression.inventory["HorizontalSlash"]
            assert observation["perception"]["context"]["weapons"][0]["level"] == slash.level
            assert sim.encounter.executed == [event for event in config.encounter.events if event.time <= sim.t]
        if episode.termination is not None:
            break
        _, terminated, truncated, info = episode.step(circular_action(sim.t))
        assert not truncated
        assert terminated == (sim.t == config.duration)

    assert not boundaries and waves == {wave.start for wave in config.waves}
    assert sim.victory and sim.t == 315 and episode.ticks == 18900
    assert info["episode_metrics"]["reached_horizon"] and episode.termination == "scenario_end"
    assert sim.encounter.special_spawned == 303 and sim.encounter.next_event is None
    assert sim.progression.gems.generated_xp == sim.progression.collected_xp + sim.progression.gems.available_xp
    assert sim.progression.granted_xp == 0 and sim.progression.collected_xp > 0 and sim.player.level > 1
    assert set(sim.progression.inventory) <= {"HorizontalSlash", "AmountCharm", "ArmorCharm"}
    assert sim.progression.inventory["HorizontalSlash"].level > 1
