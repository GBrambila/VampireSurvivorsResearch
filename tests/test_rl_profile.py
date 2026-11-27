from dataclasses import replace
import json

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
    options = {"base_profile": base.name, "eligible_passives": []}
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
