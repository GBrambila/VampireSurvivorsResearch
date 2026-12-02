from dataclasses import asdict
from pathlib import Path

import pytest

from vs_sim.config import load_config, parse_config, read_config_data
from vs_sim.sim import Simulation


CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="module")
def profile():
    return load_config(CONFIG / "forest_rl_487s_relocation_v1.json")


@pytest.mark.parametrize("kind,axis", [("EliteEnemy01", "x"), ("EliteEnemy02", "y")])
def test_boss_relocates_once_after_despawn_boundary_with_same_state(profile, kind, axis):
    def run():
        sim = Simulation(profile, seed=19)
        sim.player.x, sim.player.y = 3.0, -2.0
        sim._add_enemy(kind, sim.player.x, sim.player.y, special=True)
        enemy, = sim.enemies
        enemy.hp -= 2
        enemy.touch_cd = .07
        enemy.desired_velocity = (.2, -.1)
        enemy.applied_velocity = (.12, 0)
        removal, inner, outer = profile.encounter.removal, profile.encounter.inner, profile.encounter.outer
        edge = (removal.width if axis == "x" else removal.height) / 2
        setattr(enemy, axis, getattr(sim.player, axis) + edge - .001)
        identity = sim.next_enemy_id
        original = asdict(enemy)
        encounter = sim.encounter
        counts = encounter.counts()
        rng_state = sim.rng.getstate()
        encounter._remove_distant(sim)
        assert asdict(enemy) == original and encounter.counts() == counts
        assert sim.rng.getstate() == rng_state

        setattr(enemy, axis, getattr(sim.player, axis) + edge + .001)
        encounter._remove_distant(sim)
        assert len(sim.enemies) == 1 and sim.enemies[0] is enemy
        assert asdict(enemy) == {**original, "x": enemy.x, "y": enemy.y}
        dx, dy = abs(enemy.x - sim.player.x), abs(enemy.y - sim.player.y)
        assert dx <= outer.width / 2 and dy <= outer.height / 2
        assert dx >= inner.width / 2 or dy >= inner.height / 2
        assert dx >= profile.viewport.width / 2 + enemy.radius or dy >= profile.viewport.height / 2 + enemy.radius
        assert encounter.counts() == {**counts, "relocated": 1}
        assert sim.next_enemy_id == identity and not sim.combat_events and sim.kills == 0
        assert sim.progression.collected_xp == 0 and not sim.progression.gems.entities
        encounter._remove_distant(sim)
        assert encounter.relocated == 1 and encounter.removed == 0
        return sim.snapshot(), sim.rng.getstate()

    assert run() == run()


def test_relocation_keeps_despawn_and_formation_rules(profile):
    sim = Simulation(profile, seed=42)
    x = profile.encounter.removal.width
    sim._add_enemy("GroundEnemy02", x, 0)  # O registro nativo não sustenta preservar todos os indivíduos.
    sim._add_enemy("EliteEnemy01Late", x, 0, special=True, removable_at=profile.duration)
    sim._add_enemy("EliteEnemy01", x, -2, special=True, removable_at=.25)
    sim._add_enemy("EliteEnemy02", x, 2, special=True, expires_at=.25)
    sim._add_enemy("SwarmEnemy01", x, 0, special=True, heading_degrees=0, expires_at=.5)
    encounter = sim.encounter
    encounter._remove_distant(sim)
    assert [enemy.id for enemy in sim.enemies] == [2, 3, 4, 5]
    assert encounter.removed == 1 and encounter.relocated == 0
    sim.t = .25
    encounter._remove_distant(sim)
    assert [enemy.id for enemy in sim.enemies] == [2, 3, 5]
    assert encounter.removed == 2 and encounter.relocated == 1
    sim.t = .5
    encounter._remove_distant(sim)
    assert [enemy.id for enemy in sim.enemies] == [2, 3]
    assert encounter.removed == 3 and encounter.relocated == 1


def test_same_boss_is_removed_in_original_profile(profile):
    sim = Simulation(load_config(CONFIG / "forest_rl_487s_v1.json"), seed=19)
    sim._add_enemy("EliteEnemy01", profile.encounter.removal.width, 0, special=True)
    rng_state = sim.rng.getstate()
    sim.encounter._remove_distant(sim)
    assert not sim.enemies and sim.rng.getstate() == rng_state
    assert sim.encounter.removed == 1 and "relocated" not in sim.encounter.counts()


def test_relocation_profile_is_independent_and_validated():
    legacy = read_config_data(CONFIG / "forest_rl_487s_v1.json")
    reposition = read_config_data(CONFIG / "forest_rl_487s_relocation_v1.json")
    whip = read_config_data(CONFIG / "forest_rl_487s_whip_v1.json")
    combined = read_config_data(CONFIG / "forest_rl_487s_whip_relocation_v1.json")
    options = reposition.pop("enemy_relocation")
    assert reposition == legacy and combined == whip | {"enemy_relocation": options}
    assert options == {"version": 1, "kinds": ["EliteEnemy01", "EliteEnemy02"]}
    with pytest.raises(ValueError, match="enemy_relocation.kinds"):
        parse_config(legacy | {"enemy_relocation": {"version": 1, "kinds": ["UnknownEnemy"]}})
