from dataclasses import replace
from pathlib import Path

import pytest

from vs_sim import Simulation, load_config
from vs_sim.config import WaveSpec
from vs_sim.sim import Orb


DEMO = Path(__file__).resolve().parents[1] / "config" / "research_demo.json"


def test_collects_inside_and_on_boundary_once():
    sim = Simulation(replace(load_config(), waves=()))
    radius = sim.player.collect_radius
    outside = Orb(radius + 0.01, 0, 4)
    sim.orbs.extend([Orb(0, 0, 2), Orb(radius, 0, 1), Orb(0, radius, 0), outside])

    collected = sim.step()
    next_step = sim.step()

    assert (collected.xp, collected.level, collected.orbs) == (3, 1, 1)
    assert (next_step.xp, next_step.level, next_step.orbs) == (3, 1, 1)
    assert sim.orbs == [outside]


@pytest.mark.parametrize(
    "config_path, thresholds",
    [(None, (9, 13, 17)), (DEMO, (5, 7, 9))],
    ids=["legado", "pesquisa"],
)
def test_level_ups_at_exact_threshold_with_excess_and_multiple_levels(config_path, thresholds):
    sim = Simulation(replace(load_config(config_path), waves=()))
    first, second, third = thresholds
    assert sim.result().xp_to_next == first

    sim.orbs.append(Orb(0, 0, first - 1))
    below = sim.step()
    assert (below.level, below.xp, below.xp_to_next) == (1, first - 1, first)

    sim.orbs.append(Orb(0, 0, 1))
    exact = sim.step()
    assert (exact.level, exact.xp, exact.xp_to_next) == (2, 0, second)

    sim.orbs.extend([Orb(0, 0, second + 1), Orb(0, 0, third + 1)])
    multiple = sim.step()
    assert (multiple.level, multiple.xp, multiple.xp_to_next) == (4, 2, 2 * third - second)
    assert multiple.orbs == 0

    reset = sim.reset()
    assert (reset.level, reset.xp, reset.xp_to_next, reset.orbs) == (1, 0, first, 0)


def test_seeded_kill_drop_and_collection_replay():
    base = load_config()
    enemy = replace(base.enemy_types["bat"], speed=0, xp=base.xp_base_to_next + base.xp_growth_per_level + 2)
    distance = 2 * base.collect_radius
    cfg = replace(
        base,
        enemy_types={"bat": enemy},
        spawn_min_radius=distance,
        spawn_max_radius=distance,
        waves=(
            WaveSpec(0, 0.25, 4, 1, {"bat": 1}),
            WaveSpec(0.25, base.duration, 0, 0, {"bat": 1}),
        ),
    )
    sim = Simulation(cfg, seed=42)

    def replay():
        sim.reset(seed=42)
        drop = sim.step(dt=0.25)
        assert (drop.kills, drop.enemies, drop.orbs, drop.xp) == (1, 0, 1, 0)
        drop_state = sim.snapshot()
        orb, = sim.orbs
        assert orb.value == enemy.xp

        collected = sim.step(
            (orb.x / distance, orb.y / distance), dt=distance / cfg.player_speed
        )
        assert (collected.level, collected.xp, collected.orbs) == (2, 2, 0)
        return drop_state, sim.snapshot()

    assert replay() == replay()
