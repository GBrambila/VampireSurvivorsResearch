"""Verifica equivalência temporal do avanço por lotes."""

from dataclasses import replace
from pathlib import Path

import pytest

from vs_sim import Simulation, load_config
from vs_sim.config import WaveSpec


DT = 1 / 60
DEMO = Path(__file__).resolve().parents[1] / "config" / "research_demo.json"


def test_batches_match_individual_ticks_across_wave_boundary():
    config = load_config(DEMO)
    batched = Simulation(config, seed=17)
    individual = Simulation(config, seed=17)
    for sim in (batched, individual):
        sim.player.hp = sim.player.max_hp = 1_000_000

    for action, ticks in (((1, 0), 120), ((0, 1), 235), ((-1, -1), 60), ((0, 0), 305)):
        for _ in range(ticks):
            expected = individual.step(action, DT)
        assert batched.advance_ticks(action, ticks) == expected
        assert batched.snapshot() == individual.snapshot()
        assert batched.rng.getstate() == individual.rng.getstate()

    assert batched.victory and batched.t == config.duration
    assert batched.next_enemy_id > 1


def test_zero_ticks_do_not_advance_time_or_rng():
    sim = Simulation(seed=13)
    snapshot = sim.snapshot()
    rng = sim.rng.getstate()

    assert sim.advance_ticks((1, 0), 0) == sim.result()
    assert sim.snapshot() == snapshot
    assert sim.rng.getstate() == rng


@pytest.mark.parametrize("lethal", [False, True])
def test_batch_stops_at_first_terminal_tick(lethal):
    base = load_config()
    config = replace(base, duration=0.035, waves=())
    if lethal:
        config = replace(
            config, player_max_hp=1, spawn_min_radius=0, spawn_max_radius=0,
            waves=(WaveSpec(0, config.duration, 60, 1, {"bat": 1}),),
        )
    batched = Simulation(config)
    individual = Simulation(config)

    while not individual.done:
        expected = individual.step(dt=DT)
    actual = batched.advance_ticks((0, 0), 10)

    assert actual == expected
    assert batched.snapshot() == individual.snapshot()
    assert actual.done and actual.victory is not lethal
    assert actual.time == (DT if lethal else config.duration)


@pytest.mark.parametrize("ticks", [-1, 1.5, True])
def test_invalid_tick_count_does_not_advance(ticks):
    sim = Simulation()
    before = sim.snapshot()
    with pytest.raises(ValueError, match="ticks"):
        sim.advance_ticks((1, 0), ticks)
    assert sim.snapshot() == before
