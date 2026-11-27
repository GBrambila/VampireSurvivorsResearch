from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from vs_sim import Simulation, load_config
from vs_sim.config import WaveSpec
from vs_sim.rl import Action, EnemyObservation, Observation, OrbObservation, SimulationEnv


@pytest.fixture
def empty_config():
    return replace(load_config(), waves=())


@pytest.mark.parametrize(
    "action, vector",
    [
        (Action.IDLE, (0, 0)),
        (Action.EAST, (1, 0)),
        (2, (1, 1)),
        (Action.SOUTH, (0, 1)),
        (Action.SOUTHWEST, (-1, 1)),
        (Action.WEST, (-1, 0)),
        (Action.NORTHWEST, (-1, -1)),
        (Action.NORTH, (0, -1)),
        (Action.NORTHEAST, (1, -1)),
        ((0.25, -0.5), (0.25, -0.5)),
        ((20, 5), (20, 5)),
    ],
)
def test_actions_match_core_movement(empty_config, action, vector):
    sim = Simulation(empty_config)
    env = SimulationEnv(empty_config, dt=0.25)

    observation = env.step(action)

    assert observation.result == sim.step(vector, dt=env.dt)
    assert observation.player_xy == (sim.player.x, sim.player.y)
    assert observation.player_facing == sim.player.facing


@pytest.mark.parametrize("action", [-1, 9, True, 2.0, (1,), (float("inf"), 0)])
def test_invalid_action_leaves_observation_unchanged(empty_config, action):
    env = SimulationEnv(empty_config)
    initial = env.observe()

    with pytest.raises(ValueError):
        env.step(action)

    assert env.observe() == initial


@pytest.mark.parametrize("dt", [0, -1, True, float("inf"), float("nan"), "0.1"])
def test_invalid_fixed_step(empty_config, dt):
    with pytest.raises(ValueError, match="dt"):
        SimulationEnv(empty_config, dt=dt)


def test_replay_is_identical_after_reset_with_seed():
    demo = Path(__file__).resolve().parents[1] / "config" / "research_demo.json"
    env = SimulationEnv(load_config(demo), seed=7)

    def replay(seed):
        initial = env.reset(seed)
        actions = (Action.IDLE, Action.EAST, (-0.2, 0.5), Action.NORTHWEST)
        return [initial, *(env.step(actions[i % len(actions)]) for i in range(180))]

    first = replay(7)
    assert any(obs.enemies for obs in first)
    assert first == replay(7) == replay(None)
    assert first != replay(8)


def test_entity_observations_match_relative_positions_and_are_immutable():
    base = load_config()
    config = replace(
        base,
        waves=(WaveSpec(0, base.duration, 8, 4, {"bat": 1}),),
        spawn_min_radius=2 * base.collect_radius,
        spawn_max_radius=2 * base.collect_radius,
        enemy_types={"bat": replace(base.enemy_types["bat"], speed=0)},
    )
    env = SimulationEnv(config, seed=19, dt=0.25)
    sim = Simulation(config, seed=19)
    env.step(Action.IDLE)
    sim.step(dt=env.dt)

    observation = env.step(Action.NORTH)
    sim.step((0, -1), dt=env.dt)
    x, y = observation.player_xy
    assert isinstance(observation, Observation)
    assert observation.result == sim.result()
    assert observation.enemies == tuple(
        EnemyObservation(e.id, e.kind, (e.x - x, e.y - y), e.hp, e.touch_cd)
        for e in sim.enemies
    )
    assert observation.orbs == tuple(
        OrbObservation((orb.x - x, orb.y - y), orb.value) for orb in sim.orbs
    )
    assert observation.enemies and observation.orbs
    with pytest.raises(FrozenInstanceError):
        observation.enemies[0].hp = 0
    env.reset()
    assert observation.enemies
    assert env.observe().enemies == env.observe().orbs == ()


def test_time_limit_and_terminal_steps(empty_config):
    env = SimulationEnv(replace(empty_config, duration=0.3), dt=0.25)
    assert not env.step(Action.EAST).result.done

    terminal = env.step(Action.IDLE)

    assert terminal.result.done and terminal.result.victory
    assert terminal.result.time == terminal.duration == 0.3
    assert env.step(Action.WEST) == env.observe() == terminal
    assert not env.reset().result.done


def test_defeat_is_reported_without_advancing_after_death():
    base = load_config()
    config = replace(
        base,
        player_max_hp=1,
        spawn_min_radius=0,
        spawn_max_radius=0,
        waves=(WaveSpec(0, base.duration, 4, 1, {"bat": 1}),),
    )
    env = SimulationEnv(config, dt=0.25)

    defeat = env.step(Action.IDLE)

    assert defeat.result.done and not defeat.result.victory
    assert defeat.result.player_hp == 0
    assert env.step(Action.EAST) == defeat
