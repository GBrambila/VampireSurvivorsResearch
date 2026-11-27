from dataclasses import replace
from math import hypot

import pytest

from vs_sim.config import experimental_config_path, load_config
from vs_sim.gems import GemDrop
from vs_sim.player_stats import StatModifier
from vs_sim.research.episode import Episode, EpisodeSettings, RewardWeights
from vs_sim.rl import ACTION_KEYS, Action, discrete_direction
from vs_sim.validation import DT


@pytest.fixture
def profile():
    return load_config(experimental_config_path())


@pytest.mark.parametrize(
    "action, keyboard, movement",
    (
        (0, (), (0, 0)), (1, ("D",), (1, 0)), (2, ("D", "S"), (1, 1)),
        (3, ("S",), (0, 1)), (4, ("S", "A"), (-1, 1)), (5, ("A",), (-1, 0)),
        (6, ("A", "W"), (-1, -1)), (7, ("W",), (0, -1)), (8, ("W", "D"), (1, -1)),
    ),
)
def test_actions_are_held_four_physics_ticks(profile, action, keyboard, movement):
    episode = Episode(profile, EpisodeSettings())
    reward, terminated, truncated, info = episode.step(action)
    assert not terminated and not truncated
    assert discrete_direction(action) == movement
    assert ACTION_KEYS[action] == keyboard
    assert info["ticks"] == episode.ticks == 4
    assert info["active_s"] == pytest.approx(4 * DT)
    distance = 0.9075 * 4 * DT
    length = hypot(*movement) or 1
    assert (episode.sim.player.x, episode.sim.player.y) == pytest.approx(
        tuple(value * distance / length for value in movement)
    )
    assert reward == pytest.approx(info["active_s"] * 0.1)
    assert episode.observe()["perception"]["context"]["velocity_u_s"] == pytest.approx(
        (movement[0] * 0.9075 / length, -movement[1] * 0.9075 / length)
    )


def test_external_horizon_allows_fractional_final_tick_without_ending_scenario(profile):
    episode = Episode(profile, EpisodeSettings(horizon_s=0.035))
    reward, terminated, truncated, info = episode.step(Action.EAST)
    assert not terminated and truncated and not episode.sim.done
    assert episode.termination == "horizon"
    assert info["ticks"] == 3
    assert info["active_s"] == pytest.approx(0.035)
    assert reward == pytest.approx(0.0035)
    assert episode.sim.player.x == pytest.approx(0.035 * 0.9075)
    assert info["episode_metrics"]["reached_horizon"]
    with pytest.raises(RuntimeError, match="Reinicie"):
        episode.step(0)


def test_natural_end_takes_precedence_over_external_horizon(profile):
    duration = 0.05
    profile = replace(profile, duration=duration,
                      waves=(replace(profile.waves[0], end=duration),),
                      encounter=replace(profile.encounter, starting_at=0.01, events=()))
    episode = Episode(profile, EpisodeSettings(horizon_s=duration))
    _, terminated, truncated, info = episode.step(Action.IDLE)
    assert terminated and not truncated and episode.sim.victory
    assert info["episode_metrics"]["termination"] == "scenario_end"
    assert info["episode_metrics"]["reached_horizon"]
    assert info["active_s"] == pytest.approx(duration)


def test_actual_xp_and_upgrades_interrupt_without_charge_for_paused_time(profile):
    episode = Episode(profile, EpisodeSettings(action_ticks=8), seed=77)
    sim = episode.sim
    sim.progression.gems.drop(0, 0, GemDrop(22, "RedGem"))
    reward, terminated, truncated, info = episode.step(Action.IDLE)
    assert not terminated and not truncated
    assert info["xp_collected"] == 22 and sim.player.xp == 2 and sim.player.level == 3
    assert info["ticks"] == 1 and info["active_s"] == pytest.approx(DT)
    assert reward == pytest.approx(22 * 0.2 + DT * 0.1)
    assert [(selection["equipment_id"], selection["level"]) for selection in info["upgrades"]] == [
        ("HorizontalSlash", 2), ("HorizontalSlash", 3)
    ]
    for selection, offer in zip(info["upgrades"], sim.progression.offers, strict=True):
        assert selection["time"] == offer["time"] == sim.t
        assert selection["equipment_id"] in {option["equipment_id"] for option in offer["options"]}
    _, _, _, next_info = episode.step(Action.IDLE)
    assert next_info["xp_collected"] == 0 and next_info["upgrades"] == [] and next_info["ticks"] == 8


def test_level_based_reward_splits_one_collect_over_all_thresholds(profile):
    settings = EpisodeSettings.from_dict({"reward": {"raw_xp": 0.5, "xp_by_level": [[3, 0.3], [5, 0.1], [7, 0]]}})
    episode = Episode(profile, settings)
    episode.sim.progression.gems.drop(0, 0, GemDrop(185, "RedGem"))
    _, _, _, info = episode.step(Action.IDLE)
    assert info["xp_collected"] == 185 and episode.sim.player.level == 7
    assert info["reward_components"]["xp"] == pytest.approx(20 * 0.5 + 60 * 0.3 + 100 * 0.1)
    assert info["ticks"] == 1 and len(info["upgrades"]) == 6
    assert episode.metrics()["level_times_s"] == {"1": 0.0, **{str(level): DT for level in range(2, 8)}}
    episode.sim.progression.gems.drop(0, 0, GemDrop(1, "BlueGem"))
    _, _, _, info = episode.step(Action.IDLE)
    assert info["xp_collected"] == 1 and info["reward_components"]["xp"] == 0


def test_level_based_reward_uses_raw_xp_with_growth_and_excludes_grants(profile):
    reward = RewardWeights(raw_xp=0.5, xp_by_level=((3, 0.3),))
    episode = Episode(profile, EpisodeSettings(reward=reward))
    sim = episode.sim
    sim.grant_xp(19)
    assert episode.step(Action.IDLE)[0] == 0
    assert sim.player.level == 2
    sim.progression.set_temporary_modifiers(sim, "test", (StatModifier("Growth", "set", 1.5),))
    sim.progression.gems.drop(0, 0, GemDrop(2, "BlueGem"))
    _, _, _, info = episode.step(Action.IDLE)
    assert sim.player.level == 3 and sim.progression.total_xp == 22
    assert info["xp_collected"] == 2
    assert info["reward_components"]["xp"] == pytest.approx(2 * (0.5 + 2 * 0.3) / 3)
    assert reward.collected_reward(1, 19, 20) == 0.5
    assert reward.collected_reward(1, 20, 21) == 0.3
    assert reward.collected_reward(1, 20, 20) == 0.3


@pytest.mark.parametrize("schedule", (None, [[1, 0.5]], [[3, 0.3], [3, 0.2]], [[5, 0], [4, 0]],
                                       [[4, -0.1]], [[3, float("nan")]], [[True, 0]], [[4]]))
def test_invalid_reward_schedules_fail(schedule):
    with pytest.raises(ValueError, match="xp_by_level"):
        EpisodeSettings.from_dict({"reward": {"xp_by_level": schedule}})


def test_custom_upgrade_strategy_only_gets_current_offers(profile):
    seen = []

    def choose(offers):
        seen.append(offers)
        return "ArmorCharm"

    episode = Episode(profile, EpisodeSettings(), upgrade_selector=choose)
    episode.sim.grant_xp(5)  # Exercita uma escolha já pendente ao chegar ao adaptador.
    reward, _, _, info = episode.step(Action.IDLE)
    assert len(seen) == 1
    assert info["upgrades"][0]["equipment_id"] == "ArmorCharm"
    assert episode.sim.player_stats.Armor == 2
    assert reward == 0 and info["ticks"] == 0 and info["xp_collected"] == 0


def test_death_counts_effective_hp_and_penalty_once(profile):
    settings = EpisodeSettings(reward=RewardWeights(3, 5, 7))
    episode = Episode(profile, settings)
    sim = episode.sim
    sim.player.hp = 3
    for _ in range(2):
        sim._add_enemy("FlyingEnemy03", 0, 0)
    sim.progression.gems.drop(0, 0, GemDrop(22, "RedGem"))
    reward, terminated, truncated, info = episode.step(Action.IDLE)
    assert terminated and not truncated and sim.player.hp == 0
    assert info["active_s"] == pytest.approx(DT)
    assert info["ticks"] == 1 and info["xp_collected"] == 0
    assert info["termination"] == "death"
    assert sim.damage_taken == 10
    assert info["hp_lost"] == info["episode_metrics"]["hp_lost"] == 3
    assert info["reward_components"] == {"xp": 0, "survival": 3 * DT, "death": -7}
    assert reward == pytest.approx(-7 + 3 * DT)
    with pytest.raises(RuntimeError):
        episode.step(Action.IDLE)
    episode.reset(1)
    assert episode.hp_lost == 0 and episode.termination is None and episode.sim.player.hp == 120


def test_loss_metric_counts_damage_even_if_recovered_in_same_tick(profile):
    episode = Episode(profile, EpisodeSettings(action_ticks=1))
    sim = episode.sim
    sim.progression.set_temporary_modifiers(sim, "test", (StatModifier("Recovery", "set", 60),))
    sim._add_enemy("FlyingEnemy03", 0, 0)
    _, _, _, info = episode.step(Action.IDLE)
    assert info["hp"] == 117
    assert info["hp_lost"] == 4


def test_determinism_with_resets_and_independent_gym_instances(profile):
    gym = pytest.importorskip("gymnasium")
    import numpy as np
    from gymnasium.utils.env_checker import check_env
    from vs_sim.research.env import ResearchEnv

    settings = EpisodeSettings(horizon_s=1.111)
    first = ResearchEnv(profile, settings)
    other = ResearchEnv(profile, settings)
    check_env(first, skip_render_check=True)
    obs, info = first.reset(seed=33)
    obs_other, info_other = other.reset(seed=33)
    np.testing.assert_array_equal(obs, obs_other)
    assert info == info_other == {"seed": 33}
    results = []
    for i in range(30):
        action = np.int64(i % first.action_space.n)
        a, *one = first.step(action)
        b, *two = other.step(action)
        np.testing.assert_array_equal(a, b)
        assert one == two
        assert first.observation_space.contains(a)
        assert isinstance(first.action_space, gym.spaces.Discrete)
        results.append((a, one))
        if one[1] or one[2]:
            break
    first.reset(seed=33)
    for i, (array, recorded) in enumerate(results):
        next_obs, *outcome = first.step(i % first.action_space.n)
        np.testing.assert_array_equal(next_obs, array)
        assert outcome == recorded
    assert first.episode.sim.snapshot() == other.episode.sim.snapshot()


@pytest.mark.parametrize("bad_action", (True, -1, 9, 2.0))
def test_invalid_actions_have_no_side_effects(profile, bad_action):
    episode = Episode(profile, EpisodeSettings())
    initial = episode.observe()
    with pytest.raises(ValueError, match="ação"):
        episode.step(bad_action)
    assert episode.observe() == initial


def test_experiment_cannot_run_legacy_default():
    with pytest.raises(ValueError, match="perfil calibrado"):
        Episode(load_config(), EpisodeSettings())
