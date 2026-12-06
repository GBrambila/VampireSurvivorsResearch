import numpy as np
import pytest

from scripts.ppo_curriculum_analysis_data import concentration, episode_spans, paired_metrics, pooled_advantage, validate_return


def test_paired_tails_recompute_quantiles_with_the_same_seed_draws():
    before = {"time_s": np.array([70, 120, 240, 300]), "hp": np.array([np.nan, 0, 50, 100])}
    after = {"time_s": np.array([140, 90, 230, 290]), "hp": np.array([0, 0, 90, np.nan])}
    draws = np.array([[0, 1, 2, 3], [0, 0, 1, 1], [1, 2, 1, 2]])
    comparison = paired_metrics(before, after, draws)
    assert comparison["hp"]["n"] == 2
    assert comparison["hp"]["paired_values"] == [None, 0.0, 40.0, None]
    assert comparison["hp"]["mean"] == 20
    assert comparison["survival_p05"]["delta"] == pytest.approx(20)
    assert comparison["survival_p10"]["delta"] == pytest.approx(20)


def test_exposure_at_cut_uses_each_episode_clock_instead_of_full_suffix_length():
    active = {"worker": 0, "reset": 1, "state": None, "absolute_start_s": 0}
    restored = {"worker": 0, "reset": 2, "state": "A1-r008-w2", "absolute_start_s": 321}
    spans = episode_spans([{"reset": active, "absolute_time_s": 320}], [(active, 298)], [(restored, 330)])
    assert [(start, end) for _, start, end in spans] == [(298, 320), (321, 330)]
    s = concentration(spans, 315)
    assert s["episode_time_s"] == {"0/1": 5, "0/2": 9}
    assert s["restored_time_s_by_state"] == {"A1-r008-w2": 9}
    assert s["top_episode_share"] == pytest.approx(9 / 14)


def test_pooled_advantage_counts_decisions_instead_of_averaging_rollout_means():
    blocks = [{"decisions": 1, "advantage": {"mean": 3, "std": 0, "positive_fraction": 1}},
              {"decisions": 3, "advantage": {"mean": -1, "std": 0, "positive_fraction": 0}},
              {"decisions": 0, "advantage": None}]
    assert pooled_advantage(blocks) == {"n": 4, "mean": 0, "std": pytest.approx(3**.5),
                                        "positive": 1, "nonpositive": 3}


def test_evaluation_return_rejects_training_xp_or_missing_hp_component():
    weights = {"survival_per_second": .1, "raw_xp": .1, "death_penalty": 2, "xp_by_level": []}
    row = {"time_s": 100, "xp_collected": 50, "termination": "death", "return": 12.5,
           "reward_components": {"survival": 10, "xp": 5, "death": -2, "hp_potential": -.5}}
    validate_return(row, weights)
    with pytest.raises(ValueError, match="recompensa"):
        validate_return(row, {**weights, "raw_xp": .2})
    with pytest.raises(ValueError, match="recompensa"):
        validate_return({**row, "reward_components": {"survival": 10, "xp": 5, "death": -2}}, weights)
