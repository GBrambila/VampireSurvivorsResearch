"""Provas da análise offline com registros sintéticos, sem coletar episódios."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.diagnose_ppo_late_analysis import curriculum_budget, temporal_summary, threshold_summary
from scripts.ppo_continuation_inventory import band_of, inventory_stats


def test_thresholds_count_decisions_once_in_each_cumulative_cut():
    counts = [[2, 1, 0, 1], [4, 0, 0, 0], [0, 1, 2, 1]]
    result = threshold_summary(counts, [240, 300, 315, 360])
    assert result["300"] == {"decisions": 6, "fraction": .5, "rollouts_with_decisions": 2}
    assert result["315"]["decisions"] == 4
    assert result["360"]["decisions"] == result["360"]["rollouts_with_decisions"] == 2


def test_weighted_loss_and_episode_concentration_use_visits_and_decisions_respectively():
    def group(wave, n, late, weight, positive, unit, weighted, absolute):
        return {"wave": wave, "domain": "randomized", "eligible": late, "decisions": n,
                "weight_sum": weight, "advantage": {"mean": 1, "std": 1, "positive_fraction": positive},
                "normalized_advantage": {"mean": 0, "std": 1},
                "actor_loss_term_sum": {"unit": unit, "weighted": weighted, "absolute_weighted": absolute},
                "actor_loss_mean_contribution": weighted / 8}

    key = {"worker": 3, "episode_cursor": 17, "domain": "randomized", "late_decisions": 1}
    update = {"sb3": {"policy_gradient_loss": -.4},
              "temporal": {"decisions": 4, "eligible": 1, "empty": False, "weight_mean": 1.,
                           "relative_late_weight": .4,
                           "strata": {"early": group(1, 3, False, 2.4, 1 / 3, 2., 1.6, 2.4),
                                      "late": group(2, 1, True, 1.6, 1., -3., -4.8, 4.8)},
                           "late_episodes_by_worker": [{**key, "first_late_s": 300., "last_late_s": 300.}]}}
    second = deepcopy(update)
    second["temporal"]["late_episodes_by_worker"] = [{**key, "first_late_s": 300.06, "last_late_s": 300.06}]
    result = temporal_summary([update, second], [[3, 1], [3, 1]], 4, 2, 1)
    assert result["eligible_decisions_exact"] == 2
    assert result["eligible_fraction_exact"] == .25
    assert result["late_weight_share"] == .4
    assert result["late_absolute_loss_share"] == pytest.approx(2 / 3)
    assert result["by_phase"]["at_or_after_300"]["loss"]["weighted"] == -.6
    assert result["by_phase"]["before_300"]["advantage"]["positive"] == 2
    assert result["by_phase"]["before_300"]["advantage"]["nonpositive"] == 4
    assert result["episode_concentration"]["by_episode"] == [
        {"worker": 3, "cursor": 17, "domain": "randomized", "decisions": 2, "weight_sum": 3.2}]
    assert result["episode_concentration"]["effective_episode_count_inverse_hhi"] == 1
    with pytest.raises(ValueError, match="duplicadas"):
        temporal_summary([update, update], [[3, 1], [3, 1]], 4, 2, 1)


@pytest.mark.parametrize(("time_s", "band"), [
    (np.nextafter(120., 0.), "0-120"), (120., "120-180"), (300., "300-360"), (360., "360-487"),
])
def test_inventory_bands_use_pre_action_time_without_rounding(time_s, band):
    assert band_of(time_s) == band


def test_inventory_preserves_related_episode_and_duplicate_observation_information():
    row = {"arm": "A1", "episode_identity": [0, 0, 1, 1000], "seed": 1000, "t_s": 300.5,
           "speed_multiplier": 1., "radius_multiplier": 1., "obs_sha256": "x",
           "physics_and_upgrade_rng_sha256": "r", "domain": "nominal", "whip_level": 8,
           "hp": 30., "max_hp": 120., "xp_collected": 300, "level": 9, "enemies": 30, "enemies_within_1u": 3}
    result = inventory_stats([row, dict(row, arm="C1"), dict(row, t_s=301., obs_sha256="y")])
    assert result["snapshots"] == 3
    assert result["arm_episodes"] == 2
    assert result["related_episode_groups"] == result["scenario_seeds"] == 1
    assert result["repeated_snapshots_within_episode"] == 1
    assert result["distinct_time_observation_episode_rng_signatures"] == 2
    assert result["hp_fraction"]["median"] == .25


def test_transition_budget_is_episode_length_weighted():
    result = curriculum_budget(.05)
    first, second = result["duration_scenarios"]
    assert result["natural_reset_fraction"] == .8
    assert sum(result["within_bank_by_band_fraction"].values()) == 1.
    assert first["bank_transition_fraction_approx"] == pytest.approx(15 / 223)
    assert first["late_transition_fraction_approx"] == pytest.approx((208 * .05 + 6) / 223)
    assert second["late_transition_fraction_approx"] > first["late_transition_fraction_approx"]
