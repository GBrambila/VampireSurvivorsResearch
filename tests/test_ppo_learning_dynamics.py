"""Verificações offline, sem instanciar o simulador, redes ou ambientes."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.diagnose_ppo_learning_dynamics import mean_rank, reward_pair, tradeoffs, wave_metrics
from scripts.ppo_learning_experience import (
    collection_prefix, correlation, epoch_counts, gae_components, interval_collection, prospective, temporal_scales,
)


TRAIN = {"survival_per_second": .1, "raw_xp": .2, "death_penalty": 0, "xp_by_level": [],
         "hp_potential_v1_gamma": .9998}
EVAL = dict(TRAIN, raw_xp=.1, death_penalty=2)


@pytest.mark.parametrize(("termination", "delta"), [("death", 6.0), ("horizon", 4.0)])
def test_reward_reweights_death_and_xp_and_keeps_archived_hp(termination, delta):
    terms = {"survival": 10, "xp": 4, "death": -2 if termination == "death" else 0, "hp_potential": -.78}
    row = {"termination": termination, "time_s": 100, "xp_collected": 40, "return": sum(terms.values()),
           "reward_components": terms}
    reweighted = reward_pair(row, EVAL, TRAIN)
    assert sum(reweighted.values()) - row["return"] == pytest.approx(delta)
    assert reweighted["hp_potential"] == terms["hp_potential"]
    assert reward_pair(dict(row, reward_components=reweighted, **{"return": sum(reweighted.values())}),
                       TRAIN, EVAL) == terms
    with pytest.raises(ValueError, match="incompatíveis"):
        reward_pair(dict(row, **{"return": 0}), EVAL, TRAIN)
    with pytest.raises(ValueError, match="insuficientes"):
        reward_pair(row, EVAL, dict(TRAIN, hp_potential_v1_gamma=.98))


def test_epoch_counts_validate_each_visit_without_counting_actions_four_times():
    a = {"wave_counts": [2, 1], "damage": 2, "xp": 1, "kills": 0, "varied": 1}
    b = {"wave_counts": [1, 2], "damage": 0, "xp": 2, "kills": 2, "varied": 2}
    row = {"minibatches": [{"situation": dict(m)} for m in (a, b, b, a)]}
    assert epoch_counts(row, transitions=6, batch_size=3, epochs=2, waves=2).tolist() == [3, 3, 2, 3, 2, 3]
    row["minibatches"][-1]["situation"]["damage"] = 0
    with pytest.raises(ValueError, match="mesmas experiências"):
        epoch_counts(row, transitions=6, batch_size=3, epochs=2, waves=2)


def test_window_prefix_difference_preserves_partial_episodes_and_domain():
    def domain(transitions, starts, ends, deaths):
        return {"episodes_started": starts, "episodes_completed": ends, "deaths": deaths, "survival_s_sum": 2 * ends,
                "xp_collected_sum": 8 * ends, "return_sum": 2 * ends,
                "waves": {"1": {"transitions": transitions, "exposure_s": transitions / 15, "episodes_reaching_wave": starts,
                                "hp_at_decision_end_bins": [0, transitions], "xp_at_decision_end_bins": [transitions, 0]}}}

    early = {"segments": [{"after_new": 0, "until_new": 3,
                           "domains": {"nominal": domain(2, 1, 0, 0), "randomized": domain(1, 1, 0, 0)}}],
             "unfinished_at_checkpoint": {"nominal": 1, "randomized": 1},
             "hp_bin_lower_bounds": [0, 1], "xp_bin_lower_bounds": [0, 1]}
    late = deepcopy(early)
    late["segments"][0].update(until_new=6, domains={"nominal": domain(3, 1, 1, 0), "randomized": domain(3, 2, 1, 1)})
    late["unfinished_at_checkpoint"]["nominal"] = 0
    a, b = (collection_prefix(w, n, waves=1, n_envs=2) for w, n in ((early, 3), (late, 6)))
    result = interval_collection(a, b, horizon_only=True)
    assert result["nominal"]["transitions"] == 1
    assert result["randomized"]["transition_fraction"] == pytest.approx(2 / 3)
    assert result["nominal"]["truncations"] == 1
    assert result["nominal"]["active_start"] == 1
    assert result["nominal"]["active_end"] == 0
    assert result["randomized"]["waves"][0]["hp_at_decision_end_bins"] == [0, 2]
    early["segments"][0]["after_new"] = 1
    with pytest.raises(ValueError, match="lacuna"):
        collection_prefix(early, 3, waves=1, n_envs=2)


def test_gae_breaks_at_death_and_keeps_only_logged_truncation_bootstrap():
    # Worker 0 morre; worker 1 trunca com V(s_final)=5. O valor do reset é deliberadamente alto.
    a = {"values": np.array([[2., 3.], [40., 50.]]), "last_values": np.array([0., 0.]),
         "reward_survival": np.array([[1., 1.], [7., 9.]]), "dones": np.array([[True, True], [False, False]]),
         "bootstrap": np.array([[0., 4.5], [0., 0.]]), "advantages": np.array([[-1., 2.5], [-33., -41.]])}
    a["rewards"] = a["reward_survival"] + a["bootstrap"]
    a["returns"] = a["advantages"] + a["values"]
    td, signals = gae_components(a, .9, .95)
    np.testing.assert_allclose(td, a["advantages"])
    np.testing.assert_allclose(sum(signals.values()), a["advantages"])


def test_prospective_horizon_censors_resets_and_rollout_end():
    a = {"xp_collected": np.array([[0], [2], [3], [100]]), "episode_ids": np.array([[1], [1], [1], [2]])}
    hp = np.array([[120.], [116.], [116.], [120.]])
    result = prospective(a, hp, np.ones_like(hp, dtype=bool), delays=(1, 2))
    one = result["1"]["positive_raw_advantage"]
    assert one["xp_next_k_decisions"]["n"] == 2
    assert one["xp_next_k_decisions"]["mean"] == 2.5
    assert one["any_hp_drop_fraction"] == .5
    assert result["2"]["positive_raw_advantage"]["xp_next_k_decisions"]["mean"] == 5


def test_scales_distinguish_discount_eligibility_and_rollout():
    s = temporal_scales(.9998, .95, 256, 1 / 15)
    assert s["nominal_rollout_s"] == pytest.approx(17.0667, abs=.0001)
    assert s["gamma_lambda"]["half_life_seconds"] == pytest.approx(.8973, abs=.001)
    assert s["gamma"]["e_fold_seconds"] > 300
    assert s["weights"]["10"]["gamma"] > .97
    assert s["weights"]["10"]["gamma_lambda"] < .001


def test_ranks_tradeoffs_and_wave_denominators_keep_coverage_visible():
    rankings = mean_rank({"a": {"return": {"mean": 10}, "return_train_score": {"mean": 25}},
                          "b": {"return": {"mean": 12}, "return_train_score": {"mean": 22}}})
    assert rankings["orders"] == {"eval": ["b", "a"], "train": ["a", "b"]}
    assert rankings["reversed_pairs"] == [["a", "b"]]
    assert correlation([1, 1, 2, 2], [3, 3, 5, 5])["spearman"] == pytest.approx(1)
    x = {"time_s": np.array([60.]), "xp_collected": np.array([4]), "xp_per_minute": np.array([4.]),
         "kills_per_minute": np.array([6.]), "return": np.array([4.]), "return_train_score": np.array([4.])}
    y = dict(x, time_s=np.array([55]), xp_collected=np.array([8]), return_train_score=np.array([5]))
    assert tradeoffs(x, y, [2101])["less_time_more_xp_gains_train_return"]["n"] == 1
    f = {f"wave_1_{k}": np.array(v) for k, v in {
        "entered": [1, 1, 0], "finished": [1, 0, 0], "died": [0, 1, 0], "damage": [6., 120., np.nan],
        "exposure_s": [60., 30., 0.], "hp_unconditional": [114., 0., np.nan], "hp_survivors": [114., np.nan, np.nan],
    }.items()}
    wave = wave_metrics(f, 1)[0]
    assert wave["death_fraction_given_entered"] == .5
    assert wave["damage_per_exposed_minute"] == 84
    assert wave["hp_unconditional"]["mean"] == 57
    assert wave["hp_survivors"]["mean"] == 114
