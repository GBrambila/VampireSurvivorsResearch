from hashlib import sha256

import numpy as np
import pytest

from scripts import analyze_ppo_retention as analysis
from scripts.ppo_retention_archive import regularization_summary


def test_retention_pairs_keep_stream_reference_and_share_origin():
    samples = {"origin", "A1-256", "A2-256", "D1-128", "D1-256", "E1-256"}
    pairs = set(analysis.contrasts_for(samples))
    assert {("D1-128", "E1-256"), ("D1-256", "E1-256"), ("origin", "E1-256")} <= pairs
    assert ("A2-256", "E1-256") not in pairs
    assert ("E1-128", "E1-256") not in pairs


def test_damage_pools_exposure_and_keeps_absence_distinct_from_zero():
    metrics = analysis.damage_rates({
        "wave_1_damage": np.array([4, 8, np.nan, 0]),
        "wave_1_exposure_s": np.array([1, 60, 60, 0]),
        "wave_2_damage": np.array([0, 0, 0, 0]),
        "wave_2_exposure_s": np.zeros(4),
    })
    assert metrics["wave_1_damage"]["episodes"] == 2
    assert metrics["wave_1_damage"]["hp_per_minute_exposed"] == pytest.approx(60 * 12 / 61)
    assert metrics["wave_2_damage"]["hp_per_minute_exposed"] is None


def test_reference_kl_aggregates_only_eligible_mass_and_keeps_zero_gradient():
    def part(n, kl, zero_probe=False):
        return {
            "eligible": n, "decisions": 2048, "kl_mean_full_nats": kl * n / 2048,
            "penalty_mean_full": .01 * kl * n / 2048,
            "strata": {"1/nominal": {"decisions": n, "kl_mean_nats": kl}},
            "gradient_probe": {"ppo_actor_l2": 1, "kl_actor_l2": 0, "kl_to_ppo": 0, "cosine": None}
            if zero_probe else None,
            **dict.fromkeys(("reference_seconds", "penalty_seconds", "probe_seconds", "clock_seconds"), 0),
        }

    result = regularization_summary([part(128, .1, True), part(384, .2)])
    assert result["eligible_fraction"] == .125
    assert result["kl_eligible_only"] == pytest.approx(.175)
    assert result["kl_by_wave_domain"]["1/nominal"]["kl"] == pytest.approx(.175)
    assert result["gradient"]["kl_to_ppo"]["median"] == 0
    assert result["gradient"]["cosine"]["n"] == 0


@pytest.mark.parametrize("name", ["RL_ARCHITECTURE_REPORT.md", "RL_DEEP_SETS_V2_G.md"])
def test_verify_sources_resolves_legacy_root_reports(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(analysis, "REPOSITORY_ROOT", tmp_path)
    legacy = tmp_path / name
    moved = tmp_path / "experiments" / "ppo-foundations" / name
    moved.parent.mkdir(parents=True)
    raw = b"archived report\n"
    moved.write_bytes(raw)
    expected = sha256(raw).hexdigest()

    analysis.verify_sources({name: expected, legacy.as_posix(): expected, moved.as_posix(): expected})
    with pytest.raises(FileNotFoundError):
        analysis.verify_sources({(tmp_path / "other" / name).as_posix(): expected})

    legacy.write_bytes(b"different report\n")
    with pytest.raises(ValueError, match="Fonte alterada"):
        analysis.verify_sources({name: expected})
