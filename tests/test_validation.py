from dataclasses import replace
from pathlib import Path
import pytest

import vs_sim.config as config_module
from vs_sim.validation import CONTROLLED_HP, benchmark_controlled, collect_telemetry


@pytest.mark.parametrize("resolver", [
    config_module.default_config_path,
    config_module.calibration_config_path,
    config_module.reference_config_path,
    config_module.calibrated_config_path,
    config_module.calibrated_300s_config_path,
    config_module.calibrated_315s_config_path,
    config_module.progression_config_path,
    config_module.multiweapon_config_path,
])
def test_bundled_configuration_matches_checkout_and_loads_without_it(tmp_path, monkeypatch, resolver):
    checkout = resolver()
    bundled = Path(config_module.__file__).parent / "data" / checkout.name
    assert bundled.read_bytes() == checkout.read_bytes()
    expected = config_module.load_config(checkout)

    installed = tmp_path / "site-packages" / "vs_sim"
    resource = installed / "data" / checkout.name
    resource.parent.mkdir(parents=True)
    resource.write_bytes(bundled.read_bytes())
    monkeypatch.setattr(config_module, "__file__", str(installed / "config.py"))

    assert resolver() == resource
    assert config_module.load_config(resolver()) == expected


def test_telemetry_records_start_regular_samples_and_terminal_state():
    config = replace(config_module.load_config(), duration=2.25, waves=())

    telemetry = collect_telemetry(config, seed=42)
    assert telemetry == collect_telemetry(config, seed=42)
    assert [sample["step"] for sample in telemetry["samples"]] == [0, 60, 120, 135]
    assert telemetry["samples"][0]["result"]["player_hp"] == config.player_max_hp
    assert telemetry["samples"][-1]["result"] == telemetry["final_snapshot"]["result"]
    assert telemetry["final_snapshot"]["result"]["time"] == 2.25


def test_controlled_benchmark_completes_each_episode():
    config = replace(config_module.load_config(), duration=1.0, waves=())
    report = benchmark_controlled(config, seed=1, episodes=2)

    assert report["initial_hp"] == CONTROLLED_HP
    assert report["steps"] == 120
    assert report["simulated_seconds"] == 2.0
