import pytest
from vs_sim.landmark import MerchantMarker
from vs_sim.config import load_config, reference_config_path
from vs_sim.sim import Simulation


def test_marker_arrival_records_first_contact_only_and_reset():
    m = MerchantMarker(x=360)
    m.update(343, 0, 1.0)
    assert m.arrived_at is None
    m.update(344, 0, 2.0)
    m.update(360, 0, 3.0)
    assert m.arrived_at == 2.0
    m.reset()
    assert m.arrived_at is None


def test_reference_straight_walk():
    sim = Simulation(load_config(reference_config_path()), seed=1)
    m = MerchantMarker()
    for tick in range(180):
        sim.step((1, 0), 1 / 60)
        m.update(sim.player.x, sim.player.y, sim.t)
    assert sim.player.x == pytest.approx(360)
    assert m.arrived_at == pytest.approx(172 / 60)


@pytest.mark.parametrize('x', [float('nan'), float('inf')])
def test_invalid_marker(x):
    with pytest.raises(ValueError):
        MerchantMarker(x=x)
