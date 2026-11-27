from dataclasses import replace
import json
import math

import pytest

from vs_sim.config import default_config_path, load_config
from vs_sim.sim import Simulation


@pytest.mark.parametrize(
    "path, value",
    [
        (("meta", "window_seconds"), math.nan),
        (("player", "move_speed"), math.inf),
        (("weapon", "cooldown"), 0.0),
        (("weapon", "range"), -1.0),
        (("enemy_types", "bat", "hp"), 0.0),
        (("enemy_types", "bat", "xp"), 1.5),
        (("waves", 0, "end"), math.nan),
        (("waves", 0, "spawn_rate"), math.inf),
        (("waves", 0, "max_alive"), 2.5),
        (("waves", 0, "mix"), {"bat": 2.0, "zombie": -1.0}),
        (("spawn", "min_radius"), 600.0),
        (("combat", "contact_cooldown"), -1.0),
        (("xp",), {"base_to_next": 0, "growth_per_level": 0}),
        (("xp", "growth_per_level"), 1.5),
    ],
)
def test_load_config_rejects_invalid_values(tmp_path, path, value) -> None:
    data = json.loads(default_config_path().read_text(encoding="utf-8"))
    section = data
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    config_file = tmp_path / "invalid.json"
    config_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_file)


def test_simulation_validates_config_created_in_memory() -> None:
    cfg = replace(load_config(), weapon_cooldown=0.0)

    with pytest.raises(ValueError, match="weapon.cooldown"):
        Simulation(cfg)
