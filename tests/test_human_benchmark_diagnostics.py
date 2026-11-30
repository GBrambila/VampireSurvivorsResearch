import json

import numpy as np
import pytest

from scripts.benchmark_maneuvers import Frame, detect_maneuvers, gem_projection
from scripts.benchmark_recording import camera_bounds, scan
from scripts.diagnose_human_benchmark import gem_tensor
from scripts.summarize_human_benchmark import move_stats, timing
from vs_sim.research.encoder import Encoder, GEOMETRY_ENCODER_VERSION


def _frames():
    positions = [.65, .78, .91, 1.11, 1.31, 1.51, 1.71, 1.91, 2.11,
                 1.91, 1.71, 1.51, 1.31, 1.11, .92, .73, .54, .35, .16]
    result = []
    for i, x in enumerate(positions):
        before = i < 17
        enemies = {90: (.1 if i <= 2 else 2.1, 0., 2, .1)}
        if i <= 2:
            enemies[91] = (-.2, 0., 2, .1)
        result.append(Frame(i * .25, (x, 0.), 120. if i < 6 else 116., 0 if before else 2,
                            0 if i <= 2 else 1, .09, (x - 4.05, -2.28, x + 4.05, 2.28),
                            enemies, {1: (0., 0., 2, False)} if before else {}))
    return result


def test_return_requires_same_id_and_separates_displacement_and_death():
    takes = [{"id": 1, "time_s": 4.20, "xp": 2, "position": [0., 0.]}]
    frames = _frames()
    actual = detect_maneuvers(frames, takes, deaths={91: 0.80}, hp_losses=[(1.5, 4)])
    assert actual["unique_gem_opportunities"] == 1
    row, = actual["maneuvers"]
    assert row["xp_recovered"] == 2 and row["hp_lost"] == 4 and row["kills"] == 1
    assert row["displacement_confirmed"]
    assert row["threat_effect"]["following_alive"] == [90]
    assert row["threat_effect"]["known_kills"] == [91]
    assert row["coverage"]["represented_in_regions_s"] == row["away_s"]
    assert detect_maneuvers(frames, [{**takes[0], "id": 7}])["maneuvers"] == []
    gaps = [f for f in frames if f.time < 1.5 or f.time > 2.75]
    assert detect_maneuvers(gaps, takes)["maneuvers"] == []


def test_same_far_bin_can_have_different_world_coordinates_and_equal_tensor():
    frame = Frame(20., (0., 0.), 100., 30., 0, .09, (-4.05, -2.28, 4.05, 2.28), {},
                  {1: (0., 5., 3, False), 2: (.2, 6., 3, False), 3: (.02, .1, 2, False)})
    encoder = Encoder(version=GEOMETRY_ENCODER_VERSION)
    original = gem_tensor(frame, encoder)
    _, cells, pins = gem_projection(frame)
    assert pins == {3}
    assert cells[24] == [(1, 3), (2, 3)]
    frame.gems[1] = (0., 12., 3, False)
    np.testing.assert_array_equal(original, gem_tensor(frame, encoder))
    frame.gems[1] = (12., 0., 3, False)
    assert not np.array_equal(original, gem_tensor(frame, encoder))


def test_union_hp_and_discount_are_computed_by_episode():
    values = detect_maneuvers(_frames(), [{"id": 1, "time_s": 4.20, "xp": 2, "position": [0., 0.]}])["maneuvers"]
    row, = values
    union = move_stats([row, {**row, "gem_ids": [2]}], 10., 4)
    assert union["recovered_ids"] == 2
    assert union["hp_lost_during_intervals"] == 4
    discount = timing(values)
    assert discount["discount_to_xp"]["0.999"]["mean"] > discount["discount_to_xp"]["0.995"]["mean"]


def test_camera_projection_uses_player_independent_world_bounds():
    camera = {"orthographic": True, "origin_screen": {"x": 100, "y": 200},
              "world_x1_screen": {"x": 200, "y": 200}, "world_y1_screen": {"x": 100, "y": 300},
              "pixel_width": 810, "pixel_height": 456}
    assert camera_bounds(camera) == (-1, -2, 7.1, 2.56)


def test_incremental_reader_verifies_footer_and_allows_nested_hook_order(tmp_path):
    source = tmp_path / "events.jsonl"
    manifest = {"session_id": "record", "run": 1, "ticks_per_second": 1000,
                "start_monotonic_ticks": 1, "end_monotonic_ticks": 30, "reason": "run_end"}
    header = {"type": "session", "session_id": "record", "ticks_per_second": 1000}
    rows = [{"type": "a", "monotonic_ticks": 10, "run": 1}, {"type": "b", "monotonic_ticks": 9, "run": 1}]
    end = {"type": "end", "records": len(rows), "reason": "run_end", "dropped_shared_queue": 0}

    def record(data):
        source.write_text("\n".join(map(json.dumps, data)) + "\n", encoding="utf-8")

    record([header, *rows, end])
    audit = {}
    assert list(scan(source, manifest, audit)) == rows
    assert audit[source.name]["clock_reversals_file_order"] == 1
    record([header, *rows, {**end, "records": 3}])
    with pytest.raises(ValueError, match="Contagem"):
        list(scan(source, manifest, {}))
