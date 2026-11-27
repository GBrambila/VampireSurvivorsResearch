"""Resume os três arquivos da gravação experimental sem modificá-los."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from math import atan2, hypot, pi, tau
from pathlib import Path
from statistics import median


def records(path):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            yield json.loads(line)


def distribution(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {"n": len(values), "min": round(min(values), 6),
            "median": round(median(values), 6), "max": round(max(values), 6)}


def differences(values):
    values = sorted(value for value in values if value is not None)
    return [b - a for a, b in zip(values, values[1:])]


def analyze(directory: Path) -> dict:
    frames = {}
    replay_header = replay_end = None
    for row in records(directory / "input-replay.jsonl"):
        if row["type"] == "frame":
            frames[row["run"], row["unity_frame"]] = row
        elif row["type"] == "session":
            replay_header = row
        elif row["type"] == "end":
            replay_end = row

    def frame(event):
        return frames.get((event["run"], event["unity_frame"]), {})

    def time(event):
        return frame(event).get("game_time_s")

    grouped = defaultdict(lambda: defaultdict(list))
    despawns = {}
    events_header = events_end = None
    coverage = None
    read_failures = []
    for row in records(directory / "events.jsonl"):
        kind, data = row["type"], row.get("data")
        if kind == "session":
            events_header = row
        elif kind == "end":
            events_end = row
        elif kind == "coverage":
            coverage = data
        elif kind == "read_failed":
            read_failures.append({"group": data["group"], "error": data["error"].splitlines()[0]})
        elif kind == "projectile_despawn":
            despawns[row["run"], data["id"]] = row
        elif kind in ("weapon_fire", "projectile_spawn", "enemy_hit", "projectile_overlap"):
            weapon = data.get("weapon")
            identity = (weapon["type"], weapon["level"]) if weapon else (
                data.get("weapon_type"), data.get("weapon_level"),
            )
            grouped[identity][kind].append(row)

    entities_header = entities_end = None
    snapshots = 0
    camera = hard_bounds = None
    stage_character = set()
    for row in records(directory / "entities.jsonl"):
        if row["type"] == "session":
            entities_header = row
        elif row["type"] == "end":
            entities_end = row
        elif row["type"] == "snapshot":
            snapshots += 1
            environment = row["data"].get("environment") or {}
            camera = camera or environment.get("camera")
            hard_bounds = hard_bounds or environment.get("hard_bounds")
            stage_character.add((environment.get("stage_type"), environment.get("character_type")))
    headers = (replay_header, events_header, entities_header)
    if any(header is None for header in headers) or len({header["session_id"] for header in headers}) != 1:
        raise ValueError("Os três cabeçalhos devem pertencer à mesma sessão")

    active_windows = defaultdict(list)
    for (type_id, level), entries in grouped.items():
        if level is None:
            continue
        for row in entries.get("projectile_spawn", ()):
            end = despawns.get((row["run"], row["data"]["id"]))
            if time(row) is not None and end is not None and time(end) is not None:
                active_windows[row["run"], type_id].append((time(row), time(end), level))
    inferred = defaultdict(list)
    for (type_id, level), entries in grouped.items():
        if level is not None:
            continue
        for row in entries.get("enemy_hit", ()):
            now = time(row)
            if now is None:
                continue
            candidates = {value for start, end, value in active_windows[row["run"], type_id] if start <= now <= end}
            if len(candidates) == 1:
                inferred[type_id, candidates.pop()].append(row["data"])

    def geometry(rows):
        bodies = [row["data"]["projectile"].get("body") or {} for row in rows]
        return {
            "circle": dict(Counter(body.get("circle") for body in bodies)),
            "radius": distribution(body.get("radius") for body in bodies),
            **{f"{field}_{axis}": distribution((body.get(field) or {}).get(axis) for body in bodies)
               for field in ("size", "velocity") for axis in ("x", "y")},
        }

    def offsets(rows):
        points = defaultdict(list)
        for row in rows:
            player = (frame(row).get("player") or {}).get("position")
            if not player:
                continue
            projectile = row["data"]["projectile"]
            body = projectile.get("body") or {}
            for key, point in (("projectile", projectile.get("position")),
                               ("body_center", body.get("center")), ("body_position", body.get("position"))):
                if point is not None:
                    x, y = point["x"] - player["x"], point["y"] - player["y"]
                    points[key + "_x"].append(x)
                    points[key + "_y"].append(y)
                    points[key + "_distance"].append(hypot(x, y))
        return {key: distribution(values) for key, values in points.items()}

    weapons = []
    for (type_id, level), entries in sorted(grouped.items(), key=lambda item: str(item[0])):
        fires, spawns = entries["weapon_fire"], entries["projectile_spawn"]
        hits, overlaps = entries["enemy_hit"], entries["projectile_overlap"]
        if type_id is None:
            continue
        by_run = defaultdict(list)
        for row in fires:
            by_run[row["run"]].append(row)
        for rows in by_run.values():
            rows.sort(key=lambda row: (row["unity_frame"], row["monotonic_ticks"]))
        fire_frames = {run: [row["unity_frame"] for row in rows] for run, rows in by_run.items()}
        batches = Counter()
        lags, life, wall_life = [], [], []
        projectile_offsets = defaultdict(list)
        for row in sorted(spawns, key=lambda row: (row["run"], row["monotonic_ticks"])):
            run, order, row_time = row["run"], row["unity_frame"], time(row)
            index = bisect_right(fire_frames.get(run, ()), order) - 1
            if index >= 0 and row_time is not None:
                fire_time = time(by_run[run][index])
                if fire_time is not None and row_time >= fire_time:
                    batches[run, index] += 1
                    lags.append(row_time - fire_time)
                    player = (frame(row).get("player") or {}).get("position")
                    point = row["data"]["projectile"].get("position")
                    if player is not None and point is not None:
                        facing = by_run[run][index]["data"].get("facing") or {}
                        projectile_offsets[batches[run, index]].append((
                            row_time - fire_time, (point["x"] - player["x"]) * facing.get("x", 0),
                            point["y"] - player["y"],
                        ))
            death = despawns.get((run, row["data"]["id"]))
            if death is not None:
                if row_time is not None and time(death) is not None:
                    life.append(time(death) - row_time)
                if death["data"]["lifetime_ticks"] is not None:
                    wall_life.append(death["data"]["lifetime_ticks"] / events_header["ticks_per_second"])
        trajectories = defaultdict(dict)
        for row in overlaps:
            player = (frame(row).get("player") or {}).get("position")
            point = row["data"]["projectile"].get("position")
            if player and point and time(row) is not None:
                x, y = point["x"] - player["x"], point["y"] - player["y"]
                trajectories[row["run"], row["data"]["projectile_id"]][time(row)] = atan2(y, x)
        angular_speeds = []
        for positions in trajectories.values():
            ordered = sorted(positions.items())
            for (a, angle_a), (b, angle_b) in zip(ordered, ordered[1:]):
                if 0.015 <= b - a <= 0.20:
                    angular_speeds.append(((angle_b - angle_a + pi) % tau - pi) / (b - a))
        repeats, per_projectile = defaultdict(list), defaultdict(list)
        for hit in hits:
            data = hit["data"]
            repeats[hit["run"], data["enemy_id"]].append(time(hit))
            if data.get("projectile_id") is not None:
                per_projectile[hit["run"], data["projectile_id"], data["enemy_id"]].append(time(hit))
        weapons.append({
            "type": type_id, "level": level, "fires": len(fires), "spawns": len(spawns), "hits": len(hits),
            "overlaps": len(overlaps),
            "raw_parameters": [dict(items) for items in sorted(
                {tuple(sorted(row["data"]["weapon"].items())) for row in fires}, key=str)],
            "fire_interval_game_s": distribution(
                delta for rows in by_run.values() for delta in differences(time(row) for row in rows)),
            "projectiles_per_fire": sorted(Counter(
                batches[run, i] for run, rows in by_run.items() for i in range(len(rows))).items()),
            "spawn_delay_game_s": distribution(lags),
            "shots_by_order": {
                index: {
                    **{field: distribution(row[column] for row in rows)
                       for column, field in enumerate(("delay_game_s", "signed_facing_x", "y"))},
                    "facing_side_counts": dict(Counter(
                        "same" if row[1] > 0.01 else "opposite" if row[1] < -0.01 else "undetermined"
                        for row in rows)),
                }
                for index, rows in projectile_offsets.items()
            },
            "apparent_angular_speed_at_overlap_rad_s_up_axis": distribution(angular_speeds),
            "lifetime_game_s": distribution(life),
            "lifetime_wall_s": distribution(wall_life),
            "requested_damage": distribution(hit["data"]["requested_damage"] for hit in hits),
            "recorded_hp_loss": distribution(hit["data"]["hp_loss"] for hit in hits),
            "damage_inferred_by_unique_observed_active_level": {
                key: distribution(row[key] for row in inferred[type_id, level])
                for key in ("requested_damage", "hp_loss")
            },
            "same_target_game_s": distribution(delta for times in repeats.values() for delta in differences(times)),
            "same_projectile_target_game_s": distribution(
                delta for times in per_projectile.values() for delta in differences(times)),
            "spawn_geometry": geometry(spawns), "overlap_geometry": geometry(overlaps),
            "spawn_body_speed_world_s": distribution(
                hypot(velocity["x"], velocity["y"])
                for row in spawns
                if (velocity := (row["data"]["projectile"].get("body") or {}).get("velocity"))
            ),
            "spawn_offsets": offsets(spawns), "overlap_offsets": offsets(overlaps),
            "missing_clock_joins": sum(time(row) is None for rows in entries.values() for row in rows),
        })
    return {
        "session": replay_header["session_id"], "schema_versions": [header["schema_version"] for header in headers],
        "end": [replay_end, events_end, entities_end], "entity_snapshots": snapshots,
        "game_time_max": max(row["game_time_s"] for row in frames.values()),
        "stage_character_ids": sorted(stage_character, key=str), "camera": camera,
        "hard_bounds": hard_bounds, "coverage": coverage, "read_failures": read_failures, "weapons": weapons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume a telemetria experimental de armas")
    parser.add_argument("session_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.session_directory), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
