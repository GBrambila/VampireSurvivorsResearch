"""Mede as formações do tipo 6 em gravações detalhadas do JEV."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from math import atan2, degrees, hypot, remainder, sqrt, tau
from pathlib import Path

from .weapon_telemetry import distribution


def _records(path: Path, errors: Counter):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except ValueError:
                errors[path.name] += 1


def _path(directory: Path, name: str) -> Path:
    path = directory / f"{name}.jsonl"
    return path if path.is_file() else path.with_suffix(".jsonl.gz")


def _camera_center(camera: dict) -> tuple[float, float]:
    origin = camera["origin_screen"]
    return tuple((camera[f"pixel_{size}"] / 2 - origin[axis]) /
                 (camera[f"world_{axis}1_screen"][axis] - origin[axis])
                 for axis, size in (("x", "width"), ("y", "height")))


def _inside(position: dict, rect: dict) -> bool:
    x, y = position["x"], position["y"]
    return rect["x"] <= x <= rect["x"] + rect["width"] and rect["y"] <= y <= rect["y"] + rect["height"]


def _stream(directory: Path, name: str, errors: Counter, reference: dict | None = None):
    rows = _records(_path(directory, name), errors)
    header = next(rows)
    keys = "session_id", "ticks_per_second", "schema_version"
    if reference is not None and any(header[key] != reference[key] for key in keys):
        raise ValueError(f"Cabeçalho de outra sessão em {directory / name}")
    return header, rows


def _read_session(directory: Path) -> list[dict]:
    errors = Counter()
    header, replay = _stream(directory, "input-replay", errors)
    frames = defaultdict(dict)
    for row in replay:
        if row["type"] == "frame" and row["game_time_s"] is not None:
            frames[row["run"]][row["unity_frame"]] = row

    snapshots = defaultdict(list)
    contexts = {}
    _, entities = _stream(directory, "entities", errors, header)
    for row in entities:
        if row["type"] != "snapshot":
            continue
        run, data = row["run"], row["data"]
        time = data["game_time_s"]
        if time is None or time > 315:
            continue
        env = data.get("environment") or {}
        contexts.setdefault(run, tuple(env.get(key) for key in ("stage_type", "character_type", "clock_interval_raw")))
        swarm = [enemy for enemy in data.get("enemies") or [] if enemy["type"] == 6]
        if swarm:
            snapshots[run].append((time, swarm, env.get("camera"), (data.get("wave") or {}).get("despawn_rect")))

    events = defaultdict(lambda: defaultdict(list))
    _, callbacks = _stream(directory, "events", errors, header)
    for row in callbacks:
        native = row.get("data") or {}
        enemy_id = native.get("enemy_id") if row["type"] == "enemy_hit" else native.get("id")
        if enemy_id is not None and row["type"] in ("enemy_spawn", "enemy_death", "enemy_despawn", "enemy_hit"):
            events[row["run"]][enemy_id].append(row)

    return [{"session": header["session_id"], "run": run, "schema_version": header["schema_version"],
             "context": contexts.get(run), "coverage_s": max(row["game_time_s"] for row in replay_frames.values()),
             "invalid_lines": dict(errors), **_measure(replay_frames, snapshots[run], events[run])}
            for run, replay_frames in frames.items()]


def _measure(frames: dict, samples: list, events: dict) -> dict:
    first_seen, last_alive = {}, {}
    groups = defaultdict(set)
    velocities = defaultdict(Counter)
    visible_at = defaultdict(list)
    overlap = []
    peak_alive = 0
    for time, enemies, camera, rect in samples:
        center = _camera_center(camera) if camera and camera.get("orthographic") else None
        visible = Counter()
        alive = 0
        for enemy in enemies:
            identity, group = enemy["id"], enemy["stageEventId"]
            groups[group].add(identity)
            first_seen.setdefault(identity, time)
            position, velocity = enemy.get("position"), enemy.get("velocity")
            if enemy["dead"] or position is None:
                continue
            alive += 1
            last_alive[identity] = (time, None if rect is None else not _inside(position, rect))
            if velocity and time - first_seen[identity] < 2 and hypot(velocity["x"], velocity["y"]) > 1.7:
                velocities[identity][tuple(round(velocity[axis], 5) for axis in ("x", "y"))] += 1
            if (center is not None and abs(position["x"] - center[0]) <= camera["width_world"] / 2
                    and abs(position["y"] - center[1]) <= camera["height_world"] / 2):
                visible[group] += 1
        peak_alive = max(peak_alive, alive)
        for group, count in visible.items():
            visible_at[group].append((time, count))
        if len(visible) >= 2:
            overlap.append((time, dict(visible)))

    rows = []
    for group, identities in sorted(groups.items()):
        native_times, points, vectors, keys = [], [], [], []
        lethal_hits, deaths, removals, outside = 0, [], [], []
        for identity in sorted(identities):
            by_type = defaultdict(list)
            for row in events[identity]:
                frame = frames.get(row["unity_frame"])
                if frame is not None:
                    by_type[row["type"]].append((frame, row["data"]))
            births = [(frame, spawn) for frame, spawn in by_type["enemy_spawn"]
                      if spawn.get("source") == "SpawnEnemyUnit" and spawn.get("enemy_type") == 6]
            if not births:
                continue
            frame, spawn = births[0]
            time = frame["game_time_s"]
            native_times.append(time)
            origin = (frame.get("physics") or {}).get("position_before") or (frame.get("player") or {}).get("position")
            if origin and spawn.get("position"):
                points.append([spawn["position"][coord] - origin[coord] for coord in ("x", "y")])
                vectors.append(velocities[identity].most_common(1)[0][0] if velocities[identity] else None)
            keys.append((frame.get("keys") or {}).get("held"))
            if any(hit.get("hp_before") is not None and hit["hp_before"] > 0 and hit.get("hp_after") is not None
                   and hit["hp_after"] <= 0 for _, hit in by_type["enemy_hit"]):
                lethal_hits += 1
                continue
            died = [state["game_time_s"] for state, _ in by_type["enemy_death"]]
            despawned = [state["game_time_s"] for state, end in by_type["enemy_despawn"] if end.get("active_after") is False]
            if died:
                deaths.append(min(died) - time)
            if despawned:
                removals.append(min(despawned) - time)
                if identity in last_alive:
                    outside.append(last_alive[identity][1])
        visible = visible_at[group]
        rows.append({"stage_event_id": group, "unique_ids": len(identities), "spawn": distribution(native_times),
                     "first_snapshot_s": min(first_seen[identity] for identity in identities),
                     "visible_s": distribution(time for time, _ in visible),
                     "peak_visible": max((count for _, count in visible), default=0), "input_at_spawn": keys[0] if keys else None,
                     "lethal_hits": lethal_hits, "death_age_without_hit_s": distribution(deaths),
                     "despawn_age_without_hit_s": distribution(removals),
                     "last_alive_outside": {"outside": outside.count(True), "inside": outside.count(False),
                                            "unknown": outside.count(None)},
                     "points": points, "vectors": vectors})
    unmatched_births = sum(
        row["type"] == "enemy_spawn" and row["data"].get("source") == "SpawnEnemyUnit"
        and row["data"].get("enemy_type") == 6 and row["unity_frame"] in frames
        and frames[row["unity_frame"]]["game_time_s"] <= 315
        for identity, callbacks in events.items() if identity not in first_seen for row in callbacks
    )
    return {"formations": rows, "visible_overlap": overlap, "peak_active": peak_alive, "unmatched_births": unmatched_births}


def _fit_ellipse(points: list) -> tuple[float, float] | None:
    xx = xy = yy = sum_x = sum_y = 0.0
    # Ajuste de mínimos quadrados a a·x² + b·y² = 1 com centro na origem.
    for x, y in points:
        x2, y2 = x * x, y * y
        sum_x += x2
        sum_y += y2
        xx += x2 * x2
        xy += x2 * y2
        yy += y2 * y2
    determinant = xx * yy - xy * xy
    if determinant <= 0:
        return None
    a, b = (yy * sum_x - xy * sum_y) / determinant, (xx * sum_y - xy * sum_x) / determinant
    return (1 / sqrt(a), 1 / sqrt(b)) if min(a, b) > 0 else None


def measure(recordings: Path) -> dict:
    required = "entities", "events", "input-replay"
    runs = [run for directory in sorted(recordings.iterdir()) if directory.is_dir()
            and all(_path(directory, name).is_file() for name in required) for run in _read_session(directory)]
    formations = [formation for run in runs for formation in run["formations"]]
    radii = _fit_ellipse([point for formation in formations for point in formation["points"]])
    if radii is not None:
        for formation in formations:
            points, vectors = formation["points"], formation["vectors"]
            if not points:
                continue
            raw_angles = [atan2(y / radii[1], x / radii[0]) for x, y in points]
            offsets = [remainder(angle - raw_angles[0], tau) for angle in raw_angles]
            center = raw_angles[0] + (max(offsets) + min(offsets)) / 2
            formation["center_sim_degrees"] = degrees(remainder(-center, tau))
            formation["span_degrees"] = degrees(max(offsets) - min(offsets))
            formation["speed_nominal"] = distribution(hypot(*v) for v in vectors if v is not None)
            formation["bearing_error_degrees"] = distribution(
                abs(degrees(remainder(atan2(v[1], v[0]) - atan2(-y, -x), tau)))
                for (x, y), v in zip(points, vectors, strict=True) if v is not None)
    return {"ellipse_radii": radii, "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cruza entidades, eventos e replay para medir as hordas do tipo 6")
    parser.add_argument("recordings", type=Path, help="Pasta de gravações detalhadas do JEV")
    args = parser.parse_args()
    print(json.dumps(measure(args.recordings), ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
