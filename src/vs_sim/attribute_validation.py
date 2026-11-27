"""Compara os perfis de atributos e multiarmas e resume evidências da gravação."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform

from .config import attributes_config_path, multiweapon_config_path
from .multiweapon_validation import run_case
from .validation import DT
from .weapon_telemetry import distribution, records


WEAPON_IDS = {3: "HorizontalSlash", 11: "BouncingProjectile", 14: "OrbitalProjectile", 18: "DamageAura"}


def recording_evidence(directory: Path) -> dict:
    replay = list(records(directory / "input-replay.jsonl"))
    events = list(records(directory / "events.jsonl"))
    frames = {(row["run"], row["unity_frame"]): row for row in replay if row["type"] == "frame"}
    context = Counter()
    first_armor_change = None
    camera = None
    with_header = records(directory / "entities.jsonl")
    headers = (replay[0], events[0], next(with_header))
    session = headers[0]["session_id"]
    if any(header["session_id"] != session for header in headers):
        raise ValueError("Os arquivos da gravação devem pertencer à mesma sessão")
    initial_armor = None
    hard_bounds = False
    for row in with_header:
        if row["type"] != "snapshot":
            continue
        data = row["data"]
        env = data["environment"]
        player = env["player"]
        state = {"hp_max": player["hp_max"], "magnet_radius_raw": player["magnet_radius_raw"],
                 "modifiers": player["modifiers"], "power_ups": env["power_ups"]}
        context[json.dumps(state, sort_keys=True)] += 1
        armor = player["modifiers"]["armor_raw"]
        if initial_armor is None:
            initial_armor = armor
        elif armor != initial_armor and first_armor_change is None:
            first_armor_change = data["game_time_s"]
        camera = camera or env["camera"]
        hard_bounds = hard_bounds or env.get("hard_bounds") is not None

    by_kind = defaultdict(list)
    for row in events:
        frame = frames.get((row.get("run"), row.get("unity_frame")))
        if frame is not None:
            by_kind[row["type"]].append((row, frame))
    changes = _weapon_selection_evidence(by_kind)
    return {
        "session": session,
        "schema_versions": [header["schema_version"] for header in headers],
        "player_states": [{**json.loads(state), "snapshots": count} for state, count in context.items()],
        "first_change_in_armor_game_s": first_armor_change,
        "upgrade_and_extra_shots": changes,
        "slash_overlap_width_by_age_ticks": _slash_overlap_growth(by_kind),
        "bounds_observed": hard_bounds,
        "bounce_hypotheses": _compare_bounce_bounds(by_kind, frames, camera),
    }


def _weapon_selection_evidence(by_kind) -> dict:
    fires = defaultdict(list)
    fire_frames = defaultdict(list)
    for row, frame in by_kind["weapon_fire"]:
        weapon = row["data"]["weapon"]
        key = row["run"], weapon["type"]
        fires[key].append((frame["game_time_s"], weapon["level"]))
        fire_frames[(*key, weapon["level"])].append(row["unity_frame"])

    selections = []
    for row, frame in by_kind["level_up_selection"]:
        type_id = row["data"]["weapon_type"]
        time = frame["game_time_s"]
        times = fires[row["run"], type_id]
        before = next(((t, level) for t, level in reversed(times) if t < time), None)
        after = next(((t, level) for t, level in times if t >= time), None)
        selections.append({"type": type_id, "weapon": WEAPON_IDS.get(type_id), "game_time_s": time,
                           "level_before": before[1] if before else None, "level_after": after[1] if after else None,
                           "lag_to_fire_game_s": after[0] - time if after else None})

    batches = Counter()
    for row, _ in by_kind["projectile_spawn"]:
        weapon = row["data"].get("weapon")
        if weapon is None or weapon["type"] not in WEAPON_IDS:
            continue
        key = row["run"], weapon["type"], weapon["level"]
        candidates = fire_frames[key]
        position = bisect_right(candidates, row["unity_frame"]) - 1
        if position >= 0:
            batches[(*key, candidates[position])] += 1
    extra_shots = defaultdict(Counter)
    for row, frame in by_kind["weapon_fire"]:
        weapon = row["data"]["weapon"]
        type_id, level = weapon["type"], weapon["level"]
        if type_id not in WEAPON_IDS:
            continue
        choice = next((sample for sample in selections if sample["type"] == 55), None)
        if choice is not None:
            phase = "after" if frame["game_time_s"] > choice["game_time_s"] else "before"
            extra_shots[WEAPON_IDS[type_id], level, phase][batches[row["run"], type_id, level, row["unity_frame"]]] += 1
    return {"selections": selections,
            "shots_around_type_55": [{"weapon": weapon, "level": level, "phase": phase, "counts": sorted(counts.items())}
                                     for (weapon, level, phase), counts in sorted(extra_shots.items())]}


def _slash_overlap_growth(by_kind) -> dict:
    births = {}
    for row, frame in by_kind["projectile_spawn"]:
        data = row["data"]
        weapon = data.get("weapon") or {}
        if weapon.get("type") == 3:
            births[row["run"], data["id"]] = frame["game_time_s"], weapon["configured_area_raw"]
    sizes = defaultdict(list)
    for row, frame in by_kind["projectile_overlap"]:
        data = row["data"]
        birth = births.get((row["run"], data["projectile_id"]))
        if birth is not None:
            time, area = birth
            body = data["projectile"]["body"]
            tick = round((frame["game_time_s"] - time) / DT)
            sizes[tick].append(body["size"]["x"] / (1.47 * area))
    return {tick: distribution(values) for tick, values in sorted(sizes.items())}


def _compare_bounce_bounds(by_kind, frames, camera) -> dict:
    ended = {(row["run"], row["data"]["id"]): frame["game_time_s"]
             for row, frame in by_kind["projectile_despawn"]}
    by_run = defaultdict(list)
    for (run, _), frame in frames.items():
        by_run[run].append(frame)
    clocks = {run: [frame["game_time_s"] for frame in sequence] for run, sequence in by_run.items()}
    camera_size = camera["width_world"], camera["height_world"]
    candidates = {"emission_rectangle_8_60x5_40": ((8.60, 5.40), False),
                  "camera_rectangle_at_emission": (camera_size, False),
                  "camera_rectangle_following_player": (camera_size, True)}
    counts = dict.fromkeys(candidates, 0)
    observed_endpoints = 0
    for row, frame in by_kind["projectile_spawn"]:
        data = row["data"]
        run = row["run"]
        if (data.get("weapon") or {}).get("type") != 11:
            continue
        end = ended.get((run, data["id"]))
        body = data["projectile"]["body"]
        if end is None or body.get("velocity") is None or body.get("radius") is None:
            continue
        observed_endpoints += 1
        start = frame["game_time_s"]
        begin_index, end_index = bisect_left(clocks[run], start), bisect_right(clocks[run], end)
        origin = frame["player"]["position"]
        velocity = body["velocity"]
        for name, (size, follows) in candidates.items():
            for sample in by_run[run][begin_index:end_index]:
                age = sample["game_time_s"] - start
                center = sample["player"]["position"] if follows else origin
                if any(abs(origin[axis] + velocity[axis] * age - center[axis]) >= limit / 2 - body["radius"]
                       for axis, limit in zip(("x", "y"), size)):
                    counts[name] += 1
                    break
    return {"spawns_joined_to_removal": observed_endpoints, "unreflected_paths_that_would_cross": counts,
            "bounce_overlap_observations": sum(
                row["data"].get("weapon_type") == 11 for row, _ in by_kind["projectile_overlap"]),
            "origin_assumption": "player replay position at emission; velocity and radius from the physical body"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profiles = (multiweapon_config_path(), attributes_config_path())
    evidence = recording_evidence(args.recording) if args.recording is not None else None
    runs = []
    for seed in args.seeds:
        for profile in profiles:
            result = run_case((profile, "natural", seed))
            runs.append({"profile": profile.name, **result})
    natural_hp = [run_case((profiles[-1], "natural", seed), controlled=False) for seed in args.seeds]
    report = {"dt": DT, "movement": "circle", "upgrades": "first_offered", "xp_granted": 0,
              "platform": platform.platform(), "python": platform.python_version(),
              "controlled_hp_runs": runs, "natural_hp_attribute_runs": natural_hp, "recording": evidence}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
