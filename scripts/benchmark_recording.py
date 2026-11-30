"""Leitura incremental da sessão humana e junções por frame de Unity."""

from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from time import perf_counter

from .benchmark_maneuvers import Frame, SAMPLE_S, quantiles


SOURCE = Path("recordings/human-benchmark/20261129-232911-15700c47fdee44539c15ac853ace40e0-r000001")
JEV = Path("C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main")


def xy(value):
    return (value["x"], value["y"]) if value is not None else None


def scan(path, manifest, audit):
    """Valida contagens e identidade ao ler, e calcula o SHA no mesmo passe."""
    counter = Counter()
    digest = sha256()
    header, footer, last_ticks = None, None, None
    backsteps = out_of_bounds = group_order_errors = n_bytes = 0
    previous_order = None
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            digest.update(line)
            n_bytes += len(line)
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"JSON inválido em {path}:{i}") from exc
            kind = row.get("type", "state")
            if footer is not None:
                raise ValueError(f"Registro após o rodapé de {path}")
            counter[kind] += 1
            if kind == "session":
                if i != 1 or any(row[k] != manifest[k] for k in ("session_id", "ticks_per_second")):
                    raise ValueError(f"Cabeçalho incompatível em {path}")
                header = row
                continue
            if kind == "end":
                footer = row
                continue
            clock = row.get("automation", row)
            ticks = clock.get("monotonic_ticks")
            if clock.get("run") not in (None, manifest["run"]):
                raise ValueError(f"Run incompatível em {path}:{i}")
            if kind == "state" and (clock.get("session") != manifest["session_id"] or
                                     clock.get("ticks_per_second") != manifest["ticks_per_second"]):
                raise ValueError(f"Sessão incompatível em {path}:{i}")
            if ticks is not None:
                backsteps += last_ticks is not None and ticks < last_ticks
                out_of_bounds += not manifest["start_monotonic_ticks"] <= ticks <= manifest["end_monotonic_ticks"]
                last_ticks = ticks
            if (order := row.get("order")) is not None:
                group_order_errors += order != (previous_order or 0) + 1
                previous_order = order
            yield row
    state = path.name == "game-state.v3.jsonl"
    if not state:
        if header is None or footer is None or footer["reason"] != manifest["reason"]:
            raise ValueError(f"Fechamento inválido em {path}")
        expected = sum(counter.values()) - 2
        if path.name == "weapon-diagnostics.jsonl":
            if footer["data_bytes"] != n_bytes - len(line) or group_order_errors:
                raise ValueError(f"Bytes ou ordem divergentes em {path}")
            if {k: v["records"] for k, v in footer["groups"].items()} != {k: v for k, v in counter.items() if k != "end"}:
                raise ValueError(f"Tipos divergentes no rodapé de {path}")
        if footer.get("records", footer.get("frames")) != expected:
            raise ValueError(f"Contagem inválida em {path}: {footer}")
    audit[path.name] = {"sha256": digest.hexdigest(), "size_bytes": n_bytes, "kinds": dict(counter),
                        "header": header, "footer": footer, "clock_reversals_file_order": backsteps,
                        "outside_closed_ticks": out_of_bounds, "order_errors": group_order_errors}


def camera_bounds(camera):
    if not camera or not camera["orthographic"]:
        return None
    ox, oy = xy(camera["origin_screen"])
    x1, xy1 = xy(camera["world_x1_screen"])
    yx1, y1 = xy(camera["world_y1_screen"])
    sx, sy = x1 - ox, y1 - oy
    if sx <= 0 or sy <= 0 or abs(xy1 - oy) > .01 or abs(yx1 - ox) > .01:
        return None
    return -ox / sx, -oy / sy, (camera["pixel_width"] - ox) / sx, (camera["pixel_height"] - oy) / sy


def _wave(t):
    return str(int(t // 60) + 1)


def _loss(h):
    return max(0., max(0., h["hp_before"]) - max(0., h["hp_after"]))


def _damage_pair(row):
    return tuple(row.get(k) for k in ("unity_frame", "source_enemy_id", "hp_before", "hp_after", "amount_at_source"))


def read_human(source=SOURCE, *, on_entity=None, poll=lambda: None):
    began = perf_counter()
    audit = {}
    close_bytes = (source / "run.closed.json").read_bytes()
    closed = json.loads(close_bytes)
    if not closed["writers_drained"] or closed["reason"] != "run_end" or closed["session_id"] != source.name:
        raise ValueError("Sessão humana ainda aberta, ou cópia não corresponde à sessão")
    audit["run.closed.json"] = {"sha256": sha256(close_bytes).hexdigest(), "size_bytes": len(close_bytes)}

    inputs, by_frame = [], {}
    raw_steps, physical_s = 0, 0.
    for row in scan(source / "input-replay.jsonl", closed, audit):
        frame, phys = row["unity_frame"], row["physics"]
        if frame in by_frame or (inputs and frame < inputs[-1]["frame"]):
            raise ValueError("Ordem ou unicidade do replay não confere")
        p = row["player"]
        step_s = phys["step_delta_s"] or 0.
        record = {"frame": frame, "ticks": row["monotonic_ticks"], "time_s": row["game_time_s"],
                  "physical_before_s": physical_s, "steps": phys["steps"], "step_s": step_s,
                  "move": xy(phys["move"]), "velocity": xy(phys["velocity"]),
                  "position_before": xy(phys["position_before"]),
                  "keys": (row["keys"] or {}).get("held"),
                  "position": xy(p["position"]) if p else None, "hp": p["hp"] if p else None,
                  "level": p["level"] if p else None, "xp": p["xp"] if p else None,
                  "paused": row["paused"], "level_up": row["level_up"], "running": row["running"],
                  "focused": row["focused"], "game_state": row["game_state"]}
        inputs.append(record)
        by_frame[frame] = record
        raw_steps += phys["steps"]
        physical_s += phys["steps"] * step_s
    input_profile = [row for row in inputs if row["hp"] is not None]
    if not input_profile:
        raise ValueError("Replay sem jogador observável")
    timebase = inputs[0]["ticks"]
    ticks_per_second = closed["ticks_per_second"]
    matches = defaultdict(Counter)
    offsets = defaultdict(list)

    def align(stream, row, stamp=None):
        frame = row.get("unity_frame")
        if frame is None:
            return None
        matched = by_frame.get(frame)
        matches[stream]["frame_exact" if matched else "unmatched"] += 1
        if matched and row.get("monotonic_ticks") is not None:
            offsets[stream].append(1000 * (row["monotonic_ticks"] - matched["ticks"]) / ticks_per_second)
            if stamp is not None:
                matches[stream]["game_clock_equal"] += abs(stamp - matched["time_s"]) < 1e-6
        return matched

    events = defaultdict(list)
    for row in scan(source / "events.jsonl", closed, audit):
        kind = row["type"]
        joined = align("events", row)
        if joined is not None:
            events[kind].append({**(row["data"] or {}), "unity_frame": row["unity_frame"],
                                 "ticks": row["monotonic_ticks"], "time_s": joined["time_s"]})
        elif row["unity_frame"] is None:
            events[kind].append(row["data"])
    for records in events.values():
        records.sort(key=lambda row: (row or {}).get("ticks", 0))

    states, xp_thresholds, last_seq, seq_skipped = [], defaultdict(set), None, 0
    for row in scan(source / "game-state.v3.jsonl", closed, audit):
        p = row["player"]
        clock = row["automation"]
        joined = align("game-state", clock)
        seq = row["seq"]
        if last_seq is not None:
            if seq <= last_seq:
                raise ValueError("Sequência de estado voltou no tempo")
            seq_skipped += max(0, seq - last_seq - 1)
        last_seq = seq
        if p and p.get("hp") is not None and joined:
            states.append({"time_s": joined["time_s"], "seq": seq, **p,
                           "game_state": row["run"]["game_state"]})
            xp_thresholds[p["level"]].add(p["xp_next"])
            matches["game-state"]["integer_time_equal"] += int(joined["time_s"]) == row["run"]["survived_seconds"]
            matches["game-state"]["position_equal_0p02u"] += bool(
                joined["position"] and hypot(p["x"] - joined["position"][0], p["y"] - joined["position"][1]) <= .02)

    weapons = defaultdict(list)
    projectile_shapes = {}
    for row in scan(source / "weapon-diagnostics.jsonl", closed, audit):
        d = row["data"]
        joined = align("weapon-diagnostics", row, d.get("game_time_s"))
        if row["type"] == "frame":
            for projectile in d.get("projectiles") or ():
                body = projectile.get("body") or {}
                size = body.get("size")
                if not body.get("enabled") or not size or not projectile.get("active"):
                    continue
                key = (projectile["weapon"]["level"], projectile["id"])
                prev = projectile_shapes.get(key, (0., 0.))
                projectile_shapes[key] = (max(size["x"], prev[0]), max(size["y"], prev[1]))
        else:
            weapons[row["type"]].append({**d, "ticks": row["monotonic_ticks"],
                                        "time_s": joined["time_s"] if joined else None})

    takes = [{"id": e["id"], "time_s": e["time_s"], "xp": e["xp_delta"], "value": e["value"],
              "position": xy(e["position"])} for e in events["pickup_take"] if (e["xp_delta"] or 0) > 0]
    deaths = {}
    for e in events["enemy_death"]:
        deaths.setdefault(e["id"], e["time_s"])
    removals = {e["id"]: e["time_s"] for e in events["enemy_despawn"] if not e["active_after"]}
    kill_times = sorted(deaths.values())
    take_times, xp_cumulative = [], [0.]
    for row in takes:
        take_times.append(row["time_s"])
        xp_cumulative.append(xp_cumulative[-1] + row["xp"])

    environment = None
    wave_definitions = defaultdict(dict)
    type_seen, first_seen, samples = {}, {}, []
    previous_gems, moving_gem_samples = {}, 0
    attraction_start = {e["id"]: e["time_s"] for e in events["pickup_attraction_start"]}
    next_sample = 0.
    last_snapshot = None
    time_gaps, gem_counts, available_xp, attracted_counts, amounts = [], [], [], [], []
    game_clock_errors = []
    for row in scan(source / "entities.jsonl", closed, audit):
        poll()
        d = row["data"]
        joined = align("entities", row, d["game_time_s"])
        t = d["game_time_s"]
        if last_snapshot is not None:
            if t < last_snapshot:
                raise ValueError("O relógio de entidades voltou no tempo")
            time_gaps.append(t - last_snapshot)
        last_snapshot = t
        if joined:
            game_clock_errors.append(abs(t - joined["time_s"]))
        env = d["environment"]
        environment = environment or {k: v for k, v in env.items() if k not in ("destructibles", "static_bodies")}
        wave = d["wave"]
        minute = str(wave["minute"])
        for field in ("spawn_type", "frequency_raw", "effective_spawn_frequency_raw", "minimum_last", "maximum_last",
                      "maximum", "starting_spawns", "regular_types", "boss_types"):
            value = wave[field]
            if value not in wave_definitions[minute].setdefault(field, []):
                wave_definitions[minute][field].append(value)

        gs = [g for g in d["pickups"] if g["gem"] and g["position"] is not None]
        gems_now = {g["id"]: xy(g["position"]) for g in gs}
        moved = {ident for ident, pos in gems_now.items() if ident in previous_gems and
                 hypot(pos[0] - previous_gems[ident][0], pos[1] - previous_gems[ident][1]) > .005}
        moving_gem_samples += len(moved)
        previous_gems = gems_now
        gem_counts.append(len(gs))
        available_xp.append(sum(g["value"] or 0 for g in gs))
        attracted_counts.append(sum(bool(g["attracted"]) for g in gs))
        amounts.extend(g["value"] for g in gs if g["value"] is not None)
        for e in d["enemies"]:
            ident, et = e["id"], e["type"]
            if et not in type_seen or not type_seen[et]:
                type_seen[et] = e["species"]
            first_seen.setdefault(ident, (t, et, e["position"]))
        if on_entity is not None:
            on_entity(d, joined)
        if not joined or joined["position"] is None or t < next_sample - 1e-8:
            continue
        # Retém somente um recorte leve, com os IDs necessários para reconstrução.
        next_sample = (int((t + 1e-8) / SAMPLE_S) + 1) * SAMPLE_S
        radius = ((env.get("player") or {}).get("player_body") or {}).get("radius")
        samples.append(Frame(t, joined["position"], joined["hp"], xp_cumulative[bisect_right(take_times, t)],
            bisect_right(kill_times, t), radius or 0., camera_bounds(env.get("camera")),
            {e["id"]: (*xy(e["position"]), e["type"], (e.get("body") or {}).get("radius") or 0.)
             for e in d["enemies"] if not e["dead"] and e["position"] is not None},
            {g["id"]: (*gems_now[g["id"]], g["value"],
                       g["id"] in moved or attraction_start.get(g["id"], float("inf")) <= t) for g in gs}))

    damage = [e for e in events["player_damage"] if _loss(e)]
    other = Counter(_damage_pair(e) for e in events["enemy_contact_damage"])
    same_damage = sum((Counter(map(_damage_pair, damage)) & other).values())
    times = [p["time_s"] for p in input_profile]
    heals, frame_losses = [], []
    for a, b in zip(input_profile, input_profile[1:]):
        diff = max(0, b["hp"]) - max(0, a["hp"])
        if diff > 0:
            heals.append({"time_s": b["time_s"], "hp_gained": diff, "frame": b["frame"]})
        if diff < 0:
            frame_losses.append({"time_s": b["time_s"], "hp_lost": -diff, "frame": b["frame"]})
    by_wave = defaultdict(Counter)
    for items, key, value in ((damage, "effective_hp_loss_hooks", _loss),
                              (frame_losses, "net_hp_loss_frame", lambda r: r["hp_lost"]),
                              (heals, "net_hp_gain_frame", lambda r: r["hp_gained"]),
                              (takes, "xp", lambda r: r["xp"])):
        for row in items:
            by_wave[_wave(row["time_s"])][key] += value(row)
    for t in kill_times:
        by_wave[_wave(t)]["deaths_confirmed"] += 1
    for row in events["enemy_spawn"]:
        if row.get("source") == "SpawnEnemyUnit":
            by_wave[_wave(row["time_s"])]["spawns_hook"] += 1

    timeline = []
    for sec in range(int(inputs[-1]["time_s"]) + 1):
        index = bisect_right(times, sec + 1e-7) - 1
        p = input_profile[max(index, 0)]
        lvl = p["level"]
        prior = {value for value in xp_thresholds.get(lvl - 1, set()) if value is not None}
        floor = 0 if lvl == 1 else next(iter(prior)) if len(prior) == 1 else None
        timeline.append({"time_s": sec, "source_time_s": p["time_s"], "hp": max(0, p["hp"]), "level": lvl,
                         "xp_total": p["xp"], "xp_this_level": p["xp"] - floor if floor is not None else None,
                         "xp_collected_hook": xp_cumulative[bisect_right(take_times, sec)],
                         "kills_confirmed": bisect_right(kill_times, sec)})

    fire = [r for r in events["weapon_fire"] if r["weapon"]["type"] == 3]
    whip_intervals = [b["time_s"] - a["time_s"] for a, b in zip(fire, fire[1:])
                      if a["weapon"]["level"] == b["weapon"]["level"] and b["time_s"] > a["time_s"]]
    loss_by_species = defaultdict(Counter)
    delays = [b["time_s"] - a["time_s"] for a, b in zip(damage, damage[1:])
              if a["source_enemy_id"] == b["source_enemy_id"] and b["time_s"] - a["time_s"] <= 1]
    for h in damage:
        ident = h["source_enemy_id"]
        h["enemy_type"] = first_seen.get(ident, (None, "unknown"))[1]
        data = loss_by_species[str(h["enemy_type"])]
        data.update(events=1, hp_lost=_loss(h), raw=h["amount_at_source"] or 0)
    end = input_profile[-1]
    summary = {
        "source": str(source), "closed": closed, "integrity": audit,
        "joins": {k: {**v, "offset_ms": quantiles(offsets[k])} for k, v in matches.items()},
        "clock": {"wall_from_close_s": (closed["end_monotonic_ticks"] - timebase) / ticks_per_second,
                  "physical_steps": raw_steps, "physical_sum_s": physical_s,
                  "active_game_s": inputs[-1]["time_s"], "max_entity_input_error_s": max(game_clock_errors),
                  "entity_game_gaps_s": quantiles([g for g in time_gaps if g > 1e-6]),
                  "game_state_seq_missing_ordinals": seq_skipped,
                  "input_frame_gaps": sum(b["frame"] - a["frame"] - 1 for a, b in zip(inputs, inputs[1:])),
                  "active_frames_without_input": sum(r["steps"] and r["move"] is None for r in inputs)},
        "end": {"time_s": inputs[-1]["time_s"], "hp": end["hp"], "level": end["level"],
                "xp_total": end["xp"], "xp_events_sum": xp_cumulative[-1],
                "xp_level_start": next(iter(xp_thresholds[end["level"] - 1]), None),
                "state_terminal": states[-1],
                "game_state": inputs[-1]["game_state"], "last_player_time_s": end["time_s"]},
        "start": {"player": input_profile[0], "environment": environment, "weapon_run": weapons["run_start"]},
        "hp": {"first_effective_contact": damage[0] if damage else None, "first_observed_loss": frame_losses[0] if frame_losses else None,
               "loss_hook_total": sum(map(_loss, damage)), "loss_frame_total": sum(r["hp_lost"] for r in frame_losses),
               "gain_frame_total": sum(r["hp_gained"] for r in heals), "damage_and_contact_duplicates": same_damage,
               "damage_events": damage, "frame_loss_events": frame_losses, "heals": heals,
               "damage_by_species": dict(loss_by_species), "same_enemy_repeat_s_under_1s": quantiles(delays),
               "lethal_damage_s": next((r["time_s"] for r in damage if r["hp_after"] <= 0), None)},
        "xp": {"thresholds_by_level": {k: sorted(v, key=str) for k, v in xp_thresholds.items()},
               "gem_takes": len(takes), "distinct_gem_take_ids": len({r["id"] for r in takes}),
               "take_value_matches_delta": sum(r["value"] == r["xp"] for r in takes),
               "gem_counts": quantiles(gem_counts), "available_xp": quantiles(available_xp),
               "attracted_counts": quantiles(attracted_counts), "individual_values": quantiles(amounts),
               "native_attraction_start_events": len(events["pickup_attraction_start"]),
               "gem_samples_moving_over_0p005u": moving_gem_samples,
               "value_sets": len(events["gem_value_set"]), "condense_calls": len(events["gem_condense"]),
               "value_sets_with_condense": sum(e.get("gem_condense_id") is not None for e in events["gem_value_set"]),
               "pickup_types": dict(Counter(e["pickup_type"] for e in events["pickup_take"]))},
        "levels": {str(level): next(r["time_s"] for r in input_profile if r["level"] == level)
                   for level in sorted({r["level"] for r in input_profile})},
        "loadouts": weapons["loadout"], "weapon_levels": sorted({r["weapon"]["level"] for r in fire}),
        "recorded_selections": events["level_up_selection"],
        "whip": {"fires": len(fire), "first_fire": fire[0] if fire else None,
                 "first_physical_window_s": ([by_frame[fire[0]["unity_frame"]]["physical_before_s"],
                                              by_frame[fire[0]["unity_frame"]]["physical_before_s"] +
                                              by_frame[fire[0]["unity_frame"]]["step_s"]] if fire else None),
                 "same_level_intervals_game_s": quantiles(whip_intervals),
                 "emissions": len(events["projectile_spawn"]), "hit_records": len(events["enemy_hit"]),
                 "emissions_by_level": dict(Counter(r["weapon"]["level"] for r in events["projectile_spawn"])),
                 "positive_enemy_hp_loss": sum(_loss(r) for r in events["enemy_hit"]),
                 "projectiles_with_damage": len({r["projectile_id"] for r in events["enemy_hit"] if
                                                _loss(r) > 0 and r["projectile_id"] is not None}),
                 "projectile_lifetime_wall_s": quantiles([r["lifetime_ticks"] / ticks_per_second
                                                           for r in events["projectile_despawn"]]),
                 "maximum_sampled_enabled_hitbox_by_level": {
                     str(level): {"width_u": quantiles([ab[0] for (lvl, _), ab in projectile_shapes.items() if lvl == level]),
                                  "height_u": quantiles([ab[1] for (lvl, _), ab in projectile_shapes.items() if lvl == level])}
                     for level in sorted({key[0] for key in projectile_shapes})},
                 "positive_gem_or_item_hp_delta": sum(max(0, x["hp_delta"] or 0) for x in events["pickup_take"])},
        "waves": dict(by_wave), "wave_observations": dict(wave_definitions), "types_seen": type_seen,
        "coverage_notes": events["coverage"], "read_failures": sorted({r["group"] for r in events["read_failed"]}),
        "timeline_1s": timeline, "sampled_frames_4hz": len(samples),
        "wall_seconds_to_read": perf_counter() - began}
    return summary, samples, inputs, events, takes, deaths, removals, first_seen
