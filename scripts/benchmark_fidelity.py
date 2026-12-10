"""Medições de fidelidade por exposição e replays locais, fora do motor."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from math import atan2, degrees, hypot
from unittest.mock import patch

import numpy as np

from .benchmark_maneuvers import Frame, distance, in_camera, quantiles
from .benchmark_recording import camera_bounds, xy
from vs_sim.config import load_config
from vs_sim.sim import Enemy, Simulation
from vs_sim.swarm_calibration import _measure as measure_swarm


SCENARIO = "config/forest_rl_315s.json"
DT = 1 / 60
T_MAX = 315.
LOCAL_WINDOW = .5
TARGETS = tuple(range(10, 315, 5))


def _minute(t):
    return str(int((t + 1e-7) // 60) + 1)


def _num(summary, key, values):
    summary[key].extend(x for x in values if x is not None)


def _bearing(anchor, target):
    return int(((degrees(atan2(target[0] - anchor[0], target[1] - anchor[1])) + 22.5) % 360) // 45)


def _compact_geometry(points, radius):
    if not points:
        return {}
    coords = np.asarray([p[:2] for p in points])
    lengths = np.sqrt(np.square(coords).sum(1))
    gaps = lengths - radius - np.asarray([p[3] for p in points])
    close = lengths <= 2.
    if close.sum() < 2:
        return {"nearest_u": float(lengths.min()), "clearance_u": float(gaps.min())}
    coords = coords[close]
    r = np.asarray([p[3] for p in points])[close]
    pair_sq = np.square(coords[:, None] - coords[None, :]).sum(2)
    np.fill_diagonal(pair_sq, np.inf)
    d = np.sqrt(pair_sq)
    nearest_gap = d - (r[:, None] + r[None, :])
    upper = np.triu_indices(len(coords), 1)
    return {"nearest_u": float(lengths.min()), "clearance_u": float(gaps.min()),
            "neighbor_nearest_median_u": float(np.median(d.min(1))),
            "pair_distance_median_u": float(np.median(d[upper])),
            "overlap_pair_share": float(np.mean(nearest_gap[upper] < -.01)),
            "local_cluster_rms_u": float(np.sqrt(np.square(coords - coords.mean(0)).sum(1).mean()))}


class PhysicalCensus:
    """Estatística agregada no espaço de mundo, em amostras de um segundo."""

    def __init__(self):
        self.waves = defaultdict(lambda: defaultdict(list))
        self.species = defaultdict(lambda: defaultdict(list))
        self.transitions = Counter()
        self.series = []
        self.clusters = {}
        self.next_sample = 0.
        self.previous = self.previous_at_summary = None

    def sample(self, f, details):
        # details: id -> desired, HP atual, HP inicial, ataque, tamanho, corpo efetivo.
        minute = _minute(f.time)
        previous = self.previous
        dt = f.time - previous.time if previous else 0.
        if f.time + 1e-7 >= self.next_sample:
            self.next_sample = int(f.time + 1e-7) + 1.
            px, py = f.player
            grouped = defaultdict(list)
            regions = defaultdict(set)
            for ident, e in f.enemies.items():
                grouped[e[2]].append((ident, e))
                if distance(e, f.player) <= 2.:
                    regions["near"].add(ident)
            threat = _compact_geometry([(e[0] - px, e[1] - py, e[2], e[3]) for e in f.enemies.values()], f.radius)
            metrics = {"population": len(f.enemies), "visible": sum(in_camera(f.camera, e) is True for e in f.enemies.values())
                       if f.camera is not None else None, "near_1u": sum(distance(e, f.player) <= 1 for e in f.enemies.values()),
                       "near_2u": len(regions["near"]), "gems": len(f.gems), "gems_xp": sum((v or 0) for _, _, v, _ in f.gems.values()),
                       "gems_visible": sum(in_camera(f.camera, gem) is True for gem in f.gems.values()) if f.camera is not None else None,
                       **threat}
            if self.previous_at_summary is not None and f.time - self.previous_at_summary.time < 1.3:
                old_f = self.previous_at_summary
                old = {i for i, e in old_f.enemies.items() if distance(e, old_f.player) <= 2}
                retained = old & regions["near"]
                metrics["near_cohort_retention"] = len(retained) / len(old) if old else None
                linked = [i for i in old if i in f.enemies]
                if len(linked) >= 3:
                    a = np.array([old_f.enemies[i][:2] for i in linked])
                    b = np.array([f.enemies[i][:2] for i in linked])
                    player_diff = np.array(f.player) - old_f.player
                    speed = np.linalg.norm(player_diff)
                    metrics["same_ids_cluster_rms_change_u"] = float(np.sqrt(np.square(b - b.mean(axis=0)).sum(1).mean())
                        - np.sqrt(np.square(a - a.mean(axis=0)).sum(1).mean()))
                    metrics["cluster_moves_with_player_u"] = (float((b - a).mean(axis=0) @ player_diff / speed)
                                                                  if speed >= .5 else None)
            self.previous_at_summary = f
            for name, value in metrics.items():
                _num(self.waves[minute], name, (value,))
            self.series.append({"time_s": f.time, "wave": int(minute), "hp": f.hp, "xp": f.xp, **metrics,
                                "composition": dict(Counter(e[2] for e in f.enemies.values()))})
            for kind, rows in grouped.items():
                dest = self.species[(minute, str(kind))]
                _num(dest, "population_when_present", (len(rows),))
                _num(dest, "visible_when_present", (sum(in_camera(f.camera, e) is True for _, e in rows)
                                                    if f.camera else None,))
                _num(dest, "near_1u", (sum(distance(e, f.player) <= 1 for _, e in rows),))
                for ident, e in rows:
                    desired, hp, max_hp, contact, size, center = details[ident]
                    for key, value in (("radius_u", e[3]), ("hp", hp), ("max_hp", max_hp), ("raw_contact", contact),
                                       ("desired_u_s", hypot(*desired) if desired else None),
                                       ("body_width_u", size[0] if size else None), ("body_height_u", size[1] if size else None),
                                       ("body_center_offset_u", distance(center, e) if center else None),
                                       ("distance_u", distance(e, f.player))):
                        _num(dest, key, (value,))
                    if previous is not None and ident in previous.enemies and .07 <= dt <= .4:
                        jump = distance(e, previous.enemies[ident])
                        if jump > max(.85, 4 * hypot(*(desired or (0, 0))) * dt):
                            self.transitions[(minute, str(kind))] += 1
                        else:
                            _num(dest, "effective_same_id_u_s", (jump / dt,))
        self.previous = f

    def report(self):
        return {"waves": {k: {name: quantiles(values) for name, values in group.items()}
                          for k, group in self.waves.items()},
                "species_by_wave": {f"{w}/{kind}": {**{name: quantiles(values) for name, values in metrics.items()},
                                                   "apparent_position_jumps": self.transitions[(w, kind)]}
                                    for (w, kind), metrics in self.species.items()},
                "series_1s": self.series}


class HumanPhysical:
    def __init__(self):
        self.census = PhysicalCensus()
        self.queue = iter(TARGETS)
        self.target = next(self.queue, None)
        self.window_start = None
        self.windows = []
        self.swarm_samples = []
        self.player_centers = []
        self.clearance_delta = defaultdict(list)
        self.clearance_sign_changes = Counter()
        self.special_lives = {}

    def __call__(self, data, input_row):
        if not input_row or input_row["position"] is None:
            return
        p, t = input_row["position"], data["game_time_s"]
        env = data["environment"]
        player_body = env["player"].get("player_body") or {}
        alive = [e for e in data["enemies"] if not e["dead"] and e["position"] is not None]
        frame = Frame(t, p, input_row["hp"], input_row["xp"], 0, player_body.get("radius") or 0.,
                      camera_bounds(env["camera"]),
                      {e["id"]: (*xy(e["position"]), e["type"], (e.get("body") or {}).get("radius") or 0.)
                       for e in alive},
                      {g["id"]: (*xy(g["position"]), g["value"], g["attracted"])
                       for g in data["pickups"] if g["gem"] and g["position"] is not None})
        details = {e["id"]: (xy(e["velocity"]), e["hp"], e["maxHp"], e["attackPower"], xy((e.get("body") or {}).get("size")),
                              xy((e.get("body") or {}).get("center"))) for e in alive}
        self.census.sample(frame, details)
        if (center := xy(player_body.get("center"))) is not None and t > .5:
            self.player_centers.append(distance(center, p))
            for e in alive:
                body = e.get("body") or {}
                origin = xy(e["position"])
                if not body.get("enabled") or not body.get("circle") or distance(origin, p) > 1.:
                    continue
                enemy_center = xy(body.get("center"))
                if enemy_center is None or body["radius"] is None:
                    continue
                radius = frame.radius + body["radius"]
                by_origins = distance(origin, p) - radius
                by_centers = distance(enemy_center, center) - radius
                key = f"{_minute(t)}/{e['type']}"
                self.clearance_delta[key].append(by_origins - by_centers)
                self.clearance_sign_changes[key] += (by_origins <= 0.) != (by_centers <= 0.)
        cohort = [e for e in data["enemies"] if e["type"] == 6]
        if cohort:
            self.swarm_samples.append((t, cohort, env["camera"], data["wave"]["despawn_rect"]))
        for e in alive:
            if e["type"] not in (3, 16, 53, 1424):
                continue
            row = self.special_lives.setdefault(e["id"], {"type": e["type"], "first_s": t, "first_hp": e["hp"],
                                                          "first_distance_u": distance(xy(e["position"]), p),
                                                          "ever_in_camera": False})
            row.update(last_alive_s=t, last_alive_hp=e["hp"], last_distance_u=distance(xy(e["position"]), p),
                       ever_in_camera=row["ever_in_camera"] or in_camera(frame.camera, xy(e["position"])) is True)
        if self.target is not None and t >= self.target:
            if self.window_start is None:
                self.window_start = (frame, details, xy(player_body.get("center")))
            elif t >= self.window_start[0].time + LOCAL_WINDOW:
                self.windows.append((self.window_start, (frame, details, xy(player_body.get("center")))))
                self.window_start, self.target = None, next(self.queue, None)


def human_lifetimes(events, first_seen, inputs):
    location = {p["frame"]: p["position"] for p in inputs if p["position"] is not None}
    born = {}
    births = defaultdict(list)
    deaths = {e["id"]: e["time_s"] for e in events["enemy_death"]}
    terminal_events = {e["id"]: e["time_s"] for e in events["enemy_despawn"] if not e["active_after"]}
    for e in events["enemy_spawn"]:
        if e.get("source") == "SpawnEnemyUnit":
            born[e["id"]] = (e["time_s"], e["enemy_type"])
            src = location.get(e["unity_frame"])
            key = (_minute(e["time_s"]), str(e["enemy_type"]))
            births[key].append((e["time_s"], distance(src, xy(e["position"])) if src and e["position"] else None,
                                _bearing(src, xy(e["position"])) if src and e["position"] else None))
    known = set(born) | set(first_seen) | set(terminal_events)
    counts = defaultdict(Counter)
    for ident in known:
        obs = first_seen.get(ident)
        kind = str(born[ident][1]) if ident in born else str(obs[1]) if obs else "unknown"
        counts[kind].update(ids=1, snapshot_seen=int(obs is not None), spawn_hook=int(ident in born),
                            confirmed_is_dead=int(ident in deaths), despawn=int(ident in terminal_events),
                            despawn_without_dead_signal=int(ident in terminal_events and ident not in deaths))
    by_wave = {}
    for (wave, kind), rows in births.items():
        by_wave[f"{wave}/{kind}"] = {"n": len(rows), "distance_from_player_u": quantiles([r[1] for r in rows if r[1] is not None]),
                                     "bearing": dict(Counter(r[2] for r in rows if r[2] is not None)),
                                     "spawn_events_by_second": dict(Counter(int(r[0]) for r in rows))}
    local = defaultdict(list)
    for ident, t in terminal_events.items():
        if ident not in born:
            continue
        start, kind = born[ident]
        local[str(kind)].append(t - start)
    firsts = sorted((t, ident, kind) for ident, (t, kind) in born.items() if kind in (3, 6, 16, 53, 1424))
    groups = defaultdict(list)
    for t, ident, kind in firsts:
        if not groups[kind] or t - groups[kind][-1]["last_birth_s"] > .50:
            groups[kind].append({"first_birth_s": t, "last_birth_s": t, "ids": []})
        groups[kind][-1]["last_birth_s"] = t
        groups[kind][-1]["ids"].append(ident)
    for batches in groups.values():
        for row in batches:
            ids = row["ids"]
            row["size"] = len(ids)
            row["confirmed_dead_n"] = sum(i in deaths for i in ids)
            row["removed_without_is_dead_n"] = sum(i in terminal_events and i not in deaths for i in ids)
            row["despawn_time_s"] = quantiles([terminal_events[i] for i in ids if i in terminal_events])
    return {"births_by_wave_type": by_wave, "life_counts": dict(counts),
            "paired_spawn_to_despawn_s": {k: quantiles(v) for k, v in local.items()},
            "special_batches_by_type": dict(groups),
            "death_attribution_note": "IsDead confirmado em alguma fase, sem causa completa em todos os IDs"}


def _move(row):
    move = row["move"]
    if move is not None:
        return move[0], -move[1]
    mask = row["keys"] or 0
    return (float(bool(mask & (8 | 128))) - bool(mask & (2 | 64)),
            float(bool(mask & (4 | 32))) - bool(mask & (1 | 16)))


def input_only(config, inputs):
    """Controle isolado com o dt observado e o mesmo motor de movimento."""
    isolated = Simulation(replace(config, waves=(), encounter=None, initial_enemy_count=0))
    errors, speeds, remainders = [], [], []
    start = next(p["position"] for p in inputs if p["position"])
    prior = start
    for row in inputs:
        if row["time_s"] > T_MAX or isolated.done:
            break
        if not row["steps"] or row["position"] is None:
            continue
        dt = row["step_s"] * row["steps"]
        command = _move(row)
        if not any(command):
            remainders.append(distance(row["position"], prior))
        else:
            speeds.append(distance(row["position"], prior) / dt)
        result = isolated.step(command, min(dt, config.duration - isolated.t))
        errors.append(distance((isolated.player.x + start[0], -isolated.player.y + start[1]), row["position"]))
        prior = row["position"]
    return {"steps": len(errors), "simulated_s": result.time, "position_error_u": quantiles(errors),
            "final_error_u": errors[-1], "observed_speed_u_s_when_commanded": quantiles(speeds),
            "observed_residual_u_without_command": quantiles(remainders)}


def free_replay(config, inputs, seed, poll):
    """Replay dos comandos sem reposição de HP ou populações nativas."""
    sim = Simulation(config, seed=seed)
    census = PhysicalCensus()
    root = next(p["position"] for p in inputs if p["position"])
    errors, births, frames = [], defaultdict(list), {}
    removed = Counter()
    observed, dead = set(), set()
    native_by_time = [r for r in inputs if r["position"] is not None]
    took = []

    def world(x, y):
        return root[0] + x, root[1] - y

    add = sim._add_enemy

    def birth(*args, **kwargs):
        add(*args, **kwargs)
        e = sim.enemies[-1]
        key = f"{_minute(sim.t)}/{e.experimental_id}"
        births[key].append((sim.t, hypot(e.x - sim.player.x, e.y - sim.player.y),
                            _bearing(world(sim.player.x, sim.player.y), world(e.x, e.y)), kwargs.get("special", False)))

    for e in sim.enemies:
        births[f"1/{e.experimental_id}"].append((0., hypot(e.x - sim.player.x, e.y - sim.player.y),
            _bearing(world(sim.player.x, sim.player.y), world(e.x, e.y)), False))
    cursor, next_census = 0, 0.
    t_rows = [row["time_s"] for row in native_by_time]
    with patch.object(sim, "_add_enemy", birth):
        for i, row in enumerate(inputs):
            if sim.done or row["time_s"] > T_MAX:
                break
            if i % 120 == 0:
                poll()
            if not row["steps"]:
                continue
            old_gems = sim.progression.gems.entities.copy()
            prev_xp = sim.progression.collected_xp
            sim.advance_ticks(_move(row), row["steps"])
            while sim.pending_upgrades:
                sim.choose_upgrade(next((o.equipment_id for o in sim.pending_upgrades if o.equipment_id == "HorizontalSlash"),
                                        sim.pending_upgrades[0].equipment_id))
            for hit in sim.combat_events[cursor:]:
                if hit.kind == "enemy_died":
                    dead.add(hit.enemy_id)
            cursor = len(sim.combat_events)
            p = world(sim.player.x, sim.player.y)
            if sim.progression.collected_xp != prev_xp:
                took.extend(distance(p, world(g.x, g.y))
                            for i, g in old_gems.items() if i not in sim.progression.gems.entities)
            native = native_by_time[min(bisect_left(t_rows, sim.t), len(t_rows) - 1)]
            errors.append(distance(p, native["position"]))
            if sim.t < next_census - 1e-7 and not sim.done:
                continue
            next_census = sim.t + .20
            l, h = config.viewport.width / 2, config.viewport.height / 2
            e = {a.id: (*world(a.x, a.y), a.experimental_id, a.radius) for a in sim.enemies}
            frame = Frame(sim.t, p, sim.player.hp, sim.progression.collected_xp, sim.kills, sim.player.radius,
                          (p[0] - l, p[1] - h, p[0] + l, p[1] + h), e,
                          {g.id: (*world(g.x, g.y), g.xp, g.attracted) for g in sim.progression.gems.entities.values()})
            census.sample(frame, {a.id: (a.desired_velocity, a.hp, a.hp_max, a.contact_damage, (2*a.radius, 2*a.radius),
                                         world(a.x, a.y)) for a in sim.enemies})
            removed.update({_minute(sim.t): len(observed - e.keys() - dead)})
            observed = set(e)
            for mark in (30, 65, 125, 135, 185, 245, 300, 312):
                if mark not in frames and sim.t >= mark:
                    frames[mark] = frame
    damage = defaultdict(Counter)
    for event in sim.combat_events:
        if event.kind in ("contact_damage", "damage"):
            damage[_minute(event.time)][event.kind] += event.hp_before - event.hp_after
        if event.kind == "attack_created":
            damage[_minute(event.time)]["attack_created"] += 1
    return {"seed": seed, "time_s": sim.t, "hp": max(0., sim.player.hp), "level": sim.player.level,
            "xp": sim.progression.collected_xp, "victory": sim.victory, "kills": sim.kills,
            "upgrades": sim.progression.selections, "position_error_u": quantiles(errors),
            "census": census.report(), "damage_by_wave": dict(damage),
            "births_by_wave_type": {key: {"n": len(rows), "distance_from_player_u": quantiles([r[1] for r in rows]),
                                         "bearing": dict(Counter(r[2] for r in rows)),
                                         "special": sum(r[3] for r in rows),
                                         "spawn_events_by_second": dict(Counter(int(r[0]) for r in rows))}
                                    for key, rows in births.items()},
            "observed_losses_without_kill_in_sample": dict(removed),
            "collection_distance_u": quantiles(took), "merged_gems": sim.progression.gems.consolidated,
            "census_without_native_commands": sum(r["steps"] and r["move"] is None for r in inputs
                                                 if r["time_s"] <= sim.t)}, frames


def local_replays(config, windows, events, poll):
    """Compara perseguição e separação com posições iniciais observadas."""
    definitions = {spec.experimental_id: (name, spec) for name, spec in config.enemy_types.items() if spec.behavior == "chase"}
    unsafe_times = defaultdict(list)
    for h in events["enemy_hit"]:
        unsafe_times[h["enemy_id"]].append(h["time_s"])
    result, drawings = [], []
    for (a, da, player_a), (b, db, player_b) in windows:
        poll()
        if not player_a or not player_b or not .5 <= b.time - a.time <= .73:
            continue
        sim = Simulation(config, seed=0)
        sim.enemies.clear()
        sim.player.x, sim.player.y = player_a[0], -player_a[1]
        sim.player.hp = a.hp
        added, evaluated = {}, []
        for ident, e in a.enemies.items():
            if e[2] not in definitions or ident not in b.enemies or not da[ident][-1] or not db[ident][-1] or not e[3]:
                continue
            if distance(e, a.player) > 6 or any(a.time <= t <= b.time for t in unsafe_times[ident]):
                continue
            if distance(e, b.enemies[ident]) > .8:
                continue
            kind, spec = definitions[e[2]]
            x, y = da[ident][-1]
            sim.enemies.append(Enemy(ident, kind, x, -y, da[ident][1], spec.speed, da[ident][3] or 0.,
                                     e[3], spec.xp, experimental_id=e[2]))
            added[ident] = (*da[ident][-1], e[2], e[3])
            evaluated.append(ident)
        n = round((b.time - a.time) / DT)
        if not evaluated or n == 0:
            continue
        movement = ((player_b[0] - player_a[0]) / n, -(player_b[1] - player_a[1]) / n)
        for _ in range(n):
            sim.player.x += movement[0]
            sim.player.y += movement[1]
            sim._update_enemies(DT, movement, len(sim.enemies), 0.)
        end = {e.id: (e.x, -e.y, e.experimental_id, e.radius) for e in sim.enemies}
        ref = {i: (*db[i][-1], b.enemies[i][2], b.enemies[i][3]) for i in evaluated}
        grouped = defaultdict(list)
        time = b.time - a.time
        for i in evaluated:
            grouped[b.enemies[i][2]].append({"error_u": distance(end[i], ref[i]),
                "real_travel_u_s": distance(added[i], ref[i]) / time, "sim_travel_u_s": distance(added[i], end[i]) / (n * DT)})
        summary = {"start_s": a.time, "end_s": b.time, "ticks": n, "n": len(evaluated),
                   "real_geometry": _compact_geometry([(e[0] - player_b[0], e[1] - player_b[1], e[2], e[3])
                                                       for e in ref.values()], b.radius),
                   "sim_geometry": _compact_geometry([(e[0] - player_b[0], e[1] - player_b[1], e[2], e[3])
                                                       for e in end.values()], sim.player.radius),
                   "error_u": quantiles([distance(end[i], ref[i]) for i in evaluated]),
                   "by_type": {k: {stat: quantiles([r[stat] for r in entries]) for stat in entries[0]}
                               for k, entries in grouped.items()}}
        result.append(summary)
        if any(abs(a.time - t) <= .35 for t in (30, 65, 125, 185, 245, 295, 310)):
            drawings.append({"start_s": a.time, "end_s": b.time, "player_start": player_a, "player_end": player_b,
                             "camera": b.camera, "start": added, "real": ref, "sim": end,
                             "gems": {i: g for i, g in b.gems.items() if distance(g, player_b) < 5}})
    return result, drawings


def analyze_fidelity(capture, inputs, events, first_seen, summary, *, poll=lambda: None):
    config = load_config(SCENARIO)
    native = capture.census.report()
    replays = [free_replay(config, inputs, seed, poll) for seed in (2101, 2102, 2103)]
    windows, drawings = local_replays(config, capture.windows, events, poll)
    def point(vector):
        return dict(zip(("x", "y"), vector)) if vector is not None else None

    callback_rows = defaultdict(list)
    for kind, field in (("enemy_spawn", "id"), ("enemy_hit", "enemy_id"), ("enemy_death", "id"), ("enemy_despawn", "id")):
        for e in events[kind]:
            callback_rows[e[field]].append({"type": kind, "unity_frame": e["unity_frame"], "data": e})
    adapted = {r["frame"]: {"game_time_s": r["time_s"], "keys": {"held": r["keys"]},
                            "player": {"position": point(r["position"])},
                            "physics": {"position_before": point(r["position_before"])}} for r in inputs}
    swarm = measure_swarm(adapted, capture.swarm_samples, callback_rows)
    for row in swarm["formations"]:
        points = row.pop("points")
        row.pop("vectors")
        row["spawn_width_u"] = max(v[0] for v in points) - min(v[0] for v in points)
        row["spawn_height_u"] = max(v[1] for v in points) - min(v[1] for v in points)
    return {
        "scenario": SCENARIO, "scope_s": T_MAX,
        "config": {"player_speed_u_s": config.player_speed, "hp_max": config.player_max_hp, "radius_u": config.player_radius,
                   "armor": config.player_armor, "contact_per_enemy_s": config.contact_cooldown,
                   "global_invulnerability_s": config.player_invulnerability, "camera": asdict(config.viewport),
                   "enemy_types": {name: asdict(s) for name, s in config.enemy_types.items()},
                   "waves": [asdict(w) for w in config.waves], "separation": asdict(config.separation),
                   "encounter": asdict(config.encounter), "equipment": config.progression.starting_equipment,
                   "eligible_upgrades": sorted(s.id for s in config.progression.equipment),
                   "base_player_stats": asdict(config.progression.player_stats.base),
                   "gem_model": asdict(config.progression.gems)},
        "native": native, "native_lifetimes": human_lifetimes(events, first_seen, inputs),
        "native_swarm_calibration": swarm, "special_native_lives": capture.special_lives,
        "native_player_body_center_offset_u": quantiles(capture.player_centers),
        "clearance_origin_minus_body_center_for_enemy_within_1u": {
            k: {"delta_u": quantiles(v), "absolute_delta_u": quantiles(list(map(abs, v))),
                "different_overlap_sign": capture.clearance_sign_changes[k]} for k, v in capture.clearance_delta.items()},
        "input_only": input_only(config, inputs), "free_replays": [r for r, _ in replays], "local_windows": windows,
        "local_calibration": "Coorte de perseguidores estáveis, sem dano recebido por Whip na janela. Posições de corpos no início, "
                             "deslocamento observado do jogador em linha reta. Mede apenas perseguição e separação na coorte, "
                             "sem validar contatos, spawns, golpes ou dano. Exclui não pareados e saltos acima de 0,8 u.",
        "native_pickup_distance_u": quantiles([distance(xy(e["position"]), p["position"])
                    for e in events["pickup_take"] if (e["xp_delta"] or 0) > 0 and e["position"] and
                    (p := next((r for r in inputs[max(0, e["unity_frame"] - inputs[0]["frame"] - 1):
                                                   e["unity_frame"] - inputs[0]["frame"] + 2]
                                if r["frame"] == e["unity_frame"] and r["position"]), None))]),
        "native_post315_waves": {k: v for k, v in summary["wave_observations"].items() if int(k) >= 5},
    }, drawings
