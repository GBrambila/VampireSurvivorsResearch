"""Reconstrução offline de afastamentos e retornos com identidades persistentes."""

from collections import defaultdict
from dataclasses import dataclass
from math import cos, hypot, pi, sin
from statistics import median

import numpy as np

from vs_sim.research.spatial_observation import region_index


SAMPLE_S = 0.25
APPROACH_U = 0.8
RETREAT_U = 1.6
MIN_AWAY_S = 2.0
MAX_AWAY_S = 90.0
LOCAL_U = 1.25
GEM_DRIFT_U = 0.25


@dataclass(slots=True)
class Frame:
    time: float
    player: tuple[float, float]
    hp: float
    xp: float
    kills: int
    radius: float
    camera: tuple[float, float, float, float] | None
    # id -> (x, y, tipo experimental, raio físico)
    enemies: dict
    # id -> (x, y, valor, atraída)
    gems: dict


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def quantiles(values):
    if not values:
        return None
    lo, p05, p10, q1, med, q3, hi = np.quantile(values, (0, .05, .10, .25, .5, .75, 1)).tolist()
    return dict(n=len(values), min=lo, p05=p05, p10=p10, q1=q1, median=med, q3=q3, max=hi,
                mean=float(np.mean(values)))


def in_camera(camera, point):
    if camera is None:
        return None
    left, bottom, right, top = camera
    return left <= point[0] <= right and bottom <= point[1] <= top


def radii_at(frame):
    if frame.camera is None:
        return None
    x, y = frame.player
    l, b, r, t = frame.camera
    return .28 * (t - b) / 2, .58 * (t - b) / 2, max(
        hypot(cx - x, cy - y) for cx in (l, r) for cy in (b, t))


def gem_projection(frame):
    """Projeção offline do censo de gemas do contrato v2, antes do encoder."""
    radii = radii_at(frame)
    if radii is None:
        return None
    x, y = frame.player
    cells, detailed = defaultdict(list), []
    for ident, (gx, gy, value, _) in frame.gems.items():
        dx, dy = gx - x, gy - y
        d = hypot(dx, dy)
        cells[region_index(dx, dy, d, radii)].append((ident, value))
        if d <= radii[2]:
            detailed.append((d, ident, value))
    detailed.sort(key=lambda row: row[0])
    pins = detailed[:24]
    richest = max((row for row in detailed if row[2] is not None), key=lambda row: row[2], default=None)
    if richest is not None and richest not in pins:
        pins.append(richest)
    return radii, cells, {row[1] for row in pins}


def _window_opportunities(frames, takes):
    """Oportunidades geométricas por ID, com censura em lacunas."""
    tracks, recovered = {}, []
    visited = set()
    opportunities = 0
    taken_by_id = {row["id"]: row for row in takes}
    for i, frame in enumerate(frames):
        if i and frame.time - frames[i - 1].time > .55:
            tracks.clear()
            visited.clear()
        for ident, gem in frame.gems.items():
            if ident in tracks or gem[3] or distance(gem, frame.player) > APPROACH_U:
                continue
            if in_camera(frame.camera, gem) is not True:
                continue
            if ident not in visited:
                opportunities += 1
                visited.add(ident)
            tracks[ident] = [i, gem[:2], None, i, None]
        for ident, track in list(tracks.items()):
            first, anchor, departure, farthest, returned = track
            d, high = distance(anchor, frame.player), distance(anchor, frames[farthest].player)
            gem = frame.gems.get(ident)
            take = taken_by_id.get(ident)
            if gem is None:
                if (take and returned is not None and frames[returned].time - .30 <= take["time_s"]
                        <= frames[returned].time + 2.0 and take["time_s"] <= frame.time + 1e-6):
                    recovered.append((ident, anchor, first, departure, farthest, returned, i, take))
                del tracks[ident]
                continue
            if returned is not None:
                if frame.time - frames[returned].time > 2.0 or (d > APPROACH_U and not gem[3]):
                    del tracks[ident]
                continue
            if gem[3] or distance(anchor, gem) > GEM_DRIFT_U:
                del tracks[ident]
                continue
            if departure is None:
                if d > APPROACH_U:
                    track[2] = i
                    track[3] = i
                continue
            if frame.time - frames[departure].time > MAX_AWAY_S:
                del tracks[ident]
            elif d > high:
                track[3] = i
            elif d <= APPROACH_U:
                if high >= RETREAT_U and frame.time - frames[departure].time >= MIN_AWAY_S:
                    track[4] = i
                else:
                    track[:] = [i, anchor, None, i, None]
    return opportunities, recovered


def _approach_width(frame, anchor):
    """Raios retos livres até a região, com corpos congelados naquela amostra."""
    shapes = [(e[0] - anchor[0], e[1] - anchor[1], e[3] + frame.radius)
              for e in frame.enemies.values() if distance(e, anchor) <= LOCAL_U + e[3] + frame.radius]
    clear = []
    for bearing in range(8):
        x, y = sin(pi * bearing / 4), cos(pi * bearing / 4)
        if all(hypot(ex - x * max(0., min(LOCAL_U, ex * x + ey * y)),
                     ey - y * max(0., min(LOCAL_U, ex * x + ey * y))) > radius for ex, ey, radius in shapes):
            clear.append(bearing)
    return clear


def _threats(frame, anchor):
    return {ident: e for ident, e in frame.enemies.items() if distance(e, anchor) <= LOCAL_U}


def _density_effect(start, peak, end, anchor, deaths, removals):
    initial = _threats(start, anchor)
    final = _threats(end, anchor)
    delta = peak.player[0] - start.player[0], peak.player[1] - start.player[1]
    dz = hypot(*delta)
    moved, died, removed, unknown = [], [], [], []
    for ident in initial.keys() - final.keys():
        a = initial[ident]
        b = end.enemies.get(ident)
        if b is not None:
            shift = (b[0] - a[0], b[1] - a[1])
            along = (shift[0] * delta[0] + shift[1] * delta[1]) / dz if dz else 0.
            moved.append({"id": ident, "type": a[2], "initial_xy": a[:2], "return_xy": b[:2],
                          "shift_u": hypot(*shift), "along_retreat_u": along})
        elif start.time <= deaths.get(ident, -1) <= end.time:
            died.append(ident)
        elif start.time <= removals.get(ident, -1) <= end.time:
            removed.append(ident)
        else:
            unknown.append(ident)
    following = [row for row in moved if row["along_retreat_u"] >= .35]
    return {"density_at_departure": len(initial), "density_at_return": len(final),
            "density_drop": len(initial) - len(final), "shifted_alive": sorted(moved, key=lambda row: row["id"]),
            "following_alive": sorted(row["id"] for row in following), "known_kills": sorted(died),
            "known_removals": sorted(removed), "unknown_missing": sorted(unknown),
            "new_in_region": sorted(final.keys() - initial.keys()),
            "open_bearings_before": _approach_width(start, anchor), "open_bearings_after": _approach_width(end, anchor)}


def _coverage(frames, anchors):
    duration = defaultdict(float)
    seq = []
    for a, b in zip(frames, frames[1:]):
        dt = b.time - a.time
        projection = gem_projection(a)
        targets = set(anchors) & a.gems.keys()
        if projection is None or not targets or dt > .55:
            duration["unknown_s"] += dt
            continue
        radii, cells, pins = projection
        target_cells = {key: [(ident, value) for ident, value in items if ident in targets]
                        for key, items in cells.items() if any(ident in targets for ident, _ in items)}
        values = [a.gems[ident] for ident in targets]
        if all(in_camera(a.camera, point) is False for point in values):
            duration["outside_camera_s"] += dt
        if all(distance(a.player, point) > radii[2] for point in values):
            duration["outside_detail_s"] += dt
        if not pins.intersection(targets):
            duration["no_individual_pin_s"] += dt
        if target_cells:
            duration["represented_in_regions_s"] += dt
        mixed = any(len(items) != len(cells[key]) for key, items in target_cells.items())
        if mixed:
            duration["shares_bin_with_other_xp_s"] += dt
        distant = all(key >= 24 for key in target_cells)
        if distant:
            duration["far_only_s"] += dt
        seq.append({"time_s": a.time, "cells": sorted(target_cells), "pinned": sorted(pins & targets),
                    "outside_camera_ids": sorted(i for i in targets if not in_camera(a.camera, a.gems[i])),
                    "target_xp": sum(a.gems[i][2] or 0 for i in targets),
                    "other_xp_in_target_cells": sum(value or 0 for key in target_cells
                                                    for i, value in cells[key] if i not in targets)})
    return dict(duration), seq


def detect_maneuvers(frames, takes, *, deaths=None, removals=None, hp_losses=(), details=True):
    opportunities, candidates = _window_opportunities(frames, takes)
    groups = []
    for candidate in sorted(candidates, key=lambda row: row[7]["time_s"]):
        _, anchor, _, begin, _, back, _, _ = candidate
        group = next((group for group in reversed(groups) if abs(frames[back].time - frames[group[0][5]].time) <= 2
                      and abs(frames[begin].time - frames[group[0][3]].time) <= 2
                      and distance(anchor, group[0][1]) <= APPROACH_U), None)
        if group is None:
            groups.append([candidate])
        else:
            group.append(candidate)

    result = []
    for group in groups:
        ids = {row[0]: row[1] for row in group}
        anchor = tuple(median(p[k] for p in ids.values()) for k in (0, 1))
        first = min(row[2] for row in group)
        begin = min(row[3] for row in group)
        back = min(row[5] for row in group)
        end = max(row[6] for row in group)
        last_near = frames[max(first, begin - 1)]
        peak = max(range(begin, back), key=lambda i: distance(anchor, frames[i].player))
        start, summit, returned, final = last_near, frames[peak], frames[back], frames[end]
        collected = [row[7] for row in group]
        first_take, last_take = min(c["time_s"] for c in collected), max(c["time_s"] for c in collected)
        effect = _density_effect(start, summit, returned, anchor, deaths or {}, removals or {})
        followers = set(effect["following_alive"])
        freed = next((frame.time for frame in frames[begin:back + 1]
                      if len(_threats(frame, anchor)) < effect["density_at_departure"] and
                      any(ident in frame.enemies and distance(frame.enemies[ident], anchor) > LOCAL_U
                          for ident in followers)), None)
        coverage, projection = _coverage(frames[begin:back + 1], ids)
        row = {"anchor": anchor, "gem_ids": sorted(ids), "take_events": collected,
               "initial_opportunity_s": frames[first].time, "departure_s": frames[begin].time,
               "turn_s": summit.time, "return_s": returned.time, "first_take_s": first_take, "last_take_s": last_take,
               "max_separation_u": distance(anchor, summit.player), "exposure_waves": sorted({
                   int(t // 60) + 1 for t in (start.time, final.time)}),
               "xp_recovered": sum(c["xp"] for c in collected), "hp_net_loss": start.hp - final.hp,
               "hp_lost": sum(loss for time, loss in hp_losses if start.time < time <= final.time),
               "kills": final.kills - start.kills, "elapsed_to_first_xp_s": first_take - frames[begin].time,
               "delay_from_opportunity_s": first_take - frames[first].time,
               "away_s": returned.time - frames[begin].time, "retreat_s": summit.time - frames[begin].time,
               "return_travel_s": returned.time - summit.time, "space_freed_s": freed,
               "release_duration_s": freed - frames[begin].time if freed is not None else None,
               "displacement_confirmed": bool(followers and effect["density_drop"] > 0),
               "threat_effect": effect, "coverage": coverage}
        if details:
            row["trajectory"] = [[f.time, *f.player, f.hp, f.xp, len(_threats(f, anchor))] for f in frames[first:end + 1]]
            row["availability"] = projection
            row["snapshots"] = [
                {"time_s": f.time, "player": f.player, "camera": f.camera,
                 "enemies": {i: e for i, e in f.enemies.items() if i in followers or distance(e, anchor) <= LOCAL_U * 2},
                 "gems": {i: g for i, g in f.gems.items() if i in ids or distance(g, anchor) <= APPROACH_U * 1.5}}
                for f in (frames[first], start, summit, returned, final)]
        result.append(row)
    return {"unique_gem_opportunities": opportunities, "maneuvers": result}
