"""Contrafactuais curtos de contato e de fronteiras da observação V4."""

from collections import Counter
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, pi, sin
from unittest.mock import patch

import numpy as np

from vs_sim import sim as engine
from vs_sim.research import spatial_observation as spatial
from vs_sim.rl import Action

from .ppo_behavior_replay import clone_episode, rng_copy, state_signature, step_with_walls
from .ppo_observation_panel import WallProbe


STEP_U = 0.0001
MAX_EDIT_U = 0.10
KINDS = ("quota", "detail", "sector", "ring")
MAX_PAIRS_PER_KIND = 8


def nine_actions(source, poll, capture=None):
    """Usa o ponto exato em que o motor testa contato, antes de separar os corpos."""
    results = []
    resolve = engine.resolve_player_contact
    for action in Action:
        poll()
        episode = clone_episode(source)
        sim = episode.sim
        start = len(sim.combat_events)
        probe = WallProbe(sim)
        gap = float("inf")

        def measure(enemy, dx, dy, radius, slop):
            nonlocal gap
            gap = min(gap, hypot(dx, dy) - radius)
            return resolve(enemy, dx, dy, radius, slop)

        with patch.object(engine, "resolve_player_contact", measure):
            info = step_with_walls(episode, action, probe)
        events = sim.combat_events[start:]
        damage = [event for event in events if event.kind == "contact_damage"]
        hits = [event for event in events if event.kind == "damage"]
        results.append({
            **{key: info[key] for key in ("action", "ticks", "active_s", "hp_lost", "xp_collected", "kills",
                                          "termination", "reward_components")},
            "min_gap_u": gap if np.isfinite(gap) else None,
            "contacts": sum(event.kind in ("contact_damage", "contact_blocked") for event in events),
            "attackers": sorted({event.enemy_id for event in damage}), "hits": len(hits),
            "hp_dealt": sum(event.hp_before - event.hp_after for event in hits),
            "full_wall_ticks": probe.full, "partial_wall_ticks": probe.partial,
        })
        if capture is not None and action == capture.selection["row"]["action"]:
            witness = capture.proof.witnesses[0]
            actual = {"decision": episode.decisions, "elapsed_s": info["active_s"],
                      **state_signature(episode, rng_copy(capture.after_first_rng))}
            if actual != witness:
                raise ValueError("A medição de folga ou a ação original alterou a trajetória verificada")
    return results


def roster(episode, *, priority=False):
    player = episode.sim.player
    detail = episode._observer._window.radii[2]
    entries = []
    for enemy in episode.sim.enemies:
        boss = spatial.BOSS_BY_TYPE.get(enemy.experimental_id) is True
        x, y = enemy.x - player.x, player.y - enemy.y
        if boss == priority and (boss or hypot(x, y) <= detail):
            entries.append((x * x + y * y, enemy.id))
    return [enemy_id for _, enemy_id in sorted(entries, key=lambda entry: entry[0])]


def candidate_positions(episode, kind):
    """Três pontos com dois deslocamentos iguais, um deles cruzando a fronteira."""
    player = episode.sim.player
    radii = episode._observer._window.radii
    enemies = {enemy.id: enemy for enemy in episode.sim.enemies}
    cap = episode.settings.observation.common_limit
    if kind == "quota":
        eligible = roster(episode)
        if len(eligible) <= cap:
            return []
        rival, candidate = (enemies[i] for i in eligible[cap - 1:cap + 1])
        thresholds = [(candidate, hypot(rival.x - player.x, rival.y - player.y))]
    else:
        thresholds = [(enemy, radius) for enemy in enemies.values()
                      if kind != "detail" or spatial.BOSS_BY_TYPE.get(enemy.experimental_id) is not True
                      for radius in (radii[:2] if kind == "ring" else (radii[2],))]
    candidates = []
    for enemy, threshold in thresholds:
        x, y = enemy.x - player.x, player.y - enemy.y
        radius, angle = hypot(x, y), atan2(x, y)
        if radius < 0.18:
            continue
        if kind == "sector":
            boundary = pi / 8 + round((angle - pi / 8) / (pi / 4)) * pi / 4
            offset = radius * abs(boundary - angle)
            points = [(radius, boundary + step * STEP_U / radius) for step in (-3, -1, 1)]
        else:
            offset = abs(threshold - radius)
            # No corte da cota, o candidato externo entra no último quadro.
            factors = (3, 1, -1) if kind == "quota" else (-3, -1, 1)
            points = [(threshold + step * STEP_U, angle) for step in factors]
        if offset + 3 * STEP_U <= MAX_EDIT_U:
            positions = tuple((player.x + r * sin(a), player.y - r * cos(a)) for r, a in points)
            candidates.append((offset, enemy.id, positions))
    return sorted(candidates)


def physically_valid(source, enemy, x, y):
    sim = source.sim
    ox, oy = enemy.body_offset
    cx, cy = enemy.body_center
    if sim.obstacles is not None:
        clipped = sim.obstacles.clip(enemy.x, enemy.y, x, y, enemy.radius, (ox, oy))
        if clipped is not None and hypot(clipped[0] - x, clipped[1] - y) > 1e-9:
            return False
    px, py = sim.player.body_center
    if hypot(x + ox - px, y + oy - py) < enemy.radius + sim.player.radius - 1e-9:
        return False
    for other in sim.enemies:
        if other.id == enemy.id:
            continue
        bx, by = other.body_center
        reach = enemy.radius + other.radius
        # Permite interseção já presente quando a edição não aprofunda a penetração.
        if hypot(x + ox - bx, y + oy - by) < min(reach, hypot(cx - bx, cy - by)) - 1e-9:
            return False
    return True


@dataclass
class BoundarySide:
    episode: object
    enemy_id: int

    def __post_init__(self):
        sim, window = self.episode.sim, self.episode._observer._window
        enemy = next(enemy for enemy in sim.enemies if enemy.id == self.enemy_id)
        self.xy = enemy.x - sim.player.x, sim.player.y - enemy.y
        self.distance = hypot(*self.xy)
        self.cell = spatial.region_index(*self.xy, self.distance, window.radii)
        self.camera = window.contains(*self.xy)
        self.detail = self.distance <= window.radii[2]
        self.common = roster(self.episode)[:self.episode.settings.observation.common_limit]
        self.priority = roster(self.episode, priority=True)[:spatial.PRIORITY_CAP]


def matches_boundary(kind, control, before, after):
    roster_change = set(before.common) ^ set(after.common)
    unchanged_control = (control.cell, control.camera, control.detail, control.common, control.priority) == (
        before.cell, before.camera, before.detail, before.common, before.priority)
    if not unchanged_control or before.camera != after.camera:
        return False
    if kind == "quota":
        return (before.cell == after.cell and before.detail and after.detail and before.priority == after.priority
                and len(roster_change) == 2 and before.enemy_id in after.common and before.enemy_id not in before.common)
    if kind == "detail":
        return (before.detail and not after.detail and before.cell % 8 == after.cell % 8
                and before.priority == after.priority and
                (not roster_change or before.enemy_id in roster_change))
    same_rosters = set(before.common) == set(after.common) and set(before.priority) == set(after.priority)
    if not same_rosters or before.detail != after.detail:
        return False
    return (before.cell // 8 == after.cell // 8 and before.cell != after.cell if kind == "sector"
            else before.cell % 8 == after.cell % 8 and before.cell != after.cell)


def fixed_physics(kind, before, after, encoder):
    """Aplica somente a decisão discreta da observação em uma cópia espacial fixa."""
    episode, observer = before.episode, before.episode._observer
    if kind == "quota":
        original = episode.observe()
        cap = episode.settings.observation.common_limit
        with patch.object(observer, "_options", replace(observer._options, common_limit=cap + 1)):
            extra = episode.observe()
        positions = {enemy_id: i for i, enemy_id in enumerate(roster(episode)[:cap + 1])}
        if len(positions) != cap + 1 or not set(after.common) <= positions.keys():
            raise ValueError("O substituto da cota não pertence aos candidatos reais")
        key = "enemies"
        indices = [positions[enemy_id] for enemy_id in after.common]
        for section in ("perception", "defensive_xy_u"):
            original[section][key] = [extra[section][key][i] for i in indices]
        return encoder.encode(original)
    if kind == "detail":
        window = observer._window
        radii = (*window.radii[:2], before.distance - STEP_U / 2)
        with patch.object(observer, "_window", replace(window, radii=radii)):
            observation = episode.observe()
        observation["perception"]["radii_u"] = list(window.radii)
        return encoder.encode(observation)

    census, region_index = spatial._enemy_census, spatial.region_index
    matched = 0

    def assign(x, y, distance, radii):
        nonlocal matched
        if (x, y) == before.xy:
            matched += 1
            return after.cell
        return region_index(x, y, distance, radii)

    def remap(*args, **kwargs):
        with patch.object(spatial, "region_index", assign):
            return census(*args, **kwargs)

    with patch.object(spatial, "_enemy_census", remap):
        encoded = encoder.encode(episode.observe())
    if matched != 1:
        raise ValueError("A atribuição regional isolada precisa mover exatamente um inimigo")
    return encoded


def project_boundary(capture, kind, encoder):
    """Reconstrói os lados e o controle de atribuição antes de ramificar a física."""
    source = capture.episode
    enemies = {enemy.id: enemy for enemy in source.sim.enemies}
    for _, enemy_id, positions in candidate_positions(source, kind):
        enemy = enemies[enemy_id]
        if not all(physically_valid(source, enemy, *point) for point in positions):
            continue
        sides = []
        for x, y in positions:
            episode = clone_episode(source)
            moved = next(e for e in episode.sim.enemies if e.id == enemy_id)
            moved.x, moved.y = x, y
            sides.append(BoundarySide(episode, enemy_id))
        if not matches_boundary(kind, *sides):
            continue
        control, before, after = sides
        projected = [encoder.encode(side.episode.observe()) for side in sides]
        fixed = fixed_physics(kind, before, after, encoder)
        changed = [name for name in encoder.groups
                   if not np.array_equal(encoder.view(projected[1], name), encoder.view(fixed, name))]
        expected = {"quota": {"common"}, "detail": {"global", "common", "regions"},
                    "ring": {"regions"}, "sector": {"regions"}}
        if not changed or not set(changed) <= expected[kind]:
            # Uma borda de detalhe pode também afetar a elegibilidade de uma gema.
            continue
        row = {"panel_index": capture.selection["index"], "trajectory": capture.selection["row"]["trajectory"],
               "wave": capture.selection["row"]["wave"], "kind": kind, "enemy_id": enemy_id,
               "max_source_edit_u": max(hypot(x - enemy.x, y - enemy.y) for x, y in positions),
               "control_distance_u": hypot(*(b - a for a, b in zip(positions[0], positions[1], strict=True))),
               "cross_distance_u": hypot(*(b - a for a, b in zip(positions[1], positions[2], strict=True))),
               "distance_u": [side.distance for side in sides], "cell": [side.cell for side in sides],
               "common": [side.common for side in sides], "priority": [side.priority for side in sides],
               "fixed_physics_groups_changed": changed}
        return row, (*projected, fixed), (control, before, after)
    return None


def label_boundary(sides, poll):
    return {key: nine_actions(side.episode, poll)
            for key, side in zip(("control", "before", "after"), sides, strict=True)}


def boundary_pairs(captured, encoder, poll):
    rows, vectors, counts = [], [], Counter()
    for kind in KINDS:
        by_trajectory = Counter()
        for capture in captured:
            poll()
            if counts[kind] >= MAX_PAIRS_PER_KIND:
                break
            trajectory = capture.selection["row"]["trajectory"]
            if by_trajectory[trajectory] >= 2:
                continue
            boundary = project_boundary(capture, kind, encoder)
            if boundary is None:
                continue
            row, packed, sides = boundary
            outcomes = label_boundary(sides, poll)
            if state_signature(capture.episode, rng_copy(capture.before_rng)) != capture.before:
                raise ValueError("O teste de fronteira alterou o estado-fonte")
            rows.append({"index": len(rows), **row, "outcomes": outcomes})
            vectors.extend(packed)
            counts[kind] += 1
            by_trajectory[trajectory] += 1
    return rows, np.asarray(vectors, dtype=np.float32).reshape(-1, *encoder.shape)
