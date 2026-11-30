"""Ramificações curtas e sondagens de atributos com a física do simulador."""

from base64 import b64decode
from copy import deepcopy
from math import cos, hypot, radians, sin
from unittest.mock import patch

import numpy as np
import torch

from . import diagnose_survival as diagnostic
from vs_sim.research.spatial_observation import region_index
from vs_sim.rl import Action
from vs_sim.validation import DT


EPS = diagnostic.EPS
IMMEDIATE, SHORT, WHIP_CYCLE, EXTENDED = 4, 24, 81, 180
KINDS = ("FlyingEnemy01", "FlyingEnemy03", "GroundEnemy01")


def _generator(case):
    state = case["rng_after_action"]
    if state is None:
        return None
    buffer = bytearray(b64decode(state))
    return torch.Generator(device="cpu").set_state(torch.frombuffer(buffer, dtype=torch.uint8))


def _probabilities(loaded, episode):
    return diagnostic._infer(loaded.model.policy, loaded.checkpoint.encoder.encode(episode.observe()), None)[1]


def _verified_before(loaded, ep, case):
    vector = loaded.checkpoint.encoder.encode(ep.observe())
    _, p = diagnostic._infer(loaded.model.policy, vector, None)
    return (diagnostic.sha256(vector.tobytes()).hexdigest() == case["obs_before"]
            and np.allclose(p, case["hit"]["action_probabilities"], atol=1e-7, rtol=0)
            and abs(ep.sim.t - case["hit"]["start_s"]) <= EPS)


def _matches(ep, action, actual, expected):
    return (action == expected["action"] and ep.sim.player.level == expected["level_after"]
            and all(actual[name] == expected[name] for name in ("xp_collected", "kills", "hp_lost",
                                                                 "hp", "upgrades", "termination"))
            and abs(actual["time_s"] - expected["time_s"]) <= EPS)


def _segment_clearance(sx, sy, ex, ey, radius):
    dx, dy = ex - sx, ey - sy
    length_sq = dx * dx + dy * dy
    ratio = max(0.0, min(1.0, -(sx * dx + sy * dy) / length_sq)) if length_sq else 0.0
    return hypot(sx + ratio * dx, sy + ratio * dy) - radius


class PhysicalWindow:
    """Mede folga geométrica varrida e resultados cumulativos nos ticks-alvo."""

    def __init__(self, ep, windows, target_id, detailed=False):
        self.ep = ep
        sim = ep.sim
        self.start = sim.t
        self.deadlines = {ticks: self.start + ticks * DT for ticks in windows}
        self.rows = {}
        self.xp = sim.progression.collected_xp
        self.kills = sim.kills
        self.level = sim.player.level
        self.loss = 0.0
        self.contacts = 0
        self.detailed = detailed
        self.damage_dealt = 0.0
        self.attacks = self.hits = 0
        self.target_id = target_id
        self.closest = self.target_closest = None
        self._advance = sim._advance
        self._update = sim._update_enemies

    def update(self, dt, motion, existing, global_cooldown):
        sim = self.ep.sim
        px, py = sim.player.body_center
        before = [(x - px + motion[0], y - py + motion[1]) for x, y in
                  (enemy.body_center for enemy in sim.enemies)]
        if self.detailed:
            # Inimigos recém-gerados não percorrem o deslocamento anterior do jogador.
            before[existing:] = [(x - px, y - py) for x, y in (enemy.body_center for enemy in sim.enemies[existing:])]
        self._update(dt, motion, existing, global_cooldown)
        for (x, y), enemy in zip(before, sim.enemies, strict=True):
            ex, ey = enemy.body_center
            gap = _segment_clearance(x, y, ex - px, ey - py, sim.player.radius + enemy.radius)
            if self.closest is None or gap < self.closest:
                self.closest = gap
            if enemy.id == self.target_id and (self.target_closest is None or gap < self.target_closest):
                self.target_closest = gap

    def advance(self, ax, ay, dt, wave):
        sim = self.ep.sim
        cursor = len(sim.combat_events)
        self._advance(ax, ay, dt, wave)
        for event in sim.combat_events[cursor:]:
            if event.kind == "contact_damage":
                self.loss += event.hp_before - event.hp_after
                self.contacts += 1
            elif event.kind == "contact_blocked":
                self.contacts += 1
            elif self.detailed and event.kind == "damage":
                self.damage_dealt += event.hp_before - event.hp_after
                self.hits += 1
            elif self.detailed and event.kind == "attack_created":
                self.attacks += 1
        end = sim.t + dt
        for ticks, deadline in self.deadlines.items():
            if ticks not in self.rows and end >= deadline - EPS:
                self.rows[ticks] = self.measure(end, "observed" if abs(end - deadline) <= EPS else "missed_tick")

    def measure(self, end, status):
        sim = self.ep.sim
        row = {"status": status, "elapsed_s": end - self.start, "hp_lost": self.loss, "hp": sim.player.hp,
               "xp_collected": sim.progression.collected_xp - self.xp, "kills": sim.kills - self.kills,
               "level": sim.player.level, "levels_gained": sim.player.level - self.level, "contacts": self.contacts,
               "min_gap_u": self.closest, "min_target_gap_u": self.target_closest, "death": sim.player.hp <= 0}
        if self.detailed:
            row.update(damage_dealt=self.damage_dealt, attacks=self.attacks, hits=self.hits)
        return row

    def result(self):
        end = self.ep.sim.t
        status = "earlier_death" if self.ep.termination == "death" else "missing"
        return {str(ticks): self.rows.get(ticks) or self.measure(end, status) for ticks in self.deadlines}


def _rollout(source, action, windows, target, *, loaded=None, case=None, trace=None, verify_follow=True, detailed=False):
    branch = deepcopy(source)
    probe = PhysicalWindow(branch, windows, target, detailed)
    sim = branch.sim
    following = []
    valid = True
    original = trace is not None
    rng = _generator(case) if case is not None else None
    with patch.object(sim, "_advance", probe.advance), patch.object(sim, "_update_enemies", probe.update):
        first = diagnostic._transition(branch, action)
        if original:
            valid = (diagnostic._state_hash(branch) == case["state_after"]
                     and _matches(branch, action, first, trace[source.decisions]))
        while branch.termination is None and sim.t < max(probe.deadlines.values()) - EPS:
            index = branch.decisions
            next_action = action
            if loaded is not None:
                vector = loaded.checkpoint.encoder.encode(branch.observe())
                next_action, _ = diagnostic._infer(loaded.model.policy, vector, rng)
            result = diagnostic._transition(branch, next_action)
            following.append(next_action)
            if original and verify_follow:
                valid &= index < len(trace) and _matches(branch, next_action, result, trace[index])
    return {"action": int(action), "first": first, "windows": probe.result(), "following": following}, valid


def _classify(alternatives, chosen, ticks, probabilities, valid):
    outcomes = [row["windows"][str(ticks)] for row in alternatives]
    comparable = all(row["status"] in ("observed", "earlier_death") for row in outcomes)
    if not valid or not comparable:
        return {"classification": "inconclusive", "safe_actions": [], "safe_mass": None}
    reference = outcomes[chosen]
    safe = [i for i, row in enumerate(outcomes) if row["hp_lost"] <= EPS and not row["death"]]
    preserves = [i for i in safe if outcomes[i]["xp_collected"] >= reference["xp_collected"]
                 and outcomes[i]["levels_gained"] >= reference["levels_gained"] and outcomes[i]["kills"] >= reference["kills"]]
    progress = [i for i in safe if outcomes[i]["xp_collected"] >= reference["xp_collected"]
                and outcomes[i]["levels_gained"] >= reference["levels_gained"]]
    if reference["hp_lost"] <= EPS and not reference["death"]:
        classification = "original_safe"
    elif not safe:
        classification = "no_safe_action_in_window"
    elif preserves:
        classification = "avoidable_without_observed_productivity_loss"
    elif not progress:
        classification = "potential_xp_or_level_tradeoff"
    else:
        classification = "kills_tradeoff_only"
    return {"classification": classification, "safe_actions": safe, "safe_mass": sum(probabilities[i] for i in safe),
            "best_safe_probability": max((probabilities[i] for i in safe), default=None),
            "without_productivity_loss": preserves, "without_xp_or_level_loss": progress,
            "safe_contacting_geometry": [i for i in safe if outcomes[i]["min_gap_u"] is not None
                                         and outcomes[i]["min_gap_u"] <= EPS]}


def damage_counterfactual(ep, loaded, trace, case, *, detailed=False):
    hit = case["hit"]
    source = diagnostic._state_hash(ep)
    valid = _verified_before(loaded, ep, case)
    windows = (IMMEDIATE, SHORT)
    if case["long"]:
        windows += (WHIP_CYCLE,)
    if case["extended"]:
        windows += (EXTENDED,)
    alternatives = []
    for action in Action:
        original = action == hit["action"]
        result, verified = _rollout(ep, action, windows, hit["enemy_id"], loaded=loaded, case=case,
                                    trace=trace if original else None, detailed=detailed)
        valid &= verified
        alternatives.append(result)
    if diagnostic._state_hash(ep) != source:
        raise ValueError("Uma ramificação curta alterou seu estado-fonte")
    probabilities = hit["action_probabilities"]
    classified = {str(t): _classify(alternatives, hit["action"], t, probabilities, valid) for t in windows}
    immediate = set(classified[str(IMMEDIATE)]["safe_actions"])
    for ticks in windows[1:]:
        row = classified[str(ticks)]
        comparable = row["classification"] != "inconclusive"
        original = alternatives[hit["action"]]["windows"][str(ticks)]
        row["initially_safe_later_damaged"] = sorted(immediate - set(row["safe_actions"])) if comparable else None
        row["all_initially_safe_later_damaged"] = bool(immediate and not (immediate & set(row["safe_actions"]))) if comparable else None
        row["all_initially_safe_later_worse_than_original"] = bool(immediate) and all(
            alternatives[i]["windows"][str(ticks)]["hp_lost"] > original["hp_lost"] + EPS
            or (alternatives[i]["windows"][str(ticks)]["death"] and not original["death"])
            for i in immediate) if comparable else None
    return {**{k: hit[k] for k in ("seed", "mode", "i", "wave", "kind", "start_s", "enemy_id")},
            "valid_original_replay": bool(valid), "state_before_sha256": source, "original": hit["action"],
            "probabilities": probabilities, "classification_by_ticks": classified, "alternatives": alternatives}


def _gap(player, enemy):
    return hypot(enemy.x - player.x, enemy.y - player.y) - player.radius - enemy.radius


def _overlaps(player, enemy, neighbors):
    return {0: max(0.0, -_gap(player, enemy)), **{
        peer.id: max(0.0, enemy.radius + peer.radius - hypot(enemy.x - peer.x, enemy.y - peer.y))
        for peer in neighbors if peer.id != enemy.id}}


def _valid_position(player, enemy, neighbors, baseline):
    return all(depth <= baseline.get(key, 0.0) + EPS for key, depth in _overlaps(player, enemy, neighbors).items())


def _aim(enemy, player):
    dx, dy = player.x - enemy.x, player.y - enemy.y
    distance = hypot(dx, dy)
    enemy.desired_velocity = (dx * enemy.speed / distance, dy * enemy.speed / distance) if distance > EPS else (0.0, 0.0)
    # A integração seguinte atualiza a velocidade aplicada pela física e pela separação.
    enemy.applied_velocity = None


def _assign_kind(enemy, kind, specs, player):
    old, spec = specs[enemy.kind], specs[kind]
    old_max, new_max = old.radius_max or old.radius, spec.radius_max or spec.radius
    quantile = (enemy.radius - old.radius) / (old_max - old.radius) if old_max > old.radius else 0.5
    enemy.radius = spec.radius + max(0.0, min(1.0, quantile)) * (new_max - spec.radius)
    enemy.kind, enemy.experimental_id = kind, spec.experimental_id
    enemy.hp, enemy.hp_max = spec.hp * min(enemy.hp / old.hp, 1.0), spec.hp_max
    enemy.radius_max, enemy.xp = spec.radius_max, spec.xp
    enemy.speed, enemy.contact_damage = spec.speed, spec.contact_damage
    if enemy.desired_velocity is not None:
        _aim(enemy, player)


def _target_edits(enemy, specs, player):
    for attribute, name, values in (
        ("radius", "radius", (min(specs[k].radius for k in KINDS), max(specs[k].radius_max for k in KINDS))),
        ("hp", "hp", tuple(sorted({specs[k].hp for k in KINDS}))),
        ("speed", "speed", tuple(sorted({specs[k].speed for k in KINDS}))),
        ("contact_damage", "contact_power", tuple(sorted({specs[k].contact_damage for k in KINDS}))),
    ):
        original = getattr(enemy, attribute)
        for value in values:
            if abs(original - value) <= EPS:
                continue
            edit = {attribute: value}
            if attribute == "speed" and enemy.desired_velocity is not None:
                edit["desired_velocity"] = tuple(v * value / original for v in enemy.desired_velocity)
                edit["applied_velocity"] = None
            yield f"{name}_{value:g}", name, edit
    for donor in KINDS:
        raw = specs[donor].experimental_id
        if enemy.experimental_id != raw:
            yield f"type_{donor}", "identity_only", {"experimental_id": raw}
    x, y = enemy.x - player.x, enemy.y - player.y
    distance = hypot(x, y)
    if distance > EPS:
        for sign in (-1, 1):
            scale = max(0.001, distance + 0.035 * sign) / distance
            yield f"distance_{sign:+}", "distance", {"x": player.x + x * scale, "y": player.y + y * scale}
            angle = radians(15) * sign
            c, s = cos(angle), sin(angle)
            edit = {"x": player.x + x * c - y * s, "y": player.y + x * s + y * c}
            for field in ("desired_velocity", "applied_velocity"):
                vector = getattr(enemy, field)
                if vector is not None:
                    vx, vy = vector
                    edit[field] = (vx * c - vy * s, vx * s + vy * c)
            yield f"bearing_{sign:+}", "bearing", edit


def _scenarios(source, target_id):
    base = source.sim
    enemy = next(e for e in base.enemies if e.id == target_id)
    baseline = _overlaps(base.player, enemy, base.enemies)
    yield "base", "reference", source, None
    for name, factor, edit in _target_edits(enemy, base.cfg.enemy_types, base.player):
        trial = deepcopy(source)
        target = next(e for e in trial.sim.enemies if e.id == target_id)
        vars(target).update(edit)
        valid = _valid_position(trial.sim.player, target, trial.sim.enemies, baseline)
        yield name, factor, trial if valid else None, None if valid else "new_overlap"
    others = sorted((e for e in base.enemies if e.id != target_id and e.kind in KINDS and not e.special),
                    key=lambda e: (hypot(e.x - base.player.x, e.y - base.player.y), e.id))
    local = [e for e in others if hypot(e.x - base.player.x, e.y - base.player.y) <= 1.0]
    if local:
        trial = deepcopy(source)
        cut = {e.id for e in local[0:2]}
        trial.sim.enemies[:] = [e for e in trial.sim.enemies if e.id not in cut]
        yield "density_minus", "density", trial, None
        trial = deepcopy(source)
        peer = next(e for e in trial.sim.enemies if e.id == local[0].id)
        replacement = "FlyingEnemy03" if peer.kind != "FlyingEnemy03" else "GroundEnemy01"
        _assign_kind(peer, replacement, base.cfg.enemy_types, trial.sim.player)
        valid = _valid_position(trial.sim.player, peer, trial.sim.enemies, _overlaps(base.player, local[0], base.enemies))
        yield "composition_neighbor", "composition", trial if valid else None, None if valid else "new_overlap"
    farther = next((e for e in others if e not in local), None)
    if farther is not None:
        trial = deepcopy(source)
        peer = next(e for e in trial.sim.enemies if e.id == farther.id)
        player = trial.sim.player
        distance = player.radius + peer.radius + 0.11
        for i in range(16):
            angle = i * radians(22.5)
            peer.x, peer.y = player.x + distance * cos(angle), player.y + distance * sin(angle)
            if _valid_position(player, peer, trial.sim.enemies, {}):
                _aim(peer, player)
                yield "density_plus", "density", trial, None
                break
        else:
            yield "density_plus", "density", None, "no_non_overlapping_placement"


def generalization(source, loaded, policies, case):
    hit = case["hit"]
    header = {key: hit[key] for key in ("seed", "mode", "i", "wave", "kind", "start_s", "enemy_id")}
    if not any(e.id == hit["enemy_id"] and e.kind in KINDS for e in source.sim.enemies):
        return {**header, "source_role": case["role"], "excluded": "target_missing_or_not_regular"}
    source_hash = diagnostic._state_hash(source)
    base_trial = deepcopy(source)
    diagnostic._transition(base_trial, hit["action"])
    if not (_verified_before(loaded, source, case) and diagnostic._state_hash(base_trial) == case["state_after"]):
        return {**header, "source_role": case["role"], "excluded": "original_not_reproduced"}
    target_id = hit["enemy_id"]
    rows = {}
    for name, factor, world, excluded in _scenarios(source, target_id):
        if world is None:
            rows[name] = {"factor": factor, "excluded": excluded}
            continue
        sim = world.sim
        target = next(e for e in sim.enemies if e.id == target_id)
        observation = world.observe()
        vector = loaded.checkpoint.encoder.encode(observation)
        x, y = target.x - sim.player.x, sim.player.y - target.y
        region = region_index(x, y, hypot(x, y), observation["perception"]["radii_u"])
        outcomes = [_rollout(world, action, (IMMEDIATE,), target_id)[0]["windows"][str(IMMEDIATE)]
                    for action in Action]
        valid = all(row["status"] in ("observed", "earlier_death") for row in outcomes)
        safe = [i for i, row in enumerate(outcomes) if row["status"] == "observed"
                and row["hp_lost"] <= EPS and not row["death"]]
        predictions = {}
        for label, policy in policies.items():
            action, probabilities = diagnostic._infer(policy.model.policy, vector, None)
            predictions[label] = {"action": action, "probabilities": probabilities.tolist(),
                                  "safe_mass": float(probabilities[safe].sum()) if valid else None,
                                  "argmax_safe": action in safe if valid else None}
        rows[name] = {"factor": factor, "excluded": None if valid else "missed_comparable_tick", "region": region,
                      "gap_u": _gap(sim.player, target), "relative_u": [x, y], "radius_u": target.radius,
                      "speed_u_s": target.speed, "hp": target.hp, "power_raw": target.contact_damage,
                      "type_raw": target.experimental_id, "kind": target.kind,
                      "density_1u": sum(hypot(e.x - sim.player.x, e.y - sim.player.y) <= 1.0 for e in sim.enemies),
                      "safe_actions": safe, "predictions": predictions, "outcomes": outcomes}
    if diagnostic._state_hash(source) != source_hash:
        raise ValueError("Uma sondagem alterou seu estado-fonte")
    return {**header, "source_role": case["role"], "state_before_sha256": source_hash, "variants": rows}
