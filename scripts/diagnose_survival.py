"""Diagnóstico headless de checkpoints PPO locais. Executa somente inferência."""

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import asdict, replace
import gzip
from hashlib import sha256
from itertools import accumulate
import json
from math import cos, hypot, radians, sin
from pathlib import Path
import pickle
from random import Random
import re
from time import perf_counter
from unittest.mock import patch

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch

from .diagnose_ppo import file_sha256, optimizer_sha256, outputs
from vs_sim.research.checkpoint import load_policy, read_checkpoint, runtime_versions
from vs_sim.research.deep_sets import DeepSetsExtractor
from vs_sim.research.episode import Episode
from vs_sim.research.domain_randomization import ORIGINAL_PHYSICS
from vs_sim.research.spatial_observation import BOSS_BY_TYPE, region_index, world_vector
from vs_sim.rl import Action, discrete_direction
from vs_sim.validation import DT


CHECKPOINTS = {
    "deepsets-xp10-best": "runs/rl-315s-deepsets-xp1000-lr0001/checkpoints/step-08238592",
    "deepsets-xp10-latest": "runs/rl-315s-deepsets-xp1000-lr0001/checkpoints/step-09999872",
    "deepsets-xp1-latest": "runs/rl-315s-deepsets-xp100-lr0001/checkpoints/step-11238400",
    "mlp-xp10-best": "runs/rl-315s-xp1000-lr0001/checkpoints/step-06085120",
}
DEVELOPMENT = tuple(range(2001, 2006))
INDEPENDENT = tuple(range(2101, 2121))
RESERVED = tuple(range(3001, 3011))
MARKS = (15, 30, 45, 60, 90, 120, 180)
EPS = 1e-8
NEAR_THREAT = 0.15  # Folga entre os corpos, em unidades de mundo.
NEAR_GEM = 0.35  # Distância ao centro da gema, em unidades de mundo.
WHIP_SOON = 0.20
WINDOW_S = 24 * DT
SAMPLES_W2 = 16
SAMPLES_OTHER = 8
MODES = ("deterministic", "stochastic")


def _state_hash(episode):
    sim = {k: v for k, v in vars(episode.sim).items() if k not in ("_advance", "_update_enemies")}
    progression = copy(sim["progression"])
    gems = copy(progression.gems)
    # Gems._nearby ordena os IDs antes de usá-los. A ordem interna dos sets pode mudar na cópia.
    gems._grid = {cell: tuple(sorted(ids)) for cell, ids in gems._grid.items()}
    progression.gems = gems
    sim["progression"] = progression
    state = (sim, episode.decisions, episode.ticks, episode.termination, episode.hp_lost, episode.reward_components)
    return sha256(pickle.dumps(state, protocol=5)).hexdigest()


def _weights_hash(policy):
    digest = sha256()
    for name, tensor in policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _wave_at(waves, t):
    return next((index for index, wave in enumerate(waves, 1) if wave.start <= t < wave.end), None)


def _enemy(enemy, player):
    xy = (enemy.x - player.x, player.y - enemy.y)
    desired, applied = enemy.desired_velocity, enemy.applied_velocity
    return {"id": enemy.id, "kind": enemy.kind, "type_raw": enemy.experimental_id, "xy_u": xy,
            "distance_u": hypot(*xy), "radius_u": enemy.radius, "hp": enemy.hp,
            "desired_u_s": world_vector(desired) if desired is not None else None,
            "applied_u_s": world_vector(applied) if applied is not None else None,
            "contact_radius_u": enemy.radius + player.radius, "touch_cd_s": enemy.touch_cd,
            "power_raw": enemy.contact_damage}


def _whip(sim):
    item = sim.progression.inventory["HorizontalSlash"]
    runtime = item.runtime
    deadline = runtime.next_fire_at
    return {"level": item.level, "facing_x": sim.player.horizontal_facing,
            "remaining_s": None if deadline is None else max(0.0, deadline - sim.t),
            "queued_at_s": [row[0] for row in sorted(runtime.queue)],
            "active": [{"id": a.id, "side": a.side, "created_s": a.created_at, "expires_s": a.expires_at,
                        "body": {"xy_u": world_vector((a.body.x, a.body.y)), "size_u": [a.body.width, a.body.height]},
                        "origin_u": world_vector(a.origin), "damage": a.damage,
                        "already_hit": len(a.hit_times)} for a in runtime.attacks]}


class CombatProbe:
    """Lê a geometria no tick do contato antes de o ataque ou despawn remover o inimigo."""

    def __init__(self, sim, marks=MARKS, after_tick=None):
        self.sim = sim
        self._advance = sim._advance
        self._contacts = sim._update_enemies
        self.pending_marks = iter(sorted(set(marks) | {wave.start for wave in sim.cfg.waves if wave.start > 0}))
        self.next_mark = next(self.pending_marks, None)
        self.health = {0: (0, sim.player.hp, sim.player.max_hp)}
        self.contacts = []
        self.after_tick = after_tick

    def advance(self, ax, ay, dt, wave):
        self._advance(ax, ay, dt, wave)
        if self.after_tick is not None:
            self.after_tick(self.sim, dt, wave)
        end = self.sim.t + dt
        while self.next_mark is not None and end >= self.next_mark - EPS:
            self.health[self.next_mark] = (end, self.sim.player.hp, self.sim.player.max_hp)
            self.next_mark = next(self.pending_marks, None)

    def update_enemies(self, dt, player_movement, existing_enemies, global_cooldown):
        sim = self.sim
        first = len(sim.combat_events)
        self._contacts(dt, player_movement, existing_enemies, global_cooldown)
        new = sim.combat_events[first:]
        if not new:
            return
        by_id = {enemy.id: enemy for enemy in sim.enemies}
        wave = _wave_at(sim.cfg.waves, sim.t)
        for event in new:
            enemy = by_id.get(event.enemy_id)
            self.contacts.append({"time_s": event.time, "wave": wave, "enemy_id": event.enemy_id,
                                  "requested_damage": event.requested_damage,
                                  "hp_before": event.hp_before, "hp_after": event.hp_after,
                                  "hp_max": sim.player.max_hp, "hp_lost": event.hp_before - event.hp_after,
                                  **({"block_reason": event.reason} if event.kind == "contact_blocked" else {}),
                                  "enemy_at_tick_end": _enemy(enemy, sim.player) if enemy is not None else None})


def _representation(observation, previous_enemies, enemy_id):
    target = previous_enemies.get(enemy_id)
    if target is None:
        return {"source": "absent_before_decision"}
    perception = observation["perception"]
    radii, population = perception["radii_u"], perception["population"]
    region = region_index(*target["xy_u"], target["distance_u"], radii)
    cell = next((row for row in perception["regions"] if row["index"] == region), None)
    if not cell or not cell["enemy_count"]:
        raise ValueError("O inimigo anterior à decisão não foi localizado no censo")
    boss = BOSS_BY_TYPE.get(target["type_raw"]) is True
    group, key = ("priority", "priority_enemies") if boss else ("common", "enemies")
    group_enemies = [enemy for enemy in previous_enemies.values()
                     if (BOSS_BY_TYPE.get(enemy["type_raw"]) is True) == boss
                     and (boss or enemy["distance_u"] <= radii[2])]
    ordered = sorted(group_enemies, key=lambda row: sum(value * value for value in row["xy_u"]))
    pins = perception[key]
    row = next((i for i, enemy in enumerate(ordered[:len(pins)]) if enemy["id"] == enemy_id), None)
    if row is not None:
        pin = pins[row]
        if (tuple(pin["xy_u"]) != target["xy_u"] or pin["type_raw"] != target["type_raw"]
                or pin["distance_u"] != target["distance_u"]):
            raise ValueError("A linha reconstruída não coincide com a percepção original")
    index = target["enumeration"]
    cap, listed = population["property_cap"], population["listed"]
    sampled = (index + 1) * cap // listed != index * cap // listed
    return {"source": "detailed" if row is not None else "region_only", "group": group,
            "row": row, "region": cell, "properties_sampled": sampled}


@torch.inference_mode()
def _infer(policy, vector, generator):
    probabilities = policy.get_distribution(policy.obs_to_tensor(vector)[0]).distribution.probs[0]
    action = probabilities.argmax() if generator is None else torch.multinomial(probabilities, 1, generator=generator)
    return int(action.item()), probabilities.numpy()


def _transition(episode, action):
    _, _, _, info = episode.step(action)
    return {key: info[key] for key in ("time_s", "active_s", "ticks", "xp_collected", "kills", "hp_lost", "hp",
                                       "upgrades", "termination")}


def _approach(action, x, y):
    distance = hypot(x, y)
    dx, dy = world_vector(discrete_direction(action))
    return (dx * x + dy * y) / distance if distance > EPS else None


def _nearby_xp(contacts, decisions):
    ends = [row["time_s"] for row in decisions]
    xp = [0, *accumulate(row["xp_collected"] for row in decisions)]
    for hit in contacts:
        start, end = hit["start_s"], hit["time_s"]
        left, before = (bisect_right(ends, t + EPS) for t in (start - 1, start))
        now, after = (bisect_right(ends, t + EPS) for t in (end, end + 1))
        hit.update(xp_last_1s_before_decision=xp[before] - xp[left], xp_next_1s_after_contact=xp[after] - xp[now])


def _mark(episode, probe, seconds):
    if seconds in probe.health:
        t, hp, hp_max = probe.health[seconds]
        return {"status": "observed_alive" if hp > 0 else "death_at_mark", "time_s": t,
                "hp": hp, "max_hp": hp_max, "unconditional_hp": hp}
    status = "earlier_death" if episode.termination == "death" and episode.sim.t < seconds - EPS else "missing"
    return {"status": status, "time_s": None, "hp": None, "max_hp": None,
            "unconditional_hp": 0 if status == "earlier_death" else None}


def _episode_record(episode, probe, contacts, decisions, marks=MARKS):
    sim = episode.sim
    record = episode.metrics()
    hits = [event for event in sim.combat_events if event.kind == "damage"]
    damage_dealt = sum(event.hp_before - event.hp_after for event in hits)
    attacks = sum(event.kind == "attack_created" for event in sim.combat_events)
    record.update(damage_dealt=damage_dealt, damage_dealt_per_attack=damage_dealt / attacks if attacks else None,
                  attacks=attacks, hits=len(hits), attacks_hitting=len({event.attack_id for event in hits}))
    positive = [row for row in contacts if row["hp_lost"] > 0]
    if abs(sum(row["hp_lost"] for row in contacts) - record["hp_lost"]) > EPS:
        raise ValueError("A perda de HP do episódio e a dos eventos divergem")
    record["first_hp_loss_s"] = positive[0]["time_s"] if positive else None
    record["hp_loss_thresholds_s"] = {str(percentage): next((row["time_s"] for row in positive
        if row["hp_after"] <= row["hp_max"] * (1 - percentage / 100) + EPS), None)
        for percentage in (25, 50, 75)}
    record["hp_marks"] = {str(seconds): _mark(episode, probe, seconds) for seconds in marks}
    record["actions"] = {item.name: sum(row["action"] == item for row in decisions) for item in Action}
    record["action_changes"] = sum(a["action"] != b["action"] for a, b in zip(decisions, decisions[1:]))
    record["waves"] = []
    for index, wave in enumerate(sim.cfg.waves, 1):
        exposure = max(0.0, min(sim.t, wave.end) - wave.start)
        wave_contacts = [row for row in contacts if row["wave"] == index]
        kinds = {row["kind"] for row in wave_contacts}
        combat = [event for event in sim.combat_events if wave.start < event.time <= wave.end]
        record["waves"].append({"wave": index, "start_s": wave.start, "end_s": wave.end, "exposure_s": exposure,
            "entry_hp": _mark(episode, probe, wave.start), "hp_lost": sum(row["hp_lost"] for row in wave_contacts),
            "whip_attacks": sum(event.kind == "attack_created" for event in combat),
            "whip_hits": sum(event.kind == "damage" for event in combat),
            "whip_kills": sum(event.kind == "enemy_died" for event in combat),
            "enemies": {kind: {"contacts": sum(row["kind"] == kind for row in wave_contacts),
                               "damaging_contacts": sum(row["kind"] == kind and row["hp_lost"] > 0 for row in wave_contacts),
                               "hp_lost": sum(row["hp_lost"] for row in wave_contacts if row["kind"] == kind)}
                        for kind in sorted(kinds)}})
    minutes = sim.t / 60
    record["hp_lost_per_minute"] = record["hp_lost"] / minutes if minutes else None
    record["hp_lost_per_xp"] = record["hp_lost"] / record["xp_collected"] if record["xp_collected"] else None
    return record


def collect_episode(loaded, seed, mode, *, marks=MARKS, scope=nullcontext, on_decision=None,
                    before_decision=None, edit_input=None, poll=None, capture_replays=True, after_tick=None,
                    physics=ORIGINAL_PHYSICS, defensive_geometry=False):
    started = perf_counter()
    options = {}
    if physics != ORIGINAL_PHYSICS:
        options["physics"] = physics
    if defensive_geometry:
        options["defensive_geometry"] = True
    ep = Episode(loaded.config, loaded.experiment.environment, seed=seed, **options)
    sim = ep.sim
    generator = None if mode == "deterministic" else torch.Generator(device="cpu").manual_seed(seed)
    probe = CombatProbe(sim, marks, after_tick)
    contacts, decisions, candidates = [], [], {}
    with (scope(ep), patch.object(sim, "_advance", probe.advance),
          patch.object(sim, "_update_enemies", probe.update_enemies)):
        while ep.termination is None:
            if poll is not None:
                poll()
            observation = ep.observe()
            vector = loaded.checkpoint.encoder.encode(observation)
            if edit_input is not None:
                vector = edit_input(vector)
            action, probabilities = _infer(loaded.model.policy, vector, generator)
            t, index = sim.t, ep.decisions
            player = sim.player
            previous = {e.id: {**_enemy(e, player), "enumeration": n} for n, e in enumerate(sim.enemies)}
            near = [e for e in previous.values() if e["distance_u"] - e["contact_radius_u"] <= NEAR_THREAT]
            nearest = min(near, key=lambda e: e["distance_u"] - e["contact_radius_u"], default=None)
            pins = observation["perception"]["resources"]["gems"]["pins"]
            gems = [{**g, "distance_u": hypot(*g["xy_u"])} for g in pins if hypot(*g["xy_u"]) <= NEAR_GEM]
            whip = _whip(sim)
            stats = sim.player_stats
            decision = {"seed": seed, "mode": mode, "i": index, "start_s": t,
                        "wave": _wave_at(sim.cfg.waves, t), "action": action,
                        "p_chosen": float(probabilities[action]), "hp_before": player.hp,
                        "whip_remaining_s": whip["remaining_s"], "whip_active": len(whip["active"]),
                        "whip_level": whip["level"], "gem_count_near": len(gems),
                        "xp_near": sum(g["value_raw"] or 0 for g in gems),
                        "risk_types": sorted({e["kind"] for e in near}),
                        "nearest_gap_u": None if nearest is None else nearest["distance_u"] - nearest["contact_radius_u"],
                        "armor": stats.Armor, "player_radius_u": player.radius}
            if gems:
                nearest_gem = min(gems, key=lambda gem: gem["distance_u"])
                decision["toward_nearest_gem"] = _approach(action, *nearest_gem["xy_u"])
            if before_decision is not None:
                before_decision(ep, decision, previous)
            probe.contacts.clear()
            decision.update(_transition(ep, action))
            if on_decision is not None:
                decision["level_after"] = player.level
                on_decision(ep, decision, nearest, vector, probabilities, generator)
            decisions.append(decision)
            if not probe.contacts:
                continue
            decision_contacts = []
            for hit in probe.contacts:
                enemy_id = hit["enemy_id"]
                before = previous.get(enemy_id)
                target = hit["enemy_at_tick_end"] or before
                row = {**decision, **hit, "kind": target["kind"] if target is not None else "unknown",
                       "action_name": Action(action).name, "action_probabilities": probabilities.tolist(),
                       "enemy_before_decision": before, "whip_before_decision": whip,
                       "gems_before_decision": gems, "xp_in_decision": decision["xp_collected"],
                       "toward_attacker": _approach(action, *before["xy_u"]) if before else None,
                       "representation": _representation(observation, previous, enemy_id)}
                decision_contacts.append(row)
            contacts.extend(decision_contacts)
            main_hit = max(decision_contacts, key=lambda row: row["hp_lost"])
            if capture_replays and main_hit["hp_lost"] > 0:
                candidates[index] = {"hit": main_hit, "state_after": _state_hash(ep),
                                     "obs_before": sha256(vector.tobytes()).hexdigest(),
                                     "rng_after_action": None if generator is None else generator.get_state()}
    _nearby_xp(contacts, decisions)
    record = _episode_record(ep, probe, contacts, decisions, marks)
    record.update(mode=mode, wall_seconds=perf_counter() - started,
                  _state_hash=_state_hash(ep))
    return record, contacts, decisions, candidates


def _select_cases(episodes, mode, wave_limits=None):
    rng = Random(741083)
    for wave in range(1, 7):
        entries = [(seed, index, case) for (current, seed), (_, candidates) in episodes.items()
                   if current == mode for index, case in candidates.items() if case["hit"]["wave"] == wave]
        rng.shuffle(entries)
        counts = {}
        selected = 0
        limit = (SAMPLES_W2 if wave == 2 else SAMPLES_OTHER) if wave_limits is None else wave_limits.get(wave, 0)
        if not limit:
            continue
        for per_seed in (1, 2):
            for seed, index, case in entries:
                if counts.get(seed, 0) >= per_seed or case.get("selected"):
                    continue
                case["selected"] = True
                yield seed, index, case
                counts[seed] = counts.get(seed, 0) + 1
                selected += 1
                if selected == limit:
                    break
            if selected == limit:
                break


def _replay_case(ep, loaded, decisions, index, case):
    hit = case["hit"]
    original = hit["action"]
    start = ep.sim.t
    encoder, policy = loaded.checkpoint.encoder, loaded.model.policy
    source = _state_hash(ep)
    vector = encoder.encode(ep.observe())
    verified_before = (sha256(vector.tobytes()).hexdigest() == case["obs_before"]
                       and abs(start - hit["start_s"]) <= EPS)
    rows = []
    verified_after = follow_valid = False
    state = case["rng_after_action"]
    target = min(start + WINDOW_S, ep.settings.horizon_s)
    for item in Action:
        branch = deepcopy(ep)
        first = _transition(branch, item)
        if item == original:
            verified_after = _state_hash(branch) == case["state_after"]
        branch.settings = replace(branch.settings, horizon_s=target)
        rng = None if state is None else torch.Generator(device="cpu").set_state(state)
        followed = []
        while branch.termination is None and branch.sim.t < target - EPS:
            follow, _ = _infer(policy, encoder.encode(branch.observe()), rng)
            _transition(branch, follow)
            followed.append(follow)
        if item == original:
            expected = [row["action"] for row in decisions[index + 1:index + 1 + len(followed)]]
            follow_valid = followed == expected
        rows.append({"action": int(item), "probability": hit["action_probabilities"][item], "first": first,
                     "short": {"elapsed_s": branch.sim.t - start, "hp_lost": branch.hp_lost - ep.hp_lost,
                               "xp_collected": branch.sim.progression.collected_xp - ep.sim.progression.collected_xp,
                               "kills": branch.sim.kills - ep.sim.kills, "hp": branch.sim.player.hp,
                               "death": branch.termination == "death", "follow_actions": followed}})
    if _state_hash(ep) != source:
        raise ValueError("Uma ramificação alterou o estado-fonte")
    verified = verified_before and verified_after
    first = rows[original]["first"]
    peers = [row for row in rows if row["action"] != original]
    comparable = [row for row in peers if row["first"]["active_s"] >= first["active_s"] - EPS
                  or row["first"]["termination"] == "death"]
    safe = [row for row in comparable if row["first"]["hp_lost"] <= EPS]
    immediate = ("avoidable" if safe else "no_safe_action" if len(comparable) == len(peers) else "inconclusive")
    short_ref = rows[original]["short"]
    short_safe = [row for row in peers if row["short"]["hp_lost"] <= EPS
                  and row["short"]["elapsed_s"] >= short_ref["elapsed_s"] - EPS]
    return {"seed": hit["seed"], "mode": hit["mode"], "i": index, "wave": hit["wave"], "kind": hit["kind"],
            "start_s": start, "original": original, "state_before_hash": source, "state_hash_method": "pickle_grid_sorted",
            "verified_observation": verified_before, "verified_original_transition": verified_after,
            "verified_follow_actions": follow_valid,
            "immediate": immediate if verified else "inconclusive",
            "short": ("avoidable" if short_safe else "no_safe_action") if verified and follow_valid else "inconclusive",
            "safe_actions": [r["action"] for r in safe] if verified else [],
            "safe_probability_mass": sum(r["probability"] for r in safe) if verified else None,
            "best_safe_probability": max((r["probability"] for r in safe), default=None) if verified else None,
            "short_safe_actions": [r["action"] for r in short_safe] if verified and follow_valid else [],
            "alternatives": rows}


def _sensitivity(ep, loaded, case):
    hit = case["hit"]
    representation = hit["representation"]
    if representation["source"] != "detailed":
        return None
    observation = ep.observe()
    encoder, policy = loaded.checkpoint.encoder, loaded.model.policy
    base = encoder.encode(observation)
    names, vectors = ["base"], [base]
    group, row = representation["group"], representation["row"]
    enemy_id = hit["enemy_id"]
    copy = deepcopy(ep)
    player = copy.sim.player
    enemy = next(e for e in copy.sim.enemies if e.id == enemy_id)
    original = vars(enemy).copy()
    whip = copy.sim.progression.inventory["HorizontalSlash"].runtime
    deadline = whip.next_fire_at
    x, y = enemy.x - player.x, enemy.y - player.y
    angle = radians(15)
    distance = hypot(x, y)
    specs = copy.sim.cfg.enemy_types

    def add(name):
        names.append(name)
        vectors.append(encoder.encode(copy.observe()))

    for shift in (-1, 1):
        rotation = shift * angle
        enemy.x = player.x + x * cos(rotation) - y * sin(rotation)
        enemy.y = player.y + x * sin(rotation) + y * cos(rotation)
        if enemy.desired_velocity is not None:
            vx, vy = enemy.desired_velocity
            enemy.desired_velocity = vx * cos(rotation) - vy * sin(rotation), vx * sin(rotation) + vy * cos(rotation)
        add(f"bearing_{shift:+}")
        vars(enemy).update(original)
        if distance > EPS:
            scale = max(0.005, distance + shift * 0.035) / distance
            enemy.x, enemy.y = player.x + x * scale, player.y + y * scale
            add(f"distance_{shift:+}")
            vars(enemy).update(original)
        if enemy.desired_velocity is not None:
            scale = 1 + 0.25 * shift
            enemy.speed *= scale
            enemy.desired_velocity = tuple(v * scale for v in enemy.desired_velocity)
            add(f"speed_{shift:+}")
            vars(enemy).update(original)
        enemy.radius = max(0.005, enemy.radius + shift * 0.02)
        add(f"radius_{shift:+}")
        vars(enemy).update(original)
        enemy.contact_damage *= 1 + 0.30 * shift
        add(f"power_{shift:+}")
        vars(enemy).update(original)

    for kind in ("FlyingEnemy01", "FlyingEnemy02", "FlyingEnemy03", "GroundEnemy01"):
        spec = specs[kind]
        enemy.kind, enemy.experimental_id = kind, spec.experimental_id
        enemy.hp = min(spec.hp, enemy.hp) if enemy.hp > 0 else spec.hp
        enemy.radius, enemy.speed, enemy.contact_damage = spec.radius, spec.speed, spec.contact_damage
        if enemy.desired_velocity is not None and original["speed"] > 0:
            enemy.desired_velocity = tuple(v * spec.speed / original["speed"] for v in enemy.desired_velocity)
        add(f"species_{kind}")
        vars(enemy).update(original)

    if distance > EPS:
        max_wait = whip.stats.cycle if whip.stats is not None else copy.sim._weapon_interval()
        for label, seconds in (("soon", min(DT, max_wait)), ("late", 0.85 * max_wait)):
            whip.next_fire_at = copy.sim.t + seconds
            add(f"whip_{label}")
            enemy.x, enemy.y = player.x + x * (1 + 0.08 / distance), player.y + y * (1 + 0.08 / distance)
            add(f"whip_{label}_farther")
            vars(enemy).update(original)
        whip.next_fire_at = deadline

    # Perturbação isolada da linha, separada das alterações coerentes do JSON v2.
    detailed_rows = encoder.view(base, group)
    present = detailed_rows[:, -1] > 0
    layout = encoder.specification()["groups"]
    fields = [field["name"] for field in layout[group]["fields"]]
    slot = base.copy()
    encoder.view(slot, group)[row] = 0
    names.append("remove_detailed_row_only")
    vectors.append(slot)
    probabilities, _, _ = outputs(policy, np.stack(vectors))
    variants = {name: {"probabilities": p.tolist(), "tv": float(0.5 * abs(p - probabilities[0]).sum()),
                       "argmax_changed": bool(p.argmax() != probabilities[0].argmax())}
                for name, p in zip(names, probabilities, strict=True)}
    pooling = None
    extractor = policy.pi_features_extractor
    if isinstance(extractor, DeepSetsExtractor):
        with torch.inference_mode():
            common, priority = extractor.enemy_embeddings(torch.from_numpy(base[None]))
            group_embeddings = common if group == "common" else priority
            embedding = group_embeddings[0].numpy()[present]
        selected = embedding[int(np.count_nonzero(present[:row]))]
        others = np.delete(embedding, int(np.count_nonzero(present[:row])), axis=0)
        pooling = {"n_in_group": len(embedding), "mean_weight": 1 / len(embedding),
                   "max_channels": int(np.count_nonzero(selected > others.max(axis=0) + 1e-7)) if len(others)
                   else len(selected), "channels": len(selected)}
    interaction = None
    if distance > EPS:
        index = dict(zip(names, probabilities, strict=True))
        diff = (index["whip_late_farther"] - index["whip_late"]) - (index["whip_soon_farther"] - index["whip_soon"])
        interaction = float(0.5 * abs(diff).sum())
    weapon = encoder.view(base, "weapons")[0]
    global_ = encoder.view(base, "global")[0]
    weapon_names = [field["name"] for field in layout["weapons"]["fields"]]
    global_names = [field["name"] for field in layout["global"]["fields"]]
    return {"seed": hit["seed"], "mode": hit["mode"], "i": hit["i"], "wave": hit["wave"], "kind": hit["kind"],
            "pooling": pooling, "interaction_tv": interaction, "variants": variants,
            "cause_fields_valid": {name: bool(detailed_rows[row, len(fields) + fields.index(name)] > 0)
                                   for name in ("x", "y", "vx", "vy", "distance_u", "radius_u", "attack_power_raw")},
            "global_fields_valid": {name: bool(global_[len(global_names) + global_names.index(name)] > 0)
                                    for name in ("hp", "hp_max", "armor_raw", "player_radius_u", "invulnerable")},
            "whip_fields_valid": {name: bool(weapon[len(weapon_names) + weapon_names.index(name)] > 0)
                                 for name in ("level", "whip_native_remaining_s", "interval_configured_raw")},
            "whip_rectangles_present": int(np.count_nonzero(encoder.view(base, "whip_geometry")[:, -1] > 0))}


def _append(stream, rows):
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _run(label, checkpoint, output, seeds):
    started = perf_counter()
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    loaded = load_policy(checkpoint)
    policy = loaded.model.policy
    policy.set_training_mode(False)
    hashes = (_weights_hash(policy), optimizer_sha256(loaded.model))
    destination = output / label
    destination.mkdir()
    episodes = {}
    with ((destination / "episodes.jsonl").open("x", encoding="utf-8") as summaries,
          gzip.open(destination / "contacts.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as contacts,
          gzip.open(destination / "decisions.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as decisions):
        for mode in MODES:
            for index, seed in enumerate(seeds, 1):
                row, hits, trace, cases = collect_episode(loaded, seed, mode)
                episodes[mode, seed] = (trace, cases)
                _append(summaries, (row,))
                _append(contacts, hits)
                _append(decisions, trace)
                if index % 5 == 0 or index == len(seeds):
                    print(f"{label} {mode} {index}/{len(seeds)} em {perf_counter()-started:.1f} s", flush=True)

    count = 0
    with ((destination / "counterfactuals.jsonl").open("x", encoding="utf-8") as replays,
          (destination / "sensitivity.jsonl").open("x", encoding="utf-8") as sensitivity):
        for mode in MODES:
            by_seed = {}
            for seed, index, case in _select_cases(episodes, mode):
                by_seed.setdefault(seed, []).append((index, case))
            for seed, cases in by_seed.items():
                ep = Episode(loaded.config, loaded.experiment.environment, seed=seed)
                trace, _ = episodes[mode, seed]
                for index, case in sorted(cases):
                    while ep.decisions < index:
                        _transition(ep, trace[ep.decisions]["action"])
                    diagnostic = _replay_case(ep, loaded, trace, index, case)
                    _append(replays, (diagnostic,))
                    if diagnostic["verified_observation"] and diagnostic["verified_original_transition"]:
                        probe = _sensitivity(ep, loaded, case)
                        if probe is not None:
                            _append(sensitivity, (probe,))
                    count += 1
    if (_weights_hash(policy), optimizer_sha256(loaded.model)) != hashes:
        raise RuntimeError("Alteração inesperada dos pesos ou do Adam durante a inferência")
    result = {"seconds": perf_counter() - started, "episodes": len(episodes), "counterfactuals": count,
              "weights_sha256": hashes[0], "optimizer_sha256": hashes[1]}
    print(f"{label} concluído em {result['seconds']:.1f} s, {count} estados contrafactuais", flush=True)
    return result


def _preflight(paths):
    sources = {label: read_checkpoint(path) for label, path in paths.items()}
    reference = next(iter(sources.values()))
    expected = reference.experiment.environment
    metadata, file_hashes, runs = {}, {}, set()
    for label, cp in sources.items():
        plan = cp.experiment.seeds
        if (cp.config != reference.config or cp.manifest["scenario_sha256"] != reference.manifest["scenario_sha256"]
                or replace(cp.experiment.environment, reward=expected.reward) != expected
                or cp.manifest["encoder"] != reference.manifest["encoder"] or cp.manifest["actions"] != reference.manifest["actions"]):
            raise ValueError(f"Condições de avaliação divergentes em {label}")
        if plan.development != DEVELOPMENT or plan.evaluation != RESERVED:
            raise ValueError(f"Divisão de seeds inesperada em {label}")
        run = cp.directory.parent.parent
        runs.add(run)
        for path in (cp.directory / "manifest.json", cp.model_path):
            file_hashes[path] = file_sha256(path)
        for name in ("monitor.json", "training.json", "development.jsonl"):
            path = run / name
            if path.is_file():
                file_hashes[path] = file_sha256(path)
        development = cp.manifest.get("development_evaluation")
        metadata[label] = {"directory": cp.directory.as_posix(), "timesteps": cp.manifest["timesteps"],
                           "model_sha256": cp.manifest["model_sha256"], "experiment": asdict(cp.experiment),
                           "reward_stage": cp.manifest.get("reward_stage"), "versions": cp.manifest["versions"],
                           "historical_development": None if development is None else {
                               name: development["summary"][name]["mean"] for name in ("time_s", "xp_collected")}}
    manifests = {cp.directory.resolve() / "manifest.json" for cp in sources.values()}
    manifests.update(path.resolve() for run in runs for path in (run / "checkpoints").glob("step-*/manifest.json"))
    ranges = set()
    for manifest in sorted(manifests):
        plan = json.loads(manifest.read_bytes())["experiment"]["seeds"]
        training = range(plan["train_start"], plan["train_start"] + plan["train_count"])
        if any(seed in training for seed in (*DEVELOPMENT, *INDEPENDENT, *RESERVED)):
            raise ValueError(f"Seed reservada sobrepõe a faixa de treino em {manifest}")
        ranges.add((training.start, training.stop - 1))
    waves = [{"wave": i, "start_s": wave.start, "end_s": wave.end, "mix": dict(wave.mix)}
             for i, wave in enumerate(reference.config.waves, 1)]
    return {"checkpoints": metadata, "scenario_sha256": reference.manifest["scenario_sha256"],
            "encoder": reference.manifest["encoder"], "waves": waves, "physical_conditions_equal": True,
            "seed_audit": {"manifest_count": len(manifests), "training_ranges_inclusive": sorted(ranges),
                           "development": DEVELOPMENT, "independent": INDEPENDENT, "reserved_unused": RESERVED},
            "historical_hashes": {p.as_posix(): h for p, h in file_hashes.items()}}, file_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/rl-survival-diagnostics"))
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--smoke", action="store_true", help="Usa apenas uma seed independente por checkpoint")
    parser.add_argument("--checkpoint", nargs=2, metavar=("ROTULO", "DIRETORIO"), action="append",
                        help="Seleciona um checkpoint local. Repita para comparar modelos")
    args = parser.parse_args()
    started = perf_counter()
    selections = args.checkpoint or CHECKPOINTS.items()
    paths = {}
    for label, path in selections:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", label) or label in paths:
            parser.error(f"Rótulo de checkpoint inválido ou duplicado: {label!r}")
        paths[label] = Path(path)
    metadata, hashes = _preflight(paths)
    args.output.mkdir(parents=True, exist_ok=False)
    seeds = INDEPENDENT[:1] if args.smoke else (*DEVELOPMENT, *INDEPENDENT)
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {label: executor.submit(_run, label, path, args.output, seeds) for label, path in paths.items()}
        metadata["executions"] = {label: future.result() for label, future in futures.items()}
    if any(file_sha256(path) != checksum for path, checksum in hashes.items()):
        raise RuntimeError("Algum artefato histórico mudou durante a execução")
    metadata.update(seeds_run=seeds, modes=MODES, checkpoint_artifacts_unchanged=True, versions=runtime_versions(),
                    action_order=[action.name for action in Action], stochastic_sampler="torch.multinomial CPU, manual_seed(seed)",
                    jobs=args.jobs, seconds=perf_counter() - started, health_marks_s=MARKS,
                    near_threat_gap_u=NEAR_THREAT, near_gem_radius_u=NEAR_GEM, whip_soon_s=WHIP_SOON,
                    counterfactual_follow_window_s=WINDOW_S, counterfactual_seed=741083,
                    case_limits={"wave_2": SAMPLES_W2, "other_waves": SAMPLES_OTHER, "per_seed_wave_mode": 2})
    with (args.output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
