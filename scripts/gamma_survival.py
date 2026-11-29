"""Instrumentação offline de exposição, movimento e contrafactuais para B e D."""

from collections import Counter, defaultdict
from functools import partial
import gzip
from itertools import groupby
from math import floor, hypot
from operator import itemgetter
from random import Random
from time import perf_counter

from . import diagnose_survival as survival
from . import survival_counterfactuals as cf
from .diagnose_survival_v2 import _inference_hashes, _initialize_policy, _pack
from .representation_dataset import DENSITY_U, Reservoir, _check_stop, _measure
from .representation_geometry import zero_geometry
from .summarize_survival import _ratio, _rows, _stats
from vs_sim.research.defense import HP_MARKS_S
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import Episode
from vs_sim.research.geometry_migration import enemy_columns
from vs_sim.research.spatial_observation import world_vector
from vs_sim.rl import discrete_direction


EPS = survival.EPS
CLOSE = 0.05
DENSE = 10
BANDS = ("close", "near", "other")
REVISIT_S = 1.0
TRACE_FIELDS = ("action", "time_s", "xp_collected", "kills", "hp_lost", "hp", "upgrades", "termination", "level_after")


class TrajectoryProbe:
    def __init__(self, seed, mode, *, sample_replays=True):
        self.rng = Random(f"gamma999/general/{seed}/{mode}")
        self.reservoirs = {}
        self.general = {}
        self.departures = {}
        self.sample_replays = sample_replays

    def before(self, episode, row, enemies):
        sim, action = episode.sim, row["action"]
        player = sim.player
        self.position = (player.x, -player.y)
        self.enemies = enemies
        self.event_cursor = len(sim.combat_events)
        self.nearest = min(enemies.values(), key=lambda e: e["distance_u"] - e["contact_radius_u"], default=None)
        gap = self.nearest["distance_u"] - self.nearest["contact_radius_u"] if self.nearest else None
        norm = hypot(*discrete_direction(action))
        toward = survival._approach(action, *self.nearest["xy_u"]) if self.nearest else None
        gem = row.get("toward_nearest_gem")
        row.update(gap_u=gap, center_distance_u=min((e["distance_u"] for e in enemies.values()), default=None),
                   gap_band="other" if gap is None or gap > survival.NEAR_THREAT else "close" if gap <= CLOSE else "near",
                   toward_threat_cos=toward / norm if norm and toward is not None else None,
                   toward_gem_cos=gem / norm if norm and gem is not None else None,
                   density=sum(e["distance_u"] <= DENSITY_U for e in enemies.values()))

    def after(self, episode, row, _nearest, vector, probabilities, generator):
        sim = episode.sim
        x, y = sim.player.x, -sim.player.y
        start_x, start_y = self.position
        dense_before = row["density"] >= DENSE
        dense_after = sum(hypot(e.x - x, -e.y - y) <= DENSITY_U for e in sim.enemies) >= DENSE
        crossing = dense_before != dense_after
        row["density_crossing"] = ("enter" if dense_after else "exit") if crossing else None
        row["movement_crossing"] = crossing and dense_after == (
            sum(hypot(e["xy_u"][0] - (x - start_x), e["xy_u"][1] - (y - start_y)) <= DENSITY_U
                for e in self.enemies.values()) >= DENSE)
        start_cell, end_cell = (floor(start_x), floor(start_y)), (floor(x), floor(y))
        row["cell_entry"] = start_cell != end_cell
        row["revisit"] = False
        if row["cell_entry"]:
            self.departures[start_cell] = row["time_s"]
            departed = self.departures.get(end_cell)
            row["revisit"] = departed is not None and row["time_s"] - departed >= REVISIT_S
        row["attack_hits"] = sum(e.kind == "damage" for e in sim.combat_events[self.event_cursor:])

        wave = row["wave"]
        if not self.sample_replays or wave not in (1, 2):
            return
        band = "other" if row["gap_band"] == "other" else "near"
        key = wave, band
        reservoir = self.reservoirs.setdefault(key, Reservoir(1))
        if reservoir.offer(row["i"], self.rng):
            hit = {k: row[k] for k in ("seed", "mode", "i", "start_s", "action", "wave")}
            hit.update(enemy_id=self.nearest["id"] if self.nearest else None,
                       action_probabilities=probabilities.tolist())
            self.general[key] = _pack({"hit": hit, "state_after": survival._state_hash(episode),
                                       "obs_before": survival.sha256(vector.tobytes()).hexdigest(),
                                       "rng_after_action": None if generator is None else generator.get_state()})

    def cases(self, candidates):
        cases = [{**case, "role": "general", "stratum": key[1], "population": self.reservoirs[key].n}
                 for key, case in self.general.items()]
        # Um sorteio uniforme em cada episódio/onda com perda efetiva de HP.
        for wave in (1, 2):
            pool = [case for case in candidates.values() if case["hit"]["wave"] == wave]
            if pool:
                hit = self.rng.choice(pool)
                cases.append({**_pack(hit), "role": "damage", "stratum": "effective_loss",
                              "population": len(pool), "long": True, "extended": False})
        return cases


def _movement(trace):
    groups = defaultdict(list)
    for row in trace:
        if row["wave"] is not None:
            groups[str(row["wave"])].append(row)
    result = {}
    for wave, rows in groups.items():
        bands = {band: {"seconds": 0., "decisions": 0, "damaging_decisions": 0, "hp_lost": 0.} for band in BANDS}
        near_runs, run = [], 0.
        counters = Counter()
        for row in rows:
            band, seconds = row["gap_band"], row["active_s"]
            entry = bands[band]
            entry["seconds"] += seconds
            entry["decisions"] += 1
            entry["damaging_decisions"] += row["hp_lost"] > EPS
            entry["hp_lost"] += row["hp_lost"]
            if band != "other":
                run += seconds
                cos = row["toward_threat_cos"]
                if cos is not None and cos >= 0.5:
                    counters["toward_threat_s"] += seconds
                    whip = row["whip_remaining_s"]
                    counters["toward_threat_whip_soon"] += bool(row["whip_active"] or whip is not None and whip <= survival.WHIP_SOON)
                    counters["toward_threat_with_hit"] += row["attack_hits"] > 0
                    counters["toward_threat_with_xp"] += row["xp_collected"] > 0
                if cos is not None and cos <= -0.5:
                    counters["away_from_threat_s"] += seconds
            elif run:
                near_runs.append(run)
                run = 0.
            gem = row["toward_gem_cos"]
            if gem is not None and gem >= 0.5:
                counters["toward_gem"] += 1
                counters["toward_gem_with_xp"] += row["xp_collected"] > 0
                counters["toward_gem_with_loss"] += row["hp_lost"] > EPS
            counters["dense_s"] += seconds if row["density"] >= DENSE else 0.
            if row["density_crossing"]:
                key = f"dense_{row['density_crossing']}"
                counters[key] += 1
                counters[f"{key}_movement"] += row["movement_crossing"]
            counters["cell_entries"] += row["cell_entry"]
            counters["revisits"] += row["revisit"]
        if run:
            near_runs.append(run)
        result[wave] = {"bands": bands, "near_runs_s": near_runs, "counters": dict(counters),
                        **{f"min_{k}": min((r[k] for r in rows if r[k] is not None), default=None)
                           for k in ("center_distance_u", "gap_u")}}
    return result


def load_frozen(path):
    loaded = _initialize_policy(path)
    if (loaded.model.gamma != loaded.experiment.ppo.gamma or loaded.model.clip_range(1.) != 0.2
            or not loaded.model.policy.optimizer.state):
        raise ValueError(f"Gamma, clip ou Adam incompatível com o checkpoint {path}")
    return loaded, _inference_hashes(loaded)


def evaluate_batch(path, ablated, detailed, seeds, destination):
    started = perf_counter()
    loaded, frozen = load_frozen(path)
    encoder = loaded.checkpoint.encoder
    edit = None
    if ablated:
        columns = enemy_columns(Encoder(encoder.groups["common"].rows), encoder)[1]
        edit = partial(zero_geometry, encoder=encoder, columns=columns)
    with gzip.open(destination, "xt", encoding="utf-8", compresslevel=3) as stream:
        for mode in survival.MODES:
            for seed in seeds:
                probe = TrajectoryProbe(seed, mode) if detailed else None
                row, _, trace, candidates = survival.collect_episode(
                    loaded, seed, mode, marks=HP_MARKS_S, edit_input=edit, poll=_check_stop, capture_replays=detailed,
                    before_decision=probe.before if probe else None, on_decision=probe.after if probe else None)
                row["xp_per_minute"] = _ratio(60 * row["xp_collected"], row["time_s"])
                durations = [sum(step["active_s"] for step in steps)
                             for _, steps in groupby(trace, itemgetter("action"))]
                row["direction_runs"] = {"count": len(durations), "longest_s": max(durations, default=0.)}
                if probe:
                    row.update(movement=_movement(trace), cases=probe.cases(candidates),
                               trace=[{k: step[k] for k in TRACE_FIELDS} for step in trace])
                survival._append(stream, (row,))
    if _inference_hashes(loaded) != frozen:
        raise ValueError(f"A avaliação alterou pesos ou Adam: {path}")
    return {"episodes": len(seeds) * len(survival.MODES), "wall_seconds": perf_counter() - started, **frozen}


def case_key(case):
    hit = case["hit"]
    return hit["mode"], hit["seed"], hit["i"], case["role"]


def general_case(episode, trace, case, policies):
    hit = case["hit"]
    source = policies[case["condition"]]
    outcomes, valid = _measure(episode, hit["enemy_id"], ticket={**case, "row": hit}, trace=trace)
    valid = valid and cf._verified_before(source, episode, case)
    safe = [i for i, row in enumerate(outcomes) if row["hp_lost"] <= EPS and not row["death"]] if valid else []
    probabilities = {name: cf._probabilities(model, episode).tolist() for name, model in policies.items()}
    return {"valid_original_replay": valid, "mixed": valid and 0 < len(safe) < len(outcomes),
            "safe_actions": safe, "outcomes": outcomes, "policies": {
                name: {"probabilities": p, "safe_mass": sum(p[i] for i in safe) if valid else None,
                       "safe_argmax": max(range(len(p)), key=p.__getitem__) in safe if valid else None}
                for name, p in probabilities.items()}}


def damage_case(episode, trace, case, model):
    sim, hit = episode.sim, case["hit"]
    result = cf.damage_counterfactual(episode, model, trace, case, detailed=True)
    enemy = next((e for e in sim.enemies if e.id == hit["enemy_id"]), None)
    target = survival._enemy(enemy, sim.player) if enemy is not None else None
    velocity = world_vector(sim.player.velocity)
    if target:
        target["clearance_u"] = target["distance_u"] - target["contact_radius_u"]
        for kind in ("desired", "applied"):
            values = target[f"{kind}_u_s"]
            target[f"relative_{kind}_u_s"] = [e - p for e, p in zip(values, velocity, strict=True)] if values is not None else None
    result.update(context={"enemy": target, "player_velocity_u_s": velocity, "hp_before": sim.player.hp,
                           "invulnerability_remaining_s": sim.player_hit_cooldown,
                           "density_1u": sum(hypot(e.x - sim.player.x, e.y - sim.player.y) <= DENSITY_U
                                             for e in sim.enemies),
                           "whip": survival._whip(sim), "xp_near": hit["xp_near"],
                           "event_hp_lost": hit["hp_lost"], "decision_wave": survival._wave_at(sim.cfg.waves, sim.t)})
    for ticks, tags in result["classification_by_ticks"].items():
        if tags["classification"] == "inconclusive":
            continue
        outcomes = [row["windows"][ticks] for row in result["alternatives"]]
        chosen = outcomes[result["original"]]
        clear = [i for i, row in enumerate(outcomes) if row["min_gap_u"] is None or row["min_gap_u"] > EPS]
        tags["contact"] = ("original_clear" if result["original"] in clear else
                           "avoidable" if clear else "no_contact_free_action_in_window")
        safe = tags["safe_actions"]
        tags["safe_preserving_offense_and_progress"] = [i for i in tags["without_productivity_loss"]
                                                        if outcomes[i]["damage_dealt"] >= chosen["damage_dealt"] - EPS]
        tags["chosen_minus_best_safe_p"] = (result["probabilities"][result["original"]] - tags["best_safe_probability"]
                                           if safe else None)
    return result


def replay_batch(paths, condition, source, selected, destination):
    started = perf_counter()
    policies, hashes = {}, {}
    for name, path in paths.items():
        policies[name], hashes[name] = load_frozen(path)
    count = 0
    with gzip.open(destination, "xt", encoding="utf-8", compresslevel=3) as stream:
        for row in _rows(source):
            cases = sorted((c for c in row["cases"] if case_key(c) in selected), key=lambda c: c["hit"]["i"])
            if not cases:
                continue
            model = policies[condition]
            ep = Episode(model.config, model.experiment.environment, seed=row["seed"])
            trace = row["trace"]
            for case in cases:
                _check_stop()
                while ep.decisions < case["hit"]["i"]:
                    _check_stop()
                    survival._transition(ep, trace[ep.decisions]["action"])
                start_case = perf_counter()
                record = (damage_case(ep, trace, case, model) if case["role"] == "damage" else
                          general_case(ep, trace, {**case, "condition": condition}, policies))
                survival._append(stream, ({**{k: case["hit"][k] for k in ("i", "wave", "seed", "mode", "start_s")},
                                          **{k: case[k] for k in ("role", "stratum", "population")}, **record,
                                          "condition": condition, "branch_wall_seconds": perf_counter() - start_case},))
                count += 1
    if count != len(selected) or any(_inference_hashes(model) != hashes[name] for name, model in policies.items()):
        raise ValueError(f"Estados ausentes ou pesos/Adam alterados em {source}")
    return {"cases": count, "wall_seconds": perf_counter() - started, "frozen": hashes}


def pool_movement(rows):
    result = {}
    for wave in sorted({w for row in rows for w in row["movement"]}, key=int):
        points = [row["movement"][wave] for row in rows if wave in row["movement"]]
        bands = {band: {k: sum(row["bands"][band][k] for row in points) for k in points[0]["bands"][band]}
                 for band in BANDS}
        time = sum(b["seconds"] for b in bands.values())
        near_s = time - bands["other"]["seconds"]
        counters = Counter()
        for row in points:
            counters.update(row["counters"])
        durations = [s for row in points for s in row["near_runs_s"]]
        result[wave] = {"bands": bands, "time_s": time, "near_time_share": _ratio(near_s, time),
                        "close_time_share": _ratio(bands["close"]["seconds"], time),
                        "near_runs_s": _stats(durations), "near_runs_per_min": _ratio(60 * len(durations), time),
                        "close_damage_per_min": _ratio(60 * bands["close"]["hp_lost"], bands["close"]["seconds"]),
                        "near_approach_time_share": _ratio(counters["toward_threat_s"], near_s),
                        "dense_time_share": _ratio(counters["dense_s"], time),
                        "revisits_per_min": _ratio(60 * counters["revisits"], time), "counters": dict(counters),
                        **{k: _stats(row[k] for row in points) for k in ("min_gap_u", "min_center_distance_u")}}
    return result
