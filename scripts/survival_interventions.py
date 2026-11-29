"""Intervenções diagnósticas isoladas nos episódios do relatório V2."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import gzip
import json
from math import ceil, hypot, inf
from pathlib import Path
import pickle
from random import Random
from time import perf_counter
from unittest.mock import patch

from . import diagnose_survival as diagnostic
from .diagnose_survival_v2 import ELITE, EPS, _collect, _inference_hashes, _initialize_policy, _verify_artifacts, _write_json
from .summarize_survival import _rows
from .survival_counterfactuals import _assign_kind, _generator, _matches, _verified_before, damage_counterfactual, generalization
from vs_sim.encounter import Encounter
from vs_sim.research.episode import Episode


ORIGINAL, ABSENT, PROTECTED = "original", "no_elite", "protect_elite"
RESTORED, COMPOSITION, DENSITY = "restore_hp", "wave1_composition", "wave1_density"
MARKS = (60, 70, 80, 90)
VARIANTS = (ORIGINAL, ABSENT, PROTECTED, RESTORED, COMPOSITION, DENSITY)


def _rng_hash(sim):
    return diagnostic.sha256(pickle.dumps(sim.rng.getstate(), protocol=5)).hexdigest()


def _keep_off_camera(sim, enemy, previous_radius):
    view = sim.cfg.viewport
    xp, yp = sim.player.x, sim.player.y
    x, y = enemy.x - xp, enemy.y - yp
    if abs(y) >= view.height / 2 + previous_radius - EPS:
        enemy.y = yp + (-1 if y < 0 else 1) * max(abs(y), view.height / 2 + enemy.radius)
    elif abs(x) >= view.width / 2 + previous_radius - EPS:
        enemy.x = xp + (-1 if x < 0 else 1) * max(abs(x), view.width / 2 + enemy.radius)


class WaveTrial:
    """Intervém depois do spawn nativo de 60 s e mede em tempo físico ativo."""

    def __init__(self, branch, variant):
        self.branch = branch
        self.variant = variant
        self.boundary = None
        self.first_elite_id = None
        self.initial_enemy_kinds = {}
        self.births = []
        self.samples = []
        self.mark_rows = {}
        self.contact_cursor = 0
        self.contacts = Counter()
        self.damage = Counter()
        self.first_elite_damage = 0.0
        self.xp = self.kills = 0
        self.next_sample = 60

    def _mark(self, sim, nominal, status):
        return {"time_s": sim.t, "status": status, "elapsed_s": sim.t - 60,
                "hp": sim.player.hp, "hp_lost": sum(self.damage.values()),
                "hp_lost_other_than_first_elite": sum(self.damage.values()) - self.first_elite_damage,
                "hp_lost_first_elite": self.first_elite_damage,
                "xp_collected": sim.progression.collected_xp - self.xp, "kills": sim.kills - self.kills,
                "contacts": sum(self.contacts.values()), "contacts_by_kind": dict(self.contacts),
                "hp_lost_by_kind": dict(self.damage), "level": sim.player.level,
                "status_entered_alive": sim.player.hp > 0 and sim.t >= nominal - EPS, "rng_sha256": _rng_hash(sim)}

    def _begin(self, sim, elite):
        self.first_elite_id = elite.id
        self.contact_cursor = len(sim.combat_events)
        self.initial_enemy_kinds = {e.id: e.kind for e in sim.enemies}
        self.xp, self.kills = sim.progression.collected_xp, sim.kills
        self.boundary = {"time_s": sim.t, "state_sha256": diagnostic._state_hash(self.branch),
                         "rng_sha256": _rng_hash(sim), "elite_id": elite.id, "elite_hp": elite.hp,
                         "hp": sim.player.hp, "hp_max": sim.player.max_hp, "xp_collected": self.xp,
                         "level": sim.player.level, "position_sim_u": [sim.player.x, sim.player.y],
                         "whip": diagnostic._whip(sim)}
        if self.variant == ABSENT:
            sim.enemies.remove(elite)
        elif self.variant == PROTECTED:
            elite.removable_at = inf
        elif self.variant == RESTORED:
            sim.player.hp = sim.player.max_hp

    def _after_advance(self, sim):
        for event in sim.combat_events[self.contact_cursor:]:
            if event.kind == "contact_damage":
                kind = self.initial_enemy_kinds.get(event.enemy_id, "not_in_spawn_index")
                self.contacts[kind] += 1
                loss = event.hp_before - event.hp_after
                self.damage[kind] += loss
                if event.enemy_id == self.first_elite_id:
                    self.first_elite_damage += loss
        self.contact_cursor = len(sim.combat_events)
        for nominal in MARKS:
            if nominal not in self.mark_rows and sim.t >= nominal - EPS:
                self.mark_rows[nominal] = self._mark(sim, nominal, "observed" if abs(sim.t - nominal) <= EPS else "missed_tick")
        if sim.t <= 90 + EPS and sim.t >= self.next_sample - EPS:
            regular = [e for e in sim.enemies if not e.special]
            distance = [hypot(e.x - sim.player.x, e.y - sim.player.y) for e in regular]
            self.samples.append({"time_s": sim.t, "regular": len(regular), "regular_within_1u": sum(d <= 1 for d in distance),
                                 "regular_within_2u": sum(d <= 2 for d in distance),
                                 "wave1_carryover": sum(e.id < self.first_elite_id for e in regular),
                                 "kind_counts": dict(Counter(e.kind for e in regular))})
            self.next_sample += 0.25

    @contextmanager
    def scope(self):
        native, spawn = Encounter.advance, Encounter._spawn_regular
        branch = self.branch

        def advance(encounter, sim, wave):
            next_id = sim.next_enemy_id
            native(encounter, sim, wave)
            if sim is not branch.sim or sim.t < 60 - EPS:
                return
            if self.boundary is None and abs(sim.t - 60) <= EPS:
                elite = next((e for e in sim.enemies if e.kind == ELITE), None)
                if elite is not None:
                    self._begin(sim, elite)
            if self.boundary is not None:
                if sim.next_enemy_id != next_id:
                    self.initial_enemy_kinds.update((e.id, e.kind) for e in sim.enemies if e.id >= next_id)
                self._after_advance(sim)

        def spawn_regular(encounter, sim, wave):
            if sim is not branch.sim or self.boundary is None:
                return spawn(encounter, sim, wave)
            first_index = len(sim.enemies)
            first_wave, second_wave = sim.cfg.waves[:2]
            actual_wave = wave
            if wave is second_wave and self.variant == DENSITY:
                alive = sum(not e.special for e in sim.enemies)
                shortfall = max(0, first_wave.min_alive - alive)
                desired = encounter.spec.periodic_per_type + ceil(shortfall * encounter.spec.refill_multiplier)
                max_alive = min(first_wave.max_alive, alive + desired)
                mix = dict(wave.mix)
                if encounter.pulse_index % 2 == 0:
                    mix = dict(reversed(tuple(mix.items())))
                actual_wave = replace(wave, min_alive=first_wave.min_alive, max_alive=max_alive, mix=mix)
            spawn(encounter, sim, actual_wave)
            added = sim.enemies[first_index:]
            if wave is second_wave and self.variant == COMPOSITION:
                for enemy in added:
                    radius = enemy.radius
                    _assign_kind(enemy, next(iter(first_wave.mix)), sim.cfg.enemy_types, sim.player)
                    _keep_off_camera(sim, enemy, radius)
            self.initial_enemy_kinds.update((e.id, e.kind) for e in added)
            if sim.t <= 90 + EPS:
                self.births.append({"time_s": sim.t, "kinds": dict(Counter(e.kind for e in added)),
                                    "total": len(added)})

        with patch.object(Encounter, "advance", advance), patch.object(Encounter, "_spawn_regular", spawn_regular):
            yield

    def result(self, full):
        branch, sim = self.branch, self.branch.sim
        status = "earlier_death" if branch.termination == "death" else "missing"
        wave_marks = {str(t): self.mark_rows.get(t) or self._mark(sim, t, status) for t in MARKS}
        return {"variant": self.variant, "boundary_before_intervention": self.boundary, "full_episode": full,
                "episode": branch.metrics(), "wave_marks": wave_marks, "density_samples": self.samples,
                "regular_births": self.births, "rng_end_sha256": _rng_hash(sim),
                "post_boundary_hp_lost_by_kind": dict(self.damage),
                "post_boundary_contacts_by_kind": dict(self.contacts),
                "state_end_sha256": diagnostic._state_hash(branch)}


def wave_trials(source, loaded, trace, case, original, variants):
    verified_before = _verified_before(loaded, source, case)
    source_hash = diagnostic._state_hash(source)
    header = {key: case["hit"][key] for key in ("seed", "mode", "i", "start_s")}
    rows = {}
    verified = verified_before
    for variant in variants:
        branch = deepcopy(source)
        probe = WaveTrial(branch, variant)
        full = variant in (ORIGINAL, ABSENT, PROTECTED)
        rng = _generator(case)
        with probe.scope():
            first = diagnostic._transition(branch, case["hit"]["action"])
            if variant == ORIGINAL:
                verified &= (_matches(branch, case["hit"]["action"], first, trace[source.decisions])
                             and diagnostic._state_hash(branch) == case["state_after"])
            while branch.termination is None and (full or branch.sim.t < 90 - EPS):
                vector = loaded.checkpoint.encoder.encode(branch.observe())
                action, _ = diagnostic._infer(loaded.model.policy, vector, rng)
                index = branch.decisions
                result = diagnostic._transition(branch, action)
                if variant == ORIGINAL:
                    verified &= index < len(trace) and _matches(branch, action, result, trace[index])
        rows[variant] = probe.result(full)
        if variant == ORIGINAL:
            verified &= rows[variant]["state_end_sha256"] == original["_state_hash"]
    if diagnostic._state_hash(source) != source_hash:
        raise ValueError("Uma variante da onda alterou o estado-fonte")
    boundaries = [row["boundary_before_intervention"] for row in rows.values()]
    common = boundaries[0] is not None and all(item == boundaries[0] for item in boundaries)
    return {**header, "valid": bool(verified and common),
            "original_verified": bool(verified), "common_boundary_verified": common,
            "state_before_sha256": source_hash, "trials": rows}


def _group(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["mode"], row["seed"]].append(row)
    return grouped


def _wave_sample(cases, smoke):
    if smoke:
        return {(case["hit"]["mode"], case["hit"]["seed"]) for case in cases if case["role"] == "wave2_start"}
    result = set()
    for mode in diagnostic.MODES:
        for seeds, limit in ((diagnostic.DEVELOPMENT, 2), (diagnostic.INDEPENDENT, 6)):
            rows = [case["hit"] for case in cases if case["role"] == "wave2_start"
                    and case["hit"]["mode"] == mode and case["hit"]["seed"] in seeds]
            Random(f"wave2-v2:{mode}:{seeds[0]}").shuffle(rows)
            result.update((row["mode"], row["seed"]) for row in rows[:limit])
    return result


def _run_branches(label, paths, output, smoke):
    start = perf_counter()
    policies = {name: _initialize_policy(Path(path)) for name, path in paths.items()}
    frozen = {name: _inference_hashes(loaded) for name, loaded in policies.items()}
    loaded = policies[label]
    destination = output / label
    cases = _rows(destination / "replay-sources.jsonl.gz")
    traces = _group(_rows(destination / "decisions.jsonl.gz"))
    records = {(row["mode"], row["seed"]): row for row in _rows(destination / "episodes.jsonl")}
    pairs = _wave_sample(cases, smoke)
    groups = _group([case | {"mode": case["hit"]["mode"], "seed": case["hit"]["seed"]} for case in cases])
    counts = Counter()
    with (gzip.open(destination / "counterfactuals.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as damage,
          gzip.open(destination / "generalization.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as probes,
          gzip.open(destination / "wave2-and-elite-trials.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as waves):
        for n, ((mode, seed), selected) in enumerate(sorted(groups.items()), 1):
            ep = Episode(loaded.config, loaded.experiment.environment, seed=seed)
            trace = traces[mode, seed]
            for case in sorted(selected, key=lambda row: row["hit"]["i"]):
                while ep.decisions < case["hit"]["i"]:
                    diagnostic._transition(ep, trace[ep.decisions]["action"])
                if case["role"] == "damage":
                    row = damage_counterfactual(ep, loaded, trace, case)
                    diagnostic._append(damage, (row,))
                    counts["damage_cases"] += 1
                    counts["damage_verified"] += row["valid_original_replay"]
                if case.get("generalization"):
                    row = generalization(ep, loaded, policies, case)
                    diagnostic._append(probes, (row,))
                    counts["generalization_cases"] += 1
                    counts["generalization_verified"] += "excluded" not in row
                if case["role"] == "wave2_start":
                    variants = VARIANTS if (mode, seed) in pairs else VARIANTS[:3]
                    row = wave_trials(ep, loaded, trace, case, records[mode, seed], variants)
                    diagnostic._append(waves, (row,))
                    counts["elite_trials"] += 1
                    counts["elite_verified"] += row["valid"]
                    counts["full_wave_sets"] += len(variants) == len(VARIANTS)
            if n % 10 == 0 or n == len(groups):
                print(f"{label} ramificações {n}/{len(groups)}, {perf_counter() - start:.1f} s", flush=True)
    if any(_inference_hashes(policy) != frozen[name] for name, policy in policies.items()):
        raise ValueError("Pesos ou Adam alterados durante ramificações")
    return {"seconds": perf_counter() - start, "counts": dict(counts), "inference_hashes": frozen}


def _target_branches(output, checkpoint):
    loaded = _initialize_policy(Path(checkpoint))
    frozen = _inference_hashes(loaded)
    row, _, trace, _, _, _, crossing = _collect(loaded, 2001, "deterministic")
    destination = output / "v2-replay-2001"
    reference = json.loads((destination / "replay.json").read_bytes())["episode"]
    if row["_state_hash"] != reference["_state_hash"] or crossing is None:
        raise ValueError("O replay-alvo não reproduziu o estado e o surgimento originais")
    episode = Episode(loaded.config, loaded.experiment.environment, seed=2001)
    for decision in trace[:crossing["hit"]["i"]]:
        diagnostic._transition(episode, decision["action"])
    result = wave_trials(episode, loaded, trace, crossing, row, VARIANTS)
    if _inference_hashes(loaded) != frozen or not result["valid"]:
        raise ValueError("O replay-alvo atualizado não passou na validação")
    _write_json(destination / "wave2-and-elite-trials.json", result)
    return {"valid": result["valid"], **frozen}


def run_interventions(output, jobs):
    start = perf_counter()
    meta = json.loads((output / "metadata.json").read_bytes())
    _verify_artifacts(meta["historical_hashes"])
    paths = {label: row["directory"] for label, row in meta["checkpoints"].items()}
    target = _target_branches(output, meta["target_replay"]["directory"])
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = {label: executor.submit(_run_branches, label, paths, output, meta["smoke"]) for label in paths}
        runs = {name: future.result() for name, future in futures.items()}
    _verify_artifacts(meta["historical_hashes"])
    if any(hashes != {key: meta["collection"][label][key] for key in ("weights_sha256", "optimizer_sha256")}
           for run in runs.values() for label, hashes in run["inference_hashes"].items()):
        raise ValueError("Hashes neurais diferem entre coleta e contrafactuais")
    _write_json(output / "interventions.json", {"seconds": perf_counter() - start, "runs": runs, "target": target,
                                              "checkpoint_artifacts_unchanged": True, "jobs": jobs, "numeric_threads": 1})
