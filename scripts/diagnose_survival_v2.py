"""Diagnóstico por inferência da Deep Sets V2 e de checkpoints V1 comparáveis."""

import argparse
from base64 import b64encode
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
import gzip
import json
from math import hypot
from pathlib import Path
from random import Random
from time import perf_counter
from unittest.mock import patch

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import torch

from . import diagnose_survival as previous
from .diagnose_ppo import file_sha256, optimizer_sha256
from .summarize_survival import _rows
from vs_sim.encounter import Encounter
from vs_sim.research.checkpoint import load_policy, runtime_versions
from vs_sim.research.episode import Episode
from vs_sim.research.spatial_observation import world_vector
from vs_sim.rl import Action


V1 = Path("runs/rl-315s-deepsets-xp1000-lr0001")
V2 = Path("runs/rl-315s-deepsets-v2-xp1000-lr0001")
TARGET = Path("checkpoints/step-04999680")
LATEST = 7_005_184
BEST = 4_672_512
MARKS = (15, 30, 45, 60, 75, 90, 120)
ELITE = "EliteEnemy01"
EPS = previous.EPS


def _published(run, row):
    directory = run / row["checkpoint"]
    return directory.parent == run / "checkpoints" and (directory / "manifest.json").is_file() and (
        directory / "model.zip").is_file()


def _selections():
    history = _rows(V1 / "development.jsonl")
    eligible = [row for row in history if row["timesteps"] <= LATEST and _published(V1, row)]
    best = max(eligible, key=lambda row: (row["summary"]["return"]["mean"], -row["timesteps"]))
    closest = max(eligible, key=lambda row: row["timesteps"])
    monitor = json.loads((V2 / "monitor.json").read_bytes())
    if (monitor["best"]["timesteps"], monitor["latest"]["timesteps"]) != (BEST, LATEST):
        raise ValueError("O monitor não coincide com os dois checkpoints V2 explicitamente solicitados")
    paths = {"v1-best": V1 / best["checkpoint"], "v1-near": V1 / closest["checkpoint"],
             "v2-best": V2 / "checkpoints" / f"step-{BEST:08d}",
             "v2-latest": V2 / "checkpoints" / f"step-{LATEST:08d}",
             "v2-replay-2001": V2 / TARGET}
    return paths, {"v1_history": (V1 / "development.jsonl").as_posix(), "eligible_v1": len(eligible),
                   "v1_budget_ceiling": LATEST, "v1_best_return": best["summary"]["return"]["mean"],
                   "v1_near_gap_steps": LATEST - closest["timesteps"], "v2_monitor_status": monitor["status"]}


class EliteTrace:
    """Registra o encontro real antes e depois da remoção nativa, sem afetar o estado."""

    def __init__(self):
        self.lives = {}
        self.event_cursor = 0

    @staticmethod
    def snapshot(sim, enemy):
        player = sim.player
        x, y = enemy.x - player.x, enemy.y - player.y
        view, bounds = sim.cfg.viewport, sim.encounter.spec.removal
        outside_x = max(0.0, abs(x) - view.width / 2)
        outside_y = max(0.0, abs(y) - view.height / 2)
        return {"time_s": sim.t, "enemy_world_u": world_vector((enemy.x, enemy.y)),
                "player_world_u": world_vector((player.x, player.y)), "enemy_relative_u": world_vector((x, y)),
                "distance_u": hypot(x, y), "hp": enemy.hp, "player_hp": player.hp,
                "camera_center": outside_x == outside_y == 0,
                "camera_body": hypot(outside_x, outside_y) <= enemy.radius,
                "outside_removal": abs(x) > bounds.width / 2 or abs(y) > bounds.height / 2,
                "removable_now": sim.t >= enemy.removable_at, "radius_u": enemy.radius,
                "enemy_desired_u_s": world_vector(enemy.desired_velocity) if enemy.desired_velocity else None,
                "player_velocity_u_s": world_vector(player.velocity)}

    @contextmanager
    def scope(self, ep):
        native = Encounter.advance

        def track(encounter, sim, wave):
            if sim is not ep.sim or sim.t < 60 - EPS:
                return native(encounter, sim, wave)
            before = {e.id: e for e in sim.enemies if e.kind == ELITE}
            native(encounter, sim, wave)
            after = {e.id: e for e in sim.enemies if e.kind == ELITE}
            events = sim.combat_events[self.event_cursor:]
            self.event_cursor = len(sim.combat_events)
            for enemy_id, life in self.lives.items():
                if life["status"] != "persistent":
                    continue
                relevant = [asdict(event) for event in events if event.enemy_id == enemy_id]
                life["combat_events"].extend(relevant)
                death = next((event for event in relevant if event["kind"] == "enemy_died"), None)
                if death:
                    life.update(status="killed", end_s=death["time"], end_reason="enemy_died")
                    life["last"] = {"time_s": death["time"], "hp": 0.0,
                                    "player_hp": sim.player.hp, "last_alive": life["last"]}
                elif enemy_id in before and enemy_id not in after:
                    last = self.snapshot(sim, before[enemy_id])
                    status = "removed" if last["outside_removal"] and last["removable_now"] else "unknown"
                    life.update(status=status, end_s=sim.t, end_reason="spatial_removal" if status == "removed" else None,
                                last=last)
                elif enemy_id in after:
                    current = self.snapshot(sim, after[enemy_id])
                    if current["camera_body"] != life["last"]["camera_body"]:
                        life["camera_transitions"].append({"event": "enter" if current["camera_body"] else "exit",
                                                           **current})
                    if current["time_s"] >= life["samples"][-1]["time_s"] + 0.25 - EPS:
                        life["samples"].append(current)
                    life["last"] = current
                else:
                    life.update(status="unknown", end_s=sim.t, end_reason=None)
            for enemy_id, enemy in after.items():
                if enemy_id not in self.lives:
                    spawn = self.snapshot(sim, enemy)
                    self.lives[enemy_id] = {"enemy_id": enemy_id, "kind": ELITE, "status": "persistent",
                                            "spawn": spawn, "last": spawn, "samples": [spawn],
                                            "camera_transitions": [], "combat_events": [],
                                            "end_s": None, "end_reason": None}

        with patch.object(Encounter, "advance", track):
            yield

    def result(self):
        lives = list(self.lives.values())
        first = lives[0] if lives else None
        return {"status": first["status"] if first else "ended_before_spawn",
                "enemy_id": first["enemy_id"] if first else None, "lives": lives}


def _initialize_policy(path):
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    loaded = load_policy(path)
    loaded.model.policy.set_training_mode(False)
    return loaded


def _inference_hashes(loaded):
    return {"weights_sha256": previous._weights_hash(loaded.model.policy),
            "optimizer_sha256": optimizer_sha256(loaded.model)}


def _pack(case):
    rng = case["rng_after_action"]
    return {**case, "rng_after_action": None if rng is None else b64encode(rng.numpy().tobytes()).decode("ascii")}


def _collect(loaded, seed, mode):
    trace = EliteTrace()
    sampling = Random(f"near-v2:{seed}:{mode}")
    reservoir, seen = {}, {}
    crossing = None

    def on_decision(ep, decision, nearest, vector, probabilities, generator):
        nonlocal crossing
        is_crossing = decision["start_s"] < 60 - EPS and decision["time_s"] >= 60 - EPS
        near_clean = nearest is not None and decision["hp_lost"] <= EPS and decision["wave"] in (1, 2)
        if near_clean:
            band = decision["wave"], decision["nearest_gap_u"] <= 0.05
            seen[band] = seen.get(band, 0) + 1
            near_clean = sampling.randrange(seen[band]) == 0
        if near_clean or is_crossing:
            case = {"state_after": previous._state_hash(ep),
                    "obs_before": previous.sha256(vector.tobytes()).hexdigest(),
                    "rng_after_action": None if generator is None else generator.get_state()}
            if near_clean:
                reservoir[band] = {**case, "hit": {**decision, "kind": nearest["kind"], "enemy_id": nearest["id"],
                                                   "action_probabilities": probabilities.tolist()}}
            if is_crossing:
                crossing = {**case, "hit": {**decision, "action_probabilities": probabilities.tolist()}}

    row, hits, decisions, candidates = previous.collect_episode(loaded, seed, mode, marks=MARKS,
                                                                 scope=trace.scope, on_decision=on_decision)
    elite = {"seed": seed, "mode": mode, **trace.result()}
    row["elite_status"] = elite["status"]
    if elite["lives"] and crossing is None:
        raise ValueError("Surgimento do primeiro elite sem uma transição correspondente")
    return row, hits, decisions, candidates, elite, reservoir, crossing if elite["lives"] else None


def _target_replay(path, output, loaded=None):
    loaded = _initialize_policy(path) if loaded is None else loaded
    frozen = _inference_hashes(loaded)
    row, hits, decisions, _, elite, _, _ = _collect(loaded, 2001, "deterministic")
    ep = Episode(loaded.config, loaded.experiment.environment, seed=2001)
    for decision in decisions:
        vector = loaded.checkpoint.encoder.encode(ep.observe())
        if loaded.action(vector) != decision["action"]:
            raise ValueError(f"A ação do replay sem instrumentação divergiu em {ep.decisions}")
        previous._transition(ep, decision["action"])
    if previous._state_hash(ep) != row["_state_hash"] or _inference_hashes(loaded) != frozen:
        raise ValueError("O replay instrumentado e o replay sem instrumentação divergiram")
    destination = output / "v2-replay-2001"
    destination.mkdir()
    _write_json(destination / "replay.json", {"checkpoint": path.as_posix(), "instrumentation_identical": True,
                                            "episode": row, **frozen})
    _write_json(destination / "elite.json", elite)
    with gzip.open(destination / "decisions.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as stream:
        previous._append(stream, decisions)
    with gzip.open(destination / "contacts.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as stream:
        previous._append(stream, hits)
    print(f"Replay 2001: elite {elite['status']}, episódio {row['time_s']:.2f} s", flush=True)


def _sample_cases(episodes, reservoirs, crossings, smoke):
    for mode in previous.MODES:
        limit = 2 if smoke else 12
        selected = list(previous._select_cases(episodes, mode, {1: limit, 2: limit}))
        for wave in (1, 2):
            wave_cases = [case for _, _, case in selected if case["hit"]["wave"] == wave]
            for index, case in enumerate(wave_cases):
                yield {"role": "damage", "long": index < 6, "extended": index < 2,
                       "generalization": index < 2, **_pack(case)}
            clean = [case for (current, _), pool in reservoirs.items() if current == mode
                     for (w, _), case in pool.items() if wave == w]
            rng = Random(f"clean-v2:{mode}:{wave}")
            rng.shuffle(clean)
            # Prefere seeds distintas e um exemplar de cada faixa de folga.
            if clean:
                first = clean[0]["hit"]
                clean[1:] = sorted(clean[1:], key=lambda item: (item["hit"]["seed"] == first["seed"],
                    (item["hit"]["nearest_gap_u"] <= 0.05) == (first["nearest_gap_u"] <= 0.05)))
            for case in clean[:2]:
                yield {"role": "approach", "generalization": True, **_pack(case)}
    for case in crossings:
        yield {"role": "wave2_start", **_pack(case)}


def _run_collection(label, path, output, seeds, smoke):
    start = perf_counter()
    loaded = _initialize_policy(path)
    frozen = _inference_hashes(loaded)
    destination = output / label
    destination.mkdir()
    episodes, reservoirs, crossings = {}, {}, []
    with ((destination / "episodes.jsonl").open("x", encoding="utf-8") as summaries,
          gzip.open(destination / "contacts.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as contacts,
          gzip.open(destination / "decisions.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as decisions,
          gzip.open(destination / "elite.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as elites):
        for mode in previous.MODES:
            for index, seed in enumerate(seeds, 1):
                row, hits, trace, cases, elite, near, crossing = _collect(loaded, seed, mode)
                # A seleção histórica usa a chave (modo, seed); o trace completo já está em disco.
                episodes[mode, seed] = (None, cases)
                reservoirs[mode, seed] = near
                if crossing is not None:
                    crossings.append(crossing)
                previous._append(summaries, (row,))
                previous._append(contacts, hits)
                previous._append(decisions, trace)
                previous._append(elites, (elite,))
                if index % 5 == 0 or index == len(seeds):
                    print(f"{label} {mode} {index}/{len(seeds)}, {perf_counter() - start:.1f} s", flush=True)
    with gzip.open(destination / "replay-sources.jsonl.gz", "xt", compresslevel=3, encoding="utf-8") as stream:
        previous._append(stream, _sample_cases(episodes, reservoirs, crossings, smoke))
    if _inference_hashes(loaded) != frozen:
        raise ValueError(f"Pesos ou Adam alterados em {label}")
    return {"seconds": perf_counter() - start, "episodes": len(episodes), "elite_spawns": len(crossings), **frozen}


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def _verify_artifacts(hashes):
    if any(file_sha256(Path(path)) != checksum for path, checksum in hashes.items()):
        raise ValueError("Um artefato histórico foi alterado")


def _collect_main(output, jobs, smoke):
    start = perf_counter()
    paths, selection = _selections()
    meta, _ = previous._preflight(paths)
    target_loaded = None
    for label, path in paths.items():
        loaded = _initialize_policy(path)
        cp = loaded.checkpoint
        if cp.manifest["timesteps"] != int(path.name.removeprefix("step-")):
            raise ValueError(f"Contador inesperado em {label}")
        ep = Episode(loaded.config, loaded.experiment.environment, seed=2001)
        action, probabilities = previous._infer(loaded.model.policy, cp.encoder.encode(ep.observe()), None)
        if action not in Action or not torch.isfinite(torch.from_numpy(probabilities)).all():
            raise ValueError(f"Inferência inválida em {label}")
        if label == "v2-replay-2001":
            target_loaded = loaded
    output.mkdir(parents=True, exist_ok=False)
    _target_replay(paths.pop("v2-replay-2001"), output, target_loaded)
    meta["target_replay"] = meta["checkpoints"].pop("v2-replay-2001")
    meta["action_map"] = cp.manifest["actions"]
    meta["selection"] = selection
    reference = Path("reports/rl-survival-diagnostics/summary.json")
    if reference.is_file():
        meta["historical_reference"] = {"path": reference.as_posix(), "sha256": file_sha256(reference)}
    seeds = (*previous.DEVELOPMENT, *previous.INDEPENDENT) if not smoke else (2001, 2101)
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = {label: executor.submit(_run_collection, label, path, output, seeds, smoke)
                   for label, path in paths.items()}
        meta["collection"] = {label: future.result() for label, future in futures.items()}
    _verify_artifacts(meta["historical_hashes"])
    meta.update(checkpoint_artifacts_unchanged=True, seeds_run=seeds, modes=previous.MODES, smoke=smoke, jobs=jobs,
                numeric_threads=1, versions=runtime_versions(), collection_seconds=perf_counter() - start,
                health_marks_s=MARKS, near_threat_gap_u=previous.NEAR_THREAT, near_gem_radius_u=previous.NEAR_GEM,
                whip_soon_s=previous.WHIP_SOON, stochastic_sampler="torch.multinomial CPU, manual_seed(seed)",
                steps_per_action=loaded.experiment.environment.action_ticks)
    _write_json(output / "metadata.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/rl-survival-diagnostics-v2-7m"))
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--phase", choices=("collect", "interventions", "all"), default="all")
    parser.add_argument("--smoke", action="store_true", help="Usa as seeds 2001 e 2101 na coleta")
    args = parser.parse_args()
    if args.phase in ("collect", "all"):
        _collect_main(args.output, args.jobs, args.smoke)
    if args.phase in ("interventions", "all"):
        from .survival_interventions import run_interventions
        run_interventions(args.output, args.jobs)


if __name__ == "__main__":
    main()
