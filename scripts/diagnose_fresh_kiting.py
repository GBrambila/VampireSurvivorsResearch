"""Mede movimento relativo, coleta e combate na inferência fresh, por onda."""

import argparse
from collections import Counter, defaultdict
import gzip
from math import atan2, degrees, floor, hypot, sqrt
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ in ("__main__", "__mp_main__"):
    limit_numeric_threads()

from . import diagnose_survival as survival
from .diagnose_ppo import file_sha256
from .diagnose_survival_v2 import _inference_hashes
from .fresh_training_queue import ARMS, RUNS
from .gamma_survival import DENSE, EPS, TrajectoryProbe, load_frozen
from .representation_dataset import DENSITY_U, _check_stop, run_jobs
from .summarize_fresh_kiting import summarize
from vs_sim.research.checkpoint import read_checkpoint
from vs_sim.research.defense import HP_MARKS_S
from vs_sim.research.monitoring import published_checkpoint, read_status, writer_lock
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args
from vs_sim.rl import Action


DEFAULT_OUTPUT = Path("reports/rl-fresh-arm-e/kiting-c")
GEM_RETURN_S = 1.0
CLUSTER_INTERVAL_S = 1.0


def _cell(x, y):
    return floor(x), floor(y)


def _motion(action, near, cosine):
    if not near:
        return "no_local_enemy"
    if action == Action.IDLE:
        return "idle"
    if cosine is None:
        return "undefined_direction"
    if cosine >= 0.5:
        return "approach"
    if cosine <= -0.5:
        return "retreat"
    return "lateral"


def _center(points):
    x = sum(p[0] for p in points) / len(points)
    y = sum(p[1] for p in points) / len(points)
    rms = sqrt(sum((px - x) ** 2 + (py - y) ** 2 for px, py in points) / len(points))
    return x, y, rms


def _group_motion(first, last):
    start, before_pos, before = first
    end, after_pos, after = last
    ids = sorted(before.keys() & after.keys())
    if len(ids) < 3:
        return None
    cx, cy, radius = _center([before[i] for i in ids])
    nx, ny, new_radius = _center([after[i] for i in ids])
    ax, ay = before_pos[0] - cx, before_pos[1] - cy
    bx, by = after_pos[0] - cx, after_pos[1] - cy
    r0, fixed_r1 = hypot(ax, ay), hypot(bx, by)
    angle = degrees(atan2(ax * by - ay * bx, ax * bx + ay * by)) if min(r0, fixed_r1) > EPS else None
    return {"start_s": start, "end_s": end, "common_enemies": len(ids), "radius_before_u": radius,
            "radius_after_u": new_radius, "centroid_shift_u": hypot(nx - cx, ny - cy),
            "player_distance_before_u": r0, "player_distance_after_u": hypot(after_pos[0] - nx, after_pos[1] - ny),
            "fixed_centroid_turn_deg": angle, "fixed_centroid_radius_change_u": fixed_r1 - r0}


class KitingProbe(TrajectoryProbe):
    def __init__(self, seed, mode):
        super().__init__(seed, mode, sample_replays=False)
        self.wave_ids = None
        self.ticks = defaultdict(Counter)
        self.dense_runs = defaultdict(list)
        self.dense_wave = None
        self.xp = self.combat_cursor = 0
        self.attacks = {}
        self.offense = defaultdict(Counter)
        self.attack_hits = set()
        self.previous_sample = None
        self.group_samples = []
        self.gems_left = {}
        self.gem_returns = []
        self.returned = None

    def before(self, episode, row, enemies):
        super().before(episode, row, enemies)
        sim = episode.sim
        if self.wave_ids is None:
            self.wave_ids = {wave.start: i for i, wave in enumerate(sim.cfg.waves, 1)}
        self.dense = row["density"] >= DENSE
        nearest = self.nearest
        local = nearest is not None and nearest["distance_u"] <= DENSITY_U
        self.motion = row["relative_motion"] = _motion(row["action"], local, row["toward_threat_cos"])
        if local:
            hp = row["hp_before"] / sim.player.max_hp
            end = row["whip_remaining_s"]
            spec = sim.cfg.enemy_types[nearest["kind"]]
            row["factors"] = {
                "hp": "<50%" if hp < .5 else "50–75%" if hp < .75 else ">=75%",
                "density": "0–4" if row["density"] < 5 else "5–9" if not self.dense else ">=10",
                "time_15s": str(15 * floor((row["start_s"] + EPS) / 15)),
                "enemy_kind": nearest["kind"], "radius_0.025u": f"{floor(nearest['radius_u'] / .025) * .025:.3f}",
                "nominal_speed_u_s": f"{spec.speed:.3f}", "gap": row["gap_band"],
                "whip_level": str(row["whip_level"]), "whip_timing": ("active" if row["whip_active"] else
                    "unknown" if end is None else "soon" if end <= survival.WHIP_SOON else "later"),
            }
        self.gems_before = set(sim.progression.gems.entities) if self.gems_left else set()

        wave, t = row["wave"], row["start_s"]
        previous = self.previous_sample
        if previous is None or wave != previous[0] or t - previous[1][0] >= CLUSTER_INTERVAL_S - EPS:
            x, y = self.position
            points = {e["id"]: (x + e["xy_u"][0], y + e["xy_u"][1]) for e in enemies.values()
                      if e["distance_u"] <= DENSITY_U}
            current = (t, self.position, points)
            if previous is not None and wave == previous[0]:
                if sample := _group_motion(previous[1], current):
                    self.group_samples.append({"wave": wave, **sample})
            self.previous_sample = wave, current

    def tick(self, sim, dt, wave):
        if wave is None:
            raise ValueError("O cenário do diagnóstico deve cobrir todo o episódio com ondas")
        index = self.wave_ids[wave.start]
        totals = self.ticks[index]
        collected = sim.progression.collected_xp
        totals["xp"] += collected - self.xp
        self.xp = collected
        totals["exposure_s"] += dt
        if self.dense:
            runs = self.dense_runs[index]
            if self.dense_wave != index:
                runs.append(0.)
            runs[-1] += dt
        self.dense_wave = index if self.dense else None
        for event in sim.combat_events[self.combat_cursor:]:
            if event.kind == "contact_damage":
                totals["hp_lost"] += event.hp_before - event.hp_after
            elif event.kind == "attack_created":
                key = (index, self.motion)
                self.attacks[event.attack_id] = key
                self.offense[key]["attacks"] += 1
            elif event.kind == "damage":
                counts = self.offense[self.attacks[event.attack_id]]
                counts["damage"] += event.hp_before - event.hp_after
                counts["hits"] += 1
                if event.attack_id not in self.attack_hits:
                    self.attack_hits.add(event.attack_id)
                    counts["attacks_hitting"] += 1
            elif event.kind == "enemy_died":
                self.offense[self.attacks[event.attack_id]]["kills"] += 1
        self.combat_cursor = len(sim.combat_events)

    def after(self, episode, row, nearest, vector, probabilities, generator):
        super().after(episode, row, nearest, vector, probabilities, generator)
        sim = episode.sim
        gems = sim.progression.gems.entities
        start, end = _cell(*self.position), _cell(sim.player.x, -sim.player.y)
        if start != end:
            self.gems_left[start] = {g.id for g in gems.values() if not g.attracted and _cell(g.x, -g.y) == start}
            self.returned = None
            if row["revisit"]:
                ids = self.gems_left.get(end, set()) & self.gems_before
                event = {"wave": row["wave"], "time_s": row["time_s"], "cell": end,
                         "old_gems_available": len(ids), "old_gems_collected": 0, "xp_in_window": 0}
                self.gem_returns.append(event)
                self.returned = event, ids
        if self.returned is not None:
            event, ids = self.returned
            if row["time_s"] <= event["time_s"] + GEM_RETURN_S + EPS:
                removed = ids.difference(gems)
                ids.difference_update(removed)
                event["old_gems_collected"] += len(removed)
                event["xp_in_window"] += row["xp_collected"]
            else:
                self.returned = None

    def result(self, row, trace):
        if (sum(r["xp"] for r in self.ticks.values()) != row["xp_collected"]
                or abs(sum(r["hp_lost"] for r in self.ticks.values()) - row["hp_lost"]) > EPS
                or abs(sum(r["exposure_s"] for r in self.ticks.values()) - row["time_s"]) > EPS
                or sum(r["attacks"] for r in self.offense.values()) != row["attacks"]
                or abs(sum(r["damage"] for r in self.offense.values()) - row["damage_dealt"]) > EPS):
            raise ValueError("A atribuição de XP, tempo, HP ou ataques diverge do total do episódio")
        movements, gems, factors = _decision_groups(trace)
        return {
            "waves": {str(wave): {**{k: totals[k] for k in ("xp", "exposure_s", "hp_lost")},
                                  "moves": movements[wave], "gems": gems[wave], "factors": factors[wave],
                                  "dense_runs_s": self.dense_runs[wave],
                                  "offense": {motion: counts for (w, motion), counts in self.offense.items() if w == wave}}
                      for wave, totals in self.ticks.items()},
            "group_samples": self.group_samples, "gem_returns": self.gem_returns,
        }


def _decision_groups(trace):
    movements = defaultdict(lambda: defaultdict(Counter))
    gems = defaultdict(lambda: defaultdict(Counter))
    factors = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for row in trace:
        wave, motion, active = row["wave"], row["relative_motion"], row["active_s"]
        movements[wave][motion].update(seconds=active, decisions=1, hp_lost=row["hp_lost"])
        if row["gem_count_near"]:
            band = gems[wave][row["gap_band"]]
            band["opportunities"] += 1
            if (row["toward_gem_cos"] or 0.) >= .5:
                band.update(approaches=1, with_loss=int(row["hp_lost"] > EPS), xp=row["xp_collected"],
                            with_xp=int(row["xp_collected"] > 0))
        for factor, bucket in row.get("factors", {}).items():
            factors[wave][factor][bucket].update(seconds=active, approach=active if motion == "approach" else 0.,
                                                 retreat=active if motion == "retreat" else 0.)
    return movements, gems, factors


def _batch(path, seeds, destination):
    started = perf_counter()
    loaded, frozen = load_frozen(path)
    with gzip.open(destination, "xt", encoding="utf-8", compresslevel=3) as stream:
        for mode in survival.MODES:
            for seed in seeds:
                probe = KitingProbe(seed, mode)
                row, _, trace, _ = survival.collect_episode(loaded, seed, mode, marks=HP_MARKS_S, capture_replays=False,
                    before_decision=probe.before, on_decision=probe.after, after_tick=probe.tick, poll=_check_stop)
                row["kiting"] = probe.result(row, trace)
                survival._append(stream, (row,))
    if _inference_hashes(loaded) != frozen:
        raise ValueError(f"A inferência alterou pesos ou Adam de {path}")
    return {"episodes": len(seeds) * len(survival.MODES), "seconds": perf_counter() - started, **frozen}


def run(arm, output, jobs, thermal):
    started = perf_counter()
    source = RUNS / ARMS[arm][0]
    with writer_lock(RUNS), writer_lock(source):
        status = read_status(source)
        paths = {label: published_checkpoint(source, status, label) for label in ("best", "latest")}
        sources = {str(path): file_sha256(path) for path in {source / "monitor.json", source / "development.jsonl",
                   *(path / item for path in paths.values() for item in ("manifest.json", "model.zip"))}}
        models = {label: read_checkpoint(path) for label, path in paths.items()}
        if any(model.experiment.seeds.development != survival.DEVELOPMENT or model.experiment.seeds.evaluation != survival.RESERVED
                or any(s in range(model.experiment.seeds.train_start,
                                  model.experiment.seeds.train_start + model.experiment.seeds.train_count)
                       for s in survival.INDEPENDENT) for model in models.values()):
            raise ValueError("As partições de seeds divergem do protocolo independente")
        best, latest = models.values()
        if (best.manifest["scenario_sha256"] != latest.manifest["scenario_sha256"]
                or best.experiment.environment != latest.experiment.environment
                or best.manifest["encoder"] != latest.manifest["encoder"] or best.manifest["actions"] != latest.manifest["actions"]):
            raise ValueError("Best e latest usam condições diferentes")
        output.mkdir(parents=True, exist_ok=False)
        tasks = {f"{label}.{i // 5}": (path, survival.INDEPENDENT[i:i + 5], output / f"{label}.{i // 5}.jsonl.gz")
                 for label, path in paths.items() for i in range(0, len(survival.INDEPENDENT), 5)}
        batches = run_jobs(_batch, tasks, jobs, thermal.poll)
        if any(file_sha256(Path(path)) != digest for path, digest in sources.items()):
            raise ValueError("Um artefato de origem do diagnóstico mudou")
        metadata = {"arm": arm, "seeds": survival.INDEPENDENT, "modes": survival.MODES,
                    "development_seeds": survival.DEVELOPMENT, "reserved_unused": survival.RESERVED,
                    "jobs": jobs, "thermal": thermal.summary(), "batches": batches, "source_sha256": sources,
                    "checkpoints": {label: {"path": path.as_posix(), "step": models[label].manifest["timesteps"],
                        "development": models[label].manifest["development_evaluation"]["summary"]}
                        for label, path in paths.items()}, "collection_wall_seconds": perf_counter() - started}
        summarize(output, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), default="C")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    run(args.arm, args.output, args.jobs, thermal_from_args(args))


if __name__ == "__main__":
    main()
