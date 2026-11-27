"""Reprocessa gravações existentes para conferir escalas e lacunas de transferência."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from statistics import median

from .experiment import emit_report


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _validator(schemas: Path):
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    v1, v2 = (json.loads((schemas / f"ai-observation.v{version}.schema.json").read_bytes())
              for version in (1, 2))
    registry = Registry().with_resource(v1["$id"], Resource.from_contents(v1))
    return Draft202012Validator(v2, registry=registry)


def read_observations(path: Path, schemas: Path | None = None) -> dict:
    import numpy as np

    from .encoder import Encoder

    encoder = Encoder()
    validator = _validator(schemas) if schemas is not None else None
    digest = sha256()
    state = Counter()
    native_fields = defaultdict(set)
    xp_thresholds = defaultdict(set)
    priority_types = Counter()
    contact_speeds = Counter()
    armor = Counter()
    detail = []
    for row in _rows(path):
        if validator is not None:
            validator.validate(row)
        vector = encoder.encode(row)
        if not np.isfinite(vector).all():
            raise ValueError("A gravação produziu um vetor neural não finito")
        digest.update(vector.tobytes())
        base, pe = row["base"], row["perception"]
        state[base["match"]["status"]] += 1
        if pe is None or base["match"]["status"] != "playing":
            continue
        player, context = base["player"], pe["context"]
        armor[context["modifiers_raw"]["armor_raw"]] += 1
        detail.append(pe["radii_u"][-1])
        xp_thresholds[player["level"]].add(player["xp_next_raw"])
        for weapon in context["weapons"] or []:
            if weapon["type_raw"] == 3:
                native_fields[weapon["level"]].add(tuple(weapon[key] for key in (
                    "power_configured_raw", "area_configured_raw", "amount_configured", "speed_configured_raw",
                    "interval_configured_raw", "cooldown_configured_raw", "duration_native_raw",
                )))
        priority_types.update(pin["type_raw"] for pin in pe["priority_enemies"])
        for pin in pe["enemies"]:
            if pin["type_raw"] == 2 and pin["velocity_u_s"] is not None and pin["distance_u"] < 0.24:
                contact_speeds[round(hypot(*pin["velocity_u_s"]), 5)] += 1
    return {
        "lines": sum(state.values()), "states": dict(state), "active_with_perception": len(detail),
        "schema_validated": validator is not None,
        "encoder_sha256": digest.hexdigest(), "detail_radius_median": median(detail) if detail else None,
        "xp_next_by_level": {str(level): sorted(values, key=str) for level, values in xp_thresholds.items()},
        "near_type_2_speed_counts": dict(contact_speeds), "priority_type_counts": dict(priority_types),
        "armor_counts": dict(armor),
        "whip_raw_fields": ["power", "area", "amount", "speed", "interval", "cooldown", "duration_native"],
        "whip_raw_values_by_level": {str(level): sorted(values, key=str) for level, values in native_fields.items()},
    }


def _whip_events(run: Path):
    for row in _rows(run / "weapon-diagnostics.jsonl"):
        data = row.get("data") or {}
        if (data.get("weapon") or {}).get("type") == 3:
            yield row


def _clock_at_frames(run: Path, frames: set[int]) -> dict:
    elapsed = 0.0
    positions = {}
    for row in _rows(run / "input-replay.jsonl"):
        if row["type"] != "frame":
            continue
        physics = row["physics"]
        dt = physics["steps"] * (physics["step_delta_s"] or 0)
        if row["unity_frame"] in frames:
            positions[row["unity_frame"]] = (elapsed, elapsed + dt)
        elapsed += dt
        if len(positions) == len(frames):
            break
    return positions


def first_whip_fire(run: Path) -> dict:
    manifest = json.loads((run / "run.closed.json").read_bytes())
    fire = next(row for row in _whip_events(run) if row["type"] == "fire")
    before, after = _clock_at_frames(run, {fire["unity_frame"]})[fire["unity_frame"]]
    return {"session": manifest["session_id"], "unity_frame": fire["unity_frame"],
            "physical_before_s": before, "physical_after_s": after,
            "monotonic_since_run_start_s": (fire["monotonic_ticks"] - manifest["start_monotonic_ticks"])
            / manifest["ticks_per_second"]}


def read_run(run: Path) -> dict:
    manifest = json.loads((run / "run.closed.json").read_bytes())
    rate = manifest["ticks_per_second"]
    events = Counter()
    received = []
    for row in _rows(run / "events.jsonl"):
        events[row["type"]] += 1
        if row["type"] != "player_damage":
            continue
        data = row["data"]
        loss = max(0.0, max(data["hp_before"], 0) - max(data["hp_after"], 0))
        if loss:
            received.append({
                "frame": row["unity_frame"], "ticks": row["monotonic_ticks"],
                "enemy_id": data["source_enemy_id"], "nominal": data["amount_at_source"], "effective": loss,
                "invulnerable_before": data["invulnerable_before"],
                "invulnerable_after": data["invulnerable_after"],
                "timer_raw_before": data["invincibility_timer_before_raw"],
                "timer_raw_after": data["invincibility_timer_after_raw"],
            })
    repeats = [
        {"frames": b["frame"] - a["frame"], "monotonic_s": (b["ticks"] - a["ticks"]) / rate}
        for a, b in zip(received, received[1:])
        if a["enemy_id"] is not None and a["enemy_id"] == b["enemy_id"]
    ]
    projectile_counts = Counter()
    fire_events, first_hit = [], None
    for row in _whip_events(run):
        if row["type"] == "fire":
            fire_events.append(row)
        elif row["type"] == "emission":
            projectile_counts[row["data"]["weapon"]["level"]] += 1
        elif row["type"] == "damage" and first_hit is None:
            data = row["data"]
            first_hit = {key: data[key] for key in ("requested", "hp_before", "hp_after")}
            first_hit["effective_hp_loss"] = max(0.0, max(data["hp_before"], 0) - max(data["hp_after"], 0))
    frames = _clock_at_frames(run, {row["unity_frame"] for row in fire_events})
    same_level_intervals = [
        frames[b["unity_frame"]][0] - frames[a["unity_frame"]][0]
        for a, b in zip(fire_events, fire_events[1:])
        if a["data"]["weapon"]["level"] == b["data"]["weapon"]["level"]
        and a["unity_frame"] in frames and b["unity_frame"] in frames
    ]
    return {
        "session": manifest["session_id"], "first_fire": first_whip_fire(run),
        "first_whip_hit": first_hit, "whip_fires": len(fire_events),
        "whip_emissions_by_level": dict(projectile_counts),
        "same_level_fire_interval_physical_s": median(same_level_intervals) if same_level_intervals else None,
        "player_damage_events": events["player_damage"], "contact_aliases": events["enemy_contact_damage"],
        "hp_loss": sum(row["effective"] for row in received),
        "impacts": received, "same_enemy_consecutive": repeats,
        "frames_with_multiple_effective_impacts": sum(count > 1 for count in
                                                       Counter(row["frame"] for row in received).values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita gravações v2 e referências físicas locais")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--schemas", type=Path, help="Valida cada observação com os esquemas v1/v2 deste diretório")
    parser.add_argument("--run", type=Path, help="Partida detalhada com o manifesto run.closed.json")
    parser.add_argument("--opening-run", type=Path, action="append", default=[],
                        help="Partida adicional para comparar a fase do primeiro disparo")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.observations or args.run or args.opening_run):
        parser.error("Informe ao menos um arquivo ou uma pasta de gravação")
    if args.schemas and not args.observations:
        parser.error("--schemas exige --observations")
    report = {}
    if args.observations:
        report["observations"] = read_observations(args.observations, args.schemas)
    if args.run:
        report["run"] = read_run(args.run)
    if args.opening_run:
        report["additional_openings"] = [first_whip_fire(run) for run in args.opening_run]
    emit_report(report, args.output)


if __name__ == "__main__":
    main()
