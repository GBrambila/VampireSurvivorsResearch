"""Mede a partida humana, a física local e a informação de XP disponível na V2-G."""

import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import file_digest
import json
from math import hypot
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from .benchmark_fidelity import HumanPhysical, analyze_fidelity
from .benchmark_maneuvers import detect_maneuvers, distance, gem_projection, quantiles
from .benchmark_recording import SOURCE, read_human
from vs_sim.research.encoder import Encoder, GEOMETRY_ENCODER_VERSION
from vs_sim.research.spatial_observation import region_index
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args


OUTPUT = Path("reports/rl-human-benchmark-and-arm-e")


def write(path, result):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _value_stats(values):
    known = [value for value in values if value is not None]
    if not known:
        return None
    return {"samples": len(known), "min": min(known), "max": max(known), "sum": sum(known),
            "mean": sum(known) / len(known)}


def gem_tensor(frame, encoder):
    radii, cells, pinned = gem_projection(frame)
    px, py = frame.player
    pins = sorted(pinned, key=lambda ident: distance(frame.gems[ident], frame.player))
    gem_rows = [{"xy_u": [frame.gems[ident][0] - px, frame.gems[ident][1] - py], "value_raw": frame.gems[ident][2]}
                for ident in pins]
    count = len(frame.gems)
    eligible = sum(len(v) for k, v in cells.items() if k < 24)
    encoded = encoder.encode({"kind": "ai_observation", "schema_version": 2,
        "base": {"player": {"hp": frame.hp}, "time": {"phase_s": frame.time}},
        "perception": {"radii_u": list(radii), "camera": {"size_u": (frame.camera[2] - frame.camera[0],
                                                                  frame.camera[3] - frame.camera[1])},
            "regions": [{"index": k, "gem_count": len(v), "gem_value_raw": _value_stats([xp for _, xp in v])}
                        for k, v in cells.items()],
            "resources": {"gems": {"listed": count, "positioned": count, "complete": True, "eligible": eligible,
                                   "outside": count - eligible, "omitted": eligible - len(pins), "pins": gem_rows}}}})
    return encoded


def xp_audit(frames, maneuvers, human):
    encoder = Encoder(version=GEOMETRY_ENCODER_VERSION)
    spec = encoder.specification()
    field_map = {}
    for group, layout in spec["groups"].items():
        width = len(layout["fields"])
        field_map[group] = [{**field, "value_offset": layout["offset"] + i, "mask_offset": layout["offset"] + width + i}
                            for i, field in enumerate(layout["fields"])
                            if group == "gems" or "gem" in field["name"]]
    aggregate = defaultdict(list)
    aliases = []
    for frame in frames:
        projection = gem_projection(frame)
        if projection is None:
            continue
        radii, cells, _ = projection
        for k, r in enumerate(radii):
            aggregate[f"radius_{k}_u"].append(r)
        for key, items in cells.items():
            count, xp = len(items), sum(value or 0. for _, value in items)
            domain = "far" if key >= 24 else "inner"
            aggregate[f"{domain}_count"].append(count)
            aggregate[f"{domain}_xp"].append(xp)
            aggregate[f"{domain}_count_encoded"].append(count / (count + 16))
            aggregate[f"{domain}_xp_sum_encoded"].append(xp / (xp + 40))
            # Pares com a mesma percepção de XP por construção. Mantém nada alterado fora deste ID.
            if len(aliases) >= 3 or key < 24 or any(abs(frame.time - row["time_s"]) < 2 for row in aliases):
                continue
            target_ids = {ident for row in maneuvers if row["departure_s"] <= frame.time <= row["return_s"]
                          for ident in row["gem_ids"]}
            ident = next((i for i, _ in items if i in target_ids), None)
            if ident is None:
                continue
            gx, gy, value, attracted = frame.gems[ident]
            px, py = frame.player
            moved = (px + 1.6 * (gx - px), py + 1.6 * (gy - py), value, attracted)
            if region_index(moved[0] - px, moved[1] - py, distance(moved, frame.player), radii) != key:
                continue
            variant = replace(frame, gems={**frame.gems, ident: moved})
            baseline = gem_tensor(frame, encoder)
            compare = gem_tensor(variant, encoder)
            if not np.array_equal(baseline, compare):
                raise ValueError("O caso escolhido deveria conservar a projeção de XP")
            aliases.append({"time_s": frame.time, "gem_id": ident, "sector": key, "value": value,
                            "recorded_xy": [gx, gy], "alternate_xy": moved[:2], "radial_error_u": distance((gx, gy), moved),
                            "encoded_exactly_equal": True, "region_other_ids": [i for i, _ in items if i != ident]})
    studies = []
    for row in maneuvers:
        availability = row["availability"]
        coverage = row["coverage"]
        targets = set(row["gem_ids"])
        occlusion = {i: sum(b["time_s"] - a["time_s"] for a, b in zip(availability, availability[1:])
                           if i in a["outside_camera_ids"] and b["time_s"] - a["time_s"] <= .55) for i in targets}
        studies.append({"gem_ids": row["gem_ids"], "departure_s": row["departure_s"], "return_s": row["return_s"],
                        "coverage": coverage, "out_of_camera_s_per_id": occlusion,
                        "occupied_bins_during_retreat": sorted({k for a in availability for k in a["cells"]}),
                        "bin_mixing_max_other_xp": max((a["other_xp_in_target_cells"] for a in availability), default=None)})
    return {"encoder_version": spec["version"], "encoder_shape": spec["shape"], "groups": spec["groups"],
            "xp_fields_first_row": {k: v for k, v in field_map.items() if v},
            "neural_value_scale": "x/(abs(x)+escala)",
            "direct": "Até 24 gemas próximas no raio de detalhe, mais a elegível de maior valor se distinta. V2-G x/y relativos e valor.",
            "region": "4 anéis e 8 setores de 45°. Anel externo sem distância máxima. Contagem e valor (amostras, mínimo, máximo, soma, média).",
            "missing": "Sem centroides, distância individual ou IDs no anel externo. Coordenada mundial do jogador também não está no tensor.",
            "case_projection": "Reconstrução offline de snapshots fechados. Durante a partida não há arquivo de pacotes V2 para confirmar perdas, "
                               "omissões nem igualdade exata da ordem de seleção.",
            "aggregate": {key: quantiles(values) for key, values in aggregate.items()},
            "count_over_90pct_far": sum(x >= .90 for x in aggregate["far_count_encoded"]),
            "xp_sum_over_90pct_far": sum(x >= .90 for x in aggregate["far_xp_sum_encoded"]),
            "same_observation_witnesses": aliases, "maneuvers": studies, "native_gem_dynamics": human["xp"],
            "human_capture_cutoff_s": frames[-1].time}


def _marks(human):
    series = {row["time_s"]: row for row in human["timeline_1s"]}
    return {str(t): series[t] for t in (15, 30, 45, 60, 90, 120, 180, 240, 300, 315) if t in series}


def _hp_by_wave(human):
    end = human["end"]["time_s"]
    for idx, row in human["waves"].items():
        start = 60 * (int(idx) - 1)
        exposure = min(end - start, 60)
        row["exposure_s"] = exposure
        row["xp_per_min"] = 60 * row["xp"] / exposure
        row["hp_lost_per_min"] = 60 * row["effective_hp_loss_hooks"] / exposure
        row["xp_per_hp_lost"] = row["xp"] / row["effective_hp_loss_hooks"] if row["effective_hp_loss_hooks"] else None


def _add_event_curves(result, events):
    for row in result["maneuvers"]:
        lo, hi = row["departure_s"], row["last_take_s"]
        row["confirmed_whip_lethal_hits"] = sum(h["hp_after"] <= 0 < h["hp_before"] and lo <= h["time_s"] <= hi
                                               for h in events["enemy_hit"])
        row["frame_hp_gain_during"] = sum(max(x["hp_delta"] or 0, 0) for x in events["pickup_take"]
                                          if lo <= x["time_s"] <= hi)


def run(source, output, thermal, *, jev_root=None):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    capture = HumanPhysical()
    human, frames, inputs, events, takes, deaths, removals, first_seen = read_human(source, on_entity=capture, poll=thermal.poll)
    _hp_by_wave(human)
    human["hp_marks"] = _marks(human)
    human["end"]["xp_this_level"] = human["end"]["xp_total"] - human["end"]["xp_level_start"]
    human["end"]["xp_to_next_level"] = human["end"]["state_terminal"]["xp_next"] - human["end"]["xp_total"]
    # XP, nível e HP do fim coexistem nas fontes independentes.
    if human["end"]["xp_total"] != human["end"]["xp_events_sum"]:
        raise ValueError("XP dos eventos difere do total no jogador")
    losses = [(r["time_s"], r["hp_lost"]) for r in human["hp"]["frame_loss_events"]]
    result = detect_maneuvers(frames, takes, deaths=deaths, removals=removals, hp_losses=losses)
    _add_event_curves(result, events)
    result["common_window_opportunities"] = detect_maneuvers([f for f in frames if f.time <= 315], takes,
        deaths=deaths, removals=removals, hp_losses=losses, details=False)["unique_gem_opportunities"]
    xp = xp_audit(frames, result["maneuvers"], human)
    fidelity_start = perf_counter()
    fidelity, drawings = analyze_fidelity(capture, inputs, events, first_seen, human, poll=thermal.poll)
    fidelity["wall_seconds"] = perf_counter() - fidelity_start
    fidelity["source_sha256"] = {**{str(source / k): v["sha256"] for k, v in human["integrity"].items()},
        **{name: _digest(Path(name)) for name in ("config/forest_rl_315s.json", "config/forest_attributes_315s.json")}}
    if jev_root is not None:
        for relative in ("contracts/ai-observation-v2.md", "contracts/experimental-recording.md",
                         "src/VampireSurvivorsJev.Mod/ExperimentalCapture.cs",
                         "src/VampireSurvivorsJev.Mod/ObservationV2Probe.cs"):
            path = jev_root / relative
            if path.is_file():
                fidelity["source_sha256"][str(path)] = _digest(path)
    before = {str(source / k): v["sha256"] for k, v in human["integrity"].items()}
    if any(_digest(Path(k)) != v for k, v in before.items()):
        raise ValueError("A captura humana mudou durante o diagnóstico")
    human["wall_seconds_total"] = perf_counter() - start
    human["thermal"] = thermal.summary()
    result["method"] = {"near_u": .8, "retreat_min_u": 1.6, "away_min_s": 2, "away_max_s": 90,
                        "collection_max_s_after_return": 2, "near_density_u": 1.25, "max_gem_drift_u": .25,
                        "observation_sample_nominal_hz": 4, "scope_s": human["end"]["time_s"],
                        "native_attraction_inference": "Movimento observado >0,005 u entre amostras ou callback de início."}
    write(output / "human-summary.json", human)
    write(output / "human-maneuvers.json", result)
    write(output / "xp-observation-audit.json", xp)
    write(output / "fidelity-summary.json", fidelity)
    write(output / "horde-snapshots.json", drawings)
    print(f"{human['end']['time_s']:.3f} s de jogo, {len(result['maneuvers'])} manobras, "
          f"{len(fidelity['local_windows'])} janelas locais. Tempo {human['wall_seconds_total']:.1f} s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jev-root", type=Path, help="Checkout local do JEV para registrar hashes de proveniência")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    run(args.source, args.output, thermal_from_args(args), jev_root=args.jev_root)


if __name__ == "__main__":
    main()
