"""Consolida o diagnóstico independente por condição, onda, modo e tipo de amostra."""

from collections import Counter, defaultdict
from time import perf_counter

from .diagnose_fresh_gamma999 import DETAILED, INDEPENDENT, STEPS, _json, _write, check_sources
from .gamma_survival import BANDS, EPS, pool_movement
from .summarize_survival import _hp, _ratio, _rows, _stats
from .summarize_survival_v2 import _paired_episodes, _pairs, _tail
from vs_sim.research.defense import HP_MARKS_S


EARLY = (15, 20, 30, 45, 60, 90, 120)
OFFENSE = ("damage_dealt", "damage_dealt_per_attack", "attacks", "hits", "attacks_hitting")


def summarize_episodes(rows):
    total = lambda key: sum(r[key] for r in rows)
    waves = {}
    for wave in zip(*(r["waves"] for r in rows), strict=True):
        exposure = sum(w["exposure_s"] for w in wave)
        reached = sum(w["exposure_s"] > EPS for w in wave)
        loss = sum(w["hp_lost"] for w in wave)
        waves[str(wave[0]["wave"])] = {"reached": reached, "reached_rate": reached / len(rows), "exposure_s": exposure,
                                      "hp_lost": loss, "hp_lost_per_min": _ratio(60 * loss, exposure),
                                      "hp_entry": _hp([w["entry_hp"] for w in wave])}
    actions = {name: sum(r["actions"][name] for r in rows) for name in rows[0]["actions"]}
    defense = [r["defense"] for r in rows]
    return {"n": len(rows), **{k: _tail(r[k] for r in rows) for k in ("time_s", "xp_collected", "xp_per_minute", "level", "kills")},
            **{k: _stats(r[k] for r in rows) for k in ("hp_lost", *OFFENSE)},
            "pooled_xp_per_min": _ratio(60 * total("xp_collected"), total("time_s")),
            "pooled_xp_per_hp_lost": _ratio(total("xp_collected"), total("hp_lost")),
            "pooled_damage_per_attack": _ratio(total("damage_dealt"), total("attacks")),
            "hitting_attack_rate": _ratio(total("attacks_hitting"), total("attacks")),
            "hp": {str(t): _hp([r["hp_marks"][str(t)] for r in rows]) for t in HP_MARKS_S}, "waves": waves,
            "deaths_before": {str(t): sum(r["termination"] == "death" and r["time_s"] < t - EPS for r in rows) for t in EARLY},
            "actions": {name: count / sum(actions.values()) for name, count in actions.items()},
            "direction_run_decisions": _ratio(total("decisions"), sum(d["direction_runs"]["count"] for d in defense)),
            "direction_run_seconds": _ratio(total("time_s"), sum(r["direction_runs"]["count"] for r in rows)),
            "longest_run_seconds": _stats(r["direction_runs"]["longest_s"] for r in rows),
            "longest_run_decisions": _stats(d["direction_runs"]["max_decisions"] for d in defense),
            "distance_u": _stats(d["distance_u"] for d in defense),
            "displacement_u": _stats(d["displacement_u"] for d in defense),
            "displacement_per_distance": _stats(_ratio(d["displacement_u"], d["distance_u"]) for d in defense),
            "movement": pool_movement(rows) if "movement" in rows[0] else None}


def decompose(left, right):
    # Decomposição simétrica de D–B por faixa de folga, em HP/min.
    result = {"exposure_mix": 0., "within_band": 0.}
    for band in BANDS:
        a, b = left["bands"][band], right["bands"][band]
        if not (a["seconds"] and b["seconds"]):
            return None
        p, q = a["seconds"] / left["time_s"], b["seconds"] / right["time_s"]
        r, s = 60 * a["hp_lost"] / a["seconds"], 60 * b["hp_lost"] / b["seconds"]
        result["exposure_mix"] += (q - p) * (s + r) / 2
        result["within_band"] += (q + p) * (s - r) / 2
    result["total_delta_hp_per_min"] = sum(result.values())
    return result


def shared_states(rows):
    valid = [r for r in rows if r["valid_original_replay"]]
    mixed = [r for r in valid if r["mixed"]]
    risk = Counter()
    for row in valid:
        key = "mixed" if row["mixed"] else "all_safe" if row["safe_actions"] else "all_danger"
        risk[key] += row["population"]
    return {"sample": len(rows), "valid": len(valid), "mixed": len(mixed),
            "population_decisions": sum(r["population"] for r in rows),
            "estimated_risk_decisions": dict(risk) if len(valid) == len(rows) else None,
            "B": {k: _stats(r["policies"]["B-latest"][k] for r in mixed) for k in ("safe_mass", "safe_argmax")},
            "D": {k: _stats(r["policies"]["D-latest"][k] for r in mixed) for k in ("safe_mass", "safe_argmax")},
            "D_minus_B": {k: _pairs([(r["policies"]["B-latest"], r["policies"]["D-latest"]) for r in mixed],
                                    lambda entry: entry[k], [r["seed"] for r in mixed])
                          for k in ("safe_mass", "safe_argmax")}}


def summarize_damage(rows, exposure):
    horizons = {}
    for ticks in ("4", "24", "81"):
        tags = [r["classification_by_ticks"][ticks] for r in rows]
        valid = [(r, t) for r, t in zip(rows, tags, strict=True) if t["classification"] != "inconclusive"]
        avoidable = [(r, t) for r, t in valid if t["safe_actions"]]
        horizons[ticks] = {"valid": len(valid), "avoidable_hp": len(avoidable),
                           "classes": dict(Counter(t["classification"] for t in tags)),
                           "contact": dict(Counter(t["contact"] for _, t in valid)),
                           "preserving_offense_and_progress": sum(bool(t["safe_preserving_offense_and_progress"]) for _, t in avoidable),
                           "safe_mass_when_avoidable": _stats(t["safe_mass"] for _, t in avoidable),
                           "chosen_margin_when_avoidable": _stats(t["chosen_minus_best_safe_p"] for _, t in avoidable)}
        if ticks == "4" and len(valid) == len(rows):
            # Ponderação pelo total de decisões com dano no estrato de cada caso.
            estimated = sum(r["population"] * r["alternatives"][r["original"]]["first"]["hp_lost"] for r, _ in avoidable)
            horizons[ticks]["estimated_avoidable_decision_hp_per_min"] = _ratio(60 * estimated, exposure)
    return {"sample": len(rows), "population_damage_decisions": sum(r["population"] for r in rows), "horizons": horizons}


def _read_stage(output, name):
    directory = output / name
    info = _json(directory / "stage.json")
    return info, [(file, _rows(file)) for file in sorted(directory.glob("*.jsonl.gz"))]


def summarize(output, metadata):
    started = perf_counter()
    if (output / "summary.json").exists() or (output / "RESULTADOS.md").exists():
        raise FileExistsError("A consolidação já foi publicada")
    check_sources(metadata["source_sha256"])
    episode_stage, episode_files = _read_stage(output, "episodes")
    if sum(len(rows) for _, rows in episode_files) != episode_stage["episodes"]:
        raise ValueError("O total de episódios diverge da etapa de inferência")
    pilot, pilot_files = _read_stage(output, "pilot")
    branches, branch_files = _read_stage(output, "branches")
    panel_stage = _json(output / "panel" / "stage.json")
    branches_all = [row for _, rows in pilot_files + branch_files for row in rows]
    keys = {(r["condition"], r["mode"], r["seed"], r["i"], r["role"]) for r in branches_all}
    if len(keys) != len(branches_all) or Counter(r["role"] for r in branches_all) != branches["population"]:
        raise ValueError("Casos de ramificação ausentes ou duplicados")
    cohorts = defaultdict(list)
    for file, rows in episode_files:
        label = file.name.split(".")[0]
        for row in rows:
            if abs(row["hp_lost"] - sum(w["hp_lost"] for w in row["waves"])) > EPS:
                raise ValueError(f"A perda de HP por onda diverge do episódio: {file}")
            cohorts[label, row["mode"]].append(row)
    results, paired, behavior, general, damages = {}, {}, {}, {}, {}
    for (label, mode), rows in cohorts.items():
        rows.sort(key=lambda r: r["seed"])
        if tuple(r["seed"] for r in rows) != INDEPENDENT:
            raise ValueError(f"Seeds ausentes ou duplicadas em {label}/{mode}")
        results.setdefault(label, {})[mode] = summarize_episodes(rows)
    modes = ("deterministic", "stochastic")
    for rank in ("latest", "best"):
        comparisons = [(f"{a}-{rank}", f"{b}-{rank}") for a, b in (("B", "D"), ("A", "B"), ("A", "D"))]
        comparisons += [(f"{a}-{rank}", f"{a}-{rank}-ablated") for a in "BD"]
        for left, right in comparisons:
            comparisons_by_mode = {}
            for mode in modes:
                a, b = cohorts[left, mode], cohorts[right, mode]
                pairs = list(zip(a, b, strict=True))
                comparisons_by_mode[mode] = {**_paired_episodes(a, b, HP_MARKS_S),
                    **{k: _pairs(pairs, lambda r: r[k]) for k in ("xp_per_minute", "damage_dealt", "damage_dealt_per_attack")}}
            paired[f"{right} minus {left}"] = comparisons_by_mode
    for mode in modes:
        for wave in (1, 2):
            w = str(wave)
            subset = [r for r in branches_all if r["wave"] == wave and r["mode"] == mode]
            shared = [r for r in subset if r["role"] == "general"]
            key = f"{mode}/wave{wave}"
            general[key] = {f"{source}/{stratum}": shared_states([r for r in shared if r["condition"] == source and r["stratum"] == stratum])
                            for source in DETAILED for stratum in ("near", "other")}
            general[key]["near_pooled"] = shared_states([r for r in shared if r["stratum"] == "near"])
            left, right = (results[name][mode]["movement"].get(w) for name in DETAILED)
            behavior[key] = decompose(left, right) if left and right else None
            damages[key] = {name: summarize_damage([r for r in subset if r["condition"] == name and r["role"] == "damage"],
                            results[name][mode]["waves"][w]["exposure_s"]) for name in DETAILED}
    panel = {mark: _json(output / "panel" / f"{mark}.json") for mark in STEPS}
    check_sources(metadata["source_sha256"])
    timings = {"preparation": metadata["preflight_seconds"], "episodes": episode_stage["wall_seconds"],
               "pilot": pilot["wall_seconds"], "branches_after_pilot": branches["wall_seconds"], "panel": panel_stage["wall_seconds"]}
    result = {"seeds": INDEPENDENT, "development": "preflight.json", "episodes": results, "paired": paired,
              "damage_sample": damages, "shared_states": general, "exposure_decomposition": behavior,
              "panel": {mark: f"panel/{mark}.json" for mark in panel}, "wall_seconds": timings}
    report = _report(result, panel)
    timings["summarize"] = perf_counter() - started
    _write(output / "summary.json", result)
    with (output / "RESULTADOS.md").open("x", encoding="utf-8") as stream:
        stream.write(report)
        stream.write("\n## Tempo de parede\n\n")
        for name, seconds in timings.items():
            stream.write(f"- `{name}` em {seconds:.2f} s.\n")


def _report(result, panel):
    def fmt(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")

    lines = ["# Diagnóstico independente de A, B e D", "", "Seeds 2101–2120. Consultar [metodologia](REPORT.md) e [JSON consolidado](summary.json).",
             "", "| Condição | Modo | Média / P10 (s) | XP/min | HP aos 60 s | Dano/golpe |", "|---|---|---:|---:|---:|---:|"]
    for label, modes in result["episodes"].items():
        for mode, values in modes.items():
            lines.append(f"| {label} | {mode} | {fmt(values['time_s']['mean'])} / {fmt(values['time_s']['p10'])} | "
                         f"{fmt(values['xp_per_minute']['mean'])} | {fmt(values['hp']['60']['unconditional']['mean'])} | "
                         f"{fmt(values['pooled_damage_per_attack'])} |")
    lines += ["", "## B versus D no mesmo orçamento", "",
              "| Modo / onda | Casos mistos próximos | Massa segura B / D | Argmax seguro B / D | Tempo próximo B / D (%) |",
              "|---|---:|---:|---:|---:|"]
    for key, value in result["shared_states"].items():
        mode, wave = key.split("/wave")
        mixed = value["near_pooled"]
        movement = [result["episodes"][label][mode]["movement"].get(wave) for label in DETAILED]
        near = " / ".join(fmt(100 * row["near_time_share"]) if row else "—" for row in movement)
        mass, arg = (" / ".join(fmt(mixed[arm][k]["mean"]) for arm in "BD") for k in ("safe_mass", "safe_argmax"))
        lines.append(f"| {key} | {mixed['mixed']} | {mass} | {arg} | {near} |")
    lines += ["", "| Modo / onda | Política | Dano evitável / replays válidos em 4 / 24 / 81 ticks | HP evitável/min estimado em 4 ticks |",
              "|---|---|---|---:|"]
    for key, group in result["damage_sample"].items():
        for label, value in group.items():
            h = value["horizons"]
            proportions = " · ".join(f"{r['avoidable_hp']}/{r['valid']}" for r in h.values())
            lines.append(f"| {key} | {label} | {proportions} | {fmt(h['4'].get('estimated_avoidable_decision_hp_per_min'))} |")
    lines += ["", "## Painel arquivado", "", "| Marco | Política | RMS ator / crítico | TV média | Argmax alterado | Recuperação física |",
              "|---|---|---:|---:|---:|---:|"]
    for mark, values in panel.items():
        for label, model in values["models"].items():
            weights, effect = model["weights"], model["panels"]["states"]["all"]
            recovery = model["recovery"]["all"]["full"]
            lines.append(f"| {mark} | {label} | {fmt(weights['actor']['rms'], 5)} / {fmt(weights['critic']['rms'], 5)} | "
                         f"{fmt(effect['tv']['mean'], 5)} | {effect['argmax_changes']} | {recovery['recovered']}/{recovery['eligible']} |")
    return "\n".join(lines) + "\n"
