"""Piloto retomável de complementaridade local entre cinco políticas V4."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from itertools import permutations
import os
from pathlib import Path
import sys

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np

from vs_sim.research.checkpoint import _file_digest, load_policy, read_checkpoint, runtime_versions
from vs_sim.research.contract import GEM_NEIGHBORS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.monitoring import atomic_json, writer_lock
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop

from .confirm_ppo_hybrids import paired_summary
from .diagnose_ppo import Fields
from .diagnose_ppo_behavior import set_torch_runtime
from .diagnose_ppo_late_weighting import digest_pickle
from .ppo_behavior_replay import (WINDOWS_S, ReplayState, choose_action, clone_episode, make_episode,
                                  rollout_window, state_signature)
from .ppo_confirmation_common import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, read_json
from .ppo_curriculum_bank import load_episode, open_bank
from .ppo_progressive_evaluation import episode_digest
from .ppo_update_trace import fingerprint
from .run_ppo_late_weighting import strict_thermal
from .run_ppo_progressive import HASH_SEED, require_live_csv
from .run_ppo_selective_experiment import file_hashes


HISTORY = Path("reports/ppo-policy-diagnostics")
OUT = HISTORY / "hierarchical-policy-v4"
PANEL = HISTORY / "decoding-v4-20261204-panel"
BANK = HISTORY / "authentic-curriculum-v4/bank"
RUNS = Path("runs/ppo-experiments")
CURRICULUM = RUNS / "v4-authentic-curriculum-256"
EARLY, MIDDLE, LATE = "early", "middle", "late"
CONTEXTS = ("danger", "farm", "conflict")
SPLITS = ("development", "verification")
CHECKPOINTS = {name: run / "checkpoints" / f"step-{step:08d}" for name, run, step in (
    ("origin", RUNS / "g5-obstacles-v4-7m", 15368704), ("D1-128", CURRICULUM / "D1", 15630848),
    ("D1-256", CURRICULUM / "D1", 15892992), ("C2-256", RUNS / "v4-late-experience-weighting-256/C2", 15892992),
    ("F2-41", RUNS / "v4-counterfactual-preference-41/F2", 15452672),
)}
GAP_U, GEM_U = .40, .85
EPS = 1e-8
KEYS = ("hp_lost", "hp", "death", "xp_collected", "kills", "blocked_decisions", "blocked_per_move", "return")


def situation(encoder, vector):
    groups = encoder.specification()["groups"]
    gaps = []
    for group in ("common", "priority"):
        field = Fields(groups[group], ("clearance_u",))
        rows = encoder.view(vector, group)
        gaps.extend(field.raw(rows[(rows[:, -1] > 0) & field.valid(rows)[:, 0]]).ravel())
    fields = Fields(groups["gems"], ("x", "y", "value_raw"))
    gems = encoder.view(vector, "gems")[:GEM_NEIGHBORS]
    gems = fields.raw(gems[(gems[:, -1] > 0) & fields.valid(gems).all(axis=1)])
    nearest = min((float(np.hypot(x, y)) for x, y, xp in gems if xp > 0), default=None)
    gap = float(min(gaps)) if gaps else None
    danger, farm = gap is not None and gap <= GAP_U, nearest is not None and nearest <= GEM_U
    return (("conflict" if farm else "danger") if danger else ("farm" if farm else None),
            {"clearance_u": gap, "gem_u": nearest})


def select_panel(candidates):
    """Distribuição fixa por faixa/domínio, com desempate estável e uma seed por estado."""
    slots = [(split, band, context, domain) for split in SPLITS for band, context, domain in (
        (EARLY, "danger", "nominal"), (EARLY, "danger", "nominal"),
        (EARLY, "farm", "nominal"), (EARLY, "conflict", "nominal"),
        (MIDDLE, "danger", "randomized"), (MIDDLE, "danger", "randomized"),
        (MIDDLE, "farm", "nominal"), (MIDDLE, "conflict", "nominal"),
        (LATE, "farm", "randomized"), (LATE, "farm", "randomized"),
        (LATE, "conflict", "nominal"), (LATE, "conflict", "nominal"),
    )]
    ordered = sorted(candidates, key=lambda r: sha256(f"5.1B/{r['id']}".encode()).hexdigest())
    available = [{row["seed"]: row for row in reversed(ordered)
                  if (row["band"], row["context"], row["domain"]) == (band, context, domain)
                  and (band != EARLY or (split == "verification") == (row["archive_split"] == "test"))}
                 for split, band, context, domain in slots]
    used = {}

    def assign(slot, seen):
        for seed in available[slot]:
            if seed in seen:
                continue
            seen.add(seed)
            if seed not in used or assign(used[seed], seen):
                used[seed] = slot
                return True
        return False

    if not all(assign(slot, set()) for slot in sorted(range(len(slots)), key=lambda i: len(available[i]))):
        raise ValueError(f"Cobertura arquivada insuficiente. Seeds disponíveis por vaga: {[len(x) for x in available]}")
    return [{**available[i][seed], "split": slots[i][0]} for seed, i in sorted(used.items(), key=lambda pair: pair[1])]


def freeze():
    origin = read_checkpoint(CHECKPOINTS["origin"])
    encoder = origin.encoder
    identity = {key: origin.manifest[key] for key in ("encoder", "scenario_sha256")}
    files = [PANEL / n for n in ("panel.json", "panel.npz", "results.json")]
    prior = read_json(files[2])
    historical = prior["panel_plan"]
    if (prior["status"] != "panel_ready" or not prior["complete_replay_verified"] or not prior["sources_unchanged"]
            or prior["reserved_final_seeds_used"] or any(historical[k] != v for k, v in identity.items())
            or any(_file_digest(p) != prior["artifacts"][p.name] for p in files[:2])):
        raise ValueError("Painel e replays arquivados incompatíveis")
    settings = historical["settings"]
    curriculum_plan = CURRICULUM / "plan.json"
    bank_hash = read_json(curriculum_plan)["bank"]["sha256"]
    bank, train, _ = open_bank(BANK, bank_hash)
    if bank["runtime"] != runtime_versions() or any(bank[k] != v for k, v in identity.items()):
        raise ValueError("Banco incompatível com o cenário, encoder ou ambiente")
    excluded = set(bank["excluded_seeds"]) | set(bank["suffix_holdout_seeds"]) | set(range(3001, 3011))
    candidates = []
    data = read_json(files[0])
    with np.load(files[1], allow_pickle=False) as archive:
        for index, (row, vector) in enumerate(zip(data["rows"], archive["vectors"], strict=True)):
            if row["time_s"] >= 120 or row["seed"] in excluded:
                continue
            context, features = situation(encoder, vector)
            if context:
                digest = fingerprint(vector)["sha256"]
                if digest != row["observation"]["sha256"]:
                    raise ValueError("Tensor do replay diverge do painel")
                candidates.append(dict(id=f"replay-{index:03d}", source="replay", index=index, seed=row["seed"],
                                       time_s=row["time_s"], band=EARLY, context=context, features=features,
                                       archive_split=row["split"], domain="nominal", obs_sha256=digest))
    for row in train.values():
        if row["seed"] in excluded or row["t_s"] + 10 > settings["horizon_s"]:
            continue
        vector = encoder.encode(load_episode(BANK, row).observe())
        if fingerprint(vector)["sha256"] != row["obs_sha256"]:
            raise ValueError(f"Tensor do banco divergente em {row['id']}")
        context, features = situation(encoder, vector)
        if context:
            candidates.append(dict(id=row["id"], source="bank", seed=row["seed"], time_s=row["t_s"],
                                   band=MIDDLE if row["t_s"] < 300 else LATE, context=context, features=features,
                                   domain=row["domain"], obs_sha256=row["obs_sha256"]))
    states = select_panel(candidates)
    files += [curriculum_plan, BANK / "manifest.json", *[BANK / f"{r['id']}.pkl.zlib" for r in states if r["source"] == "bank"]]
    files += sorted(Path("src/vs_sim").rglob("*.py"))
    files += [Path("scripts") / name for name in ("diagnose_ppo_hierarchy.py", "ppo_behavior_replay.py", "ppo_curriculum_bank.py")]
    for path in CHECKPOINTS.values():
        checkpoint = read_checkpoint(path)
        if any(checkpoint.manifest[k] != v for k, v in identity.items()):
            raise ValueError(f"Checkpoint incompatível em {path}")
        files.extend((path / "manifest.json", path / "model.zip"))
    return {"format_version": 1, "runtime": runtime_versions(), "policies": {k: str(v) for k, v in CHECKPOINTS.items()},
            "windows_s": list(WINDOWS_S), "settings": settings, "bank_sha256": bank_hash,
            "criteria": {"gap_u": GAP_U, "gem_u": GEM_U, "min_wins": 3},
            "states": states, "sources_sha256": file_hashes(*files)}


def restore(case, plan, encoder, config, archive, train, poll):
    settings = EpisodeSettings.from_dict(plan["settings"])
    if case["source"] == "bank":
        row = train[case["id"]]
        episode = load_episode(BANK, row)
        sim = episode.sim
        comparable = replace(episode.settings, reward=settings.reward, defense_metrics=settings.defense_metrics,
                             defense_hp_marks_s=settings.defense_hp_marks_s)
        if (comparable != settings or episode.settings.reward.hp_potential_v1_gamma != settings.reward.hp_potential_v1_gamma
                or digest_pickle((sim.rng.getstate(), sim.progression.rng.getstate())) != row["physics_and_upgrade_rng_sha256"]):
            raise ValueError("RNG ou configuração divergente no banco")
        # Os acumuladores e a física permanecem no instante arquivado. A janela subtrai o prefixo.
        episode.settings = replace(episode.settings, reward=settings.reward)
    else:
        row = archive["rows"][case["index"]]
        actions = next(t["actions"] for t in archive["trajectories"] if t["seed"] == case["seed"])
        episode = make_episode(config, settings, encoder, case["seed"])
        for action in actions[:row["decision"]]:
            poll()
            episode.step(action)
    vector = encoder.encode(episode.observe())
    if case["source"] == "replay":
        actual = state_signature(episode, None)
        expected = {**row["restoration"]["before"], "action_rng": None}
        if episode.decisions != row["decision"] or actual != expected:
            raise ValueError(f"A fita não reproduziu o estado pré-ação {case['id']}")
    if (episode.termination is not None or episode.sim.seed != case["seed"] or episode.sim.t != case["time_s"]
            or fingerprint(vector)["sha256"] != case["obs_sha256"]
            or situation(encoder, vector) != (case["context"], case["features"])):
        raise ValueError(f"Estado inicial divergente em {case['id']}")
    before = state_signature(episode, None)
    copied = clone_episode(episode)
    if state_signature(copied, None) != before:
        raise ValueError(f"Cópia física divergente em {case['id']}")
    return ReplayState(case, copied, None, before, None), vector


def window(capture, vector, policy, encoder, poll):
    actions = []

    class RecordedPolicy:
        def predict(self, obs, deterministic):
            result = policy.predict(obs, deterministic=deterministic)
            actions.append(int(result[0].item()))
            return result

    recorded = RecordedPolicy()
    first = choose_action(recorded, vector, None)
    marks = rollout_window(capture, first, recorded, encoder, poll)
    if state_signature(capture.episode, None) != capture.before:
        raise ValueError("A continuação alterou o estado compartilhado")
    for row in marks.values():
        n = row["complete_decisions"] + row["partial_action"]
        moving = sum(a != 0 for a in actions[:n])
        if n > len(actions) or row["blocked_decisions"] > moving or row["survived_to_deadline"] is None:
            raise ValueError("Janela censurada ou contagem de bloqueios incompatível")
        row.update(death=int(row["termination"] == "death"), movement_decisions=moving,
                   blocked_per_move=row["blocked_decisions"] / moving if moving else None)
    return marks


def judge(cases, rows, choice):
    by_id = {r["id"]: r for r in cases}
    defense, farm, baseline = (choice[k] for k in ("defense", "farm", "fixed"))
    final = {i: {p: marks["10"] for p, marks in policies.items()} for i, policies in rows.items()}
    danger = [r for i, r in final.items() if by_id[i]["context"] == "danger"]
    opportunity = [r for i, r in final.items() if by_id[i]["context"] == "farm"]

    def delta(rows, field, left, right):
        return sum(r[left][field] - r[right][field] for r in rows)

    def extra_deaths(rows, left, right):
        return any(r[left]["death"] > r[right]["death"] for r in rows)

    selected = [{**r, "selected": r[choice[by_id[i]["context"]]]} for i, r in final.items()]
    d_wins = sum(r[defense]["hp_lost"] < r[farm]["hp_lost"] - EPS for r in danger)
    f_wins = sum(r[farm]["xp_collected"] > r[defense]["xp_collected"] for r in opportunity)
    checks = {"defense": d_wins >= 3 and not extra_deaths(danger, defense, farm),
              "farm": f_wins >= 3 and delta(opportunity, "hp", farm, defense) >= -EPS
              and not extra_deaths(opportunity, farm, defense),
              "selector": delta(selected, "return", "selected", baseline) > EPS
              and delta(selected, "hp_lost", "selected", baseline) <= EPS
              and delta(selected, "xp_collected", "selected", baseline) >= 0
              and not extra_deaths(selected, "selected", baseline)}
    return {"passes": all(checks.values()), "checks": checks, "danger_wins": d_wins, "farm_wins": f_wins,
            "selector_return_delta": delta(selected, "return", "selected", baseline) / len(cases)}


def fit(cases, rows):
    fixed = max(CHECKPOINTS, key=lambda p: sum(r[p]["10"]["return"] for r in rows.values()))
    choices = []
    for defense, farm in permutations(CHECKPOINTS, 2):
        for conflict in (defense, farm):
            choice = dict(fixed=fixed, danger=defense, defense=defense, farm=farm, conflict=conflict)
            score = judge(cases, rows, choice)
            choices.append(((score["passes"], sum(score["checks"].values()), score["danger_wins"] + score["farm_wins"],
                             score["selector_return_delta"]), choice, score))
    _, choice, score = max(choices, key=lambda r: r[0])
    return {"rule": choice, "development": score, "development_sha256": episode_digest(rows)}


def partition_results(cases, plan, binding, *, runner=None, require_complete=False, directory=OUT):
    results = {}
    for case in cases:
        entries = {}
        for name in CHECKPOINTS:
            path = directory / f"{case['id']}--{name}.json"
            identity = {**binding, "state": case["id"], "policy": name, "obs_sha256": case["obs_sha256"]}
            if not path.is_file():
                if runner is None:
                    if require_complete:
                        raise ValueError(f"Continuação faltante em {path.name}")
                    continue
                marks, initial = runner(case, name)
                data = {"identity": identity, "initial": initial, "marks": marks}
                atomic_json(path, {**data, "sha256": episode_digest(data)})
            record = read_json(path)
            saved = record.pop("sha256")
            if (record["identity"] != identity or saved != episode_digest(record)
                    or set(record["marks"]) != set(map(str, plan["windows_s"]))):
                raise ValueError(f"Publicação incompatível em {path.name}")
            entries[name] = record
        if len({episode_digest(entry["initial"]) for entry in entries.values()}) > 1:
            raise ValueError(f"Políticas partiram de condições diferentes em {case['id']}")
        results[case["id"]] = {name: record["marks"] for name, record in entries.items()}
    return results


def contrasts(cases, rows, choice):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    by_mark = {}
    for mark in map(str, WINDOWS_S):
        pairs = []
        for case in cases:
            policies = {p: marks[mark] for p, marks in rows[case["id"]].items()}
            pairs.append({"state": case["id"], "seed": case["seed"], "context": case["context"], **policies,
                          "selector": policies[choice[case["context"]]],
                          "oracle_pair": max((policies[choice[k]] for k in ("defense", "farm")), key=lambda r: r["return"]),
                          "oracle_all": max(policies.values(), key=lambda r: r["return"])})
        comparisons = list(dict.fromkeys(
            [(name, choice["fixed"]) for name in (*CHECKPOINTS, "selector", "oracle_pair", "oracle_all")
             if name != choice["fixed"]] + [(choice["defense"], choice["farm"])]))

        def difference(row, a, b, key):
            left, right = row[a][key], row[b][key]
            return left - right if left is not None and right is not None else None

        for row in pairs:
            row["contrasts"] = {f"{a}_minus_{b}": {k: difference(row, a, b, k) for k in KEYS} for a, b in comparisons}
        panels = {}
        for label in ("all", *CONTEXTS):
            subset = [r for r in pairs if label == "all" or r["context"] == label]
            draws = rng.integers(len(subset), size=(BOOTSTRAP_DRAWS, len(subset)))
            panels[label] = {}
            for key in pairs[0]["contrasts"]:
                panels[label][key] = {k: paired_summary(np.asarray([r["contrasts"][key][k] for r in subset], dtype=float), draws)
                                      for k in KEYS}
        by_mark[mark] = {"states": pairs, "paired": panels}
    return by_mark


def drive(plan, action, thermal, directory):
    plan_hash = _file_digest(OUT / "manifest.json")
    if plan["runtime"] != runtime_versions():
        raise ValueError("Ambiente divergente do manifesto")
    for path, expected in plan["sources_sha256"].items():
        thermal.poll()
        if _file_digest(Path(path)) != expected:
            raise ValueError(f"Fonte alterada em {path}")
    selections = {split: [r for r in plan["states"] if r["split"] == split] for split in SPLITS}
    for states in selections.values():
        if (Counter(r["context"] for r in states) != dict.fromkeys(CONTEXTS, 4)
                or Counter(r["band"] for r in states) != dict.fromkeys((EARLY, MIDDLE, LATE), 4)):
            raise ValueError("Partição fora das cotas congeladas")
    if len({r["seed"] for r in plan["states"]}) != 24 or len({r["id"] for r in plan["states"]}) != 24:
        raise ValueError("O painel exige 24 seeds e estados distintos")
    runner = None
    if action != "consolidate":
        archive = read_json(PANEL / "panel.json")
        _, train, _ = open_bank(BANK, plan["bank_sha256"])
        models = {name: load_policy(path) for name, path in CHECKPOINTS.items() if action != "smoke" or name == "origin"}
        base = models["origin"]
        captures = {}

        def runner(case, name):
            thermal.poll()
            if case["id"] not in captures:
                captures.clear()
                captures[case["id"]] = restore(case, plan, base.checkpoint.encoder, base.config, archive, train, thermal.poll)
            capture, vector = captures[case["id"]]
            print(f"{case['split']} | {case['id']} | {name}", flush=True)
            return window(capture, vector, models[name].model.policy, base.checkpoint.encoder, thermal.poll), capture.before

        if action == "smoke":
            case = next(r for r in selections["development"] if r["source"] == "replay")
            marks, initial = runner(case, "origin")
            atomic_json(OUT / "smoke.json", {"plan_sha256": plan_hash, "state": case["id"], "initial": initial, "marks": marks})
            return

    directory.mkdir(exist_ok=True)
    binding = {"plan_sha256": plan_hash, "selection_sha256": None}
    development = partition_results(selections["development"], plan, binding, runner=runner,
                                    require_complete=True, directory=directory)
    frozen_path = OUT / "selection.json"
    fitted = {**fit(selections["development"], development), "plan_sha256": plan_hash}
    if not frozen_path.is_file() and action == "run":
        atomic_json(frozen_path, fitted)
    if read_json(frozen_path) != fitted:
        raise ValueError("Escolha congelada incompatível com o desenvolvimento")
    binding["selection_sha256"] = _file_digest(frozen_path)
    verification = partition_results(selections["verification"], plan, binding, runner=runner,
                                     require_complete=True, directory=directory)
    if action == "consolidate":
        choice = fitted["rule"]
        summary = {**binding, "decision": judge(selections["verification"], verification, choice), "selection": fitted,
                   "verification": contrasts(selections["verification"], verification, choice), "continuations": 120}
        atomic_json(OUT / "summary.json", summary)
        print(summary["decision"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "run", "consolidate"))
    parser.add_argument("--hwinfo-csv", type=Path, default=Path("../../..") / DEFAULT_HWINFO_CSV)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"Fixe PYTHONHASHSEED={HASH_SEED}")
    set_torch_runtime()
    OUT.mkdir(exist_ok=True)
    with ExitStack() as locks:
        roots = ({p.parent.parent.parent for p in CHECKPOINTS.values()} - {RUNS}) | {
            p.parent.parent for p in CHECKPOINTS.values()}
        for path in sorted(roots | {Path("../../../runs/rl-fresh-training"), OUT}):
            locks.enter_context(writer_lock(path))
        if args.action == "prepare":
            path = OUT / "manifest.json"
            plan = freeze()
            if path.exists() and read_json(path) != plan:
                raise ValueError("Preserve o manifesto anterior. As fontes ou a seleção mudaram")
            if not path.exists():
                atomic_json(path, plan)
            print(f"24 estados congelados em {path}", flush=True)
            return
        thermal = strict_thermal(args.hwinfo_csv)
        if args.action in ("run", "smoke"):
            require_live_csv(thermal)
        drive(read_json(OUT / "manifest.json"), args.action, thermal, OUT / "windows")


if __name__ == "__main__":
    try:
        main()
    except ThermalStop as exc:
        sys.exit(f"Proteção térmica PPO. Motivo {exc}. Confira o HWiNFO.")
    except KeyboardInterrupt:
        sys.exit("Interrompido pelo operador. As janelas publicadas foram preservadas.")
