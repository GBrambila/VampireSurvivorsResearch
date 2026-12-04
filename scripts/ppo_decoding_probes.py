"""Compara leituras de estados comuns sem treinar as políticas que as produziram."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vs_sim.research.obstacle_observation import OBSTACLE_DIRECTIONS
from vs_sim.research.policy_panel import policy_outputs

from .diagnose_survival import EPS
from .ppo_observation_panel import REFERENCE, REGRESSION
from .ppo_probe_panel import GeometryView
from .representation_probes import (
    BATCH, HP_SCALE, FrozenProbe, _expected_hp, _loss, classification, fit, predict, ranks, validation_threshold,
)


DAMAGE, CONTACT, HP, WALL, GAP, HIT, XP = range(7)
BINARY = {"damage": DAMAGE, "contact": CONTACT, "block": WALL, "hit": HIT, "xp": XP}
MOTION = np.asarray(OBSTACLE_DIRECTIONS, dtype=int)
GAP_CAP_U = 0.5
EPOCHS = 48
HIDDEN = 32
INIT = 9181
WEIGHT_DECAY = 0.001
BOOTSTRAP = 1000
BOOTSTRAP_SEED = 161891


def physical_targets(rows):
    """Rótulos posteriores à decisão, independentes das entradas e da ação de origem."""
    def action(result):
        return (result["hp_lost"] > EPS, result["contacts"] > 0, result["hp_lost"],
                result["partial_wall_ticks"] + result["full_wall_ticks"] > 0,
                result["min_gap_u"] if result["min_gap_u"] is not None else np.nan,
                result["hits"] > 0, result["xp_collected"] > 0)

    return np.array([[action(result) for result in row["outcomes"]] for row in rows], dtype=np.float32)


def probe_loss(logits, truth):
    wall = F.binary_cross_entropy_with_logits(logits[:, MOTION, WALL], truth[:, MOTION, WALL])
    hit = F.binary_cross_entropy_with_logits(logits[..., HIT], truth[..., HIT])
    xp = F.binary_cross_entropy_with_logits(logits[..., XP], truth[..., XP])
    known = truth[..., GAP].isfinite()
    target = torch.where(known, truth[..., GAP], 0.0).clamp(-GAP_CAP_U, GAP_CAP_U) / GAP_CAP_U
    gap_error = F.smooth_l1_loss(logits[..., GAP], target, reduction="none")
    gap = torch.where(known, gap_error, 0.0).sum() / known.sum().clamp_min(1)
    return _loss(logits[..., :3], truth[..., :3]) + 0.5 * wall + 0.25 * (hit + xp + gap)


def decode(logits):
    result = logits.sigmoid()
    result[..., HP] = _expected_hp(logits) * HP_SCALE
    result[..., GAP] = logits[..., GAP].clamp(-1.0, 1.0) * GAP_CAP_U
    return result


def standardize(features, train):
    """Ajusta centro e escala apenas no conjunto de ajuste, removendo canais constantes."""
    selected = features[train].astype(np.float64)
    mean, std = selected.mean(axis=0), selected.std(axis=0)
    values = (features - mean) / np.maximum(0.05, std)
    values[:, std < 1e-10] = 0.0
    return np.clip(values, -8, 8).astype(np.float32)


def measure_tanh(before, after, present, groups):
    if not np.allclose(np.tanh(before), after, atol=1e-7, rtol=2e-7):
        raise ValueError("As capturas não correspondem à mesma transformação Tanh")
    return {
        group: {"states": len(indices), "units": int(values.size),
                "abs_ge_0_99": float(np.mean(np.abs(values) >= 0.99)) if values.size else None,
                "abs_equal_1": float(np.mean(np.abs(values) == 1)) if values.size else None}
        for group, indices in groups.items() if len(indices)
        for values in [after[indices][present[indices]]]
    }


def capture_features(policy, encoder, vectors, groups, poll):
    actor, critic = policy.pi_features_extractor, policy.vf_features_extractor
    head = policy.mlp_extractor.policy_net
    if len(head) != 4 or not all(isinstance(head[i], nn.Tanh) for i in (1, 3)):
        raise ValueError("Esperava-se a cabeça V4 com dois pares Linear e Tanh")
    modules = {
        "actor_features": actor, "critic_features": critic, "enemy_tokens": actor.contextual_encoder,
        "enemy_first_pre_tanh": actor.enemy_encoder[0], "enemy_first_tanh": actor.enemy_encoder[1],
        "decision_1_pre_tanh": head[0], "decision_1": head[1],
        "decision_2_pre_tanh": head[2], "decision_2": head[3],
    }
    capture = defaultdict(list)

    def register(name, layer):
        return layer.register_forward_hook(lambda _module, _args, out: capture[name].append(out.detach().cpu().numpy()))

    with ExitStack() as stack:
        for name, layer in modules.items():
            stack.callback(register(name, layer).remove)
        outputs = policy_outputs(policy, vectors, poll)
    features = {key: np.concatenate(capture[key]) for key in modules}
    if any(len(values) != len(vectors) or not np.isfinite(values).all() for values in features.values()):
        raise ValueError("Fila de ativações desalinhada ou não finita")

    enemy_mask = np.concatenate([encoder.view(vectors, key)[..., -1] > 0 for key in ("common", "priority")], axis=1)
    state_mask = np.ones(len(vectors), dtype=bool)
    saturation = {after: measure_tanh(features[before], features[after], mask, groups) for before, after, mask in (
        ("enemy_first_pre_tanh", "enemy_first_tanh", enemy_mask), ("decision_1_pre_tanh", "decision_1", state_mask),
        ("decision_2_pre_tanh", "decision_2", state_mask),
    )}

    # Mesmos canais extra-inimigos e estatísticas explícitas do extrator final.
    # A diferença no par pré/pós-pooling reside no uso dos tokens ou da média/máximo.
    width = features["enemy_tokens"].shape[-1]
    block = 2 * width + 2
    extracted = features["actor_features"]
    shared = np.concatenate((extracted[:, block - 2:block], extracted[:, 2 * block - 2:2 * block],
                             extracted[:, 2 * block:]), axis=1)
    for name in ("enemy_tokens", "enemy_first_pre_tanh", "enemy_first_tanh"):
        masked = np.where(enemy_mask[..., None], features[name], 0.0).reshape(len(vectors), -1)
        features[name] = np.concatenate((masked, enemy_mask, shared), axis=1)
    return features, outputs, saturation


def cohorts(rows, splits, truth):
    mixed = mixed_rows(truth[..., DAMAGE] > 0)
    test = splits["test"]
    groups = {"validation": splits["validation"], "test": test, "test/mixed": test[mixed[test]]}
    conditions = {
        "representative": lambda row: row["sample"] == "representative",
        "risk": lambda row: row["sample"] == "risk",
        "waves_1_2": lambda row: row["wave"] <= 2,
        "waves_3_plus": lambda row: row["wave"] >= 3,
        "wall_near": lambda row: min(row["min_free_u"].values()) <= 0.10,
        "crowded": lambda row: row["occupied_inner_sectors"] >= 4,
    }
    for name, condition in conditions.items():
        groups[f"test/{name}"] = np.array([i for i in test if condition(rows[i])], dtype=int)
    return groups


def mixed_rows(danger):
    return danger.any(axis=1) & (~danger).any(axis=1)


def choices(risk):
    """Resolve empates pela probabilidade uniforme entre minimizadores."""
    best = risk == risk.min(axis=1, keepdims=True)
    return best / best.sum(axis=1, keepdims=True)


def _average(values):
    return float(values.mean()) if values.size else None


def metric_groups(scores, truth, groups, *, calibrated, native=None, geometry_gap=None):
    validation = groups["validation"]
    thresholds = {}
    for name, column in BINARY.items():
        if calibrated:
            available = MOTION if column == WALL else slice(None)
            thresholds[name] = validation_threshold(truth[validation, :, column][:, available] > 0,
                                                    scores[validation, :, column][:, available])
        else:
            thresholds[name] = None

    result = {}
    for group, indices in groups.items():
        if not len(indices):
            result[group] = {"states": 0}
            continue
        labels, predictions = truth[indices], scores[indices]
        metrics = {"states": len(indices)}
        for name, column in BINARY.items():
            selected = MOTION if column == WALL else slice(None)
            target, prediction = labels[:, selected, column] > 0, predictions[:, selected, column]
            if np.isfinite(prediction).all():
                metrics[name] = classification(target, prediction, thresholds[name], calibrated=calibrated)

        danger = labels[..., DAMAGE] > 0
        possible, mixed = (~danger).any(axis=1), mixed_rows(danger)
        decision = (np.eye(scores.shape[1])[native[indices].argmax(axis=1)] if native is not None
                    else choices(predictions[..., DAMAGE]))
        safe = (decision * ~danger).sum(axis=1)
        loss = labels[..., HP]
        success = {"possible_states": int(possible.sum()), "mixed_states": int(mixed.sum()),
                   "safe_when_possible": _average(safe[possible]), "safe_mixed": _average(safe[mixed]),
                   "selected_hp_lost": _average((decision * loss).sum(axis=1)),
                   "selected_hit_rate": _average((decision * labels[..., HIT]).sum(axis=1)),
                   "selected_xp_rate": _average((decision * labels[..., XP]).sum(axis=1)),
                   "uniform_safe_mixed": _average((~danger[mixed]).mean(axis=1))}
        if native is not None:
            success["native_safe_mass_mixed"] = _average((native[indices] * ~danger).sum(axis=1)[mixed])
        if np.isfinite(predictions[..., HP]).all():
            err = np.abs(predictions[..., HP] - loss)
            success.update(hp_mae=_average(err), hp_mae_given_damage=_average(err[danger]))
        walls = labels[:, MOTION, WALL] > 0
        movement = decision[:, MOTION].sum()
        success.update(block_mass_given_movement=(float((decision[:, MOTION] * walls).sum() / movement) if movement else None),
                       movement_mass=_average(decision[:, MOTION].sum(axis=1)))
        wall_prediction = predictions[:, MOTION, WALL]
        if np.isfinite(wall_prediction).all():
            wall_mixed = mixed_rows(walls)
            moving = (choices(wall_prediction) * ~walls).sum(axis=1)
            success.update(mixed_wall_states=int(wall_mixed.sum()), unblocked_move_mixed=_average(moving[wall_mixed]))
        predicted_gap = predictions[..., GAP] if geometry_gap is None else geometry_gap[indices]
        measured_gap = labels[..., GAP]
        comparable = np.isfinite(predicted_gap) & np.isfinite(measured_gap)
        if comparable.any():
            gap_error = np.abs(np.clip(predicted_gap[comparable], -GAP_CAP_U, GAP_CAP_U)
                               - np.clip(measured_gap[comparable], -GAP_CAP_U, GAP_CAP_U))
            success.update(gap_mae_u=_average(gap_error), measured_gaps=int(comparable.sum()))
        metrics["choice"] = success
        result[group] = metrics
    return result


def reference_outputs(geometry, vectors, truth, train):
    train_truth = truth[train]
    base = np.zeros_like(truth)
    for column in (DAMAGE, CONTACT, HP, HIT, XP):
        base[..., column] = train_truth[..., column].mean()
    base[..., WALL] = train_truth[:, MOTION, WALL].mean()
    base[:, 0, WALL] = 0
    base[..., GAP] = np.nan
    score, gap, wall = geometry.references(vectors)
    analytic = np.full_like(truth, np.nan)
    analytic[..., DAMAGE] = analytic[..., CONTACT] = score
    analytic[..., WALL] = wall
    return base, analytic, gap


def fit_probe(features, labels, splits, nonlinear, poll):
    x = torch.from_numpy(standardize(features, splits["train"]))
    positions = {key: torch.from_numpy(value) for key, value in splits.items()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(INIT)
        model = FrozenProbe(x.shape[1], nonlinear, outputs=labels.shape[-1], hidden=HIDDEN)
    fit_result = fit(model, (x,), labels, positions["train"], positions["validation"], INIT, EPOCHS, poll,
                     loss_fn=probe_loss, weight_decay=WEIGHT_DECAY)
    return fit_result, predict(model, (x,), torch.arange(len(x)), poll, decode=decode)


def dataset_summary(rows, truth, splits, encoder, vectors):
    damage, contact = truth[..., DAMAGE] > 0, truth[..., CONTACT] > 0
    blocks = truth[:, MOTION, WALL] > 0
    mixed = mixed_rows(damage)
    covered = (("all", np.arange(len(rows))), *splits.items())
    result = {}
    for split, idx in covered:
        for part in ("all", "representative", "risk"):
            subset = np.array([i for i in idx if part == "all" or rows[i]["sample"] == part], dtype=int)
            selection = [rows[i] for i in subset]
            sizes = Counter(row["wave"] for row in selection)
            result[f"{split}/{part}"] = {"states": len(selection), "waves": dict(sorted(sizes.items())),
                                       "seeds": len({row["seed"] for row in selection}), "mixed_damage": int(mixed[subset].sum()),
                                       "mixed_blocks_moving": int(mixed_rows(blocks[subset]).sum()),
                                       "damage": int(damage[subset].sum()), "contacts": int(contact[subset].sum()),
                                       "contact_without_damage": int((contact[subset] & ~damage[subset]).sum()),
                                       "block_moves": int(blocks[subset].sum()), "hits": int(truth[subset, :, HIT].sum()),
                                       "xp": int(truth[subset, :, XP].sum()),
                                       "occupied_inner_sectors": dict(sorted(Counter(
                                           row["occupied_inner_sectors"] for row in selection).items())),
                                       "hp_fraction_le_0_3": sum(row["hp_fraction"] <= 0.3 for row in selection),
                                       "hp_fraction_ge_0_7": sum(row["hp_fraction"] >= 0.7 for row in selection),
                                       "wall_within_0_10_u": sum(min(row["min_free_u"].values()) <= 0.10 for row in selection),
                                       "whip_active": sum(row["whip_active"] for row in selection),
                                       "xp_within_0_85_u": sum(row["nearest_xp_u"] is not None
                                                               and row["nearest_xp_u"] <= 0.85 for row in selection)}
    geometry = GeometryView(encoder)
    state = encoder.view(vectors, "global")[:, 0]
    shields = geometry.shield.valid(state)[:, 0]
    active = shields & (state[:, geometry.shield.columns[0]] > 0)
    pinned = np.concatenate([encoder.view(vectors, name) for name in ("common", "priority")], axis=1)
    presence = pinned[..., -1] > 0
    result["availability"] = {"pin_slots_present": int(presence.sum()),
                              "present_with_current_clearance": int((presence & geometry.gap.valid(pinned)[..., 0]).sum()),
                              "valid_invulnerability_flag": int(shields.sum()), "active_invulnerability_flag": int(active.sum()),
                              "contact_and_no_damage_with_active_flag": int((contact[active] & ~damage[active]).sum()),
                              "contact_and_no_damage_without_active_flag": int((contact[~active] & ~damage[~active]).sum()),
                              "valid_wall_directions": int(geometry.walls.valid(state).sum()),
                              "min_gap_missing": int((~np.isfinite(truth[..., GAP])).sum())}
    return result


def paired_metrics(score, truth, draws, poll):
    danger = truth[..., DAMAGE] > 0
    mixed = mixed_rows(danger)
    safety = (choices(score[..., DAMAGE]) * ~danger).sum(axis=1)
    values = []
    for i, idx in enumerate(draws):
        if i % 32 == 0:
            poll()
        ranking = ranks(danger[idx], score[idx, :, DAMAGE])
        values.append((ranking["auroc"], ranking["auprc"], _average(safety[idx][mixed[idx]])))
    return np.array(values, dtype=np.float64)


def paired_contrasts(rows, test, truth, scores, steps, poll):
    # Reamostra seeds inteiras dentro do teste. As mesmas réplicas servem aos dois lados.
    clusters = [test[[rows[i]["seed"] == seed for i in test]] for seed in sorted({rows[i]["seed"] for i in test})]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [test] + [np.concatenate([clusters[i] for i in sample])
                      for sample in rng.integers(0, len(clusters), size=(BOOTSTRAP, len(clusters)))]
    links = {}
    for method in ("linear", "nonlinear"):
        for step in steps:
            for before, after in (("enemy_tokens", "actor_features"), ("actor_features", "decision_2"),
                                  ("enemy_first_pre_tanh", "enemy_first_tanh"), ("decision_1_pre_tanh", "decision_1"),
                                  ("decision_2_pre_tanh", "decision_2")):
                links[f"{step}/{method}/{before}_to_{after}"] = (f"{step}/{before}/{method}", f"{step}/{after}/{method}")
        for stage in ("enemy_tokens", "actor_features", "decision_1", "decision_2", "critic_features"):
            links[f"regression/{stage}/{method}"] = (f"{REFERENCE}/{stage}/{method}", f"{REGRESSION}/{stage}/{method}")
    for step in steps:
        links[f"{step}/native_to_linear_actor"] = (f"{step}/native", f"{step}/actor_features/linear")
        links[f"{step}/geometry_to_linear_actor"] = ("kinematic", f"{step}/actor_features/linear")
        links[f"{step}/nonlinear_vs_linear_actor"] = (f"{step}/actor_features/linear", f"{step}/actor_features/nonlinear")
    bootstrap = {name: paired_metrics(scores[name], truth, draws, poll) for name in sorted({name for pair in links.values() for name in pair})}
    result = {}
    for name, (before, after) in links.items():
        difference = bootstrap[after] - bootstrap[before]
        comparisons = {}
        for key, (point, *simulations) in zip(("auroc", "auprc", "safe_mixed"), difference.T, strict=True):
            finite = np.asarray(simulations)
            finite = finite[np.isfinite(finite)]
            comparisons[key] = {"delta": float(point) if np.isfinite(point) else None, "bootstrap_n": len(finite),
                                "ci95_percentile": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None}
        result[name] = {"before": before, "after": after, "delta_after_minus_before": comparisons}
    return result


def analyze(models, panel, vectors, splits, poll):
    rows = panel["rows"]
    encoder = next(iter(models.values())).checkpoint.encoder
    truth = physical_targets(rows)
    groups = cohorts(rows, splits, truth)
    geometry = GeometryView(encoder)
    labels = torch.from_numpy(truth.copy())
    labels[..., HP] /= HP_SCALE
    metrics, scores, saturation = {}, {}, {}
    base, kinematic, approximate_gap = reference_outputs(geometry, vectors, truth, splits["train"])
    predictions = {"labels": truth, "kinematic/gap_u": approximate_gap}

    def score(name, values, calibrated=True, native=None, gap=None, fit_info=None):
        scores[name] = values
        metrics[name] = {"fit": fit_info, "calibrated_scores": calibrated,
                         "by_cohort": metric_groups(values, truth, groups, calibrated=calibrated, native=native, geometry_gap=gap)}

    def probe_set(prefix, features):
        for stage, data in features.items():
            for approach in ("linear", "nonlinear"):
                name = f"{prefix}{stage}/{approach}"
                fitted, forecasts = fit_probe(data, labels, splits, approach == "nonlinear", poll)
                score(name, forecasts, fit_info={**fitted, "input_width": data.shape[1]})

    started = perf_counter()
    score("frequency", base)
    score("kinematic", kinematic, calibrated=False, gap=approximate_gap)
    probe_set("", {"raw_geometry": geometry.inputs(vectors)})
    for step, loaded in models.items():
        features, output, saturation[str(step)] = capture_features(loaded.model.policy, encoder, vectors, groups, poll)
        predictions.update({f"{step}/native/{key}": values for key, values in output.items()})
        native_scores = np.full_like(truth, np.nan)
        native_scores[..., DAMAGE] = 1.0 - output["probs"]
        score(f"{step}/native", native_scores, calibrated=False, native=output["probs"])
        probe_set(f"{step}/", features)
        print(f"Sondas V4 | checkpoint {step} | {len(features)} estágios de leitura", flush=True)
    fitted_s = perf_counter() - started
    started = perf_counter()
    comparisons = paired_contrasts(rows, splits["test"], truth, scores, tuple(models), poll)
    predictions.update({f"{name}/scores": value for name, value in scores.items()})
    return {
        "probe_protocol": {"epochs": EPOCHS, "batch": BATCH, "hidden_tanh": HIDDEN, "initialization": INIT,
                           "weight_decay": WEIGHT_DECAY, "adam_lr": 0.001, "bootstrap_replicates": BOOTSTRAP,
                           "bootstrap_seed": BOOTSTRAP_SEED, "gap_cap_u": GAP_CAP_U, "channels": BINARY | {"hp": HP, "gap": GAP}},
        "dataset": dataset_summary(rows, truth, splits, encoder, vectors), "metrics": metrics, "saturation": saturation,
        "paired_test_contrasts": comparisons,
        "seconds_probes_and_outputs": fitted_s, "seconds_bootstrap_and_summary": perf_counter() - started,
    }, predictions
