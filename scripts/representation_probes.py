"""Cabeças de risco supervisionadas com entradas e simuladores de produção intactos."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from math import ceil, sqrt
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads, peak_rss_bytes

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import diagnose_survival as survival
from . import diagnose_survival_v2 as history
from . import representation_dataset as dataset
from . import representation_geometry as geom
from .diagnose_ppo import outputs, stats
from vs_sim.research.deep_sets import ContextualDeepSetsExtractor, _pool
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args
from vs_sim.rl import Action


ACTIONS = len(Action)
BATCH = 128
HP_SCALE = 10.0
INIT_SEEDS = (9181, 9182, 9183)
ARCHITECTURES = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


class ActionAttention(nn.Module):
    def __init__(self, width, context_width):
        super().__init__()
        self.width = width
        self.keys = nn.Linear(width, width)
        self.queries = nn.Parameter(torch.empty(ACTIONS, 2, width))
        nn.init.normal_(self.queries, std=0.2)
        self.context = nn.Linear(context_width, 2 * width, bias=False)

    def forward(self, tokens, present, context):
        queries = self.queries + self.context(context).reshape(-1, 1, 2, self.width)
        scores = torch.einsum("bahd,bed->bahe", queries, self.keys(tokens)) / sqrt(self.width)
        eligible = present.transpose(1, 2).unsqueeze(1)
        weights = scores.masked_fill(~eligible, -1e4).softmax(-1) * eligible
        values = torch.where(present, tokens, 0)
        return torch.einsum("bahe,bed->bahd", weights, values).flatten(2)


class GeometryRisk(nn.Module):
    """Dois conjuntos de inimigos, contexto idêntico em A/B/C/D e três alvos por ação."""

    def __init__(self, space, spec, expanded, attention):
        super().__init__()
        self.base = ContextualDeepSetsExtractor(space, spec)
        enemy = self.base.enemy_encoder[0]
        width = self.base.enemy_encoder[2].out_features
        if expanded:
            self.base.enemy_encoder[0] = nn.Linear(enemy.in_features + 2 * len(geom.GEOMETRY_FIELDS),
                                                   enemy.out_features)
        self.expanded = expanded
        ctx_width = self.base.global_encoder[2].out_features + self.base.weapon_encoder[2].out_features
        self.attention = ActionAttention(width, ctx_width) if attention else None
        self.context = nn.Sequential(nn.Linear(self.base.features_dim - 4 * width, 48), nn.Tanh())
        self.action_ids = nn.Parameter(torch.empty(ACTIONS, 8))
        nn.init.normal_(self.action_ids, std=0.2)
        self.head = nn.Sequential(nn.Linear(48 + 4 * width + 8, 64), nn.Tanh(),
                                  nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 3))

    def forward(self, observations, geometry):
        base = self.base
        groups = base._groups
        state = base.global_encoder(observations[:, groups["global"].span])
        weapon = base.weapon_encoder(observations[:, base._weapon_span])
        enemies = observations[:, base._enemy_span].reshape(observations.shape[0], *base._enemy_shape)
        present = enemies[..., -1:] > 0
        inputs = torch.cat((enemies, geometry), dim=-1) if self.expanded else enemies
        tokens = base._encode_enemies(inputs, present, state, weapon)
        pooled = base._enemy_features(enemies, present, tokens)
        if self.attention is None:
            entities = torch.cat((pooled[0], pooled[1], pooled[4], pooled[5]), dim=1).unsqueeze(1)
            entities = entities.expand(-1, ACTIONS, -1)
        else:
            context = torch.cat((state, weapon), dim=1)
            entities = torch.cat([self.attention(encoded, mask, context)
                                  for encoded, mask in zip(tokens.split(base._enemy_counts, dim=1),
                                                           present.split(base._enemy_counts, dim=1), strict=True)], dim=-1)
        gems = groups["gems"].view(observations)
        available = gems[..., -1:] > 0
        gems = _pool(base.gem_encoder(torch.where(available, gems, 0.0)), available)
        regions = base.region_encoder(groups["regions"].view(observations)).flatten(1)
        passives = base.passive_encoder(observations[:, groups["passives"].span])
        context = self.context(torch.cat((pooled[2], pooled[3], pooled[6], pooled[7], *gems, regions,
                                          state, weapon, passives), dim=1))
        return self.head(torch.cat((entities, context[:, None, :].expand(-1, ACTIONS, -1),
                                    self.action_ids.expand(len(observations), -1, -1)), dim=-1))


class FrozenProbe(nn.Module):
    def __init__(self, width, nonlinear, *, outputs=3, hidden=64):
        super().__init__()
        self.outputs = outputs
        self.head = (nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, ACTIONS * outputs))
                     if nonlinear else nn.Linear(width, ACTIONS * outputs))

    def forward(self, features):
        return self.head(features).reshape(-1, ACTIONS, self.outputs)


def _expected_hp(logits):
    return logits[..., 0].sigmoid() * F.softplus(logits[..., 2])


def _loss(logits, values):
    return (F.binary_cross_entropy_with_logits(logits[..., 0], values[..., 0])
            + 0.5 * F.binary_cross_entropy_with_logits(logits[..., 1], values[..., 1])
            + 0.5 * F.smooth_l1_loss(_expected_hp(logits), values[..., 2]))


def _decode(logits):
    return torch.cat((logits[..., :2].sigmoid(), _expected_hp(logits).unsqueeze(-1) * HP_SCALE), dim=-1)


@torch.inference_mode()
def predict(model, inputs, positions, poll, *, decode=_decode):
    model.eval()
    rows = []
    for indices in positions.split(BATCH):
        poll()
        logits = model(*(x[indices] for x in inputs))
        rows.append(decode(logits))
    result = torch.cat(rows).numpy()
    if not np.isfinite(result).all():
        raise ValueError("A rede diagnóstica gerou previsões não finitas")
    return result


def fit(model, inputs, values, train, validation, seed, epochs, poll, *, loss_fn=_loss, weight_decay=0.0):
    """Somente o módulo diagnóstico é enviado ao otimizador."""
    began = perf_counter()
    rng = torch.Generator().manual_seed(seed + 503)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    best, best_state, learning = None, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for indices in train[torch.randperm(len(train), generator=rng)].split(BATCH):
            poll()
            loss = loss_fn(model(*(x[indices] for x in inputs)), values[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(indices)
        model.eval()
        with torch.inference_mode():
            val_loss = sum(len(indices) * loss_fn(model(*(x[indices] for x in inputs)), values[indices]).item()
                           for indices in validation.split(BATCH)) / len(validation)
        if not np.isfinite(val_loss):
            raise ValueError("Perda de validação não finita")
        if best is None or val_loss < best[0]:
            best = val_loss, epoch
            best_state = deepcopy(model.state_dict())
        learning.append([train_loss / len(train), val_loss])
    model.load_state_dict(best_state)
    return {"epochs": epochs, "best_epoch": best[1], "validation_loss": best[0], "learning_curves": learning,
            "wall_seconds": perf_counter() - began, "new_parameters": sum(p.numel() for p in model.parameters()),
            "optimizer_steps": ceil(len(train) / BATCH) * epochs}


def ranks(y, p):
    truth, scores = y.ravel(), p.ravel()
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if not positives or not negatives:
        return {"auroc": None, "auprc": None}
    order = np.argsort(-scores, kind="stable")
    y_ordered, p_ordered = truth[order], scores[order]
    end = np.r_[np.flatnonzero(p_ordered[1:] != p_ordered[:-1]), len(order) - 1]
    tp = np.cumsum(y_ordered)[end]
    fp = end + 1 - tp
    recall = np.r_[0, tp / positives]
    fpr = np.r_[0, fp / negatives]
    return {"auroc": float(np.trapezoid(recall, fpr)),
            "auprc": float(np.sum(np.diff(recall) * tp / (tp + fp)))}


def validation_threshold(truth, prediction):
    positives = np.sort(prediction[truth])
    return float(positives[len(positives) - ceil(0.90 * len(positives))]) if len(positives) else None


def _ratio(n, d):
    return float(n / d) if d else None


def classification(truth, probability, threshold, *, calibrated=True):
    truth, probability = truth.ravel(), probability.ravel()
    if not len(truth):
        return {"actions": 0}
    positives = int(truth.sum())
    result = {"actions": len(truth), "dangerous_actions": positives,
              "prevalence": positives / len(truth), **ranks(truth, probability)}
    if calibrated:
        bin_id = np.minimum(9, np.floor(probability * 10).astype(int))
        bins, total = [], 0.0
        for i in range(10):
            mask = bin_id == i
            if mask.any():
                predicted, observed = probability[mask].mean(), truth[mask].mean()
                bins.append([i, int(mask.sum()), float(predicted), float(observed)])
                total += mask.sum() * abs(predicted - observed)
        result.update(brier=float(np.mean((probability - truth) ** 2)), ece_10=float(total / len(truth)),
                      bins=bins)
    if threshold is not None:
        alarm = probability >= threshold
        tp, fn = int((truth & alarm).sum()), int((truth & ~alarm).sum())
        result.update(threshold=threshold, precision=_ratio(tp, alarm.sum()), recall=_ratio(tp, positives),
                      false_negative_rate=_ratio(fn, positives), false_omission_rate=_ratio(fn, (~alarm).sum()),
                      specificity=_ratio((~truth & ~alarm).sum(), (~truth).sum()), false_negatives=fn)
    return result


def _picked(prediction, truth):
    actions = prediction.argmin(axis=1)
    return actions, ~truth[np.arange(len(actions)), actions]


def evaluate(score, hp, labels, indices, thresholds, *, action_probs=None, calibrated=True, tie_choice=None):
    indices = np.asarray(indices, dtype=int)
    if not len(indices):
        return {"states": 0}
    loss = labels["loss"][indices]
    damage = loss > survival.EPS
    contact = labels["contact"][indices]
    risk_scores = score[indices]
    result = {"states": len(indices)}
    for column, (name, truth) in enumerate((("damage", damage), ("contact", contact))):
        predictions = risk_scores[..., column]
        values = classification(truth, predictions, thresholds[column], calibrated=calibrated)
        actions, selected_safe = _picked(predictions, truth)
        if tie_choice is not None:
            actions = tie_choice[indices]
            selected_safe = ~truth[np.arange(len(actions)), actions]
        possible = (~truth).any(axis=1)
        mixed = possible & truth.any(axis=1)
        values.update(possible_states=int(possible.sum()), mixed_states=int(mixed.sum()),
                      safe_when_possible=_ratio(selected_safe[possible].sum(), possible.sum()),
                      safe_when_mixed=_ratio(selected_safe[mixed].sum(), mixed.sum()),
                      selected_dangerous=float((~selected_safe).mean()),
                      uniform_safe_when_mixed=float((~truth[mixed]).mean()) if mixed.any() else None)
        if action_probs is not None:
            mass = np.sum(action_probs[indices] * ~truth, axis=1)
            values["ppo_safe_mass"] = float(mass[mixed].mean()) if mixed.any() else None
        result[name] = values
    result["damage"]["selected_loss_hp"] = float(loss[np.arange(len(actions)), risk_scores[..., 0].argmin(axis=1)].mean()) if (
        tie_choice is None) else float(loss[np.arange(len(actions)), tie_choice[indices]].mean())
    if hp is not None:
        error = np.abs(hp[indices] - loss)
        result["damage"].update(hp_mae=float(error.mean()), hp_mae_positive=float(error[damage].mean()) if damage.any() else None)
    return result


def _groups(rows, base_count):
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        prefix = row["split"]
        if i >= base_count:
            strata["transfer"].append(i)
            strata[f"transfer/{row['factor']}"].append(i)
            strata[f"transfer/{row['split']}"].append(i)
            continue
        if prefix == "train":
            continue
        strata[prefix].append(i)
        if prefix == "validation":
            continue
        if row["uniform"]:
            strata[f"{prefix}/uniform"].append(i)
        strata[f"{prefix}/wave{row['wave']}"].append(i)
        density = "0-1" if row["density_1u"] <= 1 else "2-3" if row["density_1u"] <= 3 else "4+"
        strata[f"{prefix}/density-{density}"].append(i)
        if row["risk"] == "mixed":
            strata[f"{prefix}/mixed"].append(i)
    return dict(strata)


def fitted_metrics(score, arrays, strata):
    validation = strata["validation"]
    truth = arrays["loss"] > survival.EPS, arrays["contact"]
    thresholds = [validation_threshold(values[validation], score[validation, :, i]) for i, values in enumerate(truth)]
    return {name: evaluate(score[..., :2], score[..., 2], arrays, indices, thresholds)
            for name, indices in strata.items()}


@torch.inference_mode()
def _features(extractor, observations, poll):
    blocks = []
    for batch in observations.split(BATCH):
        poll()
        blocks.append(extractor(batch))
    # A cabeça precisa de um Tensor normal para salvar a entrada no backward.
    return torch.cat(blocks).numpy()


@torch.inference_mode()
def latency(forward, inputs, poll):
    results = {}
    for size in (1, 32):
        batches = [tuple(x[i:i + size] for x in inputs)
                   for i in range(0, min(32 * size, len(inputs[0])), size)]
        for batch in batches[:8]:
            forward(*batch)
        times = []
        for _ in range(7):
            poll()
            began = perf_counter()
            for batch in batches:
                forward(*batch)
            times.append((perf_counter() - began) * 1e6 / len(batches))
        results[str(size)] = stats(times)
    return results


def _paired_transfer(rows, base_count, arrays, score):
    states = {r["key"]: i for i, r in enumerate(rows[:base_count])}
    predictions = score[..., 0].argmin(axis=1)
    safe = arrays["loss"] <= survival.EPS
    groups = defaultdict(list)
    for i, row in enumerate(rows[base_count:], base_count):
        j = states[row["key"]]
        previous = predictions[j]
        available = safe[i].any()
        groups[row["factor"]].append((not np.array_equal(safe[j], safe[i]), available and not safe[i, previous],
                                      safe[i, predictions[i]], safe[i, previous], safe[j, previous], available))
    result = {}
    for factor, values in groups.items():
        changes, needs_switch, selected, unchanged, original, available = np.asarray(values, dtype=bool).T
        result[factor] = {"variants": len(values), "safe_set_changed": int(changes.sum()),
                          "old_choice_unsafe_with_alternative": int(needs_switch.sum()),
                          "changed_choice_to_safe": int((needs_switch & selected).sum()),
                          "safe_gain_vs_reusing_choice": float(selected.mean() - unchanged.mean()),
                          "safe_delta_vs_original_physics": float(selected.mean() - original.mean()),
                          "safe_when_possible": _ratio(selected[available].sum(), available.sum())}
    return result


def _paired_networks(rows, strata, arrays, predictions, seeds):
    result = {}
    safe = arrays["loss"] <= survival.EPS
    index = np.arange(len(rows))
    decisions = {name: np.stack([safe[index, predictions[f"{name}/{seed}"][..., 0].argmin(axis=1)]
                                 for seed in seeds]).mean(axis=0) for name in ARCHITECTURES}
    for left, right in (("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")):
        result[f"{right}-{left}"] = result_for_pair = {}
        for group, indices in strata.items():
            if group not in ("test", "external", "transfer/radius", "transfer/speed", "transfer/density",
                             "transfer/composition"):
                continue
            by_seed = defaultdict(list)
            for i in indices:
                if safe[i].any() and not safe[i].all():
                    by_seed[rows[i]["seed"]].append(decisions[right][i] - decisions[left][i])
            if not by_seed:
                continue
            deltas = np.array([np.mean(values) for values in by_seed.values()])
            rng = np.random.default_rng(78181)
            draws = rng.choice(deltas, size=(2000, len(deltas)), replace=True).mean(axis=1)
            result_for_pair[group] = {"seeds": len(deltas), "states": sum(map(len, by_seed.values())),
                                      "seed_mean_delta": float(deltas.mean()),
                                      "seed_bootstrap_ci95": np.quantile(draws, (0.025, 0.975)).tolist()}
    return result


def run(output, stem, epochs, seeds, critics, thermal):
    began = perf_counter()
    rows, base, _ = dataset.read_panel(output / f"{stem}.npz")
    variants, edited, _ = dataset.read_panel(output / f"{stem}-transfer.npz")
    dataset.check_partitions(rows, variants)
    arrays = {key: np.concatenate((value, edited[key])) for key, value in base.items()}
    base_count = len(rows)
    rows += variants
    strata = _groups(rows, base_count)
    train = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=torch.long)
    validation = torch.tensor(strata["validation"], dtype=torch.long)
    observations = torch.from_numpy(arrays["vector"])
    expanded = torch.from_numpy(arrays["geometry"])
    targets = torch.from_numpy(np.stack((arrays["loss"] > survival.EPS, arrays["contact"],
                                         arrays["loss"] / HP_SCALE), axis=-1).astype(np.float32))
    all_positions = torch.arange(len(rows))
    metadata = json.loads((output / f"{stem}-metadata.json").read_bytes())
    if (output / f"{stem}-probes.json").exists():
        raise FileExistsError("Os resultados supervisionados já existem")
    references, frozen, models, predictions = {}, {}, {}, {}
    for label, source in metadata["checkpoints"].items():
        thermal.poll()
        loaded = history._initialize_policy(Path(source["directory"]))
        policy = loaded.model.policy
        if history._inference_hashes(loaded) != source["in_memory"]:
            raise ValueError(f"Pesos inesperados em {label}")
        original, _, _ = outputs(policy, arrays["vector"])
        ranks_from_policy = np.repeat((1 - original)[..., None], 2, axis=2)
        references[label] = {name: evaluate(ranks_from_policy, None, arrays, indices, (None, None),
                                            action_probs=original, calibrated=False)
                             for name, indices in strata.items()}
        predictions[f"ppo/{label}"] = original
        extractors = {"actor": policy.pi_features_extractor}
        if critics:
            extractors["critic"] = policy.vf_features_extractor
        for role, extractor in extractors.items():
            features = torch.from_numpy(_features(extractor, observations, thermal.poll))
            for name in ("linear", "nonlinear"):
                seed = seeds[0]
                torch.manual_seed(seed)
                probe = FrozenProbe(features.shape[1], name == "nonlinear")
                model_meta = fit(probe, (features,), targets, train, validation, seed, epochs, thermal.poll)
                score = predict(probe, (features,), all_positions, thermal.poll)
                key = f"{label}/{role}/{name}"
                frozen[key] = {**model_meta, "seed": seed, "extractor_features": int(features.shape[1]),
                               "frozen_parameters": sum(p.numel() for p in extractor.parameters()),
                               "latency_head_us": latency(probe, (features,), thermal.poll),
                               "latency_with_extractor_us": latency(lambda x: probe(extractor(x)), (observations,),
                                                                    thermal.poll),
                               "metrics": fitted_metrics(score, arrays, strata),
                               "paired_transfer": _paired_transfer(rows, base_count, arrays, score)}
                predictions[key] = score
        if history._inference_hashes(loaded) != source["in_memory"]:
            raise ValueError(f"A sondagem alterou pesos ou Adam em {label}")
        print(f"Extratores de {label} verificados", flush=True)

    encoder = loaded.checkpoint.encoder
    spec = encoder.specification()
    began_reference = perf_counter()
    approximate = []
    for i, vector in enumerate(arrays["vector"]):
        if i % BATCH == 0:
            thermal.poll()
        approximate.append(geom.geometric_scores(vector, encoder, spec["groups"])[0])
    approximate = np.asarray(approximate)
    heuristic = np.repeat(approximate[..., None], 2, axis=2)
    base_rate = targets[train, :, :2].mean(dim=(0, 1)).numpy()
    base_predictions = np.broadcast_to(base_rate, heuristic.shape)
    thresholds = [validation_threshold(truth[validation], heuristic[validation, :, i]) for i, truth in enumerate(
        (arrays["loss"] > survival.EPS, arrays["contact"]))]
    references["geometric"] = {name: evaluate(heuristic, None, arrays, indices, thresholds)
                               for name, indices in strata.items()}
    references["frequency"] = {name: evaluate(base_predictions, None, arrays, indices, (None, None))
                                for name, indices in strata.items()}
    reference_seconds = perf_counter() - began_reference

    for label, (extra, attention) in ARCHITECTURES.items():
        for seed in seeds:
            torch.manual_seed(seed)
            model = GeometryRisk(loaded.model.observation_space, spec, extra, attention)
            inputs = (observations, expanded)
            model_meta = fit(model, inputs, targets, train, validation, seed, epochs, thermal.poll)
            score = predict(model, inputs, all_positions, thermal.poll)
            key = f"{label}/{seed}"
            models[key] = {**model_meta, "geometry": extra, "action_attention": attention,
                           "latency_us": latency(model, inputs, thermal.poll), "metrics": fitted_metrics(score, arrays, strata),
                           "paired_transfer": _paired_transfer(rows, base_count, arrays, score)}
            predictions[key] = score
            print(f"{key}: época {model_meta['best_epoch']}/{epochs}, {model_meta['wall_seconds']:.1f} s", flush=True)

    history._verify_artifacts(metadata["historical_hashes"])
    with (output / f"{stem}-predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, **predictions, heuristic=heuristic.astype(np.float32))
    history._write_json(output / f"{stem}-probes.json", {
        "inputs": metadata["files"], "train_states": len(train), "validation_states": len(validation),
        "reference_seconds": reference_seconds, "models": models, "frozen": frozen, "references": references,
        "comparisons": _paired_networks(rows, strata, arrays, predictions, seeds), "init_seeds": seeds,
        "batch": BATCH, "learning_rate": 0.001, "numeric_threads": 1, "epochs": epochs, "hp_scale": HP_SCALE,
        "critic_probes": critics, "historical_artifacts_unchanged": True,
        "peak_rss_bytes": peak_rss_bytes(), "thermal": thermal.summary(), "seconds": perf_counter() - began,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=dataset.OUTPUT)
    parser.add_argument("--dataset", choices=("pilot", "dataset"), default="dataset")
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--initializations", type=int, choices=(1, 3), default=3)
    parser.add_argument("--critics", action="store_true")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs exige um inteiro positivo")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.output, args.dataset, args.epochs, INIT_SEEDS[:args.initializations], args.critics, thermal_from_args(args))


if __name__ == "__main__":
    main()
