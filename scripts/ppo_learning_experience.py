"""Análise offline das experiências e da atribuição de mérito do PPO V4."""

from math import log
from pathlib import Path

import numpy as np
import torch

from vs_sim.research.training_windows import DOMAINS

from .diagnose_ppo_update_equivalence import gae_reference
from .ppo_confirmation_common import descriptive
from .ppo_update_trace import fingerprint


INTERVALS = ((0, 41), (41, 128), (128, 256))
WAVE_SCALARS = ("transitions", "exposure_s", "episodes_reaching_wave")
HISTOGRAMS = ("hp_at_decision_end_bins", "xp_at_decision_end_bins")
EPISODE_SUMS = ("episodes_started", "episodes_completed", "deaths", "survival_s_sum",
                "return_sum", "xp_collected_sum")
EVENTS = ("damage", "xp", "kills", "varied")
PPO_METRICS = ("explained_variance", "value_loss", "approx_kl", "entropy_loss", "clip_fraction",
               "policy_gradient_loss")


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return {**descriptive(values), "std": float(values.std())} if values.size else {"n": 0}


def per_minute(amount, seconds):
    return 60 * amount / seconds if seconds else None


def _rank(values):
    _, counts = np.unique(values, return_counts=True)
    return np.repeat(np.cumsum(counts) - (counts + 1) / 2, counts)[np.argsort(np.argsort(values))]


def correlation(left, right):
    x, y = np.broadcast_arrays(np.asarray(left, dtype=float), np.asarray(right, dtype=float))
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": int(valid.sum()), "pearson": None, "spearman": None}
    return {"n": len(x), "pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(np.corrcoef(_rank(x), _rank(y))[0, 1])}


def epoch_counts(update, *, transitions, batch_size, epochs, waves):
    """Deduplica as mesmas transições visitadas uma vez por época."""
    batches = update["minibatches"]
    size = transitions // batch_size
    if transitions % batch_size or len(batches) != size * epochs:
        raise ValueError("Quantidade de minibatches incompatível com o plano")
    counts = []
    for epoch in range(epochs):
        total = np.zeros(waves + len(EVENTS), dtype=np.int64)
        for batch in batches[epoch * size:(epoch + 1) * size]:
            row = batch["situation"]
            wave = row["wave_counts"]
            events = [row[key] for key in EVENTS]
            if (len(wave) != waves or sum(wave) != batch_size
                    or any(type(n) is not int or not 0 <= n <= batch_size for n in [*wave, *events])):
                raise ValueError("Contagens inválidas no minibatch")
            total += [*wave, *events]
        counts.append(total)
    if any(not np.array_equal(counts[0], count) for count in counts[1:]):
        raise ValueError("As épocas não contabilizaram as mesmas experiências")
    return counts[0]


def collection_prefix(window, n_transitions, waves, n_envs):
    """Soma a partição cumulativa publicada, incluindo a janela parcial no final."""
    offsets = dict(zip(HISTOGRAMS, (window["hp_bin_lower_bounds"], window["xp_bin_lower_bounds"]), strict=True))
    sums = {
        domain: {**dict.fromkeys(EPISODE_SUMS, 0),
                 "waves": [{**dict.fromkeys(WAVE_SCALARS, 0),
                            **{key: [0] * len(bins) for key, bins in offsets.items()}} for _ in range(waves)]}
        for domain in DOMAINS
    }
    cursor = 0
    for segment in window["segments"]:
        if cursor != segment["after_new"] or not cursor < segment["until_new"] <= n_transitions:
            raise ValueError("A publicação de exposição contém lacuna ou sobreposição")
        segment_count = 0
        for domain, target in sums.items():
            source = segment["domains"][domain]
            for key in EPISODE_SUMS:
                target[key] += source[key]
            for number, wave in enumerate(target["waves"], 1):
                raw = source["waves"][str(number)]
                segment_count += raw["transitions"]
                for key in WAVE_SCALARS:
                    wave[key] += raw[key]
                for key in HISTOGRAMS:
                    if sum(raw[key]) != raw["transitions"]:
                        raise ValueError("Histograma fora da cobertura das transições")
                    wave[key] = [a + b for a, b in zip(wave[key], raw[key], strict=True)]
        if segment_count != segment["until_new"] - cursor:
            raise ValueError("Contagem de decisões diferente da largura observada da janela")
        cursor = segment["until_new"]
    active = window["unfinished_at_checkpoint"]
    if cursor != n_transitions or any(
        sums[d]["episodes_started"] - sums[d]["episodes_completed"] != active[d] for d in DOMAINS
    ) or sum(active.values()) > n_envs:
        raise ValueError("Falta exposição ou a contabilidade de episódios não fecha")
    return sums, active


def interval_collection(left, right, horizon_only):
    a, active_before = left
    b, active_after = right
    result = {}
    for d in DOMAINS:
        row = {key: b[d][key] - a[d][key] for key in EPISODE_SUMS}
        row["waves"] = []
        for i, (old, new) in enumerate(zip(a[d]["waves"], b[d]["waves"], strict=True), 1):
            row["waves"].append({"wave": i, **{key: new[key] - old[key] for key in WAVE_SCALARS},
                                 **{key: [y - x for x, y in zip(old[key], new[key], strict=True)] for key in HISTOGRAMS}})
        for w in row["waves"]:
            if (w["transitions"] < 0 or w["exposure_s"] < -1e-8 or w["episodes_reaching_wave"] < 0
                    or any(min(w[k]) < 0 for k in HISTOGRAMS)):
                raise ValueError("A exposição cumulativa regrediu entre publicações")
        row["transitions"] = sum(w["transitions"] for w in row["waves"])
        row["exposure_s"] = sum(w["exposure_s"] for w in row["waves"])
        row["active_start"] = active_before[d]
        row["active_end"] = active_after[d]
        n = row["episodes_completed"]
        if not 0 <= row["deaths"] <= n:
            raise ValueError("Mortes incompatíveis com os episódios concluídos")
        row["truncations"] = n - row["deaths"] if horizon_only else None
        row["non_death_completions"] = n - row["deaths"]
        row["completed_mean_survival_s"] = row["survival_s_sum"] / n if n else None
        row["completed_mean_return_train"] = row["return_sum"] / n if n else None
        row["completed_mean_xp"] = row["xp_collected_sum"] / n if n else None
        row["completed_pooled_xp_per_minute"] = per_minute(row["xp_collected_sum"], row["survival_s_sum"])
        result[d] = row
    denominator = sum(row["transitions"] for row in result.values())
    for row in result.values():
        row["transition_fraction"] = row["transitions"] / denominator
    return result


def experience(updates, manifests, plan):
    ppo = plan["effective_ppo"]
    size, workers, epochs, batch_size = (ppo[k] for k in ("rollout_transitions", "n_envs", "n_epochs", "batch_size"))
    origin = plan["parent_timesteps"]
    n_rollouts = plan["new_rollouts"]
    waves = manifests[0]["scenario"]["waves"]
    horizon = plan["experiment"]["environment"]["horizon_s"]
    horizon_only = horizon < waves[-1]["end"]
    if len(updates) != n_rollouts:
        raise ValueError("Log de atualizações incompleto")
    counts = []
    for i, row in enumerate(updates, 1):
        if row["timesteps"] != origin + i * size:
            raise ValueError("Passo acumulado das atualizações diverge do plano")
        counts.append(epoch_counts(row, transitions=size, batch_size=batch_size, epochs=epochs, waves=len(waves)))
    counts = np.stack(counts)
    prefixes = {}
    for i, manifest in manifests.items():
        window = manifest["training_progress"]["collection_windows"]
        prefixes[i] = collection_prefix(window, i * size, len(waves), workers)
        domains = manifest["training_execution"]["domain_randomization"]["counts"]
        seen = prefixes[i][0]
        for key, name in zip(("original", "varied"), DOMAINS, strict=True):
            actual = domains[key]
            counted = sum(w["transitions"] for w in seen[name]["waves"])
            if (actual["transitions"] != counted or actual["episodes_completed"] != seen[name]["episodes_completed"]
                    or actual["episodes_started"] - seen[name]["episodes_started"] < 0):
                raise ValueError("Os cursores e janelas não concordam com Domain Randomization")
    intervals = {}
    for lo, hi in INTERVALS:
        by_domain = interval_collection(prefixes[lo], prefixes[hi], horizon_only)
        reward = plan["experiment"]["environment"]["reward"]
        for domain in by_domain.values():
            terms = {"survival": reward["survival_per_second"] * domain["survival_s_sum"],
                     "xp": reward["raw_xp"] * domain["xp_collected_sum"], "death": -reward["death_penalty"] * domain["deaths"]}
            terms["hp_potential"] = domain["return_sum"] - sum(terms.values())
            domain["completed_reward_component_sums"] = terms
        sample = counts[lo:hi]
        total = sample.sum(axis=0)
        ref_wave_counts = [sum(d["waves"][i]["transitions"] for d in by_domain.values()) for i in range(len(waves))]
        if (total[:len(waves)].tolist() != ref_wave_counts
                or total[-1] != by_domain["randomized"]["transitions"]):
            raise ValueError("Log dos minibatches e janelas discordam sobre a distribuição")
        ppo_stats = {key: stats([r["sb3"][key] for r in updates[lo:hi]]) for key in PPO_METRICS}
        active = sum(d["exposure_s"] for d in by_domain.values())
        intervals[f"{lo + 1}-{hi}"] = {
            "rollouts": hi - lo, "transitions": (hi - lo) * size, "exposure_s": active,
            "waves": [
                {"wave": i + 1, "start_s": w["start"], "end_s": min(w["end"], horizon), "transitions": int(n),
                 "fraction": float(n / total[:len(waves)].sum()),
                 "exposure_s": sum(d["waves"][i]["exposure_s"] for d in by_domain.values())}
                for i, (w, n) in enumerate(zip(waves, ref_wave_counts, strict=True))
            ],
            "event_decisions": {key: int(count) for key, count in zip(EVENTS, total[len(waves):], strict=True)},
            "domains": by_domain, "ppo": ppo_stats,
        }
    return intervals, [
        {"rollout": i, "early_fraction": float(freq[:2].sum() / size), "varied_fraction": float(freq[-1] / size),
         "occupation_by_wave": (freq[:len(waves)].astype(float) / size).tolist(),
         **{key: float(row["sb3"][key]) for key in PPO_METRICS}}
        for i, (freq, row) in enumerate(zip(counts, updates, strict=True), 1)
    ]


def temporal_scales(gamma, gae_lambda, steps, dt):
    decay = gamma * gae_lambda

    def scales(factor):
        return {"factor": factor, "effective_decisions_1_over_1_minus": 1 / (1 - factor),
                "e_fold_seconds": -dt / log(factor), "half_life_seconds": dt * log(0.5) / log(factor),
                "seconds_for_95_percent_kernel_mass": dt * log(0.05) / log(factor)}

    return {"decision_s_at_full_ticks": dt, "rollout_decisions_per_worker": steps, "nominal_rollout_s": steps * dt,
            "gamma": scales(gamma), "gamma_lambda": scales(decay),
            "weights": {str(s): {"gamma": gamma ** (s / dt), "gamma_lambda": decay ** (s / dt)}
                        for s in (1, 3, 10, 15, 17, 20, 60, 487)},
            "gae_kernel_mass_past_nominal_rollout": decay ** steps,
            "gae_mass_beyond_rollout_if_constant_nonterminal_mean": sum(decay ** n for n in range(1, steps + 1)) / steps}


def gae_components(a, gamma, gae_lambda):
    """As parcelas da GAE usam a máscara de término original e a recompensa do buffer."""
    keep = ~a["dones"]
    values = a["values"].astype(np.float64)
    next_values = np.vstack((values[1:], a["last_values"]))
    immediate = {key.removeprefix("reward_"): a[key] for key in a if key.startswith("reward_")}
    immediate["truncation_bootstrap"] = a["bootstrap"]
    immediate["critic_td"] = (gamma * keep * next_values - values)
    recovered = sum(immediate.values())
    np.testing.assert_allclose(recovered, a["rewards"] + immediate["critic_td"], rtol=1e-6, atol=1e-7)
    signals = {}
    for key, field in immediate.items():
        trace = np.empty_like(values)
        tail = np.zeros(values.shape[1])
        for step in range(len(values) - 1, -1, -1):
            tail = field[step] + gamma * gae_lambda * keep[step] * tail
            trace[step] = tail
        signals[key] = trace
    raw, returns = gae_reference(a["rewards"], values, a["dones"], a["last_values"], gamma, gae_lambda)
    np.testing.assert_allclose(raw, sum(signals.values()), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(raw, a["advantages"], rtol=0, atol=2e-4)
    np.testing.assert_allclose(returns, a["returns"], rtol=0, atol=2e-4)
    return recovered, signals


def prospective(a, hp, positive, delays=(15, 45, 150)):
    """Desfechos observados em decisões futuras, sem atravessar reset nem borda."""
    result = {}
    for k in delays:
        if k >= len(hp):
            continue
        xp = np.cumsum(a["xp_collected"], axis=0, dtype=np.int64)
        xp = xp[k:] - xp[:-k]
        same = a["episode_ids"][k:] == a["episode_ids"][:-k]
        decline = hp[:-k] - hp[k:]
        result[str(k)] = {
            label: {"hp_change_current_to_future": stats(-decline[mask]), "xp_next_k_decisions": stats(xp[mask]),
                    "any_hp_drop_fraction": float(np.mean(decline[mask] > 1e-3)) if mask.any() else None}
            for label, flag in (("positive_raw_advantage", positive), ("other", ~positive))
            for mask in (flag[:-k] & same & np.isfinite(decline),)
        }
    return result


def decoded_field(obs, group, name):
    fields = group["fields"]
    i = next(i for i, f in enumerate(fields) if f["name"] == name)
    offset = group["offset"]
    value = obs[..., offset + i].astype(np.float64)
    valid = (obs[..., offset + len(fields) + i] == 1) & (np.abs(value) < 1)
    decoded = np.full_like(value, np.nan)
    decoded[valid] = fields[i]["scale"] * value[valid] / (1.0 - np.abs(value[valid]))
    return decoded


def rollout_dynamics(path: Path, archive, trace, spec, gamma, gae_lambda, delta_xp_weight):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if {key: fingerprint(a) for key, a in arrays.items()} != archive["fingerprints"]:
        raise ValueError("Os tensores não correspondem ao rollout arquivado")
    if arrays["dones"].any():
        raise ValueError("Este painel de métricas de HP exige os rollouts arquivados sem reset interno")
    delta, gae = gae_components(arrays, gamma, gae_lambda)
    raw = arrays["advantages"]
    steps = len(raw)
    epochs = {}
    normalized_samples = []
    for row in trace["local_steps"]:
        index = row["indices"]
        sample = torch.from_numpy(raw.T.reshape(-1)[index])
        normalized = (sample - sample.mean()) / (sample.std() + 1e-8)
        expected = row["fingerprints"]["forward"]["normalized_advantages"]
        if fingerprint(normalized) != expected:
            raise ValueError("Vantagens normalizadas divergem do minibatch arquivado")
        epochs.setdefault(row["epoch"], []).extend(index)
        normalized_samples.append(normalized.numpy())
    if any(sorted(indices) != list(range(raw.size)) for indices in epochs.values()):
        raise ValueError("Minibatches arquivados não cobrem uma passagem completa")
    normalized = np.concatenate(normalized_samples)
    batch_order = np.concatenate([row["indices"] for row in trace["local_steps"]])
    obs = arrays["observations"]
    fields = spec["groups"]["global"]
    hp = np.vstack((decoded_field(obs, fields, "hp"), decoded_field(arrays["last_observation"], fields, "hp")))
    context = {"in_detail_count": stats(np.rint(decoded_field(obs, fields, "in_detail"))),
               "whip_level": stats(np.rint(decoded_field(obs, spec["groups"]["weapons"], "level")))}
    for layer in ("walls", "player_wall"):
        distances = np.stack([decoded_field(obs, fields, entry["name"]) for entry in fields["fields"]
                              if entry["name"].startswith(f"obstacles.{layer}.")])
        known = np.isfinite(distances).all(axis=0)
        context[layer] = {"decisions_with_all_probes_known": int(known.sum()),
                          "at_least_one_clearance_below_0_25_u": int((known & (distances.min(axis=0) < .25)).sum())}
    hp_drop = hp[:-1] - hp[1:]
    varied = np.zeros(raw.shape, dtype=bool)
    for episode in archive["episodes"]:
        selected = arrays["episode_ids"] == episode["id"]
        if selected.sum() != episode["transitions"]:
            raise ValueError("A identidade de episódio diverge da coleta original")
        varied[selected] = not episode["original"]
    xp = arrays["xp_collected"]
    visits = {
        "all": np.ones_like(varied), "nominal": ~varied, "randomized": varied,
        "xp": xp > 0, "hp_drop_observed": hp_drop > 1e-3, "neither_xp_nor_hp_drop": (xp == 0) & (np.abs(hp_drop) <= 1e-3),
        "rollout_last_15_decisions_per_worker": np.broadcast_to((np.arange(steps) >= steps - 15)[:, None], varied.shape),
        "rollout_before_last_15": np.broadcast_to((np.arange(steps) < steps - 15)[:, None], varied.shape),
        "terminated": arrays["dones"] & ~arrays["truncated"], "truncated": arrays["truncated"],
    }
    weights = gamma ** np.arange(steps)
    observed = {key.removeprefix("reward_"): (weights @ arrays[key]).tolist()
                for key in arrays if key.startswith("reward_")}
    boot = gamma ** steps * arrays["last_values"].astype(np.float64)
    raw_eval = arrays["raw_rewards"] + delta_xp_weight * xp
    return {
        "transitions": raw.size, "span_s_by_worker": arrays["active_s"].sum(axis=0).tolist(),
        "sampled_terminal_decisions": int(arrays["dones"].sum()),
        "max_gae_error": float(np.max(np.abs(raw - sum(gae.values())))),
        "normalized_advantages_all_epoch_visits": stats(normalized),
        "normalized_sign_differs_from_raw_fraction": float(np.mean(
            (normalized > 0) != (raw.T.reshape(-1)[batch_order] > 0))),
        "batches_matching_archived_normalization": len(normalized_samples),
        "observable_context_before_decision": context,
        "strata": {
            name: {"advantage": stats(raw[m]), "positive_advantage_fraction": float(np.mean(raw[m] > 0)) if m.any() else None,
                   "td_residual": stats(delta[m]), "rmse_value_vs_gae_target": float(np.sqrt(np.mean(raw[m]**2))) if m.any() else None,
                   "gae_terms": {key: stats(value[m]) for key, value in gae.items()}}
            for name, m in visits.items()
        },
        "temporal_outcomes": prospective(arrays, hp[1:], raw > 0),
        "per_worker_return": {
            "observed_undiscounted": arrays["raw_rewards"].sum(axis=0).tolist(),
            "observed_discounted": (weights @ arrays["raw_rewards"]).tolist(),
            "eval_observed_undiscounted": raw_eval.sum(axis=0).tolist(),
            "eval_observed_discounted": (weights @ raw_eval).tolist(),
            "observed_discounted_components": observed, "right_boundary_critic_bootstrap": boot.tolist(),
            "discounted_with_bootstrap": (weights @ arrays["raw_rewards"] + boot).tolist(),
        },
    }
