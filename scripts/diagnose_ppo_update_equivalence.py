"""Audita um rollout congelado por checkpoint V4. Execute após as avaliações ativas."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan

from vs_sim.research.checkpoint import (
    _file_digest, load_checkpoint_model, optimizer_sha256, read_checkpoint, runtime_versions,
)
from vs_sim.research.development import evaluate_development
from vs_sim.research.domain_randomization import empty_counts
from vs_sim.research.encoder import DEFENSIVE_ENCODER_VERSION, Encoder, OBSTACLE_ENCODER_VERSION
from vs_sim.research.monitoring import RunJournal, atomic_json, published_checkpoint, read_status, writer_lock
from vs_sim.research.obstacle_migration import global_columns
from vs_sim.research.policy_panel import policy_outputs
from vs_sim.research.stability import adam_steps, effective_ppo, update_counts
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.research.train import CpuRolloutBuffer, TrainingLog, _declared_model, _weights_sha256
from vs_sim.research.training_env import TrainingSubprocVecEnv, WorkerSeeds, training_env

from .ppo_update_trace import UpdateTrace, fingerprint


RUN = Path("runs/ppo-experiments/g5-obstacles-v4-7m")
DEFAULT_CHECKPOINTS = tuple(RUN / "checkpoints" / f"step-{step}" for step in ("08464896", "15368704"))
BUFFER_FIELDS = ("observations", "actions", "rewards", "episode_starts", "values", "log_probs", "advantages", "returns")


def rng_state():
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state()


def restore_rng(state):
    python, numpy, cpu = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.random.set_rng_state(cpu)


def assert_same_rng(left, right):
    assert left[0] == right[0] and torch.equal(left[2], right[2]), "O RNG Python ou Torch divergiu"
    np.testing.assert_equal(left[1], right[1], err_msg="O RNG NumPy divergiu")


class RolloutCapture(BaseCallback):
    """Captura o retorno dos workers antes de o coletor aplicar bootstrap."""

    def __init__(self, vec, poll):
        super().__init__()
        self.vec, self.poll = vec, poll
        self.observations, self.actions, self.raw_rewards, self.dones = [], [], [], []
        self.infos, self.terminals, self.domain_rows, self.episodes = [], {}, [], {}

    def _on_rollout_start(self):
        self.poll()
        self.next_obs = self.model._last_obs.copy()
        self.domains = [info["domain_episode"] for info in self.vec.reset_infos]

    def _on_step(self):
        self.poll()
        step = len(self.actions)
        old_obs = self.model._last_obs
        actions = self.locals["actions"].reshape(-1)
        infos, dones, new_obs = (self.locals[name] for name in ("infos", "dones", "new_obs"))
        np.testing.assert_array_equal(old_obs, self.next_obs, err_msg="A observação anterior divergiu do retorno do VecEnv")
        np.testing.assert_array_equal(actions, [row["action"] for row in infos], err_msg="Ação recebida pelo worker divergiu")
        self.observations.append(old_obs.copy())
        self.actions.append(actions.copy())
        self.raw_rewards.append(self.locals["rewards"].copy())
        self.dones.append(dones.copy())
        self.infos.append([{key: row[key] for key in ("active_s", "ticks", "xp_collected", "termination",
                                                     "reward_components", "upgrades")} for row in infos])
        identifiers = []
        for rank, (info, done, domain) in enumerate(zip(infos, dones, self.domains, strict=True)):
            cursor, original = info["training_episode"]
            if (rank, cursor, original) != (domain["worker"], domain["episode_cursor"], domain["original"]):
                raise AssertionError(f"Identidade do worker ou episódio divergiu em {step}/{rank}")
            key = rank, cursor
            episode = self.episodes.setdefault(key, {**domain, "id": len(self.episodes), "transitions": 0, "completed": False})
            episode["transitions"] += 1
            identifiers.append(episode["id"])
            if bool(done) != (info["termination"] is not None):
                raise AssertionError(f"Sinal de fim de episódio inconsistente em {step}/{rank}")
            if done:
                truncated = info["TimeLimit.truncated"]
                if bool(truncated) != (info["termination"] == "horizon"):
                    raise AssertionError(f"Sinal de truncamento inconsistente em {step}/{rank}")
                self.terminals[step, rank] = (info["terminal_observation"].copy(), new_obs[rank].copy(), truncated)
                episode["completed"] = True
                self.domains[rank] = self.vec.reset_infos[rank]["domain_episode"]
        self.domain_rows.append(identifiers)
        self.next_obs = new_obs.copy()
        return True

    def _on_rollout_end(self):
        self.last_values = self.locals["values"].detach().cpu().numpy().reshape(-1).copy()


def gae_reference(rewards, values, dones, last_values, gamma, gae_lambda):
    """Recorrência independente em float64 e usando o terminal da transição atual."""
    rewards, values, last_values = (np.asarray(a, dtype=np.float64) for a in (rewards, values, last_values))
    next_values = np.vstack((values[1:], last_values))
    continues = ~np.asarray(dones, dtype=np.bool_)
    deltas = rewards + gamma * continues * next_values - values
    advantages = np.empty_like(values)
    tail = np.zeros(values.shape[1], dtype=np.float64)
    for step in range(len(values) - 1, -1, -1):
        tail = deltas[step] + gamma * gae_lambda * continues[step] * tail
        advantages[step] = tail
    return advantages, values + advantages


def _potential(hp):
    fraction = np.clip(hp, 0, 1)
    return 0.5 - 0.1 * (1 - fraction) - 0.4 * np.maximum((0.7 - fraction) / 0.7, 0) ** 2


def _close(actual, expected, name, *, atol=2e-6, rtol=2e-6):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=name)
    return float(np.abs(np.asarray(actual, dtype=np.float64) - expected).max(initial=0))


@torch.inference_mode()
def verify_rollout(model, capture, encoder, settings, poll):
    buffer = model.rollout_buffer
    if not buffer.full or buffer.generator_ready or len(capture.actions) != buffer.buffer_size:
        raise ValueError("A validação exige um rollout completo e ainda não amostrado")
    np.testing.assert_array_equal(buffer.observations, np.asarray(capture.observations), err_msg="Observações no buffer")
    actions = np.asarray(capture.actions)
    np.testing.assert_array_equal(buffer.actions[..., 0], actions, err_msg="Ações no buffer")
    dones = np.asarray(capture.dones, dtype=bool)
    starts = np.vstack((np.ones(buffer.n_envs, dtype=bool), dones[:-1]))
    np.testing.assert_array_equal(buffer.episode_starts, starts, err_msg="Episódios desalinhados no buffer")

    expected_value, expected_log = [], []
    for obs, act in zip(buffer.observations, actions, strict=True):
        poll()
        policy = model.policy
        tensor = policy.obs_to_tensor(obs)[0]
        features = policy.extract_features(tensor)
        actor = features if policy.share_features_extractor else features[0]
        logits = policy.action_net(policy.mlp_extractor.forward_actor(actor)).numpy().astype(np.float64)
        expected_log.append(logits[np.arange(len(act)), act] - np.logaddexp.reduce(logits, axis=1))
        expected_value.append(policy.predict_values(tensor).view(-1).numpy())
    errors = {"log_prob": _close(buffer.log_probs, np.asarray(expected_log), "Log-probabilidades das ações coletadas"),
              "value": _close(buffer.values, np.asarray(expected_value), "Valores coletados")}
    last = model.policy.predict_values(model.policy.obs_to_tensor(capture.next_obs)[0]).view(-1).numpy()
    errors["last_value"] = _close(capture.last_values, last, "Valor na fronteira do rollout")

    fields = encoder.groups["global"].fields
    hp_col = next(i for i, (name, _) in enumerate(fields) if name == "hp_fraction")

    def hp_fraction(observations):
        projected = encoder.view(observations, "global")
        if not np.all(projected[..., 0, len(fields) + hp_col] == 1):
            raise ValueError("A verificação da recompensa exige fração de HP observada")
        return projected[..., 0, hp_col].astype(np.float64)

    hp_before = hp_fraction(buffer.observations)
    hp_after = np.vstack((hp_before[1:], hp_fraction(capture.next_obs)))
    truncated = np.zeros_like(dones)
    bootstrap = np.zeros(dones.shape, dtype=np.float64)
    for (step, rank), (obs, reset, timeout) in capture.terminals.items():
        tail = buffer.observations[step + 1, rank] if step + 1 < len(dones) else capture.next_obs[rank]
        np.testing.assert_array_equal(tail, reset, err_msg="Observação de reset não coincide com a próxima entrada")
        hp_after[step, rank] = hp_fraction(obs)
        truncated[step, rank] = timeout
        if timeout:
            bootstrap[step, rank] = model.gamma * float(model.policy.predict_values(model.policy.obs_to_tensor(obs)[0]).item())

    weights = settings.reward
    if weights.xp_by_level:
        raise ValueError("O auditor independente de recompensa exige XP bruto com coeficiente constante")
    elapsed = np.asarray([[row["active_s"] for row in step] for step in capture.infos])
    xp = np.asarray([[row["xp_collected"] for row in step] for step in capture.infos])
    death = np.asarray([[row["termination"] == "death" for row in step] for step in capture.infos])
    expected_terms = {"survival": weights.survival_per_second * elapsed, "xp": weights.raw_xp * xp,
                      "death": -weights.death_penalty * death.astype(np.float64)}
    if weights.hp_potential_v1_gamma is not None:
        terminal = dones & ~truncated
        expected_terms["hp_potential"] = (weights.hp_potential_v1_gamma * np.where(terminal, 0, _potential(hp_after))
                                          - _potential(hp_before))
    raw = np.asarray(capture.raw_rewards)
    for name, expected in expected_terms.items():
        actual = np.asarray([[row["reward_components"][name] for row in step] for step in capture.infos])
        errors[name] = _close(actual, expected, f"Recompensa de {name}")
    errors["raw_reward"] = _close(raw, sum(expected_terms.values()), "Recompensa do ambiente")
    errors["buffer_reward"] = _close(buffer.rewards, raw + bootstrap, "Recompensa com bootstrap de truncamento")
    advantages, returns = gae_reference(buffer.rewards, buffer.values, dones, capture.last_values,
                                         model.gamma, model.gae_lambda)
    # A recorrência de referência é float64. O SB3 acumula até 256 termos em float32.
    errors["advantages"] = _close(buffer.advantages, advantages, "GAE por worker", atol=1e-4)
    errors["returns"] = _close(buffer.returns, returns, "Retornos TD(lambda)", atol=1e-4)

    episodes = list(capture.episodes.values())
    transitions = {kind: sum(e["transitions"] for e in episodes if e["original"] == original)
                   for kind, original in (("nominal", True), ("varied", False))}
    if sum(transitions.values()) != dones.size:
        raise AssertionError("Composição do rollout não reconcilia com as transições")
    terminal_keys = sorted(capture.terminals)
    width = buffer.observations.shape[-1]
    arrays = {name: getattr(buffer, name) for name in BUFFER_FIELDS}
    arrays.update(raw_rewards=raw, bootstrap=bootstrap, dones=dones, truncated=truncated, last_values=capture.last_values,
                  last_observation=capture.next_obs, active_s=elapsed, xp_collected=xp, episode_ids=np.asarray(capture.domain_rows),
                  terminal_indices=np.asarray(terminal_keys, dtype=np.int64).reshape(-1, 2),
                  terminal_observations=np.asarray([capture.terminals[key][0] for key in terminal_keys], dtype=np.float32).reshape(-1, width),
                  reset_observations=np.asarray([capture.terminals[key][1] for key in terminal_keys], dtype=np.float32).reshape(-1, width))
    for name in expected_terms:
        arrays[f"reward_{name}"] = np.asarray([[row["reward_components"][name] for row in step] for step in capture.infos])
    return arrays, {"max_abs_error": errors, "transitions": int(dones.size), "transitions_by_domain": transitions,
                    "episodes": episodes, "terminations": dict(Counter(row["termination"] for step in capture.infos
                                                                        for row in step if row["termination"])),
                    "upgraded_decisions": sum(bool(row["upgrades"]) for step in capture.infos for row in step),
                    "short_decisions": sum(row["ticks"] < settings.action_ticks for step in capture.infos for row in step),
                    "terminal_bootstraps": int(truncated.sum()), "workers_still_active": int((~dones[-1]).sum())}


def copy_rollout(source, target):
    if not source.full or source.generator_ready or target.full:
        raise ValueError("A cópia exige um rollout bruto completo e um destino vazio")
    for name in BUFFER_FIELDS:
        before, after = getattr(source, name), getattr(target, name)
        if before.shape != after.shape or before.dtype != after.dtype:
            raise ValueError(f"Campo de rollout incompatível: {name}")
        np.copyto(after, before)
    target.pos, target.full = source.pos, source.full


def model_state(model):
    adam = model.policy.optimizer.state
    return {"weights": _weights_sha256(model), "optimizer": optimizer_sha256(model),
            "named_adam": {name: {key: fingerprint(value) for key, value in adam.get(p, {}).items()}
                           for name, p in model.policy.named_parameters()},
            "adam_steps": adam_steps(model, check_tensors=True), "timesteps": model.num_timesteps,
            "ppo_epochs": model._n_updates}


def compare_updates(local, reference, checkpoint, scratch, poll):
    ppo = checkpoint.experiment.ppo
    options = effective_ppo(reference, ppo)
    if local.effective_ppo != options or type(local.rollout_buffer) is not CpuRolloutBuffer or type(reference.rollout_buffer) is not RolloutBuffer:
        raise ValueError("O comparativo exige as opções efetivas iguais e os dois buffers distintos")
    if reference.num_timesteps != checkpoint.manifest["timesteps"] or local.num_timesteps != reference.num_timesteps + ppo.rollout_steps:
        raise ValueError("O fluxo local deve conter um rollout a mais do que a referência recém-carregada")
    reference.num_timesteps = local.num_timesteps
    before = model_state(local)
    assert model_state(reference) == before, "A referência não partiu do mesmo estado"
    copy_rollout(local.rollout_buffer, reference.rollout_buffer)
    reference._current_progress_remaining = local._current_progress_remaining
    reference._total_timesteps = local._total_timesteps
    reference.set_logger(configure(str(scratch / "reference-sb3"), []))
    local.stability_every = 1
    local.stability_path = scratch / "ppo-stability.jsonl"
    encoder = checkpoint.encoder
    old_cols, added_cols = global_columns(Encoder(encoder.groups["common"].rows, version=DEFENSIVE_ENCODER_VERSION), encoder)

    initial_rng = rng_state()
    start = perf_counter()
    stock = UpdateTrace(reference, old_cols, added_cols, poll)
    stock.run()
    reference_seconds = perf_counter() - start
    final_rng = rng_state()
    restore_rng(initial_rng)
    start = perf_counter()
    experiment = UpdateTrace(local, old_cols, added_cols, poll, reference=stock)
    experiment.run()
    local_seconds = perf_counter() - start
    assert_same_rng(final_rng, rng_state())
    local_state, reference_state = model_state(local), model_state(reference)
    for state in (local_state, reference_state):
        assert state["adam_steps"] - before["adam_steps"] == len(experiment.rows)
        assert state["ppo_epochs"] - before["ppo_epochs"] == ppo.epochs
    native_metrics = local.stability_path.read_text(encoding="utf-8").strip()
    rows = experiment.rows
    summary = {"clipped_minibatches": sum(r["clip"]["applied"] for r in rows),
               "pre_clip_l2_min_median_max": np.quantile([r["grad_pre"]["global_l2"] for r in rows], (0, 0.5, 1)).tolist(),
               "post_clip_l2_min_median_max": np.quantile([r["grad_post"]["global_l2"] for r in rows], (0, 0.5, 1)).tolist(),
               "clip_factor_min_median_max": np.quantile([r["clip"]["coefficient"] for r in rows], (0, 0.5, 1)).tolist()}
    difference = experiment.first_difference
    if difference is None and local_state != reference_state:
        field = next(key for key in local_state if local_state[key] != reference_state[key])
        difference = {"step": len(rows), "stage": "state_after_training", "tensor": field}
    global_fields = [name for name, _ in encoder.groups["global"].fields]
    global_labels = [f"{name}.{role}" for role in ("value", "valid") for name in global_fields] + ["present"]
    return {"identical": difference is None, "first_difference": difference, "effective_ppo": options,
            "global_columns": {"legacy": list(old_cols), "v4": list(added_cols),
                               "v4_labels_in_rms_order": [global_labels[index] for index in added_cols]},
            "state_before": before, "local_after": local_state, "reference_after": reference_state, "summary": summary,
            "final_python_numpy_torch_rng_identical": True,
            "local_seconds": local_seconds, "reference_seconds": reference_seconds,
            "local_stability": json.loads(native_metrics), "local_steps": rows, "reference_steps": stock.rows}


class ArchivedWorker(gym.Env):
    """Entrega as transições arquivadas de um único episódio ao coletor do SB3."""

    def __init__(self, rank, arrays, episode, poll):
        self.rank, self.arrays, self.poll = rank, arrays, poll
        self.domain_episode = {key: value for key, value in episode.items()
                               if key not in ("id", "transitions", "completed")}
        self.cursor = episode["episode_cursor"]
        self.domain_counts = empty_counts()
        self.counts = self.domain_counts["original" if episode["original"] else "varied"]
        self.observation_space = gym.spaces.Box(-1.0, 1.0, arrays["observations"].shape[2:], np.float32)
        self.action_space = gym.spaces.Discrete(9)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.counts["episodes_started"]:
            raise ValueError("O trabalhador arquivado admite um único reset")
        self.cursor += 1
        self.counts["episodes_started"] += 1
        return self.arrays["observations"][0, self.rank], {"domain_episode": self.domain_episode}

    def step(self, action):
        self.poll()
        step = self.counts["transitions"]
        if action != self.arrays["actions"][step, self.rank, 0]:
            raise ValueError(f"A ação reamostrada divergiu do arquivo em {step}/{self.rank}")
        self.counts["transitions"] += 1
        observations = self.arrays["observations"]
        next_obs = observations[step + 1] if step + 1 < len(observations) else self.arrays["last_observation"]
        return next_obs[self.rank], self.arrays["raw_rewards"][step, self.rank], False, False, {}


def read_archived_rollout(path, checkpoint, poll):
    execution = json.loads((path.parent / "results.json").read_bytes())
    for name in ("manifest.json", "model.zip"):
        source = checkpoint.directory / name
        if execution["source_sha256"].get(str(source)) != _file_digest(source):
            raise ValueError("O checkpoint não corresponde à origem do rollout arquivado")
    if not execution["sources_unchanged"] or execution["versions"] != runtime_versions():
        raise ValueError("A execução arquivada exige a mesma origem e as mesmas versões")
    hashes = {name: _file_digest(path / name) for name in ("collection.json", "rollout.npz", "updates.json")}
    collection = json.loads((path / "collection.json").read_bytes())
    if collection["raw_file"] != {"path": "rollout.npz", "sha256": hashes["rollout.npz"]}:
        raise ValueError("Hash do rollout diverge da coleta arquivada")
    poll()
    with np.load(path / "rollout.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if {name: fingerprint(array) for name, array in arrays.items()} != collection["fingerprints"]:
        raise ValueError("Arrays do rollout divergem das impressões digitais arquivadas")
    ppo = checkpoint.experiment.ppo
    seeds = WorkerSeeds.restore(ppo.n_envs, checkpoint.manifest)
    if collection["starting_state"] != {"timesteps": checkpoint.manifest["timesteps"], "policy_seed": ppo.policy_seed,
                                        "seed_origin_cursor": seeds.origin, "worker_episode_cursors": list(seeds.cursors)}:
        raise ValueError("Timesteps, seed ou cursores divergem da coleta arquivada")
    if (np.any(arrays["dones"]) or np.any(arrays["truncated"]) or collection["terminations"]
            or len(collection["episodes"]) != ppo.n_envs):
        raise ValueError("O replay arquivado exige um episódio sem término por worker")
    for rank, episode in enumerate(collection["episodes"]):
        if (episode["worker"] != rank or episode["episode_cursor"] != seeds.cursors[rank]
                or episode["completed"] or episode["transitions"] != ppo.steps_per_env
                or not np.all(arrays["episode_ids"][:, rank] == episode["id"])):
            raise ValueError("Os episódios arquivados não correspondem aos workers")
    updates = json.loads((path / "updates.json").read_bytes())
    return arrays, collection, updates, hashes


def verify_archived_updates(previous, current):
    for key in ("identical", "first_difference", "state_before", "local_after", "reference_after",
                "final_python_numpy_torch_rng_identical"):
        if previous[key] != current[key]:
            raise ValueError(f"O resultado arquivado não foi reproduzido em {key}")
    for branch in ("local_steps", "reference_steps"):
        for old, new in zip(previous[branch], current[branch], strict=True):
            for key in ("indices", "fingerprints"):
                if old[key] != new[key]:
                    raise ValueError(f"O resultado arquivado divergiu em {branch}/{new['step']}/{key}")


@contextmanager
def workers(checkpoint, poll, replay=None):
    seeds = WorkerSeeds.restore(checkpoint.experiment.ppo.n_envs, checkpoint.manifest)
    poll()
    if replay is None:
        vec = training_env(checkpoint.config, checkpoint.experiment, seeds, poll=poll)
    else:
        arrays, episodes = replay
        vec = DummyVecEnv([lambda rank=rank, episode=episode: ArchivedWorker(rank, arrays, episode, poll)
                           for rank, episode in enumerate(episodes)])
    try:
        yield seeds, vec, VecCheckNan(vec, raise_exception=True, warn_once=False)
    except BaseException:
        if isinstance(vec, TrainingSubprocVecEnv):
            vec.close(abort=True)
        else:
            vec.close()
        raise
    else:
        vec.close()


def verify_evaluation(model, checkpoint, vec, poll):
    before, random_before = model_state(model), rng_state()
    mode, cursors, episodes = model.policy.training, vec.get_attr("cursor"), vec.get_attr("domain_episode")
    domain_counts = vec.get_attr("domain_counts")
    def collection_state():
        return {"last_observation": fingerprint(model._last_obs), "starts": fingerprint(model._last_episode_starts),
                "buffer": {name: fingerprint(getattr(model.rollout_buffer, name)) for name in BUFFER_FIELDS}}
    collected = collection_state()
    settings = replace(checkpoint.experiment.environment, horizon_s=0.20)
    short = replace(checkpoint.experiment, environment=settings)
    for count in sorted({1, short.evaluation_workers}):
        result = evaluate_development(model.policy, checkpoint.config, replace(short, evaluation_workers=count),
                                      checkpoint.encoder, poll)
        assert model_state(model) == before, "A avaliação alterou política, Adam ou contadores"
        assert model.policy.training == mode and vec.get_attr("cursor") == cursors
        assert vec.get_attr("domain_episode") == episodes and vec.get_attr("domain_counts") == domain_counts
        assert collection_state() == collected
        assert_same_rng(random_before, rng_state())
        assert result["seeds"] == list(short.seeds.development)
    return {"passed": True, "workers": sorted({1, short.evaluation_workers}), "horizon_s": settings.horizon_s,
            "seeds": list(short.seeds.development), "torch_python_numpy_rng_preserved": True, "worker_cursors": cursors}


def publish_copy(model, checkpoint, seeds, scratch, thermal):
    files = checkpoint.manifest
    previous_dr = (files["training_execution"]["domain_randomization"]["counts"]
                   if checkpoint.experiment.domain_randomization is not None else None)
    logger = TrainingLog(scratch, files["scenario"], checkpoint.experiment, seeds, files["timesteps"], perf_counter(),
                         None, thermal, None, files.get("geometry_migration"), previous_domain_counts=previous_dr)
    logger.experiment_run = model.update_transfer
    journal = RunJournal(scratch)
    journal.set_status("starting")
    destination = scratch / "checkpoints" / f"step-{model.num_timesteps:08d}"
    logger._save(destination, model)
    journal.record_checkpoint({"checkpoint": destination.relative_to(scratch).as_posix(), "timesteps": model.num_timesteps,
                               "training_seconds": model.optimization_seconds, "transitions_per_second": 0,
                               "phase": "checkpoint", "summary": None})
    published = published_checkpoint(scratch, read_status(scratch), "latest")
    assert published == destination, "O monitor não aponta para o checkpoint concluído"
    return read_checkpoint(published)


def verify_resume(model, published, panel, scratch, poll):
    immutable = model_state(model)
    reference = load_checkpoint_model(published, sb3.PPO)
    assert model_state(reference) == immutable, "O round-trip do checkpoint mudou pesos ou Adam por nome"
    expected = policy_outputs(model.policy, panel, poll)
    for key, value in policy_outputs(reference.policy, panel, poll).items():
        np.testing.assert_array_equal(value, expected[key], err_msg=f"Round-trip {key}")

    with workers(published, poll) as (seeds, vec, wrap):
        assert tuple(vec.get_attr("cursor")) == seeds.cursors
        resumed = _declared_model(wrap, published.experiment, published, deepcopy(published.manifest["experiment_run"]), True)
        assert model_state(resumed) == immutable and resumed._last_obs is None and not resumed.rollout_buffer.full
        wrap.reset()
        assert tuple(vec.get_attr("cursor")) == tuple(cursor + 1 for cursor in seeds.cursors)

    # Prova somente o próximo passo do Adam, com o mesmo gradiente gravado e sem avanço de episódio.
    saved = {name: p.grad.detach().clone() if p.grad is not None else None for name, p in model.policy.named_parameters()}
    for peer in (model, resumed):
        poll()
        peer.policy.optimizer.zero_grad()
        for name, p in peer.policy.named_parameters():
            p.grad = None if saved[name] is None else saved[name].clone()
        peer.policy.optimizer.step()
    assert model_state(model) == model_state(resumed), "Primeiro Adam com gradiente idêntico após a retomada"
    assert adam_steps(resumed) == immutable["adam_steps"] + 1
    return {"passed": True, "state": immutable, "schedule_lr": float(resumed.lr_schedule(1.0)),
            "next_adam_step_identical": True, "seed_cursors": list(seeds.cursors),
            "scratch_checkpoint": published.directory.relative_to(scratch).as_posix(),
            "scratch_model_sha256": published.manifest["model_sha256"]}


def audit_checkpoint(path, destination, thermal, progress, archive=None):
    checkpoint = read_checkpoint(path)
    exp, files = checkpoint.experiment, checkpoint.manifest
    ppo = exp.ppo
    if checkpoint.encoder.version != OBSTACLE_ENCODER_VERSION or not exp.domain_randomization or not exp.training_window_transitions:
        raise ValueError("Selecione um checkpoint V4 com DR e metadados de coleta por worker")
    run = deepcopy(files["experiment_run"])
    remaining = run["target_step"] - files["timesteps"]
    if remaining < ppo.rollout_steps:
        raise ValueError("O checkpoint precisa preceder o alvo congelado por pelo menos um rollout")
    started = perf_counter()
    destination.mkdir()
    replay = None
    if archive is not None:
        arrays, collection, previous_updates, archive_hashes = read_archived_rollout(archive, checkpoint, thermal.poll)
        replay = arrays, collection["episodes"]
    collection_path = (archive or destination) / "collection.json"
    rollout_file = (archive or destination) / "rollout.npz"
    updates_file = destination / "updates.json"
    artifacts = {"collection.json": str(collection_path), "rollout.npz": str(rollout_file)}
    with TemporaryDirectory(prefix="scratch-", dir=destination) as temporary:
        scratch = Path(temporary)
        with workers(checkpoint, thermal.poll, replay) as (seeds, vec, wrap):
            local = _declared_model(wrap, exp, checkpoint, run, True)
            collected_from = model_state(local)
            local.set_logger(configure(str(scratch / "timed-sb3"), []))
            tape = RolloutCapture(vec, thermal.poll) if archive is None else None
            total, callback = local._setup_learn(remaining, callback=tape, reset_num_timesteps=False)
            callback.on_training_start({}, {})
            if not local.collect_rollouts(wrap, callback, local.rollout_buffer, local.n_steps):
                raise RuntimeError("A coleta terminou antes de completar um rollout")
            callback.on_training_end()
            local._update_current_progress_remaining(local.num_timesteps, total)
            if archive is None:
                arrays, collection = verify_rollout(local, tape, checkpoint.encoder, exp.environment, thermal.poll)
                with rollout_file.open("xb") as stream:
                    np.savez(stream, **arrays)
                collection["raw_file"] = {"path": rollout_file.name, "sha256": _file_digest(rollout_file)}
                collection["fingerprints"] = {name: fingerprint(value) for name, value in arrays.items()}
                collection["starting_state"] = {
                    "timesteps": files["timesteps"], "policy_seed": ppo.policy_seed,
                    "seed_origin_cursor": seeds.origin, "worker_episode_cursors": list(seeds.cursors),
                }
                collection["seconds"] = perf_counter() - started
                atomic_json(collection_path, collection)
            else:
                for name in BUFFER_FIELDS:
                    np.testing.assert_array_equal(getattr(local.rollout_buffer, name), arrays[name], err_msg=name)
            if collection["transitions"] != ppo.rollout_steps or local.num_timesteps - files["timesteps"] != ppo.rollout_steps:
                raise AssertionError("O piloto avançou uma quantidade inesperada de transições")
            assert model_state(local) == {**collected_from, "timesteps": local.num_timesteps}, "A coleta alterou a rede ou o Adam"
            panel = arrays["observations"].reshape(-1, *checkpoint.encoder.shape)[:16].copy()
            reused = {"directory": str(archive), "sha256": archive_hashes} if archive is not None else None
            progress("updates", timesteps=files["timesteps"], artifacts=artifacts,
                     transitions_by_domain=collection["transitions_by_domain"], reused_rollout=reused)
            del arrays, tape
            rng = rng_state()
            reference = load_checkpoint_model(checkpoint, sb3.PPO)
            restore_rng(rng)
            result = compare_updates(local, reference, checkpoint, scratch, thermal.poll)
            result["updates"] = update_counts(local, run, check_tensors=True)
            atomic_json(updates_file, result)
            artifacts = {**artifacts, "updates.json": str(updates_file)}
            progress("archive_comparison" if archive is not None else "evaluation",
                     identical=result["identical"], first_difference=result["first_difference"],
                     adam_steps_compared=len(result["local_steps"]), gradient_summary=result["summary"],
                     artifacts=artifacts)
            if archive is not None:
                verify_archived_updates(previous_updates, result)
                progress("evaluation", archived_updates_reproduced=True)
            del reference
            evaluation = verify_evaluation(local, checkpoint, vec, thermal.poll)
            progress("publication", evaluation=evaluation)
            published = publish_copy(local, checkpoint, seeds, scratch, thermal)
            progress("resume", publication={"passed": True, "timesteps": published.manifest["timesteps"],
                                           "model_sha256": published.manifest["model_sha256"]})
        resumed = verify_resume(local, published, panel, scratch, thermal.poll)
    progress("complete", resume=resumed)


def audit_with_progress(path, output, thermal, report, archive=None):
    record = {"checkpoint": str(path), "status": "running", "artifacts": {}}
    report["checkpoints"].append(record)
    started = perf_counter()

    def progress(stage, **fields):
        record.update(stage=stage, **fields)
        atomic_json(output / "results.json", report)

    try:
        progress("collection")
        audit_checkpoint(path, output / path.name, thermal, progress, archive)
        record["status"] = "completed"
    except (ThermalStop, KeyboardInterrupt):
        record["status"] = "interrupted"
        raise
    except Exception:
        record["status"] = "failed"
        raise
    finally:
        record["wall_seconds"] = perf_counter() - started
        atomic_json(output / "results.json", report)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", help="Diretório de checkpoint V4, repetível")
    parser.add_argument("--reuse-rollout", type=Path, help="Pasta step-* de uma coleta arquivada sem término de episódios")
    parser.add_argument("--output", type=Path, required=True, help="Novo diretório de resultados")
    parser.add_argument("--project", type=Path, default=Path("../../.."), help="Raiz compartilhada para lock e sensor")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    if sb3.__version__ != "2.7.1" or args.no_thermal_monitor:
        parser.error("A bancada exige SB3 2.7.1 e proteção térmica estrita")
    project = args.project.resolve()
    args.require_thermal = True
    args.hwinfo_csv = args.hwinfo_csv or project / DEFAULT_HWINFO_CSV
    thermal = thermal_from_args(args)
    paths = [p.resolve() for p in args.checkpoint or DEFAULT_CHECKPOINTS]
    output = args.output.resolve()
    archive = args.reuse_rollout.resolve() if args.reuse_rollout else None
    if any(output.is_relative_to(p.parent.parent) for p in paths) or len({p.name for p in paths}) != len(paths):
        parser.error("Use um destino fora das runs originais e checkpoints com nomes distintos")
    if archive is not None and (archive.name not in {p.name for p in paths} or output.is_relative_to(archive.parent)):
        parser.error("Selecione uma coleta de um dos checkpoints e use um novo destino fora da execução arquivada")
    sources = [p / name for p in paths for name in ("manifest.json", "model.zip")]
    hashes = {str(p): _file_digest(p) for p in sources}
    report = {"format_version": 1, "versions": runtime_versions(), "source_sha256": hashes, "checkpoints": []}
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with writer_lock(project / "runs/rl-fresh-training"):
        thermal.poll()
        output.mkdir(parents=True, exist_ok=False)
        report["status"] = "running"
        try:
            for path in paths:
                record = audit_with_progress(path, output, thermal, report,
                                             archive if archive is not None and archive.name == path.name else None)
                print(f"{path.name} | {record['adam_steps_compared']} passos comparados | igualdade {record['identical']}", flush=True)
            report["status"] = "equivalent" if all(r["identical"] for r in report["checkpoints"]) else "diverged"
        except (ThermalStop, KeyboardInterrupt) as exc:
            report.update(status="interrupted", error=type(exc).__name__, reason=str(exc))
            raise
        except Exception as exc:
            report.update(status="failed", error=type(exc).__name__, reason=str(exc))
            raise
        finally:
            report["thermal"] = thermal.summary()
            report["sources_unchanged"] = {str(p): _file_digest(p) for p in sources} == hashes
            atomic_json(output / "results.json", report)
            if not report["sources_unchanged"]:
                raise RuntimeError("Um artefato de origem divergiu durante a leitura")
    return int(report["status"] != "equivalent")


if __name__ == "__main__":
    raise SystemExit(main())
