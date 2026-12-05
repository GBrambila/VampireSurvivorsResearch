
"""Braços PPO congelados no plano e retomáveis em fronteiras de rollout."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import random
from time import perf_counter, time_ns
import zlib

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecCheckNan

from vs_sim.research.checkpoint import CONTINUATION_FILE, _file_digest, load_checkpoint_model, read_checkpoint
from vs_sim.research.monitoring import RunJournal, atomic_json, checkpoint_history, read_status, writer_lock
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.stability import effective_ppo
from vs_sim.research.thermal import ThermalStop
from vs_sim.research.train import _graceful_stop
from vs_sim.research.training_env import TrainingSubprocVecEnv, WorkerSeeds, training_env
from vs_sim.research.training_windows import TrainingWindows

from .ppo_clipping_updates import ClippingLog, ClippingObserver, ClippingPPO
from .ppo_confirmation_common import read_json
from .ppo_selective_updates import training_state
from .run_ppo_selective_experiment import checkpoint_dir, file_hashes


ROLLOUTS = 256
PREFIX = 41
CADENCE = tuple(sorted({*range(0, ROLLOUTS + 1, 8), PREFIX}))
ARMS = {
    "A1": {"stream": 7123, "clip_mode": "global", "actor_critic_limits": None},
    "A2": {"stream": 7124, "clip_mode": "global", "actor_critic_limits": None},
    "B1": {"stream": 7123, "clip_mode": "independent", "actor_critic_limits": {"actor": .15, "critic": .5}},
    "B2": {"stream": 7124, "clip_mode": "independent", "actor_critic_limits": {"actor": .15, "critic": .5}},
}
KIND = "progressive_clipping_v1"


def json_value(data):
    return json.loads(json.dumps(data, allow_nan=False))


def rng_state():
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state().numpy()


def restore_rng(state):
    python, numpy, pytorch = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.random.set_rng_state(torch.from_numpy(pytorch))


class ContinuationEnv(gym.Wrapper):
    """Captura o Monitor e o ambiente sem alterar as operações de coleta."""

    def continuation_state(self):
        return pickle.dumps((self.env, rng_state()), protocol=5)

    def restore_continuation(self, payload):
        env, state = pickle.loads(payload)
        seeded = env.env
        current = self.env.env
        for key in ("rank", "origin", "partition", "plan", "domain"):
            if getattr(seeded, key) != getattr(current, key):
                raise ValueError("Worker incompatível com o estado de continuidade")
        self.env = env
        restore_rng(state)
        return self.unwrapped.encoder.encode(self.unwrapped.episode.observe())


@contextmanager
def resumed_workers(checkpoint, poll, *, wrapper=ContinuationEnv):
    seeds = WorkerSeeds.restore(checkpoint.experiment.ppo.n_envs, checkpoint.manifest)
    poll()
    vec = training_env(checkpoint.config, checkpoint.experiment, seeds, poll=poll, wrapper=wrapper)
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


class ProgressivePPO(ClippingPPO):
    after_update = None

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "after_update"]

    def train(self):
        super().train()
        if self.after_update is not None:
            self.after_update()


def expected_state(plan, step):
    n = (step - plan["parent_timesteps"]) // plan["rollout_transitions"]
    initial = plan["initial"]
    return {"timesteps": step, "ppo_epochs": initial["ppo_epochs"] + n * plan["epochs"],
            "adam_steps_by_component": {key: count + n * plan["minibatches"]
                                        for key, count in initial["adam_steps_by_component"].items()}}


def read_update_prefix(path, publication, plan):
    if publication is None:
        return b""
    raw = path.read_bytes()
    end = publication["updates_bytes"]
    prefix = raw[:end]
    if len(prefix) != end or sha256(prefix).hexdigest() != publication["updates_sha256"]:
        raise ValueError(f"Log de atualização diverge do checkpoint em {path}")
    rows = [json.loads(line) for line in prefix.splitlines()]
    if len(rows) != publication["rollout"]:
        raise ValueError("Quantidade de linhas diverge da publicação")
    for i, row in enumerate(rows, 1):
        step = plan["parent_timesteps"] + i * plan["rollout_transitions"]
        state = expected_state(plan, step)
        if (any(row[key] != state[key] for key in state)
                or row["frozen_invariant_checked"]
                or [item["minibatch"] for item in row["minibatches"]] != list(range(1, plan["minibatches"] + 1))):
            raise ValueError(f"Atualização incompatível no rollout {i}")
    return prefix


def save_unpublished_log(path, committed):
    """Mantém a cauda interrompida para auditoria e repõe o limite do checkpoint."""
    if not path.exists():
        if committed:
            raise ValueError("Log do checkpoint ausente")
        return
    raw = path.read_bytes()
    if raw[:len(committed)] != committed:
        raise ValueError("O log mudou desde a verificação")
    if tail := raw[len(committed):]:
        archive = path.parent / f"updates-unpublished-{time_ns()}.jsonl"
        with archive.open("xb") as stream:
            stream.write(tail)
        with path.open("r+b") as stream:
            stream.truncate(len(committed))


def has_attempt(run):
    return run.is_dir() and any(path.name != ".writer.lock" for path in run.iterdir())


def verified_checkpoints(run, arm, plan, digest, poll):
    """Reconhece somente um prefixo contíguo das publicações oficiais."""
    parent, stride = plan["parent_timesteps"], plan["rollout_transitions"]
    expected = [checkpoint_dir(run, parent + rollout * stride) for rollout in plan["publications"]]
    folder = run / "checkpoints"
    paths = sorted(folder.glob("step-*")) if folder.is_dir() else []
    if paths != expected[:len(paths)]:
        raise ValueError(f"Histórico fora da cadência em {run}")
    verified = []
    for path, rollout in zip(paths, plan["publications"]):
        poll()
        checkpoint = read_checkpoint(path)
        meta = checkpoint.manifest["experiment_run"]
        progress = checkpoint.manifest["training_progress"]["progressive"]
        state = expected_state(plan, parent + rollout * stride)
        if ("continuation_sha256" not in checkpoint.manifest
                or checkpoint.manifest["timesteps"] != state["timesteps"]
                or checkpoint.manifest["experiment"] != plan["experiment"]
                or checkpoint.manifest["scenario_sha256"] != plan["scenario_sha256"]
                or checkpoint.manifest["training_execution"]["adam_steps_by_component"] != state["adam_steps_by_component"]
                or checkpoint.manifest["training_execution"]["effective_ppo"] != plan["effective_ppo"]
                or meta != arm_metadata(arm, plan, digest)
                or progress["rollout"] != rollout
                or progress["reference"]["checkpoint"] != path.relative_to(run).as_posix()
                or any(progress["state"][key] != value for key, value in state.items())):
            raise ValueError(f"Publicação incompatível com o plano em {path}")
        prefix = progress.get("prefix")
        if rollout >= PREFIX and arm in plan["pilots"]:
            if not prefix or prefix["pilot_state"] != plan["pilots"][arm]["final"]:
                raise ValueError(f"Verificação do prefixo ausente em {path}")
            if rollout == PREFIX and prefix["equivalent"] != (progress["state"] == prefix["pilot_state"]
                                                               and all(prefix["checks"].values())):
                raise ValueError(f"Prova de equivalência inconsistente em {path}")
        verified.append((checkpoint, progress))
    if (run / "monitor.json").is_file():
        latest = read_status(run)["latest"]
        if latest is not None and latest not in [progress["reference"] for _, progress in verified]:
            raise ValueError(f"Monitor aponta para uma publicação inválida em {run}")
    return verified


def arm_metadata(arm, plan, digest):
    parent = plan["parent_timesteps"]
    return {"format_version": 1, "kind": plan.get("kind", KIND), "name": arm, "transfer": "preserve",
            "plan_sha256": digest, "parent_checkpoint": plan["origin"], "parent_timesteps": parent,
            "parent_seed_cursor": plan["parent_seed_cursor"], "new_transitions_budget": plan["new_transitions"],
            "target_step": parent + plan["new_transitions"], "initial_checkpoint": f"checkpoints/step-{parent:08d}",
            "initial_model_state": plan["initial"], "intervention": plan["arms"][arm],
            "parent_model_sha256": plan["origin_sha256"]["model.zip"],
            "parent_manifest_sha256": plan["origin_sha256"]["manifest.json"]}


def verify_prefix(pilot, model, execution, first, thermal):
    thermal.poll()
    archived = read_checkpoint(Path(pilot["checkpoint"]))
    with preserve_training_rng():
        reference = load_checkpoint_model(archived, PPO, force_reset=False)
    prior = archived.manifest["training_execution"]
    checks = {"first_rollout": first == pilot["first_rollout"],
              "progress": pilot["final"] == training_state(reference) == training_state(model),
              "last_observations": np.array_equal(model._last_obs, reference._last_obs),
              "episode_starts": np.array_equal(model._last_episode_starts, reference._last_episode_starts),
              **{key: prior.get(key) == execution.get(key) for key in
                 ("worker_episode_cursors", "seed_origin_cursor", "seed_partition_history", "domain_randomization")}}
    return {"equivalent": all(checks.values()), "checks": checks,
            "pilot_state": pilot["final"], "pilot_checkpoint": pilot["checkpoint"]}


class ProgressiveLog(ClippingLog):
    def __init__(self, *args, arm, plan, digest, vec, updates, previous, show, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm, self.plan, self.digest = arm, plan, digest
        self.vec, self.updates, self.show = vec, updates, show
        self.last = previous
        self.prefix = previous.get("prefix") if previous is not None else None
        self.first_rollout = previous.get("first_rollout") if previous is not None else None
        self.elapsed_before = previous["reference"]["training_seconds"] if previous is not None else 0.0
        self.deadline -= self.elapsed_before

    def _on_training_start(self):
        if self.last is None:
            self.save()

    def _on_rollout_start(self):
        # A publicação pertence ao fim da atualização, antes da próxima coleta.
        self._poll_thermal()
        self.situations = []
        self.wave_ends = self.windows.ends

    def save(self):
        self._poll_thermal()
        step = self.model.num_timesteps
        rollout = (step - self.initial_step) // self.plan["rollout_transitions"]
        self.updates.flush()
        os.fsync(self.updates.fileno())
        state = training_state(self.model)
        if rollout == PREFIX and (pilot := self.plan["pilots"].get(self.arm)):
            self.prefix = verify_prefix(pilot, self.model, self.execution(self.model), self.first_rollout, self.thermal)
        elapsed = self.elapsed_before + perf_counter() - self.started
        path = checkpoint_dir(self.output, step)
        reference = {"checkpoint": path.relative_to(self.output).as_posix(), "timesteps": step,
                     "new_transitions": step - self.initial_step, "training_seconds": elapsed,
                     "transitions_per_second": (step - self.initial_step) / elapsed, "phase": "checkpoint", "summary": None}
        progress = {"rollout": rollout, "state": state, "reference": reference, "first_rollout": self.first_rollout,
                    "prefix": self.prefix, "updates_bytes": self.updates.tell(),
                    "updates_sha256": _file_digest(self.output / "updates.jsonl")}
        with preserve_training_rng():
            workers = self.vec.env_method("continuation_state")
            state = {"version": 1, "plan_sha256": self.digest, "arm": self.arm, "step": step,
                     "rng": rng_state(), "workers": workers, "windows": self.windows,
                     "reset_infos": self.vec.reset_infos,
                     "action_rng": None if self.model.observer.collection_rng is None
                     else self.model.observer.collection_rng.numpy()}
            payload = zlib.compress(pickle.dumps(state, protocol=5), level=1)
            self._save(path, self.model, continuation=payload,
                       training_progress={"progressive": progress, "collection_windows": self.windows.publication()})
            read_checkpoint(path)
        self.journal.record_checkpoint(reference)
        self.last = progress
        if rollout == PREFIX and self.prefix is not None:
            print(f"{self.arm} | prefixo 41 {'equivalente' if self.prefix['equivalent'] else 'divergente'}", flush=True)

    def updated(self):
        self._poll_thermal()
        rollout = (self.model.num_timesteps - self.initial_step) // self.plan["rollout_transitions"]
        if rollout in self.plan["publications"]:
            self.save()
        self.show(rollout, self.elapsed_before + perf_counter() - self.started, self.last["rollout"])


def restore_continuation(checkpoint, model, vec, log, observer):
    payload = (checkpoint.directory / CONTINUATION_FILE).read_bytes()
    if sha256(payload).hexdigest() != checkpoint.manifest["continuation_sha256"]:
        raise ValueError("Estado de continuidade mudou após a leitura")
    state = pickle.loads(zlib.decompress(payload))
    if ((state["version"], state["plan_sha256"], state["arm"], state["step"]) !=
            (1, log.digest, log.arm, model.num_timesteps) or len(state["workers"]) != model.n_envs
            or state["windows"].cursor != model.num_timesteps - log.initial_step
            or (state["action_rng"] is None) != (observer.collection_rng is None)):
        raise ValueError("Estado de continuidade incompatível com o checkpoint")
    observations = [vec.env_method("restore_continuation", data, indices=rank)[0]
                    for rank, data in enumerate(state["workers"])]
    if (not np.array_equal(np.stack(observations), model._last_obs)
            or model._last_episode_starts.shape != (model.n_envs,)
            or log.execution(model) != checkpoint.manifest["training_execution"]):
        raise ValueError("Os ambientes restaurados divergem da fronteira gravada")
    log.windows = state["windows"]
    vec.reset_infos = state["reset_infos"]
    if state["action_rng"] is not None:
        observer.collection_rng = torch.from_numpy(state["action_rng"])
    restore_rng(state["rng"])


def train_arm(run, arm, origin, plan, digest, thermal, show, *, model_type=ProgressivePPO,
              observer_type=ClippingObserver, log_type=ProgressiveLog, worker_type=ContinuationEnv):
    run.mkdir(exist_ok=True)
    with writer_lock(run), _graceful_stop() as stop:
        journal = RunJournal(run)
        publications = verified_checkpoints(run, arm, plan, digest, thermal.poll)
        last, previous = publications[-1] if publications else (origin, None)
        path = run / "updates.jsonl"
        committed = read_update_prefix(path, previous, plan)
        goal = plan["new_rollouts"]
        if previous is None and has_attempt(run):
            raise ValueError(f"{arm} já foi iniciado e não tem fronteira válida. Use --restart-arm {arm}.")
        if previous is not None:
            if "status" not in journal.state:
                journal.set_status("recovering")
            recovered = {path for path, _ in checkpoint_history(run, journal.state)}
            for cp, progress in publications:
                if cp.directory not in recovered:
                    journal.record_checkpoint(progress["reference"])
            if journal.state["latest"] != previous["reference"]:
                journal._publish(latest=previous["reference"])
            if previous["rollout"] == goal:
                with preserve_training_rng():
                    loaded = load_checkpoint_model(last, PPO)
                    if training_state(loaded) != previous["state"]:
                        raise ValueError(f"Pesos ou Adam do braço concluído {arm} são inválidos")
                journal.set_status("completed", "transition_budget")
                show(goal, previous["reference"]["training_seconds"], goal)
                print(f"{arm} | concluído e validado", flush=True)
                return
            print(f"{arm} | retomada exata do rollout {previous['rollout']}", flush=True)
        else:
            print(f"{arm} | início na origem {plan['parent_timesteps']}", flush=True)

        save_unpublished_log(path, committed)
        journal.set_status("starting")
        try:
            experiment = replace(origin.experiment, ppo=replace(origin.experiment.ppo,
                                                                 transitions=plan["new_transitions"]))
            treatment = plan["arms"][arm]
            sample_seed = None if treatment["stream"] == 7123 else treatment["stream"]
            with (resumed_workers(last, thermal.poll, wrapper=worker_type) as (seeds, vec, wrapped),
                  path.open("ab") as updates):
                model = load_checkpoint_model(last, model_type, env=wrapped, force_reset=previous is None)
                model.effective_ppo = json_value(effective_ppo(model, experiment.ppo))
                if model.effective_ppo != plan["effective_ppo"] or training_state(model) != (
                        previous["state"] if previous is not None else plan["initial"]):
                    raise ValueError("O PPO carregado diverge da publicação")
                if previous is None:
                    model.collection_seconds = model.optimization_seconds = 0.0

                def record(row):
                    updates.write((json.dumps(row, allow_nan=False) + "\n").encode("utf-8"))
                    updates.flush()

                def poll_update():
                    thermal.poll()
                    if stop():
                        raise InterruptedError("Parada solicitada durante a otimização")

                observer = model.observer = observer_type(
                    model, poll_update, record, mode=treatment["clip_mode"], collection_seed=sample_seed,
                    branch_max_norms=treatment["actor_critic_limits"], first_path=run / "first-minibatch.json")
                observer.initial_steps = plan["initial"]["adam_steps_by_component"]
                if previous is not None:
                    observer.completed = previous["rollout"] * plan["minibatches"]
                log = log_type(run, origin.manifest["scenario"], experiment, seeds, plan["parent_timesteps"],
                                     perf_counter(), None, thermal, None, origin.manifest.get("geometry_migration"),
                                     journal=journal, stop_requested=stop,
                                     matching_rollout=plan["pilots"].get(arm, {}).get("first_rollout"),
                                     arm=arm, plan=plan, digest=digest, vec=vec, updates=updates,
                                     previous=previous, show=show)
                log.experiment_run = arm_metadata(arm, plan, digest)
                model.after_update = log.updated
                if previous is None:
                    log.windows = TrainingWindows(origin.config.waves, model.n_envs,
                                                  experiment.training_window_transitions, 0)
                else:
                    restore_continuation(last, model, vec, log, observer)
                journal.set_status("training")
                target = plan["parent_timesteps"] + plan["new_transitions"]
                model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=False, callback=log)
                if model.num_timesteps != target or log.last is None or log.last["state"]["timesteps"] != target:
                    raise InterruptedError("Parada antes do alvo ou antes da publicação. Retome pelo último checkpoint.")
                observer.verify(model)
                with preserve_training_rng():
                    final = read_checkpoint(checkpoint_dir(run, target))
                    loaded = load_checkpoint_model(final, PPO)
                    if training_state(loaded) != training_state(model):
                        raise ValueError("Pesos ou Adam divergem após publicação")
                report = {"arm": arm, "plan_sha256": digest, "latest": log.last, "checkpoint": str(final.directory),
                          "checkpoint_files_sha256": file_hashes(final.model_path, final.directory / "manifest.json"),
                          "collection_seconds": model.collection_seconds, "optimization_seconds": model.optimization_seconds,
                          "thermal": thermal.summary()}
                atomic_json(run / "training.json", report)
            journal.set_status("completed", "transition_budget")
        except (KeyboardInterrupt, InterruptedError, ThermalStop) as exc:
            journal.set_status("interrupted", str(exc))
            raise
        except Exception as exc:
            journal.set_status("failed", str(exc))
            raise
        if stop():
            raise InterruptedError("Parada solicitada com o braço concluído.")
