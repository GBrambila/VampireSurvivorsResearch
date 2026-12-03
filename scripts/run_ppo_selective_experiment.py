"""Executa sequencialmente os braços de atualização integral e de cabeça fixa."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

from vs_sim.research.performance import limit_numeric_threads

if __name__ == "__main__":
    limit_numeric_threads()

import numpy as np
import torch
from stable_baselines3 import PPO

from vs_sim.research.checkpoint import _file_digest, load_checkpoint_model, load_policy, read_checkpoint, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.evaluate import INDEPENDENT_SEEDS
from vs_sim.research.monitoring import RunJournal, atomic_json, published_checkpoint, read_status, writer_lock
from vs_sim.research.policy_panel import preserve_training_rng
from vs_sim.research.stability import effective_ppo
from vs_sim.research.thermal import DEFAULT_HWINFO_CSV, ThermalStop, add_thermal_arguments, thermal_from_args
from vs_sim.research.train import TrainingLog, _graceful_stop
from vs_sim.research.training_env import WorkerSeeds
from vs_sim.research.training_windows import TrainingWindows

from .confirm_ppo_hybrids import REPLAY_KEYS, add_exposure, episode_id, episode_scalars, paired_summary
from .diagnose_ppo_policy_comparison import EVALUATIONS, RUN
from .diagnose_ppo_update_equivalence import BUFFER_FIELDS, workers
from .ppo_behavior_replay import play_episode
from .ppo_confirmation_common import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, collect, descriptive, interval, read_json,
                                      require_partitions, run_workers, start_worker)
from .ppo_observation_panel import REFERENCE
from .ppo_selective_updates import ObservedPPO, UpdateObserver, training_state
from .ppo_update_trace import fingerprint


ROLLOUTS = 41
TRANSITIONS = 83_968
SEEDS = tuple(range(42_001, 42_021))
ARMS = ("A", "B")
SAMPLES = ("origin", *ARMS)


def checkpoint_dir(run, step):
    return run / "checkpoints" / f"step-{step:08d}"


def file_hashes(*paths):
    return {str(path): _file_digest(path) for path in paths}


def define(checkpoint, archived_evaluation):
    files = checkpoint.manifest
    experiment = checkpoint.experiment
    archive = read_json(archived_evaluation)
    settings = EpisodeSettings.from_dict(archive["settings"])
    require_partitions({"origin": checkpoint}, SEEDS)
    if (checkpoint.encoder.version != 4 or experiment.domain_randomization is None
            or experiment.ppo.rollout_steps * ROLLOUTS != TRANSITIONS
            or tuple(archive["seeds"]) != INDEPENDENT_SEEDS or set(SEEDS).intersection(INDEPENDENT_SEEDS)
            or archive["split"] != "independent" or archive["inference"] != "both"
            or archive["stochastic_seed_source"] != "episode_seed"
            or archive["scenario_sha256"] != files["scenario_sha256"]
            or archive["checkpoint_model_sha256"] != files["model_sha256"]
            or archive["checkpoint_manifest_sha256"] != _file_digest(checkpoint.directory / "manifest.json")
            or replace(settings, reward=experiment.environment.reward) != experiment.environment):
        raise ValueError("A origem diverge do protocolo de aprendizado seletivo")
    seeds = WorkerSeeds.restore(experiment.ppo.n_envs, files)
    plan = {"format_version": 1, "origin": str(checkpoint.directory), "parent_timesteps": files["timesteps"],
            "target_step": files["timesteps"] + TRANSITIONS, "new_rollouts": ROLLOUTS, "new_transitions": TRANSITIONS,
            "source_sha256": file_hashes(checkpoint.directory / "manifest.json", checkpoint.model_path, archived_evaluation),
            "source_experiment": files["experiment"], "starting_worker_seeds": asdict(seeds),
            "scenario_sha256": files["scenario_sha256"], "encoder_version": checkpoint.encoder.version,
            "arms": {"A": {"freeze": []}, "B": {"freeze": ["mlp_extractor.policy_net", "action_net"]}},
            "evaluation": {"seeds": SEEDS, "reserved_unused": experiment.seeds.evaluation, "settings": asdict(settings),
                           "modes": tuple(INFERENCE_KEYS), "physics": "nominal", "stochastic_seed_source": "episode_seed"},
            "runtime": runtime_versions()}
    return json.loads(json.dumps(plan)), settings


class ArmLog(TrainingLog):
    def __init__(self, *args, journal, stop_requested, matching_rollout=None):
        super().__init__(*args)
        self.journal, self.stop_requested = journal, stop_requested
        self.matching_rollout = matching_rollout
        self.first_rollout = None

    def _continue_rollout(self):
        return not self.stop_requested() and super()._continue_rollout()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if self.first_rollout is None:
            self.first_rollout = {key: fingerprint(getattr(self.model.rollout_buffer, key)) for key in BUFFER_FIELDS}
            if self.matching_rollout is not None and self.first_rollout != self.matching_rollout:
                raise ValueError("O primeiro rollout divergiu antes da intervenção")
            atomic_json(self.output / "first-rollout.json", self.first_rollout)

    def execution(self, model):
        return {**super().execution(model), "effective_ppo": model.effective_ppo,
                "adam_steps_by_component": model.observer.verify(model)}

    def save(self):
        path = self.output / "checkpoints" / f"step-{self.model.num_timesteps:08d}"
        self._save(path, self.model, training_progress={"collection_windows": self.windows.publication()})
        seconds = perf_counter() - self.started
        step = self.model.num_timesteps
        self.journal.record_checkpoint({"checkpoint": path.relative_to(self.output).as_posix(), "timesteps": step,
                                        "new_transitions": step - self.initial_step, "training_seconds": seconds,
                                        "transitions_per_second": (step - self.initial_step) / seconds,
                                        "phase": "checkpoint", "summary": None})
        if published_checkpoint(self.output, read_status(self.output), "latest") != path:
            raise ValueError("O monitor divergiu do checkpoint publicado")
        print(f"{self.output.name} | checkpoint {step} (+{step - self.initial_step})", flush=True)
        return path


def train_arm(arm, output, checkpoint, plan, plan_sha, source_state, thermal, matching_rollout, *,
              model_type=ObservedPPO, log_type=ArmLog, make_observer=None, kind="selective_updates_v1"):
    source = checkpoint.manifest
    exp = checkpoint.experiment
    ppo = exp.ppo
    experiment = replace(exp, ppo=replace(ppo, transitions=TRANSITIONS))
    metadata = {"format_version": 1, "kind": kind, "name": arm, "transfer": "preserve",
                "plan_sha256": plan_sha, "parent_checkpoint": plan["origin"], "parent_timesteps": source["timesteps"],
                "parent_model_sha256": source["model_sha256"], "parent_manifest_sha256": plan["source_sha256"][
                    str(checkpoint.directory / "manifest.json")], "parent_seed_cursor": source["training_seed_cursor"],
                "new_transitions_budget": TRANSITIONS, "target_step": plan["target_step"],
                "initial_model_state": source_state, "intervention": plan["arms"][arm]}
    output.mkdir()
    started = perf_counter()
    with writer_lock(output), _graceful_stop() as stop:
        journal = RunJournal(output)
        journal.set_status("starting")
        try:
            with workers(checkpoint, thermal.poll) as (seeds, vec, wrapped), \
                    (output / "updates.jsonl").open("x", encoding="utf-8") as log:
                model = load_checkpoint_model(checkpoint, model_type, env=wrapped, force_reset=True)
                model.effective_ppo = effective_ppo(model, ppo)
                if (training_state(model) != source_state or model.seed != ppo.policy_seed
                        or tuple(vec.get_attr("cursor")) != seeds.cursors):
                    raise ValueError("A retomada alterou o estado inicial de um braço")
                model.collection_seconds = model.optimization_seconds = 0.0

                def record(row):
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()

                model.observer = (UpdateObserver(model, arm == "B", thermal.poll, record) if make_observer is None
                                  else make_observer(model, thermal.poll, record))
                callback = log_type(output, source["scenario"], experiment, seeds, source["timesteps"], perf_counter(),
                                    None, thermal, None, source.get("geometry_migration"), journal=journal,
                                    stop_requested=stop, matching_rollout=matching_rollout)
                callback.experiment_run = metadata
                callback.windows = TrainingWindows(checkpoint.config.waves, ppo.n_envs, exp.training_window_transitions, 0)
                callback.init_callback(model)
                callback.save()
                journal.set_status("training")
                model.learn(total_timesteps=TRANSITIONS, reset_num_timesteps=False, callback=callback)
                if stop() and model.num_timesteps < plan["target_step"]:
                    raise InterruptedError("Treinamento interrompido pelo operador")
                steps = ROLLOUTS * ppo.epochs * (ppo.rollout_steps // ppo.batch_size)
                if (model.num_timesteps != plan["target_step"] or model.observer.completed != steps
                        or model._n_updates != source_state["ppo_epochs"] + ROLLOUTS * ppo.epochs):
                    raise ValueError("O braço encerrou fora do orçamento de rollouts completos")
                last = training_state(model)
                adam_counts = model.observer.verify(model)
                path = callback.save()
                with preserve_training_rng():
                    published = read_checkpoint(path)
                    loaded = load_checkpoint_model(published, PPO)
                    if (training_state(loaded) != last
                            or published.manifest["training_execution"]["adam_steps_by_component"] != adam_counts):
                        raise ValueError("O checkpoint final diverge do estado treinado")
                    del loaded
                report = {"arm": arm, "plan_sha256": plan_sha, "checkpoint": str(path), "checkpoint_files_sha256":
                          file_hashes(path / "manifest.json", path / "model.zip"), "first_rollout": callback.first_rollout,
                          "initial": source_state, "final": last, "frozen": model.observer.frozen_identity,
                          "final_weights_delta": model.observer.final_weight_delta(),
                          "steps": steps, "rollouts": ROLLOUTS, "training_seconds": perf_counter() - callback.started,
                          "wall_seconds": perf_counter() - started, "collection_seconds": model.collection_seconds,
                          "optimization_seconds": model.optimization_seconds, "execution": callback.execution(model),
                          "checkpoints": callback.checkpoints, "thermal": thermal.summary()}
            atomic_json(output / "training.json", report)
            journal.set_status("completed", "transition_budget")
            return report
        except (KeyboardInterrupt, InterruptedError, ThermalStop) as exc:
            journal.set_status("interrupted", str(exc))
            raise
        except Exception as exc:
            journal.set_status("failed", str(exc))
            raise


_evaluation = None


def init_evaluation(paths, settings, stop):
    global _evaluation
    start_worker()
    _evaluation = ({name: load_policy(path) for name, path in paths.items()}, settings, stop)


def measure(task):
    models, settings, stop = _evaluation
    mode, seed, sample = task.split("/")
    seed = int(seed)
    model = models[sample]

    def poll():
        if stop.is_set():
            raise InterruptedError("Avaliação interrompida")

    started = perf_counter()
    actual, _ = play_episode(model.model.policy, model.config, settings, model.checkpoint.encoder, seed, mode, poll)
    waves = [(wave.start, wave.end) for wave in model.config.waves]
    row = add_exposure({key: actual[key] for key in REPLAY_KEYS}, actual["defense"]["actions"], waves, settings.horizon_s)
    return {**row, "id": task, "mode": mode, "seed": seed, "sample": sample,
            "measurement_seconds": perf_counter() - started}


def summarize(rows, seeds=SEEDS, *, samples=SAMPLES, contrasts=(("A", "B"), ("origin", "A"), ("origin", "B"))):
    table = {row["id"]: episode_scalars(row) for row in rows}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    modes = {}
    for mode in INFERENCE_KEYS:
        by_sample = {sample: [table[episode_id(mode, seed, sample)] for seed in seeds] for sample in samples}
        fields = tuple(by_sample[samples[0]][0])
        vectors = {sample: {key: np.asarray([row[key] for row in entries], dtype=np.float64) for key in fields}
                   for sample, entries in by_sample.items()}
        draws = rng.integers(0, len(seeds), (BOOTSTRAP_DRAWS, len(seeds)))
        survival_quantiles = {}
        for before, after in contrasts:
            x, y = (vectors[sample]["time_s"] for sample in (before, after))
            survival_quantiles[f"{after}-{before}"] = {
                label: {"delta": float(np.quantile(y, q) - np.quantile(x, q)),
                        "ci95": interval(np.quantile(y[draws], q, axis=1) - np.quantile(x[draws], q, axis=1))}
                for label, q in (("p10", 0.1), ("median", 0.5))}
        modes[mode] = {"metrics": {sample: {key: descriptive(values[np.isfinite(values)]) for key, values in block.items()}
                                   for sample, block in vectors.items()},
                       "paired": {f"{b}-{a}": {key: paired_summary(vectors[b][key] - vectors[a][key], draws)
                                               for key in fields} for a, b in contrasts},
                       "survival_quantile_deltas": survival_quantiles}
    return {"seeds": list(seeds), "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "paired_episode_seed"},
            "modes": modes}


def execute(args, thermal):
    origin = read_checkpoint(checkpoint_dir(args.run, REFERENCE))
    plan, settings = define(origin, args.evaluations / f"step-{REFERENCE:08d}.json")
    plan_path = args.output / "plan.json"
    thermal.poll()
    if args.evaluate_only:
        if read_json(plan_path) != plan:
            raise ValueError("A avaliação exige o plano original da execução")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
    digest = _file_digest(plan_path)
    with writer_lock(args.output):
        overall = {"status": "running", "plan_sha256": digest, "arms": {}, "source_sha256": plan["source_sha256"]}
        try:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(origin.manifest["training_execution"]["torch_interop_threads"])
            torch.use_deterministic_algorithms(True)
            source_state = training_state(load_checkpoint_model(origin, PPO))
            completed = {}
            paths = {"origin": origin.directory}
            for arm in ARMS:
                thermal.poll()
                directory = args.output / arm
                matching = completed["A"]["first_rollout"] if arm == "B" else None
                result = (read_json(directory / "training.json") if args.evaluate_only else
                          train_arm(arm, directory, origin, plan, digest, source_state, thermal, matching))
                paths[arm] = published_checkpoint(directory, read_status(directory), "latest")
                if (result["plan_sha256"] != digest or result["initial"] != source_state
                        or result["final"]["timesteps"] != plan["target_step"] or paths[arm] != Path(result["checkpoint"])
                        or result["checkpoint_files_sha256"] != file_hashes(paths[arm] / "manifest.json", paths[arm] / "model.zip")
                        or (matching is not None and result["first_rollout"] != matching)):
                    raise ValueError("Um braço diverge do plano ou do seu checkpoint final")
                completed[arm] = result
                overall["arms"][arm] = str(directory / "training.json")
                atomic_json(args.output / "results.json", overall)
            hashes = {**plan["source_sha256"], **completed["A"]["checkpoint_files_sha256"],
                      **completed["B"]["checkpoint_files_sha256"]}
            evaluate = argparse.Namespace(**{**vars(args), "output": args.output / "evaluation"})
            tasks = {episode_id(mode, seed, sample) for mode in INFERENCE_KEYS for seed in SEEDS for sample in SAMPLES}
            protocol = {**plan["evaluation"], "experiment_plan_sha256": digest, "source_sha256": hashes}
            collect(evaluate, thermal, protocol, tasks,
                    lambda pending: closing(run_workers(sorted(pending), measure, init_evaluation, (paths, settings),
                                                        args.jobs, thermal.poll)), summarize)
            overall.update(status="completed", evaluation=str(evaluate.output / "results.json"))
        except (KeyboardInterrupt, InterruptedError, ThermalStop) as exc:
            overall.update(status="interrupted", error=str(exc))
            raise
        except Exception as exc:
            overall.update(status="failed", error=str(exc))
            raise
        finally:
            unchanged = all(Path(path).is_file() and _file_digest(Path(path)) == value
                            for path, value in plan["source_sha256"].items())
            overall.update(sources_unchanged=unchanged, thermal=thermal.summary(), thermal_source=str(thermal.source))
            if not unchanged:
                overall.update(status="failed", error="A origem foi alterada durante a execução")
            atomic_json(args.output / "results.json", overall)
        if not unchanged:
            raise ValueError("A origem foi alterada durante a execução")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("../../.."))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--evaluations", type=Path, default=EVALUATIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4, 6), default=6)
    parser.add_argument("--evaluate-only", action="store_true", help="Reutiliza somente os dois braços concluídos")
    add_thermal_arguments(parser)
    args = parser.parse_args()
    for attr in ("project", "run", "evaluations", "output"):
        setattr(args, attr, getattr(args, attr).resolve())
    if (args.no_thermal_monitor or not all(path.is_relative_to(args.project) for path in (args.run, args.evaluations, args.output))
            or any(args.output.is_relative_to(path) for path in (args.run, args.evaluations))):
        parser.error("Use proteção térmica estrita e um destino no projeto separado das origens")
    args.require_thermal = True
    args.hwinfo_csv = args.hwinfo_csv or args.project / DEFAULT_HWINFO_CSV
    thermal = thermal_from_args(args)
    with writer_lock(args.project / "runs/rl-fresh-training"), writer_lock(args.run):
        thermal.poll()
        execute(args, thermal)


if __name__ == "__main__":
    main()
