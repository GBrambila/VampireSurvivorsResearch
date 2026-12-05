"""Checkpoint PPO com cenário, ações e especificação do encoder."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from errno import EEXIST
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from logging import getLogger
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import sleep
from typing import TypeVar

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import FlattenExtractor

from .. import __version__
from ..config import SCENARIO_FIDELITY_FIELDS, SimConfig, parse_config
from ..rl import ACTION_KEYS, Action, discrete_direction
from .architecture import DEFAULT_ARCHITECTURE, policy_options
from .domain_randomization import validate_domain_progress
from .encoder import Encoder
from .experiment import Experiment


CHECKPOINT_VERSION = 1
CONTINUATION_FILE = "continuation.pkl.zlib"
PPOType = TypeVar("PPOType", bound=PPO)
_RENAME_DELAYS = (0.05, 0.10, 0.20, 0.40, 0.80, 1.00)
_TRANSIENT_WINERRORS = {5, 32, 33}


def _actions() -> list[dict]:
    return [{"id": action.value, "name": action.name, "simulation_xy": list(discrete_direction(action)),
             "keys": list(ACTION_KEYS[action])} for action in Action]


def _scenario_digest(scenario: dict) -> str:
    payload = json.dumps(scenario, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def optimizer_sha256(model: PPO, *, ignore_lr: bool = False) -> str:
    """Hash estável dos grupos, opções, passos e momentos do otimizador."""
    digest = sha256()

    def update(value):
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
            update([str(array.dtype), list(array.shape)])
            digest.update(array.tobytes())
        elif isinstance(value, dict):
            update(sorted(value.items()))
        elif isinstance(value, (list, tuple)):
            digest.update(f"[{len(value)}]".encode())
            for entry in value:
                update(entry)
        else:
            digest.update(json.dumps(value).encode() + b"\n")

    state = model.policy.optimizer.state_dict()
    if ignore_lr:
        for group in state["param_groups"]:
            group.pop("lr")
    update(state)
    return digest.hexdigest()


def runtime_versions() -> dict:
    return {"python": platform.python_version(), "simulator": __version__,
            **{name: version(name) for name in ("numpy", "gymnasium", "torch", "stable-baselines3")}}


def _publish_directory(staged: Path, directory: Path) -> None:
    for attempt in range(len(_RENAME_DELAYS) + 1):
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(EEXIST, "Checkpoint já existe", directory)
        try:
            staged.rename(directory)
        except OSError as exc:
            if attempt == len(_RENAME_DELAYS) or getattr(exc, "winerror", None) not in _TRANSIENT_WINERRORS:
                raise
            sleep(_RENAME_DELAYS[attempt])
        else:
            if attempt:
                getLogger(__name__).warning("Checkpoint %s publicado após %d retentativa(s).", directory.name, attempt)
            return


def save_checkpoint(directory: Path, model: PPO, scenario: dict, experiment: Experiment,
                    seed_cursor: int, *, development_evaluation: dict | None = None,
                    reward_stage: dict | None = None, training_execution: dict | None = None,
                    parallelism_change: dict | None = None, geometry_migration: dict | None = None,
                    contact_transfer: dict | None = None, training_progress: dict | None = None,
                    experiment_run: dict | None = None, continuation: bytes | None = None) -> Path:
    encoder = experiment.encoder()
    if model.observation_space.shape != encoder.shape:
        raise ValueError("Espaço do modelo incompatível com o encoder do checkpoint")
    if encoder.defensive_geometry and (parse_config(scenario).contact_fidelity is None
            or model.policy_kwargs["features_extractor_kwargs"]["encoder_spec"] != encoder.specification()):
        raise ValueError("O checkpoint defensivo exige física corrigida e rede vinculada ao layout do encoder")
    if experiment.domain_randomization is not None:
        provenance = experiment_run or {}
        validate_domain_progress(experiment.domain_randomization, training_execution, seed_cursor, model.num_timesteps,
                                 inherited_cursor=provenance.get("parent_seed_cursor", 0),
                                 inherited_timesteps=provenance.get("parent_timesteps", 0))
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Um bloqueio persistente no temporário não deve ocultar a falha de publicação.
    with TemporaryDirectory(prefix=".checkpoint-", dir=directory.parent, ignore_cleanup_errors=True) as temporary:
        staged = Path(temporary) / directory.name
        staged.mkdir()
        model_path = staged / "model.zip"
        model.save(model_path)
        manifest = {
            "format_version": CHECKPOINT_VERSION, "algorithm": "PPO", "timesteps": int(model.num_timesteps),
            "architecture": experiment.ppo.architecture,
            "training_seed_cursor": seed_cursor, "versions": runtime_versions(),
            "model_sha256": _file_digest(model_path), "scenario_sha256": _scenario_digest(scenario),
            "scenario": scenario, "experiment": asdict(experiment), "actions": _actions(),
            "encoder": encoder.specification(),
        }
        if development_evaluation is not None:
            manifest["development_evaluation"] = development_evaluation
        if reward_stage is not None:
            manifest["reward_stage"] = reward_stage
        if training_execution is not None:
            manifest["training_execution"] = training_execution
        if parallelism_change is not None:
            manifest["parallelism_change"] = parallelism_change
        if geometry_migration is not None:
            manifest["geometry_migration"] = geometry_migration
        if contact_transfer is not None:
            manifest["contact_transfer"] = contact_transfer
            manifest["new_transitions"] = int(model.num_timesteps) - contact_transfer["parent_timesteps"]
        if experiment_run is not None:
            manifest["experiment_run"] = experiment_run
            manifest["new_transitions"] = int(model.num_timesteps) - experiment_run["parent_timesteps"]
            _validate_experiment_run(experiment_run, manifest)
        if training_progress is not None:
            manifest["training_progress"] = training_progress
        if continuation is not None:
            state_path = staged / CONTINUATION_FILE
            state_path.write_bytes(continuation)
            manifest["continuation_sha256"] = _file_digest(state_path)
        (staged / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")
        _publish_directory(staged, directory)
    return directory


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    config: SimConfig
    experiment: Experiment
    encoder: Encoder
    manifest: dict

    @property
    def model_path(self) -> Path:
        return self.directory / "model.zip"


def read_checkpoint(directory: Path) -> Checkpoint:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != CHECKPOINT_VERSION or manifest.get("algorithm") != "PPO":
        raise ValueError("Formato de checkpoint PPO incompatível")
    experiment = Experiment.from_dict(manifest["experiment"])
    if manifest.get("architecture", DEFAULT_ARCHITECTURE) != experiment.ppo.architecture:
        raise ValueError("Arquitetura PPO incompatível com o experimento do checkpoint")
    encoder = experiment.encoder()
    if manifest.get("encoder") != encoder.specification() or manifest.get("actions") != _actions():
        raise ValueError("Layout do encoder ou mapa de ações incompatível com o checkpoint")
    scenario = manifest["scenario"]
    if manifest.get("scenario_sha256") != _scenario_digest(scenario):
        raise ValueError("Hash do cenário diverge do manifesto")
    if manifest.get("model_sha256") != _file_digest(directory / "model.zip"):
        raise ValueError("Hash do modelo diverge do manifesto")
    if "continuation_sha256" in manifest:
        state = directory / CONTINUATION_FILE
        if not state.is_file() or manifest["continuation_sha256"] != _file_digest(state):
            raise ValueError("Estado de continuidade ausente ou divergente do manifesto")
    if type(manifest.get("training_seed_cursor")) is not int or manifest["training_seed_cursor"] < 0:
        raise ValueError("Cursor de seeds inválido")
    run = manifest.get("experiment_run")
    if run is not None:
        _validate_experiment_run(run, manifest)
    if experiment.domain_randomization is not None:
        provenance = run or {}
        validate_domain_progress(experiment.domain_randomization, manifest.get("training_execution"),
                                 manifest["training_seed_cursor"], manifest["timesteps"],
                                 inherited_cursor=provenance.get("parent_seed_cursor", 0),
                                 inherited_timesteps=provenance.get("parent_timesteps", 0))
    config = parse_config(scenario)
    if encoder.defensive_geometry and config.contact_fidelity is None:
        raise ValueError("O checkpoint defensivo exige um cenário com fidelidade de contato")
    if transfer := manifest.get("contact_transfer"):
        if (not encoder.defensive_geometry or manifest["scenario_sha256"] != transfer["scenario_sha256"]
                or not 0 <= transfer["parent_timesteps"] <= manifest["timesteps"]
                or manifest["new_transitions"] != manifest["timesteps"] - transfer["parent_timesteps"]):
            raise ValueError("Proveniência da transferência de contato incompatível")
    return Checkpoint(directory, config, experiment, encoder, manifest)


def _validate_experiment_run(run, manifest: dict) -> None:
    if (not isinstance(run, dict) or run.get("format_version") != 1 or "contact_transfer" in manifest
            or type(run.get("parent_timesteps")) is not int
            or not 0 <= run["parent_timesteps"] <= manifest["timesteps"]
            or type(run.get("parent_seed_cursor")) is not int
            or not 0 <= run["parent_seed_cursor"] <= manifest["training_seed_cursor"]
            or type(run.get("new_transitions_budget")) is not int or run["new_transitions_budget"] <= 0
            or run.get("target_step") != run["parent_timesteps"] + run["new_transitions_budget"]
            or manifest["timesteps"] > run["target_step"]
            or manifest.get("new_transitions") != manifest["timesteps"] - run["parent_timesteps"]
            or not isinstance(run.get("plan_sha256"), str) or len(run["plan_sha256"]) != 64
            or not isinstance(run.get("initial_checkpoint"), str)):
        raise ValueError("Proveniência do experimento declarativo incompatível")
    reference = Path(run["initial_checkpoint"])
    if reference.parent != Path("checkpoints") or not reference.name.startswith("step-"):
        raise ValueError("Proveniência do experimento declarativo incompatível")
    if "scenario_transfer" in run:
        transfer = run["scenario_transfer"]
        scenario = manifest["scenario"]
        if (not isinstance(transfer, dict) or set(transfer) != {"parent_sha256", "added_fidelity"}
                or not isinstance(added := transfer["added_fidelity"], dict)
                or not added or not added.keys() <= SCENARIO_FIDELITY_FIELDS
                or not added.keys() <= scenario.keys()
                or _scenario_digest(added) != _scenario_digest({key: scenario[key] for key in added})
                or _scenario_digest({key: value for key, value in scenario.items() if key not in added})
                != transfer["parent_sha256"]):
            raise ValueError("Proveniência das correções de fidelidade incompatível com o cenário")


@dataclass(frozen=True)
class LoadedPolicy:
    checkpoint: Checkpoint
    model: PPO

    @property
    def config(self) -> SimConfig:
        return self.checkpoint.config

    @property
    def experiment(self) -> Experiment:
        return self.checkpoint.experiment

    def action(self, vector: np.ndarray) -> int:
        result, _ = self.model.predict(vector, deterministic=True)
        return int(result.item())

    def action_from_observation(self, observation: dict) -> int:
        return self.action(self.checkpoint.encoder.encode(observation))

    def stochastic_action(self, seed: int) -> Callable[[np.ndarray], int]:
        return stochastic_policy_action(self.model.policy, seed)


def stochastic_policy_action(policy, seed: int) -> Callable[[np.ndarray], int]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    policy.set_training_mode(False)

    def sample(vector: np.ndarray) -> int:
        with torch.inference_mode():
            tensor, _ = policy.obs_to_tensor(vector)
            probabilities = policy.get_distribution(tensor).distribution.probs
            return int(torch.multinomial(probabilities, 1, generator=generator).item())

    return sample


def load_checkpoint_model(checkpoint: Checkpoint, algorithm: type[PPOType], **overrides) -> PPOType:
    """Restaura a política e o otimizador com a classe e opções gravadas pelo SB3."""
    model = algorithm.load(checkpoint.model_path, device="cpu", **overrides)
    if (model.observation_space.shape != checkpoint.encoder.shape or model.action_space.n != len(Action)
            or model.num_timesteps != checkpoint.manifest["timesteps"]):
        raise ValueError("Espaços ou contador do modelo incompatíveis com o manifesto")
    _, options = policy_options(checkpoint.experiment.ppo, checkpoint.manifest["encoder"],
                                encoder_version=checkpoint.experiment.encoder_version)
    if (model.policy.features_extractor_class is not options.get("features_extractor_class", FlattenExtractor)
            or any(model.policy_kwargs.get(name) != value for name, value in options.items())):
        raise ValueError("Arquitetura ou opções neurais do modelo incompatíveis com o manifesto")
    return model


def load_policy(directory: Path) -> LoadedPolicy:
    """Abre um checkpoint local confiável no formato nativo da biblioteca."""
    checkpoint = read_checkpoint(directory)
    torch.set_num_threads(1)
    model = load_checkpoint_model(checkpoint, PPO)
    return LoadedPolicy(checkpoint, model)
