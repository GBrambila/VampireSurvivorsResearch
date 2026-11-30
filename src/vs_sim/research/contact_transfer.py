"""Transferência explícita de pesos V2-G para a geometria defensiva v3."""

from dataclasses import asdict, replace
from pathlib import Path

from stable_baselines3.common.utils import update_learning_rate

from ..config import parse_config
from .architecture import GEOMETRY_ARCHITECTURE, policy_options
from .checkpoint import Checkpoint, _file_digest, _scenario_digest, optimizer_sha256
from .encoder import GEOMETRY_ENCODER_VERSION
from .experiment import Experiment


def transfer_plan(scenario: dict, experiment: Experiment, source: Checkpoint, output: Path,
                  optimizer: str) -> dict:
    original = source.experiment
    source_dir = source.directory.resolve()
    source_run = source_dir.parent.parent if source_dir.parent.name == "checkpoints" else source_dir
    if output.exists() or output.resolve().is_relative_to(source_run):
        raise ValueError("A transferência exige uma run nova fora da execução de origem")
    if optimizer not in ("preserve", "reset"):
        raise ValueError("Escolha explicitamente preservar ou reiniciar o Adam")
    if (source.encoder.version != GEOMETRY_ENCODER_VERSION or source.config.contact_fidelity is not None
            or experiment.ppo.architecture != GEOMETRY_ARCHITECTURE or not experiment.encoder().defensive_geometry
            or parse_config(scenario).contact_fidelity is None):
        raise ValueError("A transferência exige V2-G em física histórica como origem e contato corrigido com encoder v3 como destino")
    a, b = source.encoder.specification(), experiment.encoder().specification()
    if {**a, "version": b["version"], "observation_contract": b["observation_contract"]} != b:
        raise ValueError("O layout do encoder de destino precisa coincidir campo a campo")
    ppo = experiment.ppo
    unchanged = ("policy_seed", "n_envs", "hidden_layers", "gamma", "gae_lambda", "entropy_coefficient",
                 "batch_size", "epochs")
    if (original.environment != experiment.environment or original.seeds != experiment.seeds
            or any(getattr(original.ppo, name) != getattr(ppo, name) for name in unchanged)
            or (experiment.domain_randomization is not None and experiment.domain_randomization != original.domain_randomization)):
        raise ValueError("Cenário experimental, recompensa, seeds e hiperparâmetros básicos precisam ser compatíveis")
    return {
        "version": 1, "parent_checkpoint": str(source_dir), "parent_timesteps": source.manifest["timesteps"],
        "parent_model_sha256": source.manifest["model_sha256"],
        "parent_manifest_sha256": _file_digest(source_dir / "manifest.json"),
        "parent_scenario_sha256": source.manifest["scenario_sha256"], "scenario_sha256": _scenario_digest(scenario),
        "from_encoder_version": source.encoder.version, "to_encoder_version": b["version"],
        "from_physics": "historical", "to_physics": "contact_fidelity_v1",
        "optimizer": optimizer, "seed_protocol": "continue_worker_cursors_reset_episodes",
        "source_experiment": asdict(original), "destination_experiment": asdict(experiment),
        "ppo_changes": {name: {"before": value, "after": getattr(ppo, name)} for name, value in asdict(original.ppo).items()
                        if value != getattr(ppo, name)},
    }


def rebind_model(model, experiment: Experiment, plan: dict) -> None:
    """Mantém o PPO e seus contadores, reconstruindo a política com o contrato correto."""
    source = model.policy
    plan["parent_optimizer_sha256"] = optimizer_sha256(model)
    state = source.state_dict()
    _, options = policy_options(experiment.ppo, experiment.encoder().specification(),
                                encoder_version=experiment.encoder_version)
    model.policy_kwargs = {**model.policy_kwargs, **options}
    model._setup_model()
    model.policy.load_state_dict(state, strict=True)
    if plan["optimizer"] == "preserve":
        if (tuple(dict(source.named_parameters())) != tuple(dict(model.policy.named_parameters()))
                or len(source.optimizer.param_groups) != 1 or len(model.policy.optimizer.param_groups) != 1):
            raise ValueError("Ordem ou grupos do Adam incompatíveis com a transferência")
        model.policy.optimizer.load_state_dict(source.optimizer.state_dict())
    update_learning_rate(model.policy.optimizer, experiment.ppo.learning_rate)
    plan["initial_optimizer_sha256"] = optimizer_sha256(model)
