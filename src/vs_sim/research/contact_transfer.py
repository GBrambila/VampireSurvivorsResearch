"""Transferência explícita de pesos V2-G para a geometria defensiva v3."""

from dataclasses import asdict, replace
import json
from pathlib import Path

from stable_baselines3.common.utils import update_learning_rate

from ..config import parse_config
from .architecture import GEOMETRY_ARCHITECTURE, policy_options
from .checkpoint import Checkpoint, _file_digest, _scenario_digest, optimizer_sha256
from .encoder import GEOMETRY_ENCODER_VERSION
from .episode import RewardWeights
from .experiment import Experiment
from .stability import adam_steps


TRANSFER_PLAN_FILE = "transfer-plan.json"


def transfer_binding(plan: dict) -> dict:
    """Identidade do experimento antes de existir o primeiro checkpoint."""
    fields = ("parent_model_sha256", "parent_manifest_sha256", "parent_timesteps", "scenario_sha256", "optimizer")
    experiment = plan["destination_experiment"]
    ppo = {key: value for key, value in experiment["ppo"].items() if key not in ("transitions", "wall_seconds")}
    binding = {**{key: plan[key] for key in fields}, "experiment": {**experiment, "ppo": ppo}}
    return json.loads(json.dumps(binding, allow_nan=False))


def verify_transfer_binding(run: Path, plan: dict) -> None:
    if json.loads((run / TRANSFER_PLAN_FILE).read_bytes()) != transfer_binding(plan):
        raise ValueError("O plano de inicialização publicado não corresponde à transferência")


def transfer_plan(scenario: dict, experiment: Experiment, source: Checkpoint, output: Path,
                  optimizer: str, *, allow_existing: bool = False) -> dict:
    original = source.experiment
    _validate_destination(source, output, allow_existing)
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
    unchanged = ("policy_seed", "n_envs", "hidden_layers", "gamma", "entropy_coefficient")
    if not experiment.training_window_transitions:
        unchanged += ("gae_lambda", "batch_size", "epochs")
    if (original.environment != experiment.environment or original.seeds != experiment.seeds
            or any(getattr(original.ppo, name) != getattr(ppo, name) for name in unchanged)
            or (experiment.domain_randomization is not None and experiment.domain_randomization != original.domain_randomization)):
        raise ValueError("Cenário experimental, recompensa, seeds e hiperparâmetros básicos precisam ser compatíveis")
    if experiment.training_window_transitions and (
            optimizer != "preserve" or experiment.domain_randomization != original.domain_randomization
            or experiment.panel_timesteps[:1] != (source.manifest["timesteps"],)):
        raise ValueError("A bateria exige o Adam, a randomização e o painel inicial de F-best")
    return _provenance(scenario, experiment, source, optimizer, from_physics="historical")


def long_horizon_plan(scenario: dict, experiment: Experiment, source: Checkpoint, output: Path, *,
                      allow_existing: bool = False) -> dict:
    """Continuação explícita de uma política v3 com o mesmo ator, crítico e Adam."""
    _validate_destination(source, output, allow_existing)
    original = source.experiment
    old, new = original.environment, experiment.environment
    parsed = parse_config(scenario)
    if (not source.encoder.defensive_geometry or experiment.encoder().specification() != source.encoder.specification()
            or source.config.contact_fidelity is None or parsed.contact_fidelity is None
            or experiment.domain_randomization is None or experiment.domain_randomization != original.domain_randomization
            or experiment.seeds != original.seeds):
        raise ValueError("Horizonte longo exige preservar encoder defensivo v3, seeds e Domain Randomization")
    defensive_reward = RewardWeights(0.1, 0.05, 2, hp_potential_v1_gamma=0.9998)
    if old.horizon_s == 487:
        comparable = replace(
            experiment, environment=replace(new, reward=old.reward),
            ppo=replace(experiment.ppo, transitions=original.ppo.transitions),
            panel_timesteps=original.panel_timesteps,
        )
        if (scenario != source.manifest["scenario"] or new.horizon_s >= parsed.duration
                or old.reward != defensive_reward or new.reward != replace(defensive_reward, raw_xp=0.10)
                or comparable != original or not experiment.training_window_transitions
                or experiment.panel_timesteps[:1] != (source.manifest["timesteps"],)):
            raise ValueError("A etapa XP 0,10 exige o mesmo cenário de 487 s e altera somente a recompensa de XP bruto")
        return {**_provenance(scenario, experiment, source, "preserve", from_physics="contact_fidelity_v1"),
                "kind": "long_horizon_xp010_v1", "actor": "preserved", "critic": "preserved",
                "reward_changes": {"raw_xp": {"before": old.reward.raw_xp, "after": new.reward.raw_xp}}}
    if (original.ppo.gamma != 0.999 or experiment.ppo.gamma != 0.9998
            or replace(experiment.ppo, gamma=original.ppo.gamma, transitions=original.ppo.transitions,
                       wall_seconds=original.ppo.wall_seconds) != original.ppo):
        raise ValueError("O desconto é o único hiperparâmetro PPO alterado nesta etapa")
    if (old.horizon_s != 315 or new.horizon_s != 487 or new.horizon_s >= parsed.duration
            or new.reward != defensive_reward
            or replace(new, reward=old.reward, horizon_s=old.horizon_s,
                       defense_hp_marks_s=old.defense_hp_marks_s) != old
            or parsed.waves[:len(source.config.waves)] != source.config.waves
            or not experiment.training_window_transitions
            or experiment.panel_timesteps[:1] != (source.manifest["timesteps"],)):
        raise ValueError("A continuação exige o prefixo histórico, truncamento a 487 s, recompensa defensiva v1 e painel inicial")
    return {**_provenance(scenario, experiment, source, "preserve", from_physics="contact_fidelity_v1"),
            "kind": "long_horizon_v1", "actor": "preserved", "critic": "preserved"}


def _validate_destination(source: Checkpoint, output: Path, allow_existing: bool) -> None:
    source_dir = source.directory.resolve()
    source_run = source_dir.parent.parent if source_dir.parent.name == "checkpoints" else source_dir
    if (output.exists() and not allow_existing) or output.resolve().is_relative_to(source_run):
        raise ValueError("A transferência exige uma run nova fora da execução de origem")


def _provenance(scenario: dict, experiment: Experiment, source: Checkpoint, optimizer: str, *,
                from_physics: str) -> dict:
    original, ppo = source.experiment, experiment.ppo
    source_dir = source.directory.resolve()
    return {
        "version": 1, "parent_checkpoint": str(source_dir), "parent_timesteps": source.manifest["timesteps"],
        "parent_model_sha256": source.manifest["model_sha256"],
        "parent_manifest_sha256": _file_digest(source_dir / "manifest.json"),
        "parent_scenario_sha256": source.manifest["scenario_sha256"], "scenario_sha256": _scenario_digest(scenario),
        "from_encoder_version": source.encoder.version, "to_encoder_version": experiment.encoder().version,
        "from_physics": from_physics, "to_physics": "contact_fidelity_v1",
        "optimizer": optimizer, "seed_protocol": "continue_worker_cursors_reset_episodes",
        "source_experiment": asdict(original), "destination_experiment": asdict(experiment),
        "ppo_changes": {name: {"before": value, "after": getattr(ppo, name)} for name, value in asdict(original.ppo).items()
                        if value != getattr(ppo, name)},
    }


def rebind_model(model, experiment: Experiment, plan: dict) -> None:
    """Mantém o PPO e seus contadores, reconstruindo a política com o contrato correto."""
    source = model.policy
    plan["parent_optimizer_sha256"] = optimizer_sha256(model)
    track = experiment.training_window_transitions
    if track:
        plan["parent_adam_steps"] = adam_steps(model, check_tensors=True)
        plan["parent_adam_without_lr_sha256"] = optimizer_sha256(model, ignore_lr=True)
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
    if track and optimizer_sha256(model, ignore_lr=True) != plan["parent_adam_without_lr_sha256"]:
        raise ValueError("A transferência modificou estados ou opções do Adam além da taxa")
