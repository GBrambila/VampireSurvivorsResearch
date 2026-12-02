"""Migra um checkpoint local Deep Sets V2 para o contrato geométrico."""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from .architecture import GEOMETRY_ARCHITECTURE, observation_encoder, policy_options
from .checkpoint import Checkpoint, load_checkpoint_model, read_checkpoint, save_checkpoint
from .encoder import ENCODER_VERSION, GEOMETRY_ENCODER_VERSION, Encoder
from .geometry import ENEMY_GEOMETRY_FIELDS
from .training_env import WorkerSeeds


SOURCE_ARCHITECTURE = "deep_sets_contextual"
ENEMY_GROUPS = ("common", "priority")
_SEMANTIC_BLOCKS = ("value", "valid")


def _columns(group: dict) -> tuple:
    fields = tuple((field["name"], field["scale"]) for field in group["fields"])
    columns = tuple((block, *field) for block in _SEMANTIC_BLOCKS for field in fields) + (
        ("present", None, None),)
    if len(columns) != group["shape"][1] or len({name for name, _ in fields}) != len(fields):
        raise ValueError("Layout de colunas inválido")
    return columns


def enemy_columns(original: Encoder, expanded: Encoder) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Retorna colunas de destino para os canais antigos e para a geometria do diagnóstico."""
    if (original.version, expanded.version) != (ENCODER_VERSION, GEOMETRY_ENCODER_VERSION):
        raise ValueError("A migração exige encoder legado 1 e encoder geométrico 2")
    source, target = original.specification()["groups"], expanded.specification()["groups"]
    if source.keys() != target.keys():
        raise ValueError("Os grupos do encoder não correspondem")
    for name in source.keys() - set(ENEMY_GROUPS):
        if any(source[name][key] != target[name][key] for key in ("shape", "fields")):
            raise ValueError(f"O grupo {name} mudou durante a migração")
    legacy, current = (_columns(groups["common"]) for groups in (source, target))
    for groups, columns in ((source, legacy), (target, current)):
        if _columns(groups["priority"]) != columns:
            raise ValueError("Comuns e prioritários precisam usar as mesmas colunas")
    if any(source[group]["shape"][0] != target[group]["shape"][0] for group in ENEMY_GROUPS):
        raise ValueError("O número de slots de inimigos deve ser preservado")
    geometry = tuple((block, *field) for block in _SEMANTIC_BLOCKS for field in ENEMY_GEOMETRY_FIELDS)
    if set(current) != (set(legacy) | set(geometry)) or set(legacy).intersection(geometry):
        raise ValueError("A expansão deve acrescentar somente valores e máscaras geométricos")
    return tuple(current.index(item) for item in legacy), tuple(current.index(item) for item in geometry)


def input_weights(policy, encoder_name: str) -> dict:
    weights = tuple(getattr(extractor, encoder_name)[0].weight
                    for extractor in (policy.pi_features_extractor, policy.vf_features_extractor))
    identities = {id(weight) for weight in weights}
    result = {name: parameter for name, parameter in policy.named_parameters() if id(parameter) in identities}
    if len(result) != 2:
        raise ValueError("A migração exige camadas independentes de ator e crítico")
    return result


def enemy_input_weights(policy) -> dict:
    return input_weights(policy, "enemy_encoder")


def _expand(tensor, shape, legacy_columns):
    if tensor.ndim != 2 or tensor.shape != (shape[0], len(legacy_columns)) or shape[1] <= len(legacy_columns):
        raise ValueError("Forma inesperada na projeção expandida")
    target = tensor.new_zeros(shape)
    target[:, legacy_columns] = tensor
    return target


def expanded_policy_state(source, target, legacy_columns, *, select_weights=enemy_input_weights):
    """Constrói um state_dict completo, inclusive os aliases SB3 do extrator do ator."""
    before, after = source.state_dict(keep_vars=True), target.state_dict(keep_vars=True)
    if before.keys() != after.keys():
        raise ValueError("Os nomes dos tensores da política não correspondem")
    old_weights = {id(p) for p in select_weights(source).values()}
    new_weights = {id(p) for p in select_weights(target).values()}
    result = {}
    for name, reference in after.items():
        tensor = before[name].detach()
        resized = id(reference) in new_weights
        if (resized != (id(before[name]) in old_weights) or tensor.dtype != reference.dtype
                or (not resized and tensor.shape != reference.shape)
                or not torch.isfinite(tensor).all()):
            raise ValueError(f"Tensor da política incompatível na migração: {name}")
        result[name] = _expand(tensor, reference.shape, legacy_columns) if resized else tensor.clone()
    return result


def _optimizer_layout(policy):
    names = {id(parameter): name for name, parameter in policy.named_parameters()}
    optimizer = policy.optimizer
    portable = optimizer.state_dict()
    ids, groups = {}, []
    for live, saved in zip(optimizer.param_groups, portable["param_groups"], strict=True):
        members = [names[id(p)] for p in live["params"]]
        groups.append(members)
        ids.update(zip(members, saved["params"], strict=True))
    if (len(ids) != len(names) or sum(map(len, groups)) != len(ids) or len(set(ids.values())) != len(ids)
            or not portable["state"].keys() <= set(ids.values())):
        raise ValueError("Parâmetros inesperados no estado do Adam")
    return portable, ids, groups


def expanded_adam_state(source, target, legacy_columns, *, select_weights=enemy_input_weights):
    """Remapeia o Adam pelo nome do parâmetro, mantendo grupos, opções e passos."""
    if (type(source.optimizer) is not torch.optim.Adam or type(target.optimizer) is not torch.optim.Adam
            or source.optimizer.defaults != target.optimizer.defaults):
        raise ValueError("A migração exige instâncias compatíveis do Adam")
    old, old_ids, old_groups = _optimizer_layout(source)
    new, new_ids, new_groups = _optimizer_layout(target)
    if tuple(map(set, old_groups)) != tuple(map(set, new_groups)):
        raise ValueError("Os grupos de parâmetros do Adam mudaram")
    old_parameters = dict(source.named_parameters())
    new_parameters = dict(target.named_parameters())
    resized = set(select_weights(target))
    states, groups = {}, []
    for names, old_group, new_group in zip(new_groups, old["param_groups"], new["param_groups"], strict=True):
        groups.append({**deepcopy(old_group), "params": new_group["params"]})
        moments = {"exp_avg", "exp_avg_sq"}
        if old_group["amsgrad"]:
            moments.add("max_exp_avg_sq")
        for name in names:
            values = old["state"].get(old_ids[name])
            if not values:
                continue  # Adam inicializa esse estado no primeiro gradiente.
            if values.keys() != (moments | {"step"}):
                raise ValueError(f"Estado do Adam não reconhecido em {name}")
            updated = {}
            for key, value in values.items():
                shape = () if key == "step" else old_parameters[name].shape
                if (not isinstance(value, torch.Tensor) or value.shape != shape
                        or not torch.isfinite(value).all()):
                    raise ValueError(f"Estado do Adam incompatível em {name}.{key}")
                updated[key] = (_expand(value, new_parameters[name].shape, legacy_columns)
                                if key != "step" and name in resized else value.clone())
            states[new_ids[name]] = updated
    return {"state": states, "param_groups": groups}


def migration_source(checkpoint: Checkpoint, output: Path) -> Path:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use uma pasta nova para a migração: {output}")
    source_dir = checkpoint.directory.resolve()
    source_run = source_dir.parent.parent if source_dir.parent.name == "checkpoints" else source_dir
    if output.resolve().is_relative_to(source_run):
        raise ValueError("O destino da migração deve ficar fora da execução de origem")
    return source_dir


def expand_model(checkpoint: Checkpoint, experiment, legacy, *, select_weights=enemy_input_weights):
    encoder = experiment.encoder()
    WorkerSeeds.restore(experiment.ppo.n_envs, checkpoint.manifest)
    torch.set_num_threads(1)
    model = load_checkpoint_model(checkpoint, PPO)
    if model.n_envs != experiment.ppo.n_envs:
        raise ValueError("Paralelismo do modelo incompatível com a migração")
    source = model.policy
    initial_updates = model._n_updates
    # Reconstrói somente os objetos dependentes do espaço no modelo em memória. Os hiperparâmetros
    # e contadores vêm do PPO carregado, inclusive os que o manifesto do experimento não expõe.
    _, options = policy_options(experiment.ppo, encoder.specification(), encoder_version=experiment.encoder_version)
    model.policy_kwargs = {**model.policy_kwargs, **options}
    model.observation_space = gym.spaces.Box(-1.0, 1.0, shape=encoder.shape, dtype=np.float32)
    model._last_obs = model._last_original_obs = model._last_episode_starts = None
    model._setup_model()
    model.policy.load_state_dict(expanded_policy_state(source, model.policy, legacy, select_weights=select_weights),
                                 strict=True)
    model.policy.optimizer.load_state_dict(expanded_adam_state(source, model.policy, legacy,
                                                               select_weights=select_weights))
    if model._n_updates != initial_updates or model.num_timesteps != checkpoint.manifest["timesteps"]:
        raise ValueError("Os contadores do PPO mudaram durante a migração")
    return model


def migrate(checkpoint: Checkpoint, output: Path) -> Path:
    """Publica um novo checkpoint. A retomada normal continua exigindo a mesma arquitetura."""
    source_dir = migration_source(checkpoint, output)
    original = checkpoint.experiment
    if original.ppo.architecture != SOURCE_ARCHITECTURE:
        raise ValueError("A migração geométrica exige um checkpoint Deep Sets V2")
    experiment = replace(original, ppo=replace(original.ppo, architecture=GEOMETRY_ARCHITECTURE))
    encoder = observation_encoder(GEOMETRY_ARCHITECTURE, experiment.environment.observation.common_limit)
    legacy, added = enemy_columns(checkpoint.encoder, encoder)
    model = expand_model(checkpoint, experiment, legacy)
    metadata = {
        "parent_checkpoint": source_dir.as_posix(),
        "parent_timesteps": model.num_timesteps, "parent_model_sha256": checkpoint.manifest["model_sha256"],
        "from_architecture": SOURCE_ARCHITECTURE, "to_architecture": GEOMETRY_ARCHITECTURE,
        "from_encoder_version": checkpoint.encoder.version, "to_encoder_version": encoder.version,
        "legacy_columns_in_target": list(legacy), "geometry_columns": list(added),
        "optimizer": "adam_state_transferred", "ppo_updates": model._n_updates,
    }
    return save_checkpoint(
        output, model, checkpoint.manifest["scenario"], experiment, checkpoint.manifest["training_seed_cursor"],
        development_evaluation=checkpoint.manifest.get("development_evaluation"),
        reward_stage=checkpoint.manifest.get("reward_stage"), training_execution=checkpoint.manifest.get("training_execution"),
        parallelism_change=checkpoint.manifest.get("parallelism_change"), geometry_migration=metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint local e confiável da Deep Sets V2")
    parser.add_argument("--output", type=Path, required=True, help="Nova pasta para o checkpoint V2-G")
    args = parser.parse_args()
    try:
        print(f"Checkpoint migrado em {migrate(read_checkpoint(args.checkpoint), args.output)}")
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
