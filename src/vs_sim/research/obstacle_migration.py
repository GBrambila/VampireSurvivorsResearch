"""Publica uma cópia v4 de um checkpoint defensivo v3, com pesos e Adam expandidos."""

import argparse
from dataclasses import replace
from pathlib import Path

from .architecture import GEOMETRY_ARCHITECTURE
from .checkpoint import Checkpoint, _file_digest, read_checkpoint, save_checkpoint
from .encoder import DEFENSIVE_ENCODER_VERSION, OBSTACLE_ENCODER_VERSION, Encoder
from .geometry_migration import _columns, expand_model, input_weights, migration_source
from .obstacle_observation import OBSTACLE_FIELDS


def global_columns(original: Encoder, expanded: Encoder) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if (original.version, expanded.version) != (DEFENSIVE_ENCODER_VERSION, OBSTACLE_ENCODER_VERSION):
        raise ValueError("A migração de obstáculos exige um encoder v3 e um destino v4")
    source, target = original.specification()["groups"], expanded.specification()["groups"]
    if source.keys() != target.keys() or any(
        source[name][field] != target[name][field]
        for name in source.keys() - {"global"} for field in ("shape", "fields")
    ):
        raise ValueError("Somente a entrada global pode mudar durante a migração")
    if source["global"]["shape"][0] != 1 or target["global"]["shape"][0] != 1:
        raise ValueError("A projeção global exige uma linha por amostra")
    before, after = _columns(source["global"]), _columns(target["global"])
    added = tuple((role, *field) for role in ("value", "valid") for field in OBSTACLE_FIELDS)
    if set(after) != set(before) | set(added) or set(before).intersection(added):
        raise ValueError("A expansão global deve adicionar somente os valores e máscaras de obstáculos")
    return tuple(after.index(item) for item in before), tuple(after.index(item) for item in added)


def global_input_weights(policy) -> dict:
    return input_weights(policy, "global_encoder")


def migrate(checkpoint: Checkpoint, output: Path) -> Path:
    source_dir = migration_source(checkpoint, output)
    original = checkpoint.experiment
    if original.ppo.architecture != GEOMETRY_ARCHITECTURE:
        raise ValueError("A migração de obstáculos exige Deep Sets contextual com geometria defensiva")
    experiment = replace(original, encoder_version=OBSTACLE_ENCODER_VERSION)
    legacy, added = global_columns(checkpoint.encoder, experiment.encoder())
    manifest = checkpoint.manifest
    parent_hash = _file_digest(source_dir / "manifest.json")
    model = expand_model(checkpoint, experiment, legacy, select_weights=global_input_weights)
    if (parent_hash != _file_digest(source_dir / "manifest.json")
            or manifest["model_sha256"] != _file_digest(checkpoint.model_path)):
        raise ValueError("O checkpoint de origem mudou durante a migração")

    migration = {
        "group": "global", "parent_checkpoint": source_dir.as_posix(),
        "parent_manifest_sha256": parent_hash, "parent_model_sha256": manifest["model_sha256"],
        "parent_scenario_sha256": manifest["scenario_sha256"], "parent_versions": manifest["versions"],
        "parent_timesteps": model.num_timesteps, "parent_seed_cursor": manifest["training_seed_cursor"],
        "from_encoder_version": DEFENSIVE_ENCODER_VERSION, "to_encoder_version": OBSTACLE_ENCODER_VERSION,
        "legacy_columns_in_target": list(legacy), "obstacle_columns": list(added),
        "optimizer": "adam_state_transferred", "ppo_updates": model._n_updates,
    }
    if "geometry_migration" in manifest:
        migration["previous"] = manifest["geometry_migration"]
    # As contagens da randomização e a proveniência anterior continuam ligadas à mesma física.
    preserved = {key: manifest[key] for key in (
        "development_evaluation", "reward_stage", "training_execution", "parallelism_change",
        "contact_transfer", "training_progress", "experiment_run",
    ) if key in manifest}
    return save_checkpoint(output, model, manifest["scenario"], experiment, manifest["training_seed_cursor"],
                           geometry_migration=migration, **preserved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint PPO v3 local e confiável")
    parser.add_argument("--output", type=Path, required=True, help="Novo diretório para o checkpoint v4")
    args = parser.parse_args()
    try:
        print(f"Checkpoint migrado em {migrate(read_checkpoint(args.checkpoint.resolve()), args.output.resolve())}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
