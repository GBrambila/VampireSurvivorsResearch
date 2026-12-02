"""Resolução e validação de experimentos PPO declarados em JSON."""

from dataclasses import asdict, fields
import json
from pathlib import Path
import re

from ..config import SCENARIO_FIDELITY_FIELDS, parse_config, read_config_data
from .architecture import GEOMETRY_ARCHITECTURE
from .checkpoint import Checkpoint, _file_digest, _scenario_digest, read_checkpoint
from .domain_randomization import DomainRandomization, EnemyPhysics
from .encoder import Encoder, GEOMETRY_ENCODER_VERSION
from .episode import EpisodeSettings, RewardWeights
from .experiment import Experiment, PPOSettings, SeedPlan
from .observation import ObservationOptions
from .thermal import DEFAULT_HWINFO_CSV, HWiNFOLog, ThermalMonitor
from .training_env import WorkerSeeds


FORMAT_VERSION = 1
DEFINITION_FILE = Path("config/ppo-next-experiment.json")
FROZEN_FILE = "experiment-run.json"
CURRENT_FILE = Path("runs/.ppo-experiment-current.json")
TRANSFER_MODES = {
    "preserve": {"actor": "preserved", "critic": "preserved", "adam": "preserved"},
    "reset_optimizer": {"actor": "preserved", "critic": "preserved", "adam": "initialized"},
    "actor_only": {"actor": "preserved", "critic": "initialized", "adam": "initialized"},
}
_JSON_FIELDS = {
    (): Experiment, ("environment",): EpisodeSettings, ("ppo",): PPOSettings, ("seeds",): SeedPlan,
    ("environment", "reward"): RewardWeights, ("environment", "observation"): ObservationOptions,
    ("domain_randomization",): DomainRandomization,
}
_ARRAY_FIELDS = {"development", "evaluation", "hidden_layers", "evaluation_timesteps", "panel_timesteps",
                 "speed_range", "radius_range", "xp_by_level", "defense_hp_marks_s"}
_THERMAL_DEFAULTS = dict(csv=DEFAULT_HWINFO_CSV.as_posix(), column="CPU (Tctl/Tdie) [°C]",
                         separator=",", time_format="%d.%m.%Y %H:%M:%S.%f")


def read_json(path: Path) -> dict:
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Campo JSON repetido em {path}: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Valor JSON inválido em {path}: {value}")

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique, parse_constant=invalid)


def _object(data, allowed, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label} deve ser um objeto JSON")
    if unknown := data.keys() - set(allowed):
        raise ValueError(f"Campos desconhecidos em {label}: {', '.join(sorted(unknown))}")


def _experiment_fields(values, section=()):
    label = ".".join(section) or "experiment/overrides"
    _object(values, (field.name for field in fields(_JSON_FIELDS[section])), label)
    for key, value in values.items():
        child = (*section, key)
        if child in _JSON_FIELDS and not (child == ("domain_randomization",) and value is None):
            _experiment_fields(value, child)
        if key in _ARRAY_FIELDS and not isinstance(value, (tuple, list)):
            raise ValueError(f"{'.'.join(child)} deve ser um array")


def _merge(base: dict, overrides: dict) -> dict:
    result = dict(base)
    for key, value in overrides.items():
        old = base.get(key)
        result[key] = _merge(old, value) if isinstance(old, dict) and isinstance(value, dict) else value
    return result


def _differences(before, after, path="") -> dict:
    if isinstance(before, dict) and isinstance(after, dict):
        changes = {}
        for key in sorted(before.keys() | after.keys()):
            changes.update(_differences(before.get(key), after.get(key), f"{path}.{key}" if path else key))
        return changes
    return {path: {"before": before, "after": after}} if before != after else {}


def local_path(value, base: Path, boundary: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} precisa de um caminho")
    path = (base / value).resolve()
    if not path.is_relative_to(boundary):
        raise ValueError(f"{label} precisa ficar dentro de {boundary}")
    return path


def run_path(value, worktree: Path) -> Path:
    runs = (worktree / "runs").resolve()
    output = local_path(value, worktree, runs, "output")
    if output == runs or output.is_relative_to(runs / ".worktrees") or output == worktree / CURRENT_FILE:
        raise ValueError("Escolha um diretório próprio dentro de runs/ neste worktree")
    return output


def _asset_hashes(directory: Path) -> dict:
    metadata = directory / "dataset-metadata.json"
    manifest = read_json(metadata)
    hashes = {name: _file_digest(directory / name) for name in ("dataset.npz", "dataset-transfer.npz")}
    if any(digest != manifest["files"][name]["sha256"] for name, digest in hashes.items()):
        raise ValueError("Os dados do painel congelado divergem do manifesto")
    return {"dataset-metadata.json": _file_digest(metadata), **hashes}


def _operation(values, source, project):
    _object(values, ("thermal", "policy_panel"), "operation")
    old = source.manifest.get("experiment_run", {}).get("operation", {}) if source else {}
    thermal = values.get("thermal", {})
    _object(thermal, _THERMAL_DEFAULTS, "operation.thermal")
    thermal = {**_THERMAL_DEFAULTS, **old.get("thermal", {}), **thermal}
    thermal["csv"] = str(local_path(thermal["csv"], project, project, "operation.thermal.csv"))
    if (thermal["separator"] not in (",", ";") or not isinstance(thermal["column"], str)
            or not thermal["column"].endswith("[°C]")
            or not isinstance(thermal["time_format"], str) or not thermal["time_format"]):
        raise ValueError("Configuração inválida do CSV do HWiNFO")
    panel = values.get("policy_panel", old.get("policy_panel"))
    if panel is not None:
        panel = str(local_path(panel, project, project, "operation.policy_panel"))
    return {"thermal": thermal, "policy_panel": panel}


def thermal_monitor(plan: dict) -> ThermalMonitor:
    settings = plan["operation"]["thermal"]
    reader = HWiNFOLog(Path(settings["csv"]), settings["separator"], settings["column"], settings["time_format"])
    return ThermalMonitor(None, reader, required=True)


def _compatible_transfer(source, experiment, development_history):
    original = source.experiment
    before, after = original.environment, experiment.environment
    if (original.ppo.architecture != experiment.ppo.architecture
            or original.ppo.hidden_layers != experiment.ppo.hidden_layers
            or source.encoder.specification() != experiment.encoder().specification()):
        raise ValueError("Arquitetura, camadas e contrato do encoder precisam ser idênticos na transferência")
    if (before.observation, before.action_ticks, before.upgrades) != (after.observation, after.action_ticks, after.upgrades):
        raise ValueError("A transferência preserva observação, duração das ações e escolha de melhorias")
    old, new = original.seeds, experiment.seeds
    if (old.train_start, old.train_count) != (new.train_start, new.train_count):
        raise ValueError("O intervalo de seeds de treino precisa ser mantido para preservar os cursores")
    if not set(old.evaluation).issubset(new.evaluation) or development_history.intersection(new.evaluation):
        raise ValueError("As seeds de avaliação reservadas precisam continuar reservadas e separadas do desenvolvimento")


def resolve_plan(data: dict, worktree: Path, project: Path) -> tuple[dict, Checkpoint | None]:
    keys = ("format_version", "name", "description", "hypothesis", "output", "source_checkpoint",
            "source_hashes", "transfer", "scenario", "experiment", "overrides", "operation")
    _object(data, keys, "experimento")
    if type(data.get("format_version")) is not int or data["format_version"] != FORMAT_VERSION:
        raise ValueError("Versão desconhecida da configuração de experimento PPO")
    name = data.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", name):
        raise ValueError("Use um nome de experimento com letras, números, pontos, hífens ou underscores")
    if any(not isinstance(data[key], str) for key in ("description", "hypothesis") if key in data):
        raise ValueError("description e hypothesis devem ser textos")
    output = run_path(data.get("output"), worktree)
    if output.exists():
        raise FileExistsError(f"A saída já existe. Use resume para um experimento registrado: {output}")

    source = None
    transfer = None
    identity = None
    scenario_transfer = {}
    if "source_checkpoint" in data:
        if "experiment" in data:
            raise ValueError("Uma ramificação herda a configuração do checkpoint")
        transfer = data.get("transfer")
        if not isinstance(transfer, str) or transfer not in TRANSFER_MODES:
            raise ValueError(f"Declare transfer como {', '.join(TRANSFER_MODES)}")
        directory = local_path(data["source_checkpoint"], project, project, "source_checkpoint")
        source_run = directory.parent.parent if directory.parent.name == "checkpoints" else directory
        if output.is_relative_to(source_run) or source_run.is_relative_to(output):
            raise ValueError("A nova saída precisa ficar separada da execução de origem")
        source = read_checkpoint(directory)
        scenario = source.manifest["scenario"]
        if "scenario" in data:
            target = read_config_data(local_path(data["scenario"], worktree, project, "scenario"))
            added = target.keys() - scenario.keys()
            prefix = {key: value for key, value in target.items() if key not in added}
            if (not added or not added <= SCENARIO_FIDELITY_FIELDS
                    or _scenario_digest(prefix) != source.manifest["scenario_sha256"]):
                raise ValueError("A ramificação só pode adicionar correções de fidelidade ao cenário arquivado")
            scenario_transfer["scenario_transfer"] = {
                "parent_sha256": source.manifest["scenario_sha256"],
                "added_fidelity": {key: target[key] for key in sorted(added)},
            }
            scenario = target
        base = asdict(source.experiment)
        execution = source.manifest.get("training_execution", {})
        identity = {
            "checkpoint": str(directory), "manifest_sha256": _file_digest(directory / "manifest.json"),
            "model_sha256": source.manifest["model_sha256"], "scenario_sha256": source.manifest["scenario_sha256"],
            "timesteps": source.manifest["timesteps"], "training_seed_cursor": source.manifest["training_seed_cursor"],
            "versions": source.manifest["versions"], "experiment": source.manifest["experiment"],
            "seed_execution": {k: execution[k] for k in ("n_envs", "seed_origin_cursor", "worker_episode_cursors",
                                                         "seed_partition_history") if k in execution},
        }
        hashes = data.get("source_hashes", {})
        _object(hashes, ("manifest_sha256", "model_sha256"), "source_hashes")
        if any(identity[key] != value for key, value in hashes.items()):
            raise ValueError("Os hashes do checkpoint de origem divergem da declaração")
    else:
        if "transfer" in data or "source_hashes" in data:
            raise ValueError("Uma política de transferência exige source_checkpoint")
        scenario = read_config_data(local_path(data.get("scenario"), worktree, project, "scenario"))
        base = data.get("experiment")
        if isinstance(base, str):
            base = read_json(local_path(base, worktree, project, "experiment"))
        _experiment_fields(base)

    overrides = data.get("overrides", {})
    _experiment_fields(overrides)
    experiment = Experiment.from_dict(_merge(base, overrides))
    ppo = experiment.ppo
    if ppo.transitions != ppo.scheduled_transitions:
        raise ValueError("O orçamento de novas transições precisa ser múltiplo exato do rollout agregado")
    if experiment.evaluation_interval_seconds is None:
        raise ValueError("Informe evaluation_interval_seconds para publicar avaliações de desenvolvimento")
    parsed = parse_config(scenario)
    encoder = experiment.encoder()
    if experiment.environment.horizon_s > parsed.duration:
        raise ValueError("O horizonte excede a duração do cenário resolvido")
    if encoder.defensive_geometry and parsed.contact_fidelity is None:
        raise ValueError("O encoder defensivo exige um cenário com fidelidade de contato")
    if (domain := experiment.domain_randomization) is not None and domain.original_probability < 1:
        for speed in domain.speed_range:
            for radius in domain.radius_range:
                EnemyPhysics(speed, radius).apply(parsed)
    development_history = set(experiment.seeds.development)
    if source is not None:
        development_history.update(source.experiment.seeds.development)
        development_history.update(source.manifest.get("experiment_run", {}).get("development_seed_history", ()))
        _compatible_transfer(source, experiment, development_history)
    seeds = WorkerSeeds.restore(ppo.n_envs, source.manifest if source else None)
    seeds.partitions(experiment.seeds.train_count)

    parent = identity["timesteps"] if identity else 0
    target = parent + ppo.transitions
    for schedule in (experiment.evaluation_timesteps, experiment.panel_timesteps):
        if any((step - parent) % ppo.rollout_steps for step in schedule if parent < step <= target):
            raise ValueError("Os marcos dentro do orçamento precisam coincidir com o fim de um rollout")
    operation = _operation(data.get("operation", {}), source, project)
    panel_steps = [step for step in experiment.panel_timesteps if parent <= step <= target]
    if panel_steps:
        if (ppo.architecture != GEOMETRY_ARCHITECTURE
                or encoder.shape != Encoder(32, version=GEOMETRY_ENCODER_VERSION).shape
                or operation["policy_panel"] is None):
            raise ValueError("Os marcos ativos exigem V2-G de 6.200 entradas e operation.policy_panel")
        operation["policy_panel_hashes"] = _asset_hashes(Path(operation["policy_panel"]))

    effective = asdict(experiment)
    reference = source.experiment if source else Experiment.from_dict(base)
    changes = _differences(asdict(reference), effective)
    value_changes = [name for name in changes if name.startswith("environment.reward.")
                     or name in ("ppo.gamma", "environment.horizon_s", "domain_randomization")
                     or name.startswith("domain_randomization.")]
    warnings = []
    if scenario_transfer:
        value_changes.extend(f"scenario.{name}" for name in scenario_transfer["scenario_transfer"]["added_fidelity"])
        warnings.append("O cenário foi alterado por correções de fidelidade. A referência inicial usa a nova física.")
    if source and value_changes:
        warnings.append("As mudanças nas condições de treino afetam os alvos do crítico. "
                        "Consulte a política de transferência para saber se seu estado inicial foi preservado.")
    if source and ppo.n_envs != source.experiment.ppo.n_envs:
        warnings.append("A nova partição mantém o histórico dos cursores e reorganiza as trajetórias do rollout.")
    return {
        **scenario_transfer,
        "format_version": FORMAT_VERSION, "definition": data, "name": name, "output": str(output),
        "mode": "branch" if source else "fresh", "source": identity,
        "transfer": transfer, "components": (TRANSFER_MODES[transfer] if source else
                                               dict.fromkeys(("actor", "critic", "adam"), "initialized")),
        "scenario": scenario, "scenario_sha256": _scenario_digest(scenario), "encoder": encoder.specification(),
        "experiment": effective, "differences": changes, "operation": operation, "warnings": warnings,
        "critic_target_changes": value_changes if source else [], "initial_seed_cursors": asdict(seeds),
        "development_seed_history": sorted(development_history),
        "inherited_timesteps": parent, "new_transitions": ppo.transitions, "target_step": target,
        "rollouts": ppo.transitions // ppo.rollout_steps, "steps_per_env": ppo.steps_per_env,
        "evaluation_marks": [step for step in experiment.evaluation_timesteps if parent < step <= target],
        "panel_marks": panel_steps,
    }, source


def check_panel(plan: dict, step: int) -> None:
    operation = plan["operation"]
    if any(mark > step for mark in plan["panel_marks"]):
        if _asset_hashes(Path(operation["policy_panel"])) != operation["policy_panel_hashes"]:
            raise ValueError("O painel congelado diverge da configuração registrada")
