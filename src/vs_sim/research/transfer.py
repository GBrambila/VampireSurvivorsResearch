"""Inferência externa em CPU com os manifestos e encoders oficiais."""

from dataclasses import dataclass
from math import isclose
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from ..rl import ACTION_KEYS, Action
from ..validation import DT
from .checkpoint import Checkpoint, _file_digest, load_checkpoint_model, read_checkpoint
from .contract import (
    DEFENSIVE_OBSERVATION_CONTRACT, DEFENSIVE_OBSERVATION_KIND, OBSTACLE_OBSERVATION_CONTRACT,
    OBSTACLE_OBSERVATION_SCHEMA_VERSION,
)
from .encoder import DEFENSIVE_ENCODER_VERSION, OBSTACLE_ENCODER_VERSION
from .geometry import ENEMY_GEOMETRY_FIELDS


def _center(physics):
    return physics[0] if physics is not None else None


def _physical_body(body, physics):
    if body is None:
        return None
    half_size = physics[1] if physics is not None else None
    radius = size = None
    if half_size is not None and body["active"] is True:
        x, y = half_size
        size = [2 * x, 2 * y]
        if body["shape"] == "circle" and isclose(x, y, rel_tol=1e-5, abs_tol=1e-7):
            radius = x
    return {**body, "size_u": size, "radius_u": radius}


def defensive_observation(observation: dict, contact: dict | None) -> dict:
    """Projeção v3 da Observação v2 decodificada e do contato v1 da mesma amostra.

    Sem contato, preserva os campos v2 de um replay e deixa os centros ausentes.
    As máscaras, as diferenças de velocidade e a folga são calculadas pelo encoder.
    """
    if (observation.get("kind"), observation.get("schema_version")) != ("ai_observation", 2):
        raise ValueError("A transferência defensiva exige uma Observação v2 decodificada")
    if contact is not None and (type(contact.get("version")) is not int or contact["version"] != 1):
        raise ValueError("Versão de contato incompatível com a transferência defensiva")
    perception = observation.get("perception")
    centers = {}
    if perception is not None:
        perception = perception.copy()
        player_center = _center(contact["player"]) if contact is not None else None
        if contact is not None:
            context = perception["context"]
            perception["context"] = {**context, "body": _physical_body(context["body"], contact["player"])}
        for pins, group in (("enemies", "enemies"), ("priority_enemies", "priority")):
            rows = perception[pins]
            aligned = contact[group] if contact is not None else [None] * len(rows)
            if len(aligned) != len(rows):
                raise ValueError(f"Linhas de contato desalinhadas com {pins}")
            points = []
            for entry in aligned:
                enemy_center = _center(entry)
                points.append([enemy_center[0] - player_center[0], enemy_center[1] - player_center[1]]
                              if enemy_center is not None and player_center is not None else None)
            centers[pins] = points
            if contact is not None:
                perception[pins] = [{**pin, "body": _physical_body(pin["body"], entry)}
                                    for pin, entry in zip(rows, aligned, strict=True)]
    return {"kind": DEFENSIVE_OBSERVATION_KIND, "schema_version": 1, "base": observation["base"],
            "perception": perception, "defensive_xy_u": centers}


def defensive_observation_with_obstacles(observation: dict, contact: dict | None, *, obstacles: dict | None = None) -> dict:
    converted = defensive_observation(observation, contact)
    converted["schema_version"] = OBSTACLE_OBSERVATION_SCHEMA_VERSION
    converted["obstacle_clearance"] = obstacles
    return converted


# A arquitetura continua a cargo do carregador de checkpoints. Adaptadores são escolhidos pelo contrato.
_ADAPTERS = {
    (DEFENSIVE_ENCODER_VERSION, DEFENSIVE_OBSERVATION_CONTRACT): defensive_observation,
    (OBSTACLE_ENCODER_VERSION, OBSTACLE_OBSERVATION_CONTRACT): defensive_observation_with_obstacles,
}


@dataclass(frozen=True)
class MovementDecision:
    action: int
    probabilities: list[float]


class MovementPolicy:
    """Usa apenas a política congelada de um checkpoint local confiável."""

    action_keys = ACTION_KEYS

    @classmethod
    def load(cls, directory: Path, *, stochastic: bool = False, seed: int = 0):
        directory = directory.resolve(strict=True)
        manifest_digest = _file_digest(directory / "manifest.json")
        checkpoint = read_checkpoint(directory)
        if manifest_digest != _file_digest(directory / "manifest.json"):
            raise ValueError("Manifesto mudou durante a leitura; selecione um checkpoint publicado")
        spec = checkpoint.manifest["encoder"]
        adapter = _ADAPTERS.get((spec["version"], spec["observation_contract"]))
        if adapter is None:
            raise ValueError(f"Sem adaptador de transferência para {spec['observation_contract']} v{spec['version']}")
        torch.set_num_threads(1)
        model = load_checkpoint_model(checkpoint, PPO)
        if (not isinstance(model.observation_space, spaces.Box) or model.observation_space.dtype != np.float32
                or not isinstance(model.action_space, spaces.Discrete) or model.action_space.start != 0):
            raise ValueError("Espaços do modelo incompatíveis com os tensores e IDs da transferência")
        if checkpoint.manifest["model_sha256"] != _file_digest(checkpoint.model_path):
            raise ValueError("Pesos mudaram durante a leitura; selecione um checkpoint publicado")
        return cls(checkpoint, model.policy, adapter, manifest_digest, stochastic=stochastic, seed=seed)

    def __init__(self, checkpoint: Checkpoint, policy, adapter, manifest_digest: str, *, stochastic: bool, seed: int):
        self.checkpoint = checkpoint
        self.encoder = checkpoint.encoder
        self.policy = policy
        self.policy.set_training_mode(False)
        self.policy.requires_grad_(False)
        self.adapter = adapter
        self.manifest_sha256 = manifest_digest
        self.stochastic, self.seed = stochastic, seed
        self._generator = torch.Generator(device="cpu").manual_seed(seed) if stochastic else None
        self.parameters = sum(p.numel() for p in self.policy.parameters())
        if any(not torch.isfinite(p).all().item() for p in self.policy.parameters()):
            raise ValueError("O checkpoint contém pesos não finitos")
        self._defense_names = [name for name, _ in ENEMY_GEOMETRY_FIELDS]

    @property
    def period_s(self) -> float:
        return self.checkpoint.experiment.environment.action_ticks * DT

    def transform(self, observation: dict, contact: dict | None, *, obstacles: dict | None = None):
        if self.encoder.obstacle_clearance:
            return self.encoder.encode(self.adapter(observation, contact, obstacles=obstacles))
        return self.encoder.encode(self.adapter(observation, contact))

    def decide(self, vector: np.ndarray) -> MovementDecision:
        with torch.inference_mode():
            tensor, _ = self.policy.obs_to_tensor(vector)
            distribution = self.policy.get_distribution(tensor)
            probs = distribution.distribution.probs
            if probs.shape != (1, len(Action)) or not torch.isfinite(probs).all().item():
                raise ValueError("Distribuição de ações inválida")
            chosen = (distribution.mode() if self._generator is None
                      else torch.multinomial(probs, 1, generator=self._generator))
            return MovementDecision(int(chosen.item()), probs[0].tolist())

    def coverage(self, vector: np.ndarray) -> dict:
        """Denominadores das máscaras escalares e das quatro features defensivas."""
        coverage = {}
        for name, group in self.encoder.groups.items():
            rows = self.encoder.view(vector, name)
            width = len(group.fields)
            present = int(np.count_nonzero(rows[:, -1]))
            # Células vazias podem carregar contagens válidas. Incluímos essas máscaras.
            valid = rows[:, width:2 * width]
            item = {"present": present, "rows": group.rows, "valid": int(np.count_nonzero(valid)),
                    "scalars": int(valid.size)}
            if name in ("common", "priority"):
                item["defensive_valid"] = {field: int(np.count_nonzero(valid[:, i]))
                                           for i, (field, _) in enumerate(group.fields)
                                           if field in self._defense_names}
            coverage[name] = item
        return coverage
