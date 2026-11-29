"""Seleção da política e das opções de rede do PPO."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .experiment import PPOSettings


DEFAULT_ARCHITECTURE = "mlp"
GEOMETRY_ARCHITECTURE = "deep_sets_contextual_geometry"


def _mlp(settings: PPOSettings, _observation_layout: dict) -> tuple[str, dict]:
    # A política nativa mantém FlattenExtractor, Tanh e inicialização ortogonal do SB3.
    return "MlpPolicy", {"net_arch": {"pi": list(settings.hidden_layers), "vf": list(settings.hidden_layers)}}


def _deep_sets(settings: PPOSettings, observation_layout: dict) -> tuple[str, dict]:
    from torch import nn

    from .deep_sets import ContextualDeepSetsExtractor, DeepSetsExtractor

    extractor = DeepSetsExtractor if settings.architecture == "deep_sets" else ContextualDeepSetsExtractor

    return "MlpPolicy", {
        "features_extractor_class": extractor,
        "features_extractor_kwargs": {"encoder_spec": observation_layout},
        "share_features_extractor": False,
        "net_arch": {"pi": [128, 128], "vf": [128, 128]},
        "activation_fn": nn.Tanh,
        "ortho_init": True,
    }


_POLICIES = {DEFAULT_ARCHITECTURE: _mlp, "deep_sets": _deep_sets, "deep_sets_contextual": _deep_sets,
             GEOMETRY_ARCHITECTURE: _deep_sets}
ARCHITECTURES = tuple(_POLICIES)


def validate_architecture(name: str) -> None:
    if not isinstance(name, str) or name not in _POLICIES:
        raise ValueError(f"Arquitetura PPO desconhecida: {name!r}")


def _encoder_version(architecture: str) -> int:
    from .encoder import ENCODER_VERSION, GEOMETRY_ENCODER_VERSION

    return GEOMETRY_ENCODER_VERSION if architecture == GEOMETRY_ARCHITECTURE else ENCODER_VERSION


def observation_encoder(architecture: str, common_limit: int):
    from .encoder import Encoder

    validate_architecture(architecture)
    return Encoder(common_limit, version=_encoder_version(architecture))


def policy_options(settings: PPOSettings, observation_layout: dict) -> tuple[str | type, dict]:
    """Seleciona o alias ou a classe SB3 e seus argumentos com base no encoder."""
    if observation_layout.get("version") != _encoder_version(settings.architecture):
        raise ValueError("Versão do encoder incompatível com a arquitetura PPO")
    return _POLICIES[settings.architecture](settings, observation_layout)


def transfer_actor(architecture: str, target, source) -> None:
    """Transfere o ator para uma nova etapa de recompensa."""
    validate_architecture(architecture)
    if (target.share_features_extractor != (architecture == DEFAULT_ARCHITECTURE)
            or target.observation_space != source.observation_space or target.action_space != source.action_space
            or target.features_extractor_class is not source.features_extractor_class
            or target.features_extractor_kwargs != source.features_extractor_kwargs
            or target.share_features_extractor != source.share_features_extractor
            or target.net_arch != source.net_arch or target.activation_fn is not source.activation_fn):
        raise ValueError("A transferência exige atores estruturalmente compatíveis")
    if target.share_features_extractor and next(target.pi_features_extractor.parameters(), None) is not None:
        raise ValueError("A transferência do ator exige um extrator de parâmetros independente do crítico")

    target.pi_features_extractor.load_state_dict(source.pi_features_extractor.state_dict())
    target.mlp_extractor.policy_net.load_state_dict(source.mlp_extractor.policy_net.state_dict())
    target.action_net.load_state_dict(source.action_net.state_dict())
