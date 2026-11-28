"""Seleção da política e das opções de rede do PPO."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .experiment import PPOSettings


DEFAULT_ARCHITECTURE = "mlp"


def _mlp(settings: PPOSettings, _observation_layout: dict) -> tuple[str, dict]:
    # A política nativa mantém FlattenExtractor, Tanh e inicialização ortogonal do SB3.
    return "MlpPolicy", {"net_arch": {"pi": list(settings.hidden_layers), "vf": list(settings.hidden_layers)}}


_POLICIES = {DEFAULT_ARCHITECTURE: _mlp}


def validate_architecture(name: str) -> None:
    if not isinstance(name, str) or name not in _POLICIES:
        raise ValueError(f"Arquitetura PPO desconhecida: {name!r}")


def policy_options(settings: PPOSettings, observation_layout: dict) -> tuple[str | type, dict]:
    """Seleciona o alias ou a classe SB3 e seus argumentos com base no encoder."""
    return _POLICIES[settings.architecture](settings, observation_layout)


def transfer_actor(architecture: str, target, source) -> None:
    """Transfere o ator para uma nova etapa de recompensa."""
    if architecture != DEFAULT_ARCHITECTURE:
        raise ValueError(f"Transferência do ator ainda indisponível para {architecture!r}")
    # O extrator da MLP só achata o vetor e não tem parâmetros.
    target.mlp_extractor.policy_net.load_state_dict(source.mlp_extractor.policy_net.state_dict())
    target.action_net.load_state_dict(source.action_net.state_dict())
