"""Extratores Deep Sets para os ramos independentes da política PPO."""

from dataclasses import dataclass

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import Tensor, nn
from torch.nn import functional as F


_ENEMY_WIDTH = 32
_GEM_WIDTH = 16
_REGION_WIDTH = 16
_GLOBAL_WIDTH = 32
_WEAPON_WIDTH = 16
_PASSIVE_WIDTH = 8


@dataclass(frozen=True)
class _Group:
    span: slice
    rows: int
    columns: int

    @classmethod
    def from_spec(cls, spec: dict) -> "_Group":
        rows, columns = spec["shape"]
        offset = spec["offset"]
        return cls(slice(offset, offset + rows * columns), rows, columns)

    def view(self, observations: Tensor) -> Tensor:
        return observations[..., self.span].view(observations.shape[0], self.rows, self.columns)

    @property
    def size(self) -> int:
        return self.rows * self.columns


def _encoder(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs), nn.Tanh())


def _adjacent_span(first: _Group, second: _Group) -> slice:
    if first.span.stop != second.span.start:
        raise ValueError("A especificação precisa manter os grupos contíguos")
    return slice(first.span.start, second.span.stop)


def _pool(embeddings: Tensor, presence: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    count = presence.sum(dim=1, dtype=embeddings.dtype)
    mean = torch.where(presence, embeddings, 0.0).sum(dim=1) / count.clamp_min(1)
    maximum = torch.where(presence, embeddings, -torch.inf).amax(dim=1)
    maximum = torch.where(count > 0, maximum, 0.0)
    return mean, maximum, count / embeddings.shape[1]


class DeepSetsExtractor(BaseFeaturesExtractor):
    """Codifica linhas de entidades com pesos compartilhados e preserva grupos ordenados."""

    def __init__(self, observation_space, encoder_spec: dict):
        if (observation_space.shape != tuple(encoder_spec["shape"])
                or encoder_spec["layout"] != "values, valid, present"):
            raise ValueError("Espaço de observação incompatível com a especificação do encoder")
        specs = encoder_spec["groups"]
        groups = {name: _Group.from_spec(spec) for name, spec in specs.items()}
        enemy_fields = specs["common"]["fields"]
        if enemy_fields != specs["priority"]["fields"]:
            raise ValueError("Comuns e prioritários precisam usar os mesmos campos")
        features_dim = (2 * (2 * _ENEMY_WIDTH + 2) + (2 * _GEM_WIDTH + 1)
                        + groups["regions"].rows * _REGION_WIDTH + _GLOBAL_WIDTH + _WEAPON_WIDTH + _PASSIVE_WIDTH)
        super().__init__(observation_space, features_dim)
        self._groups = groups
        common, priority = groups["common"], groups["priority"]
        self._enemy_span = _adjacent_span(common, priority)
        self._enemy_counts = (common.rows, priority.rows)
        self._enemy_shape = (sum(self._enemy_counts), common.columns)
        self._weapon_span = _adjacent_span(groups["weapons"], groups["whip_geometry"])
        self._distance = next(i for i, field in enumerate(enemy_fields) if field["name"] == "distance_u")
        self._distance_valid = len(enemy_fields) + self._distance

        self.enemy_encoder = _encoder(common.columns, 32, _ENEMY_WIDTH)
        self.gem_encoder = _encoder(groups["gems"].columns, 16, _GEM_WIDTH)
        self.region_encoder = _encoder(groups["regions"].columns, 32, _REGION_WIDTH)
        self.global_encoder = _encoder(groups["global"].size, 64, _GLOBAL_WIDTH)
        self.weapon_encoder = _encoder(groups["weapons"].size + groups["whip_geometry"].size, 32, _WEAPON_WIDTH)
        self.passive_encoder = _encoder(groups["passives"].size, 16, _PASSIVE_WIDTH)

    def _encode_enemies(self, enemies: Tensor, presence: Tensor, _global_state: Tensor, _weapon: Tensor) -> Tensor:
        return self.enemy_encoder(torch.where(presence, enemies, 0.0))

    def _encode_enemies_and_context(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        global_state = self.global_encoder(observations[..., self._groups["global"].span])
        weapon = self.weapon_encoder(observations[..., self._weapon_span])
        enemies = observations[..., self._enemy_span].view(observations.shape[0], *self._enemy_shape)
        presence = enemies[..., -1:] > 0
        embeddings = self._encode_enemies(enemies, presence, global_state, weapon)
        return enemies, presence, embeddings, global_state, weapon

    def enemy_embeddings(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """Devolve os embeddings pré-pooling de comuns e prioritários, com seus slots preservados."""
        _, _, embeddings, _, _ = self._encode_enemies_and_context(observations)
        common, priority = embeddings.split(self._enemy_counts, dim=1)
        return common, priority

    def _enemy_features(self, enemies: Tensor, presence: Tensor, embeddings: Tensor) -> tuple[Tensor, ...]:
        known = presence.squeeze(-1) & (enemies[..., self._distance_valid] > 0)
        distances = torch.where(known, enemies[..., self._distance], torch.inf)
        features = []
        for encoded, mask, distance in zip(embeddings.split(self._enemy_counts, dim=1),
                                           presence.split(self._enemy_counts, dim=1),
                                           distances.split(self._enemy_counts, dim=1), strict=True):
            minimum = distance.amin(dim=1, keepdim=True)
            features.extend((*_pool(encoded, mask), torch.where(minimum == torch.inf, -1.0, minimum)))
        return tuple(features)

    def forward(self, observations: Tensor) -> Tensor:
        groups = self._groups
        enemies, presence, embeddings, global_state, weapon = self._encode_enemies_and_context(observations)
        enemy_features = self._enemy_features(enemies, presence, embeddings)

        gems = groups["gems"].view(observations)
        gem_presence = gems[..., -1:] > 0
        gem_embeddings = self.gem_encoder(torch.where(gem_presence, gems, 0.0))
        gem_summary = _pool(gem_embeddings, gem_presence)

        # Regiões ausentes, por exemplo, ainda podem publicar contagens válidas.
        regions = self.region_encoder(groups["regions"].view(observations)).flatten(1)
        passives = self.passive_encoder(observations[..., groups["passives"].span])
        return torch.cat((*enemy_features, *gem_summary, regions, global_state, weapon, passives), dim=1)


class _ContextualEnemyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(_ENEMY_WIDTH + _GLOBAL_WIDTH + _WEAPON_WIDTH, _ENEMY_WIDTH)
        self.output_layer = nn.Linear(_ENEMY_WIDTH, _ENEMY_WIDTH)

    def forward(self, embeddings: Tensor, context: Tensor) -> Tensor:
        # A primeira Linear sobre [h_i, c] equivale à soma das duas projeções.
        # A projeção do contexto é calculada uma vez e tem o único viés dessa camada.
        entity_weights, context_weights = self.input_layer.weight.split(
            (_ENEMY_WIDTH, _GLOBAL_WIDTH + _WEAPON_WIDTH), dim=1,
        )
        entity_term = F.linear(embeddings, entity_weights)
        context_term = F.linear(context, context_weights, self.input_layer.bias).unsqueeze(1)
        residual = self.output_layer((entity_term + context_term).tanh()).tanh()
        return embeddings + residual


class ContextualDeepSetsExtractor(DeepSetsExtractor):
    """Condiciona cada inimigo ao personagem e à arma antes da agregação."""

    def __init__(self, observation_space, encoder_spec: dict):
        super().__init__(observation_space, encoder_spec)
        self.contextual_encoder = _ContextualEnemyEncoder()

    def _encode_enemies(self, enemies: Tensor, presence: Tensor, global_state: Tensor, weapon: Tensor) -> Tensor:
        embeddings = super()._encode_enemies(enemies, presence, global_state, weapon)
        context = torch.cat((global_state, weapon), dim=1)
        return self.contextual_encoder(embeddings, context)
