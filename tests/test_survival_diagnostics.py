from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("stable_baselines3")

import torch

from scripts import diagnose_survival as diagnostic
from scripts.summarize_survival import _hp
from vs_sim.attacks import CombatEvent
from vs_sim.config import experimental_config_path, load_config
from vs_sim.research.checkpoint import LoadedPolicy
from vs_sim.research.encoder import Encoder
from vs_sim.research.episode import Episode, EpisodeSettings
from vs_sim.research.observation import ObservationOptions
from vs_sim.rl import Action


@pytest.fixture
def config():
    return load_config(experimental_config_path())


def test_episode_record_reports_effective_weapon_damage(config):
    ep = Episode(config, EpisodeSettings())
    ep.sim.combat_events.extend((
        CombatEvent("attack_created", 1.0, attack_id=1),
        CombatEvent("damage", 1.1, attack_id=1, enemy_id=1, requested_damage=5.0, hp_before=2.0, hp_after=0.0),
        CombatEvent("damage", 1.1, attack_id=1, enemy_id=2, requested_damage=5.0, hp_before=7.0, hp_after=2.0),
        CombatEvent("attack_created", 2.0, attack_id=2),
    ))
    row = diagnostic._episode_record(ep, diagnostic.CombatProbe(ep.sim), [], [], marks=())
    assert row["damage_dealt"] == 7.0
    assert row["damage_dealt_per_attack"] == 3.5


def test_probe_captures_effective_contact_without_changing_simulation(config):
    ep = Episode(config, EpisodeSettings(), seed=2101)
    sim = ep.sim
    sim.enemies.clear()
    sim.player.hp = 3
    sim._add_enemy("FlyingEnemy01", 0.01, -0.01)
    control = deepcopy(ep)
    probe = diagnostic.CombatProbe(sim)
    with patch.object(sim, "_advance", probe.advance), patch.object(sim, "_update_enemies", probe.update_enemies):
        actual = diagnostic._transition(ep, Action.IDLE)
    assert actual == diagnostic._transition(control, Action.IDLE)
    assert diagnostic._state_hash(ep) == diagnostic._state_hash(control)
    hit, = probe.contacts
    assert hit["requested_damage"] == 5 and hit["hp_lost"] == 3
    assert hit["hp_after"] == 0 and hit["enemy_at_tick_end"]["kind"] == "FlyingEnemy01"
    assert hit["enemy_at_tick_end"]["xy_u"][1] > 0 and hit["wave"] == 1
    after_death = diagnostic._mark(ep, probe, 15)
    control.termination = "horizon"
    missing = diagnostic._mark(control, probe, 15)
    health = _hp([after_death, missing])
    assert health["statuses"] == {"earlier_death": 1, "missing": 1}
    assert health["survivors"]["n"] == 0
    assert health["unconditional"]["n"] == 1 and health["unconditional"]["mean"] == 0


def test_cause_row_and_region_are_reconstructed_before_truncation(config):
    ep = Episode(config, EpisodeSettings(observation=ObservationOptions(common_limit=1)), seed=2101)
    sim = ep.sim
    sim.enemies.clear()
    sim._add_enemy("FlyingEnemy03", 0.00, -0.20)
    sim._add_enemy("FlyingEnemy01", 0.00, -0.30)
    observation = ep.observe()
    enemies = {e.id: {**diagnostic._enemy(e, sim.player), "enumeration": n} for n, e in enumerate(sim.enemies)}
    first, second = (diagnostic._representation(observation, enemies, e.id) for e in sim.enemies)
    assert first["source"] == "detailed" and first["row"] == 0
    assert second["source"] == "region_only" and second["row"] is None
    assert first["region"] == second["region"] and first["region"]["enemy_count"] == 2
    assert diagnostic._representation(observation, enemies, 65000) == {"source": "absent_before_decision"}


def test_replay_hash_ignores_set_bucket_order_in_gem_index(config):
    ep = Episode(config, EpisodeSettings(), seed=2101)
    peer = deepcopy(ep)
    ep.sim.progression.gems._grid = {(0, 0): {1, 9, 17}}
    peer.sim.progression.gems._grid = {(0, 0): {17, 9, 1}}
    assert diagnostic._state_hash(ep) == diagnostic._state_hash(peer)
    peer.sim.progression.gems._grid[(0, 0)].remove(17)
    assert diagnostic._state_hash(ep) != diagnostic._state_hash(peer)


class _East:
    def set_training_mode(self, mode):
        assert mode is False

    def obs_to_tensor(self, vector):
        return torch.as_tensor(vector).view(1, -1), False

    def get_distribution(self, tensor):
        probabilities = torch.full((1, len(Action)), 0.025)
        probabilities[0, Action.EAST] = 0.80
        return SimpleNamespace(distribution=torch.distributions.Categorical(probs=probabilities))


def test_stochastic_inference_reproduces_existing_sampler():
    policy = _East()
    loaded = LoadedPolicy(None, SimpleNamespace(policy=policy))
    generator = torch.Generator(device="cpu").manual_seed(2120)
    vector = Encoder().encode({"kind": "ai_observation", "schema_version": 2})
    stock = loaded.stochastic_action(2120)
    ours = [diagnostic._infer(policy, vector, generator)[0] for _ in range(40)]
    assert ours == [stock(vector) for _ in range(40)] and len(set(ours)) > 1


def test_replay_original_and_nine_actions_from_a_damage_state(config, monkeypatch):
    settings = replace(EpisodeSettings(), horizon_s=0.7)
    encoder = Encoder()
    loaded = SimpleNamespace(config=config, experiment=SimpleNamespace(environment=settings),
                             checkpoint=SimpleNamespace(encoder=encoder), model=SimpleNamespace(policy=_East()))

    def controlled(cfg, episode_settings, *, seed):
        ep = Episode(cfg, episode_settings, seed=seed)
        ep.sim.enemies.clear()
        ep.sim._add_enemy("FlyingEnemy01", 0, 0)
        threat = ep.sim.enemies[-1]
        threat.x = ep.sim.player.radius + threat.radius + 0.012
        return ep

    monkeypatch.setattr(diagnostic, "Episode", controlled)
    metrics, contacts, trace, candidates = diagnostic.collect_episode(loaded, 2101, "deterministic")
    assert metrics["hp_lost"] == sum(r["hp_lost"] for r in contacts) > 0
    assert contacts[0]["action"] == Action.EAST and contacts[0]["toward_attacker"] > 0.99
    ep = controlled(config, settings, seed=2101)
    before = diagnostic._state_hash(ep)
    row = diagnostic._replay_case(ep, loaded, trace, 0, candidates[0])
    assert row["verified_observation"] and row["verified_original_transition"] and row["verified_follow_actions"]
    assert row["immediate"] == "avoidable" and Action.WEST in row["safe_actions"]
    assert [variant["action"] for variant in row["alternatives"]] == list(Action)
    assert diagnostic._state_hash(ep) == before
