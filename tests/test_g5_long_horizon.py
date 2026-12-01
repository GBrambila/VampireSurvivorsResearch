from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from vs_sim import Simulation, load_config
from vs_sim.config import read_config_data
from vs_sim.rl import Action
from vs_sim.validation import DT, set_controlled_hp
from vs_sim.research.domain_randomization import EnemyPhysics
from vs_sim.research.episode import Episode, EpisodeSettings, RewardWeights, hp_potential
from vs_sim.research.experiment import Experiment


GAMMA = 0.9998
SETTINGS = EpisodeSettings(reward=RewardWeights(.1, .05, 2, hp_potential_v1_gamma=GAMMA))
PROFILE = Path("config/forest_rl_487s_v1.json")


@pytest.fixture(scope="module")
def extended():
    return load_config(PROFILE)


def test_xp010_transfer_changes_only_raw_xp_and_preserves_optimizer(extended, tmp_path):
    pytest.importorskip("stable_baselines3")
    from vs_sim.research.checkpoint import Checkpoint, _scenario_digest
    from vs_sim.research.contact_transfer import long_horizon_plan

    scenario = read_config_data(PROFILE)
    original = Experiment.read(Path("config/rl_ppo_487s_defensive_v1.json"))
    experiment = Experiment.read(Path("config/rl_ppo_487s_defensive_xp010_v1.json"))
    parent = 6_038_016
    directory = tmp_path / "origin" / "checkpoints" / f"step-{parent:08d}"
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    manifest = {"timesteps": parent, "scenario": scenario, "scenario_sha256": _scenario_digest(scenario),
                "model_sha256": "a" * 64}
    source = Checkpoint(directory, extended, original, original.encoder(), manifest)
    output = tmp_path / "xp010"

    for budget, target in ((249_856, 6_287_872), (999_424, 7_037_440)):
        stage = replace(experiment, ppo=replace(experiment.ppo, transitions=budget))
        plan = long_horizon_plan(scenario, stage, source, output)
        assert plan["kind"] == "long_horizon_xp010_v1"
        assert plan["actor"] == plan["critic"] == "preserved"
        assert plan["optimizer"] == "preserve"
        assert plan["parent_timesteps"] + stage.ppo.scheduled_transitions == target
        assert plan["reward_changes"] == {"raw_xp": {"before": .05, "after": .10}}
        assert plan["scenario_sha256"] == manifest["scenario_sha256"]

    changed_reward = replace(experiment.environment.reward, death_penalty=3)
    with pytest.raises(ValueError, match="somente a recompensa de XP bruto"):
        long_horizon_plan(scenario, replace(experiment, environment=replace(experiment.environment, reward=changed_reward)),
                          source, output)
    with pytest.raises(ValueError, match="somente a recompensa de XP bruto"):
        long_horizon_plan(scenario, replace(experiment, ppo=replace(experiment.ppo, learning_rate=.0001)),
                          source, output)
    changed_scenario = {**scenario, "meta": {**scenario["meta"], "notes": "Outro cenário"}}
    with pytest.raises(ValueError, match="mesmo cenário"):
        long_horizon_plan(changed_scenario, experiment, source, output)
    with pytest.raises(ValueError, match="fora da execução de origem"):
        long_horizon_plan(scenario, experiment, source, directory.parent.parent / "xp010")


def test_potential_endpoints_monotonicity_and_discounted_cycle():
    assert (hp_potential(-1), hp_potential(0), hp_potential(.7), hp_potential(1), hp_potential(2)) == (
        0, 0, .47, .5, .5)
    increments = [hp_potential(i / 1000) - hp_potential((i - 1) / 1000) for i in range(1, 1001)]
    assert min(increments) > 0
    assert hp_potential(.7 - 1e-6) == pytest.approx(hp_potential(.7 + 1e-6), abs=3e-7)
    high, low = hp_potential(.8), hp_potential(.4)
    damage, recovery = GAMMA * low - high, GAMMA * high - low
    assert damage < 0 < recovery
    assert damage + GAMMA * recovery == pytest.approx((GAMMA**2 - 1) * high)


def test_potential_uses_fraction_before_and_after_action_and_records_raw_xp(extended, monkeypatch):
    ep = Episode(extended, SETTINGS)
    ep.sim.player.hp = 60

    def changed(*_):
        ep.sim.t += DT
        ep.sim.player.hp = 90
        ep.sim.player.max_hp = 180
        ep.sim.progression.add_xp(ep.sim, 2, collected=True, time=ep.sim.t)

    monkeypatch.setattr(ep, "_advance_action", changed)
    reward, terminated, truncated, info = ep.step(Action.IDLE)
    shaping = (GAMMA - 1) * hp_potential(.5)
    assert not terminated and not truncated
    assert info["reward_components"] == pytest.approx(
        {"survival": .1 * DT, "xp": .1, "death": 0, "hp_potential": shaping})
    assert reward == pytest.approx(.1 * DT + .1 + shaping)


@pytest.mark.parametrize("hp,terminated,truncated", [(80., False, True), (1., True, False)])
def test_death_takes_precedence_over_truncation_at_same_tick(extended, hp, terminated, truncated):
    settings = replace(SETTINGS, horizon_s=DT)
    ep = Episode(extended, settings, seed=4, defensive_geometry=True)
    sim = ep.sim
    sim.player.hp = hp
    sim._add_enemy("GroundEnemy01", 0, 0)
    enemy = sim.enemies[0]
    ox, oy = enemy.body_offset
    px, py = sim.player.body_center
    enemy.x, enemy.y = px - ox, py - oy
    _, done, cut, info = ep.step(Action.IDLE)
    assert (done, cut) == (terminated, truncated)
    assert info["hp_lost"] == min(hp, 9)
    assert info["reward_components"]["death"] == (-2 if terminated else 0)
    final = 0 if terminated else GAMMA * hp_potential((hp - 9) / 120)
    assert info["reward_components"]["hp_potential"] == pytest.approx(final - hp_potential(hp / 120))


def test_experiment_refuses_shaping_with_different_ppo_discount():
    exp = Experiment.read(Path("config/rl_ppo_487s_defensive_v1.json"))
    assert exp.encoder().version == 3 and exp.encoder().shape == (6200,)
    assert exp.ppo.gamma == exp.environment.reward.hp_potential_v1_gamma == GAMMA
    with pytest.raises(ValueError, match="mesmo gamma"):
        replace(exp, ppo=replace(exp.ppo, gamma=.999))


def test_probabilistic_event_advances_schedule_if_skipped(extended):
    first = replace(extended.encounter.events[1], time=1.5, probability=0)
    second = replace(first, time=2, probability=1)
    config = replace(extended, encounter=replace(extended.encounter, events=(first, second)))
    sim = Simulation(config, seed=18)
    sim.step(dt=2)
    assert sim.encounter.executed == [second]
    assert sim.encounter.next_event is None
    assert sum(enemy.special for enemy in sim.enemies) == 50


def test_geometry_of_new_enemy_types_uses_same_dr_scaling(extended):
    physics = EnemyPhysics(1.2, .8)
    ep = Episode(extended, SETTINGS, physics=physics, defensive_geometry=True)
    kinds = ("HeavyEnemy02", "EliteEnemy03")
    for kind in kinds:
        ep.sim._add_enemy(kind, 2, 2)
    for enemy, kind in zip(ep.sim.enemies, kinds, strict=True):
        base, scaled = extended.enemy_types[kind], ep.sim.cfg.enemy_types[kind]
        assert scaled.radius == base.radius * physics.radius_multiplier
        assert scaled.speed == base.speed * physics.speed_multiplier
        assert scaled.hp == base.hp and scaled.contact_damage == base.contact_damage
        assert len(enemy.body_offset_samples) == (3 if kind == "HeavyEnemy02" else 2)
    observation = ep.observe()
    assert observation["perception"]["enemies"][0]["type_raw"] == 17
    assert observation["perception"]["priority_enemies"][0]["type_raw"] == 51


def test_prefix_and_later_waves_to_external_horizon(extended):
    legacy = load_config(Path("config/forest_rl_contact_fidelity_v1.json"))
    # HP controlado em ambas as trajetórias para atingir o corte independentemente da política.
    old = Episode(legacy, replace(SETTINGS, horizon_s=315), seed=2001)
    new = Episode(extended, replace(SETTINGS, horizon_s=487), seed=2001)
    set_controlled_hp(old.sim)
    set_controlled_hp(new.sim)
    assert extended.waves[:len(legacy.waves)] == legacy.waves
    checked = 0
    for step in range(12_000):
        action = 1 + step // 100 % 8
        if not old.termination:
            old.step(action)
        _, terminated, truncated, _ = new.step(action)
        sim = new.sim
        if sim.t < 315:
            assert old.sim.result() == sim.result()
            if step % 100 == 0 or sim.t >= 314.9:
                assert old.sim.snapshot() == sim.snapshot()
                assert old.sim.rng.getstate() == sim.rng.getstate()
                assert old.sim.combat_events == sim.combat_events
                assert old.observe() == new.observe()
                checked += 1
        if step and 329.9 <= sim.t < 330:
            assert any(enemy.experimental_id == 16 for enemy in sim.enemies)
        if sim.t >= 330:
            assert all(enemy.experimental_id != 16 for enemy in sim.enemies)
        if terminated or truncated:
            break
    assert checked >= 45
    assert old.termination == "scenario_end" and old.sim.t == 315
    assert truncated and not terminated and new.termination == "horizon" and not sim.done
    assert sim.t == pytest.approx(487, abs=1e-9)
    assert sim.wave_at().start == 480 and sim.wave_at().refill_interval == 1.5
    events = Counter(event.kind for event in sim.encounter.executed)
    assert events["EliteEnemy01Late"] == events["EliteEnemy03"] == 1
    by_type = {enemy.kind: enemy for enemy in sim.enemies if enemy.special}
    assert by_type["EliteEnemy03"].hp == 27
    assert by_type["EliteEnemy01Late"].hp_max % 5 == 0
    sim.step((0, 0), DT)
    assert sim.t > 487 and not sim.done


def test_sb3_bootstraps_real_environment_truncation_with_final_observation(monkeypatch):
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    from vs_sim.research.env import ResearchEnv

    cfg = load_config(PROFILE)
    settings = replace(SETTINGS, horizon_s=DT)

    class LowInitialHP(ResearchEnv):
        def reset(self, **kwargs):
            _, info = super().reset(**kwargs)
            if not hasattr(self, "seen_reset"):
                self.episode.sim.player.hp = 48
                self.seen_reset = True
            return self.encoder.encode(self.episode.observe()), info

    vec = DummyVecEnv([lambda: LowInitialHP(cfg, settings)])
    env = vec.envs[0]
    fields = env.encoder.groups["global"].fields
    index = next(i for i, (name, _) in enumerate(fields) if name == "hp_fraction")
    captured = {}

    class Capture(BaseCallback):
        def _on_step(self):
            if "first" not in captured:
                captured["first"] = self.locals["infos"][0]
                captured["auto_reset_hp"] = self.locals["new_obs"][0, index]
            return True

        def _on_rollout_end(self):
            captured["rewards"] = self.model.rollout_buffer.rewards.copy()

    try:
        torch.set_num_threads(1)
        model = PPO("MlpPolicy", vec, n_steps=2, batch_size=2, n_epochs=1, gamma=GAMMA)
        monkeypatch.setattr(model.policy, "predict_values", lambda obs: obs[:, index:index + 1] * 2)
        model.learn(total_timesteps=2, callback=Capture())
    finally:
        vec.close()

    first = captured["first"]
    assert first["TimeLimit.truncated"] and first["termination"] == "horizon"
    assert np.isfinite(first["terminal_observation"]).all()
    assert first["terminal_observation"][index] == pytest.approx(.4)
    assert captured["auto_reset_hp"] == 1
    shaping = (GAMMA - 1) * hp_potential(.4)
    assert first["reward_components"]["hp_potential"] == pytest.approx(shaping)
    assert captured["rewards"][0, 0] == pytest.approx(.1 * DT + shaping + GAMMA * .8)
