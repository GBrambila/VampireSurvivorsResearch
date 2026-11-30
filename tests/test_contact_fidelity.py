from dataclasses import asdict, replace
from itertools import groupby
import json
from math import dist, pi
from pathlib import Path
import sys

import pytest

from vs_sim.config import load_config, read_config_data
from vs_sim.gems import GemDrop
from vs_sim.sim import Simulation
from vs_sim.spatial import experimental_to_world
from vs_sim.validation import DT


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "config/forest_rl_315s.json"
CORRECTED = ROOT / "config/forest_rl_contact_fidelity_v1.json"
CAPTURE = Path(__file__).parent / "fixtures/contact_validation_v1.json"


@pytest.fixture(scope="module")
def profile():
    return load_config(CORRECTED)


@pytest.fixture(scope="module")
def capture():
    return json.loads(CAPTURE.read_bytes())


def _isolated(profile):
    return Simulation(replace(profile, waves=(), encounter=None))


def _enemy(sim, type_id, center=None, *, radius=None):
    kind = next(name for name, spec in sim.cfg.enemy_types.items() if spec.experimental_id == type_id)
    sim._add_enemy(kind, 0, 0)
    enemy = sim.enemies[-1]
    enemy.speed = 0.0
    if radius is not None:
        enemy.radius = radius
    if center is not None:
        ox, oy = enemy.body_offset
        enemy.x, enemy.y = center[0] - ox, center[1] - oy
    return enemy


def _place_near_player(sim, enemy, normal=(1, 0), *, gap=-0.002):
    px, py = sim.player.body_center
    ox, oy = enemy.body_offset
    reach = sim.player.radius + enemy.radius + gap
    enemy.x = px + normal[0] * reach - ox
    enemy.y = py + normal[1] * reach - oy


def _gap(sim, enemy):
    return dist(sim.player.body_center, enemy.body_center) - sim.player.radius - enemy.radius


def test_current_pos_can_miss_contact_resolved_from_physical_centers(profile, capture):
    native = next(row for row in capture["geometry_examples"] if row["step"] == 3255)
    rp, re = native["player_semi_axes_u"][0], native["enemy_semi_axes_u"][1]
    assert dist(native["player_xy_u"], native["enemy_xy_u"]) - rp - re > 0.05
    physical_distance = dist(native["player_center_u"], native["enemy_center_u"])
    assert abs(physical_distance - rp - re) < 2e-6

    sim = _isolated(profile)
    sim.player.x, sim.player.y = experimental_to_world(*native["player_xy_u"])
    center = experimental_to_world(*native["player_center_u"])
    assert sim.player.body_center == pytest.approx(center, abs=2e-6)
    assert sim.player.radius == pytest.approx(rp)
    enemy = _enemy(sim, native["type"], radius=re)
    ex, ey = experimental_to_world(*native["enemy_center_u"])
    normal = ((ex - center[0]) / physical_distance, (ey - center[1]) / physical_distance)
    # O callback gravou o fim da separação. A penetração inicial é construída para o teste.
    _place_near_player(sim, enemy, normal)
    world_gap = dist((sim.player.x, sim.player.y), (enemy.x, enemy.y)) - rp - re
    assert world_gap > 0.04
    assert _gap(sim, enemy) == pytest.approx(-0.002)
    sim.step()
    event, = sim.combat_events
    assert (event.kind, event.enemy_id, event.hp_before - event.hp_after) == ("contact_damage", enemy.id, 4)
    assert _gap(sim, enemy) == pytest.approx(1e-6, abs=1e-12)
    assert sim.player.body_center == pytest.approx(center, abs=2e-6)
    sim.step()
    assert sim.combat_events == [event]


@pytest.mark.parametrize("radius,offset", [(0.096, (0.009, -0.126)), (0.108, (0.027, -0.108)),
                                           (0.114, (0.036, -0.099)), (0.120, (0.045, -0.090))])
def test_body_offset_depends_on_radius(profile, radius, offset):
    sim = _isolated(profile)
    enemy = _enemy(sim, 2, radius=radius)
    assert enemy.body_offset == pytest.approx(offset)


def test_enemy_separation_uses_the_same_physical_centers(profile):
    sim = _isolated(profile)
    a = _enemy(sim, 2, (3.0, 1.0), radius=0.108)
    b = _enemy(sim, 7, (3.02, 1.21), radius=0.132)
    limit = (a.radius + b.radius) * (1 - profile.separation.allowed_overlap)
    assert dist((a.x, a.y), (b.x, b.y)) > limit
    assert dist(a.body_center, b.body_center) < limit
    sim.step()
    assert dist(a.body_center, b.body_center) == pytest.approx(limit, abs=2e-6)
    assert sim.player.hp == 120 and not sim.combat_events


def test_replays_recorded_contact_order_and_damage_gate(profile, capture):
    sim = _isolated(profile)
    first = capture["previous_player_damage"]
    sim.player.hp = first["hp_after"]
    sim.player_damage_lock_until = profile.contact_fidelity.damage_lock
    replay = []
    for step, contacts in groupby(capture["sequence"], key=lambda row: row[0]):
        batch = list(contacts)
        sim.t = (step - first["physics_step"] - 1) * DT
        sim.enemies.clear()
        for index, (_, enemy_id, kind, power, _, _, dead, _) in enumerate(batch):
            enemy = _enemy(sim, kind)
            assert enemy.contact_damage == power
            enemy.id = enemy_id
            if dead:
                enemy.hp = 0
            _place_near_player(sim, enemy, (-1 if index else 1, 0))
        before = len(sim.combat_events)
        sim._update_enemies(DT, (0, 0), len(batch), 0.0)
        events = sim.combat_events[before:]
        assert len(batch) == len(events)
        for event, (_, enemy_id, _, power, hp_in, hp_out, dead, lock) in zip(events, batch, strict=True):
            assert (event.enemy_id, event.requested_damage, event.hp_before, event.hp_after) == (
                enemy_id, power, hp_in, hp_out,
            )
            assert event.reason == ("dead" if dead else "receiving_damage" if lock else None)
            replay.append(event)
    damaging = [event for event in replay if event.kind == "contact_damage"]
    assert len(replay) == 98 and len(damaging) == 12
    assert sum(row.hp_before - row.hp_after for row in damaging) == 52
    assert sum(b.time - a.time == pytest.approx(8 * DT) for a, b in zip(damaging, damaging[1:])) == 6
    assert sim.player_hit_cooldown == 0
    sim.reset()
    assert sim.player_damage_lock_until == 0 and not sim.combat_events


def test_new_source_remains_blocked_on_tick_seven_and_hits_on_tick_eight(profile):
    sim = _isolated(profile)
    first, second = _enemy(sim, 2), _enemy(sim, 7)
    _place_near_player(sim, first)
    _place_near_player(sim, second, (-1, 0))
    sim.step()
    assert [event.enemy_id for event in sim.combat_events] == [first.id, second.id]
    assert [event.reason for event in sim.combat_events] == [None, "receiving_damage"]
    assert sim.player.hp == 116
    sim.enemies.remove(first)
    for _ in range(7):
        _place_near_player(sim, second)
        sim.step()
        assert sim.combat_events[-1].reason == "receiving_damage"
    _place_near_player(sim, second)
    sim.step()
    assert sim.player.hp == 107 and sim.combat_events[-1].reason is None
    assert sim.player_hit_cooldown == 0


def test_native_invulnerability_channel_is_separate_from_damage_lock(profile):
    sim = _isolated(profile)
    enemy = _enemy(sim, 2)
    _place_near_player(sim, enemy)
    sim.player_hit_cooldown = 0.15
    sim.step()
    assert sim.player.hp == 120 and sim.player_damage_lock_until == 0
    assert sim.combat_events[-1].reason == "invulnerability"


@pytest.mark.parametrize("level", (4, 5, 10, 14))
def test_encirclement_scales_only_hp_at_spawn(profile, level):
    old, new = Simulation(load_config(LEGACY), seed=2101), Simulation(profile, seed=2101)
    for sim in (old, new):
        sim.player.level = level
        sim.t = 300
        event, = [event for event in sim.cfg.encounter.events if event.formation == "encirclement"]
        assert event.time == sim.t and event.count == 100
        sim.encounter.spawn_special(sim, event)
    assert len(old.enemies) == len(new.enemies) == 100
    for a, b in zip(old.enemies, new.enemies, strict=True):
        assert a.hp == 42 and b.hp == b.hp_max == 3 * level
        assert replace(a, hp=b.hp, hp_max=b.hp_max) == b
    assert old.rng.getstate() == new.rng.getstate()


def test_player_movement_whip_and_gems_keep_world_origins(profile):
    old, new = _isolated(load_config(LEGACY)), _isolated(profile)
    for sim in (old, new):
        enemy = _enemy(sim, 2, radius=0.108)
        enemy.x, enemy.y = 0.75, 0.0
        sim.progression.gems.drop(0.0, 0.092, GemDrop(1, "BlueGem"))
        sim.advance_ticks((0, 0), 2)
        assert sim.progression.collected_xp == 1
        sim.advance_ticks((1, 0), 20)
        sim.advance_ticks((0, 0), 64)
    assert old.player.x == new.player.x == pytest.approx(20 * DT * profile.player_speed)
    assert old.player.y == new.player.y == 0
    assert old.combat_events == new.combat_events
    assert old.kills == new.kills == 1
    for sim in (old, new):
        weapon = sim.progression.inventory["HorizontalSlash"].runtime
        assert weapon.attacks[0].origin == (sim.player.x, sim.player.y)
    assert old.progression.gems.entities == new.progression.gems.entities


@pytest.mark.parametrize("factor", (0.8, 1.2))
def test_randomization_scales_offsets_and_radius_from_base_at_reset(profile, factor):
    from vs_sim.research.domain_randomization import EnemyPhysics, ORIGINAL_PHYSICS
    from vs_sim.research.episode import Episode, EpisodeSettings

    variation = EnemyPhysics(1.2, factor)
    episode = Episode(profile, EpisodeSettings(), seed=2101, physics=variation)
    sim = episode.sim
    enemy = _enemy(sim, 2, radius=factor * 0.108)
    assert enemy.body_offset == pytest.approx((factor * 0.027, factor * -0.108))
    assert sim.player.body_offset == (-0.01, -0.07)
    assert sim.cfg.enemy_types[enemy.kind].radius == pytest.approx(factor * 0.096)
    assert sim.cfg.enemy_types[enemy.kind].speed == pytest.approx(1.2 * 0.35574)
    _place_near_player(sim, enemy)
    sim.step()
    assert _gap(sim, enemy) == pytest.approx(1e-6)
    assert sim.combat_events[0].kind == "contact_damage"
    episode.reset(2101, physics=ORIGINAL_PHYSICS)
    assert sim.cfg is profile
    assert _enemy(sim, 2, radius=0.108).body_offset == pytest.approx((0.027, -0.108))
    episode.reset(2101, physics=variation)
    assert _enemy(sim, 2, radius=factor * 0.108).body_offset == enemy.body_offset


def test_versioned_geometry_keeps_v2_unmodified_and_reports_missing_centers(profile):
    np = pytest.importorskip("numpy")
    from vs_sim.research.domain_randomization import EnemyPhysics
    from vs_sim.research.encoder import DEFENSIVE_ENCODER_VERSION, GEOMETRY_ENCODER_VERSION, Encoder
    from vs_sim.research.observation import ObservationV2

    sim = Simulation(EnemyPhysics(1.0, 1.2).apply(profile))
    sim.enemies.clear()
    known = _enemy(sim, 2, (-0.01, -0.32), radius=0.108 * 1.2)
    unknown = _enemy(sim, 3, (1.25, 0.0))
    known.desired_velocity = unknown.desired_velocity = (0.4, 0.2)
    sim.player.velocity = (0.0, 0.0)
    v2 = ObservationV2(sim).observe()
    defensive = ObservationV2(sim, defensive_geometry=True).observe()
    assert defensive["base"] == v2["base"] and defensive["perception"] == v2["perception"]
    assert v2["kind"] == "ai_observation" and v2["schema_version"] == 2
    assert defensive["defensive_xy_u"]["enemies"][0] == pytest.approx([0.0, 0.25])
    assert defensive["defensive_xy_u"]["priority_enemies"] == [None]
    old, new = Encoder(version=GEOMETRY_ENCODER_VERSION), Encoder(version=DEFENSIVE_ENCODER_VERSION)
    assert old.shape == new.shape == (6200,)
    assert old.specification()["observation_contract"] != new.specification()["observation_contract"]
    assert old.specification()["groups"] == new.specification()["groups"]
    with pytest.raises(ValueError, match="contrato de observação"):
        old.encode(defensive)
    with pytest.raises(ValueError, match="contrato de observação"):
        new.encode(v2)
    old_values, values = old.encode(v2), new.encode(defensive)
    assert np.isfinite(values).all()
    for group in ("global", "regions", "gems", "weapons", "whip_geometry", "passives"):
        np.testing.assert_array_equal(old.view(old_values, group), new.view(values, group))
    fields = [name for name, _ in new.groups["common"].fields]
    clearance, closing = fields.index("clearance_u"), fields.index("closing_u_s")
    common = new.view(values, "common")[0]
    priority = new.view(values, "priority")[0]
    gap = 0.25 - 0.09 - known.radius
    assert common[clearance] == pytest.approx(gap / (gap + 0.1))
    assert common[closing] == pytest.approx(0.2 / 1.2)
    assert common[clearance + len(fields)] == common[closing + len(fields)] == 1
    assert priority[clearance + len(fields)] == priority[closing + len(fields)] == 0
    assert priority[fields.index("relative_vx") + len(fields)] == 1
    pin, = v2["perception"]["enemies"]
    assert pin["body"]["radius_u"] == known.radius
    assert any(region["footprint_u2"]["sum"] == pytest.approx(pi * known.radius**2, abs=1e-6)
               for region in v2["perception"]["regions"] if region["footprint_u2"])
    with pytest.raises(ValueError, match="física de contato"):
        ObservationV2(Simulation(load_config(LEGACY)), defensive_geometry=True)


def test_overlay_only_changes_contact_and_the_300_second_event(profile):
    original = read_config_data(LEGACY)
    restored = read_config_data(CORRECTED, contact_base=original)
    del restored["contact_fidelity"]
    matched = [row for row in restored["encounter"]["events"] if "hp_per_player_level" in row]
    assert len(matched) == 1 and matched[0].pop("hp_per_player_level") == 3
    assert restored == original == read_config_data(LEGACY)
    assert profile.contact_cooldown == 8 * DT and profile.player_invulnerability == 0


def test_checkpoint_does_not_accept_defensive_encoder_by_shape(tmp_path):
    pytest.importorskip("stable_baselines3")
    from vs_sim.research.architecture import policy_options
    from vs_sim.research.checkpoint import read_checkpoint
    from vs_sim.research.encoder import DEFENSIVE_ENCODER_VERSION, Encoder
    from vs_sim.research.experiment import Experiment

    experiment = Experiment.read(ROOT / "config/rl_ppo_fresh_v2g_xp050_gamma999.json")
    encoder = Encoder(version=DEFENSIVE_ENCODER_VERSION)
    with pytest.raises(ValueError, match="Versão do encoder"):
        policy_options(experiment.ppo, encoder.specification())
    manifest = {"format_version": 1, "algorithm": "PPO", "architecture": experiment.ppo.architecture,
                "encoder": encoder.specification(), "experiment": asdict(experiment)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Layout do encoder"):
        read_checkpoint(tmp_path)


def test_evaluation_modes_require_explicit_defensive_transfer(monkeypatch, capsys):
    pytest.importorskip("stable_baselines3")
    from scripts.evaluate_domain_randomization import main

    args = ["evaluate", "--plan", "--condition", "original", "--contact-mode", "corrected-defensive"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "--allow-defensive-transfer" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [*args, "--allow-defensive-transfer"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["inference_encoder_version"] == 3
    assert report["independent_seeds"] == list(range(2101, 2121))
    assert report["reserved_unused"] == list(range(3001, 3011))
