from __future__ import annotations
from dataclasses import asdict, replace
import math
import pytest
from vs_sim.config import WaveSpec, load_config
from vs_sim.sim import Enemy, Orb, Simulation


def circle_action( t: float, ) -> tuple[float, float]:
    angle = (
        t * 0.55
    )
    return (
        math.cos(angle),
        math.sin(angle),
    )

def advance( sim: Simulation, seconds: float, dt: float = 1 / 60, ) -> None:
    target = min(
        seconds,
        sim.cfg.duration,
    )
    while (
        not sim.done
        and sim.t < target - 1e-12
    ):
        sim.step(
            circle_action(
                sim.t
            ),
            min(
                dt,
                target
                - sim.t,
            ),
        )

def test_config_covers_exactly_five_minutes() -> None:
    cfg = load_config()
    assert (
        cfg.duration
        == 300.0
    )
    assert (
        cfg.waves[0].start
        == 0
    )
    assert (
        cfg.waves[-1].end
        == 300
    )
    for (
        left,
        right,
    ) in zip(
        cfg.waves,
        cfg.waves[1:],
    ):
        assert (
            left.end
            == right.start
        )

def test_same_seed_same_policy_is_deterministic() -> None:
    sim_a = Simulation(
        seed=123
    )
    sim_b = Simulation(
        seed=123
    )
    for _ in range(
        1800
    ):
        action = circle_action(
            sim_a.t
        )
        result_a = sim_a.step(
            action,
            1 / 60,
        )
        result_b = sim_b.step(
            action,
            1 / 60,
        )
        assert (
            result_a
            == result_b
        )
    assert (
        sim_a.snapshot()
        == sim_b.snapshot()
    )

def test_spawn_cap_is_respected() -> None:
    sim = Simulation(
        seed=7
    )
    for _ in range(
        60 * 150
    ):
        wave = sim.wave_at()
        if (
            wave is None
            or sim.done
        ):
            break
        sim.step(
            (
                0.0,
                0.0,
            ),
            1 / 60,
        )
        assert (
            len(sim.enemies)
            <= wave.max_alive
        )
        if sim.player.hp <= 0:
            break

def test_time_limit_ends_episode_as_victory_if_alive() -> None:
    sim = Simulation(
        seed=1
    )
    # HP artificialmente alto apenas para testar
    # a logica do limite de 300 segundos.
    sim.player.max_hp = (
        1_000_000
    )
    sim.player.hp = (
        1_000_000
    )
    while not sim.done:
        sim.step(
            circle_action(
                sim.t
            ),
            min(
                0.25,
                sim.cfg.duration
                - sim.t,
            ),
        )
    assert (
        sim.t
        == pytest.approx(
            300.0
        )
    )
    assert sim.done
    assert sim.victory

def test_invalid_dt_rejected() -> None:
    sim = Simulation(
        seed=1
    )
    with pytest.raises(
        ValueError
    ):
        sim.step(
            (
                0,
                0,
            ),
            0,
        )
    with pytest.raises(
        ValueError
    ):
        sim.step(
            (
                0,
                0,
            ),
            float("nan"),
        )

def test_action_is_normalized() -> None:
    sim = Simulation(
        seed=1
    )
    x0 = sim.player.x
    y0 = sim.player.y
    sim.step(
        (
            10.0,
            0.0,
        ),
        0.5,
    )
    assert (
        sim.player.x
        - x0
        == pytest.approx(
            sim.player.speed
            * 0.5
        )
    )
    assert (
        sim.player.y
        == pytest.approx(
            y0
        )
    )


def test_weapon_fires_once_after_idle_period() -> None:
    cfg = load_config()
    empty_wave = replace(cfg.waves[0], spawn_rate=0.0)
    sim = Simulation(replace(cfg, waves=(empty_wave, *cfg.waves[1:])))
    for _ in range(3 * 60):
        sim.step()
    assert not sim.enemies

    enemy_spec = cfg.enemy_types["skeleton"]
    target = Enemy(
        id=1,
        kind="skeleton",
        x=cfg.weapon_range / 2,
        y=0.0,
        **asdict(enemy_spec),
    )
    sim.enemies.append(target)

    sim.step()
    assert target.hp == enemy_spec.hp - cfg.weapon_damage
    sim.step()
    assert target.hp == enemy_spec.hp - cfg.weapon_damage


@pytest.mark.parametrize(
    "weapon_timer",
    [
        pytest.param(0.0, id="weapon-ready"),
        pytest.param(1.0, id="weapon-cooling-down"),
    ],
)
def test_lethal_contact_stops_player_attack_and_collection(weapon_timer: float) -> None:
    sim = Simulation()
    enemy_spec = sim.cfg.enemy_types["bat"]
    enemy = Enemy(id=1, kind="bat", x=0.0, y=0.0, **asdict(enemy_spec))
    orb = Orb(x=0.0, y=0.0, value=sim.player.xp_to_next)
    sim.enemies.append(enemy)
    sim.orbs.append(orb)
    sim.player.hp = enemy_spec.contact_damage - 1.0
    sim.weapon_timer = weapon_timer

    result = sim.step()

    assert result.done
    assert not result.victory
    assert result.time == pytest.approx(1 / 60)
    assert result.player_hp == 0.0
    assert result.damage_taken == enemy_spec.contact_damage
    assert result.kills == 0
    assert enemy.hp == enemy_spec.hp
    assert sim.orbs == [orb]
    assert result.xp == 0
    assert result.level == 1


@pytest.mark.parametrize("mode", ["nearest", "directional_area"])
def test_out_of_range_enemy_does_not_bank_attacks(mode: str) -> None:
    cfg = replace(load_config(), waves=(), weapon_mode=mode, weapon_area_width=10)
    sim = Simulation(cfg)
    spec = replace(cfg.enemy_types["skeleton"], speed=0, hp=100)
    target = Enemy(id=1, kind="skeleton", x=cfg.weapon_range + 1, y=0, **asdict(spec))
    sim.enemies.append(target)

    sim.step(dt=5)
    assert target.hp == spec.hp
    timer_out_of_range = sim.weapon_timer
    sim.step((1, 0))

    assert target.hp == spec.hp - cfg.weapon_damage
    assert timer_out_of_range == 0
    sim.step()
    assert target.hp == spec.hp - cfg.weapon_damage


def test_partial_spawn_cap_discards_blocked_quota_before_next_wave() -> None:
    base = load_config()
    cfg = replace(
        base,
        weapon_range=0,
        enemy_types={"bat": replace(base.enemy_types["bat"], speed=0)},
        waves=(
            WaveSpec(0, 10, 1.8, 1, {"bat": 1}),
            WaveSpec(10, base.duration, 0, 30, {"bat": 1}),
        ),
    )
    sim = Simulation(cfg)

    assert sim.step(dt=10).enemies == 1
    budget_at_cap = sim.spawn_budget
    assert sim.step().enemies == 1
    assert 0 <= budget_at_cap < 1


def test_step_crossing_waves_matches_steps_split_at_boundaries() -> None:
    cfg = replace(
        load_config(),
        duration=3.0,
        waves=(
            WaveSpec(0.0, 1.0, 1.0, 10, {"bat": 1.0}),
            WaveSpec(1.0, 2.0, 2.0, 10, {"zombie": 1.0}),
            WaveSpec(2.0, 3.0, 3.0, 10, {"ghost": 1.0}),
        ),
    )
    sim = Simulation(cfg)
    split = Simulation(cfg)
    action = (1.0, 0.0)

    sim.step(action, dt=2.5)
    for dt in (1.0, 1.0, 0.5):
        split.step(action, dt)

    assert [enemy.kind for enemy in sim.enemies] == ["bat", "zombie", "zombie", "ghost"]
    assert sim.spawn_budget == pytest.approx(0.5)
    assert sim.snapshot() == split.snapshot()


def test_step_crossing_waves_stops_at_lethal_substep() -> None:
    cfg = load_config()
    sim = Simulation(
        replace(
            cfg,
            duration=2.0,
            waves=(
                WaveSpec(0.0, 1.0, 0.0, 10, {"bat": 1.0}),
                WaveSpec(1.0, 2.0, 2.0, 10, {"zombie": 1.0}),
            ),
        )
    )
    spec = cfg.enemy_types["bat"]
    sim.enemies.append(Enemy(id=1, kind="bat", x=0.0, y=0.0, **asdict(spec)))
    sim.player.hp = spec.contact_damage

    result = sim.step(dt=1.5)

    assert result.done and not result.victory
    assert result.time == 1.0
    assert [enemy.kind for enemy in sim.enemies] == ["bat"]


def test_zero_weight_cannot_be_selected(monkeypatch) -> None:
    cfg = load_config()
    wave = WaveSpec(0.0, cfg.duration, 1.0, 1, {"bat": 0.0, "zombie": 1.0})
    sim = Simulation(replace(cfg, waves=(wave,)))
    monkeypatch.setattr(sim.rng, "random", lambda: 0.0)

    sim.step(dt=1.0)

    assert [enemy.kind for enemy in sim.enemies] == ["zombie"]


@pytest.mark.parametrize(
    "action",
    [(math.nan, 0), (0, math.inf), (1,), (1, 0, 0), (None, 0), None, "12"],
)
def test_invalid_action_leaves_state_unchanged(action) -> None:
    sim = Simulation()
    before = sim.snapshot()

    with pytest.raises(ValueError, match="ação"):
        sim.step(action)

    assert sim.snapshot() == before


@pytest.mark.parametrize("dt", [math.inf, -math.inf, -1.0, None, "0.1"])
def test_invalid_time_step_leaves_state_unchanged(dt) -> None:
    sim = Simulation()
    before = sim.snapshot()

    with pytest.raises(ValueError, match="dt"):
        sim.step(dt=dt)

    assert sim.snapshot() == before


def test_step_rejects_dt_that_cannot_advance_clock() -> None:
    sim = Simulation()
    sim.step(dt=1.0)
    before = sim.snapshot()

    with pytest.raises(ValueError, match="dt"):
        sim.step(dt=math.ulp(sim.t) / 4)

    assert sim.snapshot() == before


def test_normalizes_large_finite_action_without_overflow() -> None:
    sim = Simulation()
    dt = 1 / 60

    sim.step((1.7e308, 1.7e308), dt)

    expected = sim.player.speed * dt / math.sqrt(2)
    assert (sim.player.x, sim.player.y) == pytest.approx((expected, expected))


def test_enemy_contact_at_tangency_survives_rounding() -> None:
    sim = Simulation(replace(load_config(), waves=(), weapon_range=0.0))
    spec = sim.cfg.enemy_types["bat"]
    sim.enemies.append(Enemy(id=1, kind="bat", x=22.0, y=27.0, **asdict(spec)))

    result = sim.step(dt=1.0)

    assert result.damage_taken == spec.contact_damage


@pytest.mark.parametrize("touch_cd, hits", [(0.0, 1), (0.5, 1), (0.75, 0)])
def test_swept_enemy_contact_respects_remaining_cooldown(touch_cd: float, hits: int) -> None:
    sim = Simulation(replace(load_config(), waves=(), weapon_range=0.0))
    spec = replace(sim.cfg.enemy_types["bat"], speed=0.0)
    sim.enemies.append(
        Enemy(
            id=1,
            kind="bat",
            x=sim.player.speed / 2,
            y=0.0,
            touch_cd=touch_cd,
            **asdict(spec),
        )
    )

    result = sim.step((1.0, 0.0), dt=1.0)

    assert result.damage_taken == hits * spec.contact_damage


def test_spawned_enemy_cannot_touch_player_earlier_in_step(monkeypatch) -> None:
    base = load_config()
    spec = replace(base.enemy_types["bat"], speed=0.0)
    radius = base.player_speed / 2
    cfg = replace(
        base,
        weapon_range=0.0,
        enemy_types={"bat": spec},
        waves=(WaveSpec(0.0, base.duration, 1.0, 1, {"bat": 1.0}),),
        spawn_min_radius=radius,
        spawn_max_radius=radius,
    )
    sim = Simulation(cfg)
    monkeypatch.setattr(sim.rng, "random", lambda: 0.5)

    result = sim.step((1.0, 0.0), dt=1.0)

    assert result.enemies == 1
    assert sim.enemies[0].x == pytest.approx(radius)
    assert result.damage_taken == 0.0


def test_collects_orbs_along_path_without_collecting_new_drop_retroactively() -> None:
    sim = Simulation(replace(load_config(), waves=()))
    midpoint = sim.player.speed / 2
    collect_radius = sim.player.collect_radius
    tangent_orb = Orb(x=midpoint, y=collect_radius, value=2)
    missed_orb = Orb(x=midpoint, y=collect_radius + 1, value=3)
    sim.orbs.extend((tangent_orb, missed_orb))
    spec = replace(sim.cfg.enemy_types["bat"], speed=0.0)
    enemy = Enemy(id=1, kind="bat", x=midpoint, y=0.0, **asdict(spec))
    sim.enemies.append(enemy)

    result = sim.step((1.0, 0.0), dt=1.0)

    assert result.kills == 1
    assert result.xp == tangent_orb.value
    assert sim.orbs == [missed_orb, Orb(x=midpoint, y=0.0, value=spec.xp)]
