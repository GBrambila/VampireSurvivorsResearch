import sys
from types import SimpleNamespace

import pytest

from vs_sim import benchmark, cli, viewer


@pytest.mark.parametrize("app", [cli, benchmark], ids=["cli", "benchmark"])
@pytest.mark.parametrize("flag, value", [("--dt", "inf"), ("--seconds", "nan")])
def test_headless_commands_reject_nonfinite_arguments(app, flag, value, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [app.__name__, flag, value])

    with pytest.raises(SystemExit) as error:
        app.main()

    assert error.value.code == 2


def test_viewer_accumulates_frame_time_into_fixed_steps(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from vs_sim.config import reference_config_path
    monkeypatch.setattr(sys, "argv", ["vs-view", "--fps", "120", "--config", str(reference_config_path())])

    frames = iter((0, 16, 17, 17, 100, 0))
    events = iter([[]] * 5 + [[pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda fps: next(frames)))
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))

    sim = viewer.Simulation()
    step = sim.step
    steps = []

    def record_step(action, dt):
        steps.append(dt)
        return step(action, dt)

    monkeypatch.setattr(viewer, "Simulation", lambda *args, **kwargs: sim)
    monkeypatch.setattr(sim, "step", record_step)

    try:
        viewer.main()
    finally:
        pygame.quit()

    assert steps == [1 / 60] * 6
    assert sim.t == pytest.approx(0.1)


@pytest.mark.parametrize("legacy", [False, True])
def test_viewer_opens_explicit_regression_profiles_and_draws_horizontal_strike(monkeypatch, legacy):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from vs_sim.config import default_config_path, reference_config_path

    argv = ["vs-view", "--config", str(default_config_path() if legacy else reference_config_path())]
    monkeypatch.setattr(sys, "argv", argv)
    frames = iter(([], [pygame.event.Event(pygame.QUIT)]))
    monkeypatch.setattr(pygame.event, "get", lambda: next(frames))
    monkeypatch.setattr(pygame.time, "Clock", lambda: SimpleNamespace(tick=lambda fps: 17))
    simulations = []
    original = viewer.Simulation

    def simulation(*args, **kwargs):
        sim = original(*args, **kwargs)
        simulations.append(sim)
        return sim

    rectangles = []
    draw = pygame.draw.rect

    def record_rect(surface, color, rect, **kwargs):
        rectangles.append(tuple(rect))
        return draw(surface, color, rect, **kwargs)

    monkeypatch.setattr(viewer, "Simulation", simulation)
    monkeypatch.setattr(pygame.draw, "rect", record_rect)
    try:
        viewer.main()
    finally:
        pygame.quit()

    sim, = simulations
    if legacy:
        assert sim.cfg.duration == 300
        assert rectangles == []
    else:
        assert sim.cfg.duration == 60
        assert sim.cfg.weapon_mode == "horizontal_area"
        assert sim.cfg.player_max_hp == 120
        assert sim.cfg.initial_enemy_count == 10
        assert rectangles and set(rectangles) == {(640, 316, 208, 88)}
