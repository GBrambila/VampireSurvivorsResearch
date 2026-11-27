from types import SimpleNamespace

from vs_sim.config import experimental_config_path, load_config
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.playback import Playback


def test_playback_cadence_speed_pause_and_restart_share_the_episode():
    policy = SimpleNamespace(
        config=load_config(experimental_config_path()),
        experiment=SimpleNamespace(environment=EpisodeSettings(horizon_s=1.15)),
        action_from_observation=lambda obs: obs["base"]["input"]["seq"] % 9,
    )
    regular = Playback(policy, seed=19)
    fast = Playback(policy, seed=19)
    fast.change_speed(1)
    assert fast.speed == 2
    for _ in range(30):
        regular.advance_frame(20)
    for _ in range(30):
        fast.advance_frame(10)
    assert regular.episode.sim.snapshot() == fast.episode.sim.snapshot()
    assert regular.last_action == fast.last_action

    snapshot = fast.episode.sim.snapshot()
    fast.toggle_pause()
    fast.advance_frame(10_000)
    assert fast.episode.sim.snapshot() == snapshot
    fast.toggle_pause()
    fast.advance_frame(500)
    regular.advance_frame(1000)
    assert regular.episode.sim.snapshot() == fast.episode.sim.snapshot()
    assert regular.episode.termination == fast.episode.termination == "horizon"
    assert regular.total_reward == fast.total_reward
    fast.restart()
    assert fast.episode.sim.t == 0 and fast.total_reward == 0 and fast.last_action is None
    assert fast.speed == 2 and not fast.paused
