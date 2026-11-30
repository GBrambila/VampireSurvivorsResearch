"""Exposição e resultados de coleta por faixas fixas de novas transições."""

from bisect import bisect_right
from dataclasses import dataclass


DOMAINS = ("nominal", "randomized")
# O último compartimento inclui os valores acima do último limite.
HP_BINS = (0, 20, 40, 60, 80, 100, 120)
XP_BINS = (0, 25, 50, 100, 200, 300, 400)
EPS = 1e-8


def _by_wave():
    return {"transitions": 0, "exposure_s": 0.0, "episodes_reaching_wave": 0,
            "hp_at_decision_end_bins": [0] * len(HP_BINS), "xp_at_decision_end_bins": [0] * len(XP_BINS)}


def _by_domain(waves):
    return {"episodes_started": 0, "episodes_carried_in": 0, "episodes_completed": 0,
            "completed_crossing_left": 0, "deaths": 0, "survival_s_sum": 0.0,
            "return_sum": 0.0, "xp_collected_sum": 0, "waves": {str(wave): _by_wave() for wave in range(1, waves + 1)}}


@dataclass
class _Episode:
    cursor: int
    domain: str
    first_transition: int
    window: int
    xp: int = 0
    last_wave: int = -1


class TrainingWindows:
    def __init__(self, waves, n_envs, width, start, previous=None):
        self.waves = waves
        self.ends = tuple(wave.end for wave in waves)
        self.width = width
        self.active = [None] * n_envs
        self.cursor = start
        self.segments = []
        self.segment = None
        self.discarded = previous["unfinished_at_checkpoint"] if previous else dict.fromkeys(DOMAINS, 0)

    def _unfinished(self):
        counts = dict.fromkeys(DOMAINS, 0)
        for episode in self.active:
            if episode is not None:
                counts[episode.domain] += 1
        return counts

    def _seal(self):
        if self.segment is not None:
            row = {**self.segment, "until_new": self.cursor}
            if self.cursor == row["window"][1]:
                row["incomplete_at_window_end"] = self._unfinished()
            return row
        return None

    def record(self, step, rank, info):
        if step != self.cursor + 1:
            raise ValueError("As transições de coleta não são consecutivas")
        window = self.cursor // self.width * self.width
        if self.segment is None:
            self.segment = {"window": [window, window + self.width], "after_new": self.cursor,
                            "domains": {name: _by_domain(len(self.waves)) for name in DOMAINS}}
        cursor, nominal = info["training_episode"]
        domain = "nominal" if nominal else "randomized"
        aggregate = self.segment["domains"][domain]
        episode = self.active[rank]
        if episode is None:
            episode = self.active[rank] = _Episode(cursor, domain, step, window)
            aggregate["episodes_started"] += 1
        elif episode.cursor != cursor or episode.domain != domain:
            raise ValueError("O episódio de coleta mudou sem transição terminal")
        elif episode.window != window:
            aggregate["episodes_carried_in"] += 1
            episode.window, episode.last_wave = window, -1

        episode.xp += info["xp_collected"]
        end = info["time_s"]
        start = end - info["active_s"]
        first = min(bisect_right(self.ends, start + EPS), len(self.ends) - 1)
        waves = aggregate["waves"]
        sampled = waves[str(first + 1)]
        sampled["transitions"] += 1
        sampled["hp_at_decision_end_bins"][bisect_right(HP_BINS, info["hp"]) - 1] += 1
        sampled["xp_at_decision_end_bins"][bisect_right(XP_BINS, episode.xp) - 1] += 1
        for i in range(first, len(self.waves)):
            wave = self.waves[i]
            exposure = min(end, wave.end) - max(start, wave.start)
            if exposure > 0:
                row = waves[str(i + 1)]
                row["exposure_s"] += exposure
                if i > episode.last_wave:
                    row["episodes_reaching_wave"] += 1
                    episode.last_wave = i
            if wave.end >= end - EPS:
                break

        if row := info.get("episode_metrics"):
            crossed = episode.first_transition <= window
            row["training_window"] = {"first_new_transition": episode.first_transition, "last_new_transition": step,
                                      "completion_window": [window, window + self.width], "crossed_window": crossed}
            aggregate["episodes_completed"] += 1
            aggregate["completed_crossing_left"] += crossed
            aggregate["deaths"] += row["termination"] == "death"
            aggregate["survival_s_sum"] += row["time_s"]
            aggregate["return_sum"] += row["return"]
            aggregate["xp_collected_sum"] += row["xp_collected"]
            self.active[rank] = None
        self.cursor = step
        if step == window + self.width:
            self.segments.append(self._seal())
            self.segment = None

    def publication(self) -> dict:
        tail = self._seal()
        return {"width": self.width, "hp_bin_lower_bounds": HP_BINS, "xp_bin_lower_bounds": XP_BINS,
                "episodes_discarded_on_resume": self.discarded, "unfinished_at_checkpoint": self._unfinished(),
                "segments": [*self.segments, tail] if tail is not None else self.segments}

    def published(self):
        self.segments = []
        self.segment = None
        self.discarded = dict.fromkeys(DOMAINS, 0)
