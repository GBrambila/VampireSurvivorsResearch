"""Métricas compactas de movimento, HP e contatos nos episódios de pesquisa."""

from bisect import bisect_left
from math import hypot

from ..rl import Action


HP_MARKS_S = (15, 30, 45, 60, 90, 120)
TIME_EPS = 1e-8


class DefenseMetrics:
    def __init__(self, sim, marks=HP_MARKS_S):
        self.hp_samples = {}
        self.mark = 0
        self.marks = marks
        self.ends = tuple(wave.end for wave in sim.cfg.waves)
        self.damage = [0.0] * len(self.ends)
        self.contacts = [0] * len(self.ends)
        self.physical_contacts = [0] * len(self.ends) if marks != HP_MARKS_S and sim.cfg.contact_fidelity else None
        self.contact_total = 0
        self.origin = self.position = (sim.player.x, sim.player.y)
        self.distance = 0.0
        self.actions = [0] * len(Action)
        self.previous_action = None
        self.action_changes = self.run_length = self.longest_run = 0

    def needs_sample(self, end: float) -> bool:
        return self.mark < len(self.marks) and end >= self.marks[self.mark] - TIME_EPS

    def sample_hp(self, sim) -> None:
        while self.needs_sample(sim.t):
            self.hp_samples[self.marks[self.mark]] = (sim.t, sim.player.hp, sim.player.max_hp)
            self.mark += 1

    def record(self, sim, action: int, events) -> None:
        self.actions[action] += 1
        if action == self.previous_action:
            self.run_length += 1
        else:
            self.action_changes += self.previous_action is not None
            self.previous_action, self.run_length = action, 1
        self.longest_run = max(self.longest_run, self.run_length)
        x, y = sim.player.x, sim.player.y
        self.distance += hypot(x - self.position[0], y - self.position[1])
        self.position = (x, y)
        for event in events:
            damaging = event.kind == "contact_damage"
            if not damaging and (self.physical_contacts is None or event.kind != "contact_blocked"):
                continue
            self.contact_total += damaging
            # O evento recebe o tempo de fim do passo físico. Na fronteira,
            # o dano pertence à onda que acabou de avançar.
            index = bisect_left(self.ends, event.time - TIME_EPS)
            if index < len(self.ends) and event.time > sim.cfg.waves[index].start:
                if self.physical_contacts is not None:
                    self.physical_contacts[index] += 1
                self.contacts[index] += damaging
                self.damage[index] += event.hp_before - event.hp_after

    def metrics(self, sim, termination: str | None) -> dict:
        marks = {}
        for mark in self.marks:
            if mark in self.hp_samples:
                t, hp, maximum = self.hp_samples[mark]
                value = {"status": "observed_alive" if hp > 0 else "death_at_mark", "time_s": t,
                         "hp": hp, "max_hp": maximum, "unconditional_hp": hp}
            else:
                dead = termination == "death" and sim.t < mark - TIME_EPS
                value = {"status": "earlier_death" if dead else "missing", "time_s": None,
                         "hp": None, "max_hp": None, "unconditional_hp": 0.0 if dead else None}
            marks[str(mark)] = value
        decisions = sum(self.actions)
        runs = self.action_changes + 1 if decisions else 0
        return {
            "hp_marks": marks,
            "waves": [{"wave": i + 1, "start_s": wave.start, "end_s": wave.end,
                       "exposure_s": max(0.0, min(sim.t, wave.end) - wave.start),
                       "hp_lost": self.damage[i], "contacts": self.contacts[i],
                       **({"physical_contacts": self.physical_contacts[i]} if self.physical_contacts is not None else {})}
                      for i, wave in enumerate(sim.cfg.waves)],
            "contacts": self.contact_total,
            "actions": {action.name: self.actions[action] for action in Action},
            "action_changes": self.action_changes,
            "action_change_rate": self.action_changes / (decisions - 1) if decisions > 1 else 0.0,
            "direction_runs": {"count": runs, "mean_decisions": decisions / runs if runs else 0.0,
                               "max_decisions": self.longest_run},
            "distance_u": self.distance,
            "displacement_u": hypot(self.position[0] - self.origin[0], self.position[1] - self.origin[1]),
        }
