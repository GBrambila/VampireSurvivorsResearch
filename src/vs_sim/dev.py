"""Controles do visualizador e relatório de uma sessão de desenvolvimento."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import json
from math import hypot
from pathlib import Path
from time import perf_counter, time_ns

from .attacks import PatternAttack
from .benchmark import action_at
from .circular_weapons import AuraAttack, CircleAttack
from .encounter import SpawnEvent
from .player_stats import STAT_NAMES, StatModifier
from .progression import choose_automatic_upgrades
from .sim import Simulation
from .validation import DT, STEPS_PER_SECOND, set_controlled_hp


SPEEDS = (1, 2, 5, 10)
XP_GRANT = 5
TICKS_PER_MINUTE = 60 * STEPS_PER_SECOND
MAX_TICKS_PER_FRAME = 60


@dataclass
class DevelopmentMetrics:
    invulnerable: bool = False
    damage_received: float = 0.0
    damage_dealt: float = 0.0
    xp_collected: int = 0


def enemy_overlap_distribution(enemies) -> dict:
    bins = {"none": 0, "up_to_2_percent": 0, "over_2_to_5_percent": 0,
            "over_5_to_10_percent": 0, "over_10_percent": 0}
    maximum = 0.0
    for a, b in combinations(enemies, 2):
        radii = a.radius + b.radius
        overlap = max(0.0, 1 - hypot(a.x - b.x, a.y - b.y) / radii) if radii else 0.0
        maximum = max(maximum, overlap)
        if overlap <= 1e-12:
            key = "none"
        elif overlap <= 0.02:
            key = "up_to_2_percent"
        elif overlap <= 0.05:
            key = "over_2_to_5_percent"
        elif overlap <= 0.10:
            key = "over_5_to_10_percent"
        else:
            key = "over_10_percent"
        bins[key] += 1
    return {"pair_counts": bins, "max_fraction": maximum}


class DevelopmentSession:
    def __init__(self, sim: Simulation, profile: str | Path, *, controlled: bool = False) -> None:
        self.config = sim.cfg
        self.seed = sim.seed
        self.profile = str(profile)
        self.controlled = controlled
        self.paused = False
        self.automatic = False
        self.auto_upgrades = False
        self.speed_index = 0
        self.wave_index = 0
        self.waves = tuple(wave for wave in self.config.waves if wave.start < self.config.duration)
        self.events = self.config.encounter.events if self.config.encounter is not None else ()
        self.status = ""
        self._begin(sim, wave_number=None, invulnerable=False)

    @property
    def speed(self) -> int:
        return SPEEDS[self.speed_index]

    def _begin(self, sim: Simulation, *, wave_number: int | None, invulnerable: bool) -> None:
        self.sim = sim
        if self.controlled:
            set_controlled_hp(sim)
        self.wave_number = wave_number
        self.start_time = sim.t
        self.metrics = DevelopmentMetrics(invulnerable=invulnerable)
        sim._dev_metrics = self.metrics
        self.steps = 0
        self.headless_seconds = 0.0
        self.credit = 0
        self.discard_frame_time = False
        self.injected_xp = 0
        self.event_index = 0
        self.manual_events = []
        self.equipment_panel = False
        self.equipment_index = 0
        self.equipment_level = 1
        self.equipment_edits = []
        self.attribute_table = False
        self.attribute_index = 0
        self.attribute_input: str | None = None
        self.attribute_edits = []
        self.weapon_hitboxes = set()
        self.samples = [self._sample()]

    @property
    def equipment_catalog(self):
        if self.sim.progression is None or not self.sim.progression.spec.track_weapons:
            return ()
        return tuple(item for item in self.sim.progression.catalog.values() if item.implemented)

    def toggle_equipment_panel(self) -> None:
        self.equipment_panel = not self.equipment_panel
        self.attribute_input = None
        self.credit %= 1000
        self.discard_frame_time = True

    def switch_profile(self, sim: Simulation, profile: Path) -> None:
        immune = self.metrics.invulnerable
        self.config = sim.cfg
        self.profile = str(profile)
        self.waves = tuple(wave for wave in sim.cfg.waves if wave.start < sim.cfg.duration)
        self.events = sim.cfg.encounter.events if sim.cfg.encounter is not None else ()
        self.wave_index = 0
        self._begin(sim, wave_number=None, invulnerable=immune)
        self.equipment_panel = True
        self.discard_frame_time = True

    def select_equipment(self, direction: int) -> None:
        catalog = self.equipment_catalog
        self.equipment_index = (self.equipment_index + direction) % len(catalog)
        item = self.sim.progression.inventory.get(catalog[self.equipment_index].id)
        self.equipment_level = item.level if item is not None else 1

    def edit_equipment(self, action: str) -> None:
        spec = self.equipment_catalog[self.equipment_index]
        if action == "hitbox":
            self.weapon_hitboxes.symmetric_difference_update((spec.id,))
            return
        progression = self.sim.progression
        owned = progression.inventory.get(spec.id)
        previous = owned.level if owned is not None else 0
        level = self.equipment_level
        if action in ("previous_level", "next_level"):
            level = max(1, min(spec.max_level, level + (1 if action == "next_level" else -1)))
            if owned is None:
                self.equipment_level = level
                return
        elif action == "maximum":
            level = spec.max_level
        elif action == "remove":
            level = 0
        try:
            progression.set_equipment_for_test(self.sim, spec.id, level, isolate=action == "isolate")
        except ValueError as exc:
            self.status = str(exc)
            return
        self.equipment_level = level or 1
        self.equipment_edits.append({
            "time": self.sim.t, "equipment_id": spec.id, "action": action, "previous_level": previous, "level": level,
        })
        self.status = f"{spec.id} · {'nível ' + str(level) if level else 'removido'}"

    @property
    def selected_attribute(self) -> str:
        return STAT_NAMES[self.attribute_index]

    def toggle_attribute_table(self) -> None:
        if self.sim.player_stats is not None:
            self.attribute_table = not self.attribute_table
            self.attribute_input = None

    def select_attribute(self, direction: int) -> None:
        self.attribute_index = (self.attribute_index + direction) % len(STAT_NAMES)

    def set_attribute(self, name: str, value: float) -> None:
        progression = self.sim.progression
        if self.sim.player_stats is None:
            raise ValueError("Perfil sem atributos editáveis")
        previous = getattr(self.sim.player_stats, name, None)
        keep = tuple(modifier for modifier in progression.temporary_modifiers.get("development", ())
                     if modifier.stat != name)
        progression.set_temporary_modifiers(self.sim, "development", (*keep, StatModifier(name, "set", value)))
        effective = getattr(self.sim.player_stats, name)
        self.attribute_edits.append({"time": self.sim.t, "stat": name, "previous": previous,
                                     "requested": value, "effective": effective})
        self.status = f"{name} · {effective:g}"

    def restore_attributes(self) -> None:
        if self.sim.player_stats is None:
            raise ValueError("Perfil sem atributos editáveis")
        self.sim.progression.set_temporary_modifiers(self.sim, "development", ())
        self.attribute_edits.append({"time": self.sim.t, "action": "restore"})
        self.status = "Edições de atributos removidas"

    def weapon_timers(self, equipment_id: str) -> dict:
        item = self.sim.progression.inventory.get(equipment_id)
        if item is None or item.runtime is None:
            return {}
        weapon = item.runtime
        now = self.sim.t
        hits = []
        for attack in weapon.attacks:
            if isinstance(attack, AuraAttack):
                deadlines = attack.ready_at.items()
            else:
                interval = None
                if isinstance(attack, CircleAttack):
                    interval = attack.emission.config.hit_interval
                elif isinstance(attack, PatternAttack) and attack.emission.spec.hit_policy != "once_per_attack":
                    interval = attack.emission.spec.repeat_interval
                deadlines = ((enemy_id, hit + interval) for enemy_id, hit in attack.hit_times.items()) if interval else ()
            hits.extend((deadline - now, attack.id, enemy_id) for enemy_id, deadline in deadlines if deadline > now)
        return {
            "fire": max(0.0, weapon.next_fire_at - now) if weapon.next_fire_at is not None else None,
            "queued": max(0.0, weapon.queue[0][0] - now) if weapon.queue else None,
            "reacquires": sorted(hits),
        }

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.credit %= 1000
        self.discard_frame_time = True

    def cycle_speed(self) -> None:
        self.speed_index = (self.speed_index + 1) % len(SPEEDS)
        self.credit %= 1000

    def toggle_invulnerability(self) -> None:
        self.metrics.invulnerable = not self.metrics.invulnerable

    def toggle_automatic(self) -> None:
        self.automatic = not self.automatic

    def toggle_auto_upgrades(self) -> None:
        if self.sim.progression is None:
            return
        self.auto_upgrades = not self.auto_upgrades
        if self.auto_upgrades and self.sim.pending_upgrades:
            choose_automatic_upgrades(self.sim)
            self.discard_frame_time = True

    def restart(self) -> None:
        self._begin(Simulation(self.config, seed=self.seed), wave_number=None, invulnerable=self.metrics.invulnerable)
        self.wave_index = 0
        self.discard_frame_time = True
        self.status = "Reiniciado desde o início"

    def start_wave(self) -> None:
        if not self.waves:
            self.status = "Perfil sem ondas"
            return
        wave = self.waves[self.wave_index]
        number = self.wave_index + 1
        self.wave_index = number % len(self.waves)
        encounter = self.config.encounter
        if encounter is not None:
            encounter = replace(encounter, starting_spawns=0, events=())
        isolated = replace(
            self.config, duration=min(wave.end, self.config.duration), waves=(wave,),
            initial_enemy_count=0, encounter=encounter,
        )
        sim = Simulation(isolated, seed=self.seed)
        sim.t = wave.start
        self._begin(sim, wave_number=number, invulnerable=self.metrics.invulnerable)
        self.discard_frame_time = True
        self.status = f"Onda {number} isolada"

    def trigger_event(self) -> None:
        if not self.events or self.sim.encounter is None:
            self.status = "Perfil sem eventos especiais"
            return
        if self.sim.done:
            self.status = "Reinicie ou selecione uma onda para executar eventos"
            return
        if self.sim.pending_upgrades:
            self.status = "Selecione a melhoria pendente para executar eventos"
            return
        event = self.events[self.event_index]
        self.sim.encounter.spawn_special(self.sim, event)
        self.manual_events.append(self._event_record(event, self.sim.t, "manual"))
        self.event_index = (self.event_index + 1) % len(self.events)
        self.status = f"Evento executado {event.kind} ×{event.count}"

    def add_xp(self) -> None:
        if not self.sim.done:
            self.sim.grant_xp(XP_GRANT)
            self.injected_xp += XP_GRANT
            self.status = f"+{XP_GRANT} XP de teste"
            if self.auto_upgrades:
                choose_automatic_upgrades(self.sim)

    def _tick(self, manual_action, after_step) -> None:
        action = action_at(self.sim.t) if self.automatic else manual_action
        started = perf_counter()
        self.sim.step(action, DT)
        self.headless_seconds += perf_counter() - started
        if self.auto_upgrades and self.sim.pending_upgrades:
            choose_automatic_upgrades(self.sim)
        self.steps += 1
        if after_step is not None:
            after_step()
        if self.steps % TICKS_PER_MINUTE == 0:
            self.samples.append(self._sample())

    def single_step(self, action, after_step=None) -> None:
        if self.paused and not self.sim.done and not self.sim.pending_upgrades:
            self._tick(action, after_step)

    def advance_frame(self, milliseconds: int, action, after_step=None) -> None:
        if self.discard_frame_time:
            self.discard_frame_time = False
            return
        if self.sim.pending_upgrades:
            self.credit %= 1000
            return
        if self.paused or self.equipment_panel or self.sim.done:
            return
        self.credit += milliseconds * STEPS_PER_SECOND * self.speed
        for _ in range(min(self.credit // 1000, MAX_TICKS_PER_FRAME)):
            if self.sim.done or self.sim.pending_upgrades:
                break
            self._tick(action, after_step)
            self.credit -= 1000

    @staticmethod
    def _event_record(event: SpawnEvent, time: float, source: str) -> dict:
        return {**asdict(event), "scheduled_time": event.time, "time": time, "source": source}

    def _sample(self) -> dict:
        sim = self.sim
        encounter = sim.encounter
        scheduled = (
            [self._event_record(event, event.time, "scheduled") for event in encounter.executed]
            if encounter is not None else []
        )
        sample = {
            "time": sim.t,
            "steps": self.steps,
            "population": len(sim.enemies),
            "population_by_type": dict(sorted(Counter(e.kind for e in sim.enemies).items())),
            "spawned": sim.next_enemy_id - 1,
            "deaths": sim.kills,
            "spatial_removals": encounter.removed if encounter is not None else 0,
            "damage_received": self.metrics.damage_received,
            "damage_dealt": self.metrics.damage_dealt,
            "xp_collected": self.metrics.xp_collected,
            "xp_injected": self.injected_xp,
            "special_events": sorted([*scheduled, *self.manual_events], key=lambda event: event["time"]),
            "overlap": enemy_overlap_distribution(sim.enemies),
            "headless_seconds": self.headless_seconds,
        }
        if sim.progression is not None:
            sample["progression"] = sim.progression.report(sim.player.level)
            sample["xp_collected"] = sim.progression.collected_xp
            sample["xp_injected"] = sim.progression.granted_xp
            if sim.progression.spec.track_weapons:
                sample["equipment_edits"] = self.equipment_edits.copy()
            if sim.player_stats is not None:
                sample["attribute_edits"] = self.attribute_edits.copy()
        return sample

    def report(self) -> dict:
        samples = self.samples.copy()
        current = self._sample()
        if samples[-1]["steps"] == self.steps:
            samples[-1] = current
        else:
            samples.append(current)
        previous = {"time": self.start_time, "steps": 0, "headless_seconds": 0.0}
        rows = []
        for sample in samples:
            seconds = sample["headless_seconds"] - previous["headless_seconds"]
            steps = sample["steps"] - previous["steps"]
            simulated = sample["time"] - previous["time"]
            rows.append({
                **sample,
                "headless": {
                    "steps": steps, "simulated_seconds": simulated, "wall_seconds": seconds,
                    "ms_per_step": seconds * 1000 / steps if steps else None,
                    "realtime_factor": simulated / seconds if seconds > 0 else None,
                },
            })
            previous = sample
        report = {
            "profile": self.profile,
            "seed": self.seed,
            "dt": DT,
            "mode": "isolated_wave" if self.wave_number is not None else "full_episode",
            "wave": self.wave_number,
            "start_time": self.start_time,
            "end_time": self.sim.t,
            "done": self.sim.done,
            "controls": {"invulnerable": self.metrics.invulnerable, "automatic": self.automatic,
                         "speed": self.speed, "paused": self.paused, "controlled_hp": self.controlled},
            "samples": rows,
        }
        if self.sim.progression is not None:
            report["controls"]["auto_upgrades"] = self.auto_upgrades
        return report

    def export(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"run-{time_ns()}.json"
        report = json.dumps(self.report(), ensure_ascii=False, indent=2, allow_nan=False)
        with path.open("x", encoding="utf-8") as output:
            output.write(report + "\n")
        self.status = f"Relatório {path.name}"
        return path

    def hud(self) -> list[str]:
        scope = f"onda {self.wave_number} isolada" if self.wave_number is not None else "episódio completo"
        immune = "sim" if self.metrics.invulnerable else "não"
        automatic = "sim" if self.automatic else "não"
        event = self.events[self.event_index] if self.events else None
        next_event = f"{event.kind} ({event.time:g}s)" if event is not None else "Evento —"
        return [
            f"DESENVOLVIMENTO | {scope} | {'pausado' if self.paused else 'em execução'}",
            f"F1 Imune {immune} | F2 Auto {automatic} | F3 {self.speed}x",
            f"F4 Pausa | F5 Passo | F6 Reiniciar | F7 Onda {self.wave_index + 1 if self.waves else '—'}",
            f"F8 {next_event} | F9 +{XP_GRANT} XP | F10 Exportar",
            f"F11 Melhorias auto {'sim' if self.auto_upgrades else 'não'}" if self.sim.progression else "",
            "F12 Equipamentos",
            self.status,
        ]
