"""Registra uma carga controlada e quadros das ondas tardias com Pygame headless."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pygame

from vs_sim.config import load_config
from vs_sim.research.domain_randomization import EnemyPhysics, ORIGINAL_PHYSICS
from vs_sim.research.episode import Episode
from vs_sim.research.experiment import Experiment, emit_report
from vs_sim.research.thermal import add_thermal_arguments, thermal_from_args
from vs_sim.validation import set_controlled_hp
from vs_sim.viewer import _draw_encounter_enemy


MARKS = (319, 331, 362, 425, 482, 487)
LABELS = ("Cerco ativo", "Cerco expirado", "Zumbis e Mudman verde", "Morcegos e Mudman cinza",
          "Chefe e onda de zumbis", "Truncamento externo")


def draw_panel(image, font, sim, index):
    left, top = 12 + index % 3 * 350, 78 + index // 3 * 296
    pygame.draw.rect(image, (21, 29, 40), (left, top, 336, 282), border_radius=7)
    center = left + 168, top + 144
    scale = 30
    view = sim.cfg.viewport
    camera = pygame.Rect(0, 0, round(view.width * scale), round(view.height * scale))
    camera.center = center
    pygame.draw.rect(image, (96, 170, 213), camera, 1)
    image.set_clip(pygame.Rect(left + 7, top + 34, 322, 217))
    for enemy in sim.enemies:
        x, y = enemy.body_center
        _draw_encounter_enemy(pygame, image, enemy.kind, round(center[0] + (x - sim.player.x) * scale),
                              round(center[1] + (y - sim.player.y) * scale), max(2, round(enemy.radius * scale)),
                              enemy.heading_degrees == 180)
    pygame.draw.circle(image, (145, 232, 191), center, 5)
    image.set_clip(None)
    image.blit(font.render(f"{sim.t:.2f} s  |  {len(sim.enemies)} inimigos", True, (225, 233, 244)), (left + 11, top + 9))
    image.blit(font.render(LABELS[index], True, (174, 187, 205)), (left + 11, top + 253))


def trace(config, experiment, physics, poll, draw=None):
    encoder = experiment.encoder()
    episode = Episode(config, experiment.environment, seed=2001, physics=physics, defensive_geometry=True)
    sim = episode.sim
    set_controlled_hp(sim)
    times, decisions = Counter(), Counter()
    states = []
    started = perf_counter()
    while episode.termination is None:
        poll()
        start = sim.wave_at().start
        before = perf_counter()
        _, terminated, truncated, _ = episode.step(1 + episode.decisions // 100 % 8)
        times[start] += perf_counter() - before
        decisions[start] += 1
        index = len(states)
        if index < len(MARKS) and sim.t >= MARKS[index] - 1e-9:
            if not np.isfinite(encoder.encode(episode.observe())).all():
                raise FloatingPointError("Observação não finita na carga controlada")
            if draw is not None:
                draw(sim, index)
            states.append({"requested_s": MARKS[index], "time_s": sim.t, "wave_start_s": sim.wave_at().start,
                           "living_counts": dict(sorted(Counter(enemy.kind for enemy in sim.enemies).items()))})
    elapsed = perf_counter() - started
    if not truncated or terminated or sim.done or len(states) != len(MARKS):
        raise ValueError("A carga controlada deve atingir 487 s por truncamento externo")
    return {"seed": sim.seed, "physics": asdict(physics), "initial_hp": sim.player.max_hp, "ticks": episode.ticks,
            "decisions": episode.decisions, "active_seconds": sim.t, "wall_seconds": elapsed,
            "wall_decisions_per_s": episode.decisions / elapsed, "termination": episode.termination,
            "waves": [{"start_s": wave.start, "decisions": decisions[wave.start], "wall_seconds": times[wave.start]}
                      for wave in config.waves],
            "marks": states, "events": [asdict(event) for event in sim.encounter.executed],
            "counts": sim.encounter.counts()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    add_thermal_arguments(parser)
    args = parser.parse_args()
    images = args.output / "ondas-simuladas.png"
    stats = args.output / "physics-validation.json"
    if images.exists() or stats.exists():
        parser.error("Escolha um destino novo para a validação")
    thermal = thermal_from_args(args)
    thermal.poll()
    config = load_config("config/forest_rl_487s_v1.json")
    experiment = Experiment.read(Path("config/rl_ppo_487s_defensive_v1.json"))
    pygame.font.init()
    font = pygame.font.SysFont("Segoe UI", 16)
    image = pygame.Surface((1060, 696))
    image.fill((15, 20, 28))
    title = pygame.font.SysFont("Segoe UI", 24, bold=True)
    image.blit(title.render("Mad Forest  /  G5-long-horizon-v1", True, (240, 243, 248)), (18, 12))
    image.blit(font.render("HP controlado  |  Câmera em azul  |  Centros físicos dos inimigos", True, (174, 187, 205)), (18, 49))
    traces = [
        trace(config, experiment, ORIGINAL_PHYSICS, thermal.poll, lambda sim, i: draw_panel(image, font, sim, i)),
        trace(config, experiment, EnemyPhysics(1.2, .8), thermal.poll),
    ]
    emit_report({"workload": "controlled_hp_fixed_actions_no_policy", "thermal": thermal.summary(), "traces": traces}, stats)
    pygame.image.save(image, images)


if __name__ == "__main__":
    main()
