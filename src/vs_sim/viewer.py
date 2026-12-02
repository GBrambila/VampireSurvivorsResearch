from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from .dev import DevelopmentSession
from .attacks import Attack
from .config import attributes_config_path, multiweapon_config_path, load_config
from .player_stats import RESERVED_STATS, STAT_NAMES
from .research.playback import PLAYBACK_SPEEDS, CheckpointFollower, FollowMode, Playback
from .research.domain_randomization import EnemyPhysics, ORIGINAL_PHYSICS
from .circular_weapons import CircularWeapon
from .sim import Simulation
from .landmark import MerchantMarker
from .validation import set_controlled_hp
from math import isfinite


_SIMULATION_HZ = 60
_ATTACK_FLASH_SECONDS = 0.15
_ENCOUNTER_COLORS = {
    "FlyingEnemy01": (125, 169, 217),
    "FlyingEnemy02": (181, 145, 232),
    "FlyingEnemy03": (156, 126, 206),
    "EliteEnemy01": (238, 141, 88),
    "SwarmEnemy01": (98, 205, 201),
    "GroundEnemy01": (130, 182, 104),
    "GroundEnemy02": (200, 100, 100),
    "FastEnemy01": (238, 204, 122),
    "EncirclementEnemy01": (193, 117, 169),
    "HeavyEnemy01": (160, 167, 185),
    "EliteEnemy02": (234, 116, 97),
    "HeavyEnemy02": (134, 142, 151),
    "EliteEnemy01Late": (238, 141, 88),
    "EliteEnemy03": (222, 111, 186),
}


@dataclass(frozen=True)
class OrthographicViewport:
    window_size: tuple[int, int]
    world_size: tuple[float, float]
    center: tuple[float, float]

    @cached_property
    def scale(self) -> float:
        width, height = self.window_size
        world_width, world_height = self.world_size
        return min(width / world_width, height / world_height)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        half_width, half_height = (size * self.scale / 2 for size in self.world_size)
        width, height = self.window_size
        return width / 2 - half_width, height / 2 - half_height, width / 2 + half_width, height / 2 + half_height

    def world_to_screen(self, x: float, y: float) -> tuple[float, float]:
        width, height = self.window_size
        cx, cy = self.center
        return width / 2 + (x - cx) * self.scale, height / 2 + (y - cy) * self.scale

    def screen_to_world(self, x: float, y: float) -> tuple[float, float]:
        width, height = self.window_size
        cx, cy = self.center
        return cx + (x - width / 2) / self.scale, cy + (y - height / 2) / self.scale


def _draw_hitbox(pygame, screen, x: int, y: int, radius: int) -> None:
    color = (106, 235, 222)
    pygame.draw.circle(screen, color, (x, y), radius, 1)
    pygame.draw.line(screen, color, (x - 2, y), (x + 2, y))
    pygame.draw.line(screen, color, (x, y - 2), (x, y + 2))


def _draw_obstacles(pygame, screen, obstacles, world_to_screen, center, world_size) -> None:
    px, py = center
    half_width, half_height = world_size[0] / 2, world_size[1] / 2
    cells = obstacles.visible_cells(px - half_width, py - half_height, px + half_width, py + half_height)
    for x, y, size, player_only in cells:
        left, top = world_to_screen(x, y)
        right, bottom = world_to_screen(x + size, y + size)
        fill, border = ((68, 48, 35), (142, 115, 77)) if player_only else ((41, 60, 65), (94, 138, 146))
        rect = pygame.Rect(left, top, right - left, bottom - top)
        pygame.draw.rect(screen, fill, rect)
        pygame.draw.rect(screen, border, rect, width=1)


def _draw_slash(pygame, screen, attack: Attack, world_to_screen, time: float, show_hitboxes: bool) -> None:
    left, top, right, bottom = attack.body.bounds
    x0, y0 = world_to_screen(left, top)
    x1, y1 = world_to_screen(right, bottom)
    width, height = x1 - x0, y1 - y0
    base = x0 if attack.side > 0 else x1
    span = attack.side * width
    age = min(1.0, (time - attack.created_at) / (attack.expires_at - attack.created_at))
    gold = (255, round(222 - 72 * age), round(129 - 57 * age))
    pygame.draw.polygon(screen, gold, [
        (base + round(span * 0.06), y0 + round(height * 0.66)),
        (base + round(span * 0.54), y0),
        (base + round(span * 0.98), y0 + round(height * 0.25)),
        (base + round(span * 0.66), y1),
        (base + round(span * 0.34), y0 + round(height * 0.58)),
    ])
    if show_hitboxes:
        pygame.draw.rect(screen, (106, 235, 222), pygame.Rect(x0, y0, width, height), 1)


def _draw_encounter_enemy(pygame, screen, kind, x, y, radius, facing_left):
    color = _ENCOUNTER_COLORS.get(kind, (200, 100, 100))
    if kind == "SwarmEnemy01":
        tip = -radius if facing_left else radius
        points = [(x + tip, y), (x - tip, y - radius // 2), (x - tip // 2, y),
                  (x - tip, y + radius // 2)]
    elif kind == "FastEnemy01":
        points = [(x, y - radius), (x + radius, y + radius // 2), (x - radius, y + radius // 2)]
    elif kind.startswith("Elite"):
        points = [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)]
    elif kind in ("HeavyEnemy01", "HeavyEnemy02"):
        points = [(x - radius // 2, y - radius), (x + radius // 2, y - radius), (x + radius, y),
                  (x + radius // 2, y + radius), (x - radius // 2, y + radius), (x - radius, y)]
    else:
        pygame.draw.circle(screen, color, (x, y), radius, 2 if kind == "EncirclementEnemy01" else 0)
        return
    pygame.draw.polygon(screen, color, points)


def _draw_spawn_bounds(pygame, screen, font, visible, sim):
    width = min(224, visible.width - 20)
    height = min(174, visible.height - 20)
    if width < 100 or height < 70:
        return
    panel = pygame.Rect(visible.right - width - 10, visible.bottom - height - 10, width, height)
    pygame.draw.rect(screen, (13, 21, 18), panel)
    spec = sim.encounter.spec
    scale = min((width - 18) / spec.removal.width, (height - 40) / spec.removal.height)
    cx, cy = panel.centerx, panel.y + (height - 26) // 2
    rectangles = (
        (spec.removal, (231, 132, 120), "Rem"),
        (spec.outer, (245, 190, 99), "Ext"),
        (spec.inner, (134, 201, 155), "Int"),
        (sim.cfg.viewport, (140, 169, 228), "Cam"),
    )
    for index, (size, color, label) in enumerate(rectangles):
        frame = pygame.Rect(0, 0, round(size.width * scale), round(size.height * scale))
        frame.center = (cx, cy)
        pygame.draw.rect(screen, color, frame, 1)
        caption = font.render(label, True, color)
        screen.blit(caption, (panel.left + index * width // 4 + 4, panel.bottom - 23))
    for enemy in sim.enemies:
        x = cx + round((enemy.x - sim.player.x) * scale)
        y = cy + round((enemy.y - sim.player.y) * scale)
        if panel.left + 3 <= x < panel.right - 3 and panel.top + 3 <= y < panel.bottom - 28:
            pygame.draw.circle(screen, _ENCOUNTER_COLORS.get(enemy.kind, (214, 214, 214)), (x, y), 2)
    pygame.draw.circle(screen, (255, 220, 110), (cx, cy), 3)


def _movement(pygame) -> tuple[float, float]:
    keys = pygame.key.get_pressed()
    return (
        float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - float(keys[pygame.K_a] or keys[pygame.K_LEFT]),
        float(keys[pygame.K_s] or keys[pygame.K_DOWN]) - float(keys[pygame.K_w] or keys[pygame.K_UP]),
    )


_GEM_COLORS = {
    "BlueGem": (107, 178, 250),
    "GreenGem": (99, 210, 150),
    "RedGem": (245, 111, 118),
    "BloodGem": (189, 99, 167),
}


def _draw_progression(pygame, screen, font, visible, sim):
    x = visible.left + 16
    bar = pygame.Rect(x, visible.bottom - 20, min(230, max(1, visible.width - 32)), 6)
    pygame.draw.rect(screen, (54, 71, 64), bar)
    ratio = min(1.0, sim.player.xp / sim.player.xp_to_next)
    pygame.draw.rect(screen, (122, 205, 164), (bar.x, bar.y, round(bar.width * ratio), bar.height))
    lines = [f"Nível {sim.player.level}   XP {sim.player.xp:g}/{sim.player.xp_to_next}"]
    inventory = [f"{item.spec.id}  Nv. {item.level}/{item.spec.max_level}"
                 for item in sim.progression.inventory.values()]
    lines.extend(inventory if sim.player_stats is None else _wrap_labels(font, inventory, visible.width - 32))
    for index, label in enumerate(lines):
        screen.blit(font.render(label, True, (226, 238, 229)), (x, bar.y - 23 * (len(lines) - index)))


def _draw_upgrade_choices(pygame, screen, font, visible, sim):
    options = sim.pending_upgrades
    if not options:
        return []
    shade = pygame.Surface(visible.size, pygame.SRCALPHA)
    shade.fill((8, 15, 12, 218))
    screen.blit(shade, visible.topleft)
    title = font.render(f"Nível {sim.player.level + 1}   Escolha uma melhoria", True, (245, 230, 186))
    screen.blit(title, (visible.centerx - title.get_width() // 2, visible.top + 14))
    has_attributes = sim.player_stats is not None
    max_height = 104 if has_attributes else 47
    rows = min(len(options), max(1, (visible.height - 62) // (max_height + 8)))
    columns = (len(options) + rows - 1) // rows
    width = min(620 if has_attributes else 380, max(1, (visible.width - 24) // columns - 8))
    height = min(max_height, max(1, (visible.height - 62) // rows - 6))
    left = visible.centerx - (columns * (width + 8) - 8) // 2
    top = visible.top + 50 + max(0, (visible.height - 62 - rows * (height + 6)) // 2)
    buttons = []
    for index, option in enumerate(options):
        col, row = divmod(index, rows)
        rect = pygame.Rect(left + col * (width + 8), top + row * (height + 6), width, height)
        color = (54, 85, 70) if rect.collidepoint(pygame.mouse.get_pos()) else (36, 57, 48)
        pygame.draw.rect(screen, color, rect, border_radius=4)
        key = f"{index + 1} " if index < 9 else ""
        action = "Adquirir" if option.acquire else f"Nível {option.level}"
        if has_attributes:
            verb = "Adquirir" if option.acquire else "Melhorar"
            action = f"{verb} {option.level - 1} → {option.level}"
        label = font.render(f"{key}{option.equipment_id} · {action}", True, (245, 247, 238))
        screen.blit(label, (rect.x + 8, rect.y + 3),
                    area=pygame.Rect(0, 0, max(0, rect.width - 12), label.get_height()))
        if has_attributes:
            changes = sim.progression.preview_upgrade(sim, option)
            parts = []
            for name, (before, after) in changes.items():
                previous = "—" if before is None else f"{before:.7g}"
                parts.append(f"{name} {previous} → {after:.7g}")
            for line, description in enumerate(_wrap_labels(font, parts, rect.width - 16)):
                y = rect.y + 28 + line * font.get_linesize()
                if y + font.get_height() > rect.bottom:
                    break
                details = font.render(description, True, (167, 206, 186))
                screen.blit(details, (rect.x + 8, y), area=pygame.Rect(0, 0, rect.width - 12, details.get_height()))
        elif rect.height >= 44:
            item = sim.progression.catalog[option.equipment_id]
            level = item.levels[option.level - 1]
            weapon = level.parameters or item.weapon
            if weapon is not None:
                description = f"Poder {weapon.damage:g} · {weapon.amount} ataque(s) · Raio {weapon.radius:g}"
            elif level.shots:
                description = f"Dano ×{level.damage_multiplier:g} · {len(level.shots)} golpes · Área ×{level.area_multiplier:g}"
            else:
                description = f"Dano ×{level.damage_multiplier:g}   Intervalo ×{level.cooldown_multiplier:g}"
            details = font.render(description, True, (167, 206, 186))
            screen.blit(details, (rect.x + 8, rect.y + 23),
                        area=pygame.Rect(0, 0, max(0, rect.width - 12), details.get_height()))
        buttons.append((rect, option))
    return buttons


def _wrap_labels(font, parts, width):
    lines = []
    current = ""
    for part in parts:
        joined = f"{current}  ·  {part}" if current else part
        if current and font.size(joined)[0] > width:
            lines.append(current)
            current = part
        else:
            current = joined
    if current:
        lines.append(current)
    return lines


_WEAPON_COLORS = {
    "OrbitalProjectile": (233, 171, 96),
    "DamageAura": (113, 210, 164),
    "BouncingProjectile": (126, 178, 246),
}


def _draw_circular_weapon(pygame, screen, weapon, world_to_screen, scale, show_hitboxes):
    color = _WEAPON_COLORS[weapon.behavior]
    for attack in weapon.attacks:
        center = world_to_screen(*attack.position)
        radius = round(attack.body.radius * scale)
        if radius > 0:
            if weapon.behavior == "DamageAura":
                pygame.draw.circle(screen, color, center, radius, 1)
            else:
                pygame.draw.circle(screen, color, center, radius)
            if show_hitboxes:
                _draw_hitbox(pygame, screen, *world_to_screen(attack.body.x, attack.body.y), radius)


def _draw_equipment_panel(pygame, screen, font, visible, dev):
    surface = pygame.Surface(visible.size, pygame.SRCALPHA)
    surface.fill((9, 15, 12, 237))
    screen.blit(surface, visible.topleft)
    if dev.attribute_table:
        _draw_attribute_table(screen, font, visible, dev)
        return
    x, y = visible.left + 18, visible.top + 17
    progression = dev.sim.progression
    labels = [
        "DESENVOLVIMENTO  /  EQUIPAMENTOS",
        "↑↓ Equipamento   ←→ Nível   Enter Conceder",
        "End Maximizar   Del Remover   I Isolar   H Hitbox",
        "F12 Fechar",
    ]
    has_attributes = dev.sim.player_stats is not None
    if has_attributes:
        labels[-1] = "Tab Atributos   F12 Fechar"
    elif not dev.equipment_catalog:
        labels = [labels[0], "P Abrir perfil multiarmas", "F12 Voltar ao perfil atual"]
    for label in labels:
        screen.blit(font.render(label, True, (211, 231, 221)), (x, y))
        y += 25
    y += 12
    catalog = dev.equipment_catalog
    footer_y = visible.bottom - (84 if has_attributes else 35)
    count = max(1, (footer_y - y) // 28)
    start = max(0, dev.equipment_index - count + 1)
    for index in range(start, min(len(catalog), start + count)):
        spec = catalog[index]
        item = progression.inventory.get(spec.id)
        totals = progression.weapon_totals.get(spec.id)
        level = item.level if item is not None else 0
        selected = index == dev.equipment_index
        marker = "›" if selected else " "
        hitbox = " +H" if spec.id in dev.weapon_hitboxes else ""
        target = f" →{dev.equipment_level}" if selected and not level else ""
        text = f"{marker} {spec.id:<20} {level}/{spec.max_level}{target}{hitbox}"
        if totals is not None:
            text += f"   dano {totals.damage:.1f}   mortes {totals.kills}"
        if item is not None and item.runtime is not None and item.runtime.stats is not None:
            text += f"   qtd. {item.runtime.stats.amount}"
        color = (251, 221, 141) if selected else (205, 224, 212)
        screen.blit(font.render(text, True, color), (x, y))
        y += 28
    if has_attributes and catalog:
        timers = dev.weapon_timers(catalog[dev.equipment_index].id)
        if timers:
            fire = "—" if timers["fire"] is None else f"{timers['fire']:.3f} s"
            queued = "—" if timers["queued"] is None else f"{timers['queued']:.3f} s"
            text = f"Próximo disparo {fire}   Emissão na fila {queued}"
            screen.blit(font.render(text, True, (174, 211, 192)), (x, footer_y))
            readout = " · ".join(f"{attack}/{enemy} {delay:.3f} s"
                                 for delay, attack, enemy in timers["reacquires"][:3])
            text = f"Reacertos por ataque/alvo   {readout or '—'}"
            screen.blit(font.render(text, True, (174, 211, 192)), (x, footer_y + 23))
    if dev.status:
        screen.blit(font.render(dev.status, True, (224, 237, 227)), (x, visible.bottom - 28))


def _draw_attribute_table(screen, font, visible, dev):
    sim = dev.sim
    x, y = visible.left + 18, visible.top + 14
    light, accent = (211, 231, 221), (251, 221, 141)
    title = "DESENVOLVIMENTO  /  ATRIBUTOS"
    instructions = "↑↓ Selecionar   Enter Editar   R Restaurar   Tab Equipamentos"
    header = f"{'Atributo':<20} {'Base':>11} {'Bônus Δ':>11} {'Em uso':>11}"
    for label in (title, instructions, header):
        screen.blit(font.render(label, True, light), (x, y))
        y += 25
    base = sim.progression.spec.player_stats.base
    effective = sim.player_stats
    count = max(1, (visible.bottom - y - 66) // 23)
    start = max(0, dev.attribute_index - count + 1)
    for index in range(start, min(len(STAT_NAMES), start + count)):
        name = STAT_NAMES[index]
        selected = index == dev.attribute_index
        a, b = getattr(base, name), getattr(effective, name)
        marker = "›" if selected else " "
        label = name + ("*" if name in RESERVED_STATS else "")
        text = f"{marker} {label:<18} {a:>11.7g} {b - a:>+11.7g} {b:>11.7g}"
        screen.blit(font.render(text, True, accent if selected else light), (x, y))
        y += 23
    screen.blit(font.render("* Reservado para calibração futura", True, light), (x, visible.bottom - 51))
    text = dev.status
    if dev.attribute_input is not None:
        text = f"{dev.selected_attribute}   {dev.attribute_input}▏   Enter Aplicar · Esc Cancelar"
    if text:
        screen.blit(font.render(text, True, accent), (x, visible.bottom - 27))


def _attribute_key(pygame, dev, event) -> bool:
    key = event.key
    if dev.attribute_input is not None:
        if key == pygame.K_RETURN:
            try:
                buffer = dev.attribute_input.replace(",", ".")
                value = float(buffer)
                dev.set_attribute(dev.selected_attribute, value)
            except ValueError as exc:
                dev.status = str(exc)
            dev.attribute_input = None
        elif key == pygame.K_BACKSPACE:
            dev.attribute_input = dev.attribute_input[:-1]
        else:
            letter = getattr(event, "unicode", "")
            if not letter or letter not in "0123456789.,+-eE":
                return False
            dev.attribute_input += letter
    elif key == pygame.K_UP:
        dev.select_attribute(-1)
    elif key == pygame.K_DOWN:
        dev.select_attribute(1)
    elif key == pygame.K_RETURN:
        dev.attribute_input = ""
    elif key == pygame.K_r:
        try:
            dev.restore_attributes()
        except ValueError as exc:
            dev.status = str(exc)
    else:
        return False
    return True


def main() -> None:
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit(
            "Pygame nao esta instalado.\n"
            "Execute:\n"
            ".\\.venv\\Scripts\\python.exe "
            "-m pip install -e \".[viewer]\""
        ) from exc
    parser = argparse.ArgumentParser(
        description=(
            "Visualizador Pygame "
            "do cenário de referência"
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", help="Cenário para controle manual")
    source.add_argument("--checkpoint", type=Path, help="Reproduz uma política PPO a partir de um checkpoint local")
    source.add_argument("--run", type=Path, help="Abre o melhor checkpoint publicado no início da reprodução")
    source.add_argument("--follow", "--follow-best", type=Path,
                        help="Acompanha os checkpoints publicados, começando pelo mais recente")
    parser.add_argument("--playback-config", type=Path, help="Testa a política de --checkpoint ou --run em outro perfil de RL")
    parser.add_argument("--enemy-physics", type=float, nargs=2, metavar=("VELOCIDADE", "RAIO"),
                        help="Reproduz PPO sob multiplicadores fixos dos inimigos")
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
    )
    parser.add_argument("--merchant-x", type=float,
                        help="Posição alternativa do marcador no eixo X (unidades do perfil)")
    parser.add_argument("--no-merchant", action="store_true", help="Oculta a referencia experimental")
    parser.add_argument("--hitboxes", action="store_true", help="Mostra círculos físicos e seus centros (H)")
    parser.add_argument("--magnet", action="store_true", help="Mostra o círculo magnético (M)")
    parser.add_argument("--spawn-bounds", action="store_true", help="Mostra o mapa dos limites de geração (G)")
    parser.add_argument("--controlled", action="store_true", help="Usa o HP da carga de teste para diagnóstico visual")
    parser.add_argument("--playback-speed", type=float, choices=PLAYBACK_SPEEDS, default=1.0,
                        help="Velocidade inicial de reprodução da política")
    parser.add_argument("--dev", action="store_true", help="Ativa os controles de desenvolvimento F1–F10")
    parser.add_argument("--dev-report-dir", type=Path, default=Path("dev_reports"), help="Diretório para relatórios de F10")
    args = parser.parse_args()
    if args.merchant_x is not None and (not isfinite(args.merchant_x) or args.merchant_x <= 0):
        parser.error("--merchant-x deve ser positivo e finito")
    if args.playback_config is not None and args.checkpoint is None and args.run is None:
        parser.error("--playback-config exige --checkpoint ou --run")
    physics = ORIGINAL_PHYSICS
    if args.enemy_physics is not None:
        if args.checkpoint is None and args.run is None and args.follow is None:
            parser.error("--enemy-physics exige reprodução ou acompanhamento PPO")
        try:
            physics = EnemyPhysics(*args.enemy_physics)
        except ValueError as exc:
            parser.error(str(exc))
    if (any(path is not None for path in (args.checkpoint, args.run, args.follow))
            and (args.dev or args.controlled or args.merchant_x is not None)):
        parser.error("A reprodução PPO usa o cenário e as regras do treinamento")
    if args.run is not None:
        from .research.monitoring import published_checkpoint, read_status

        try:
            args.checkpoint = published_checkpoint(args.run, read_status(args.run), "best")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Melhor checkpoint indisponível: {exc}")
    playback = None
    follower = None
    if args.follow is not None:
        follower = CheckpointFollower(args.follow, seed=args.seed, speed=args.playback_speed, physics=physics)
        config_path, cfg, sim = args.follow, None, None
    elif args.checkpoint is not None:
        from .research.checkpoint import load_policy

        override = load_config(args.playback_config) if args.playback_config is not None else None
        playback = Playback(load_policy(args.checkpoint), seed=args.seed, speed=args.playback_speed, config=override,
                            checkpoint=args.checkpoint, physics=physics)
        config_path = args.playback_config or args.checkpoint
        sim = playback.episode.sim
        cfg = sim.cfg
    else:
        config_path = args.config if args.config is not None else attributes_config_path()
        cfg = load_config(config_path)
        sim = Simulation(cfg, seed=args.seed)
    reference = cfg is not None and "red_eyed_bat" in cfg.enemy_types
    dev = DevelopmentSession(sim, config_path, controlled=args.controlled) if args.dev else None
    if args.controlled and dev is None:
        set_controlled_hp(sim)
    camera = cfg.viewport if cfg is not None else None
    marker_spec = cfg.merchant_marker if cfg is not None else None
    merchant = None
    if not args.no_merchant and playback is None and follower is None:
        if marker_spec is not None:
            merchant = MerchantMarker.from_experimental(
                args.merchant_x if args.merchant_x is not None else marker_spec.offset_x,
                marker_spec.offset_y, marker_spec.radius, origin=(sim.player.x, sim.player.y),
            )
        elif reference:
            merchant = MerchantMarker() if args.merchant_x is None else MerchantMarker(x=args.merchant_x)
    track_arrival = merchant is not None and marker_spec is None
    pygame.init()
    if follower is not None:
        screen = pygame.display.set_mode((810, 456), pygame.RESIZABLE)
    elif camera is None:
        screen = pygame.display.set_mode((1280, 720))
    else:
        screen = pygame.display.set_mode(
            (round(camera.width * camera.reference_pixels_per_unit),
             round(camera.height * camera.reference_pixels_per_unit)),
            pygame.RESIZABLE,
        )
    if camera is not None:
        title = f"{cfg.player_name} - Simulador 2D"
    else:
        title = "Mad Forest - Antonio / Whip" if reference else "Simulador de pesquisa"
    if follower is not None:
        pygame.display.set_caption(f"Acompanhar PPO - seed {args.seed}")
    elif playback is None:
        pygame.display.set_caption(f"{title} - {cfg.duration:g} s")
    else:
        pygame.display.set_caption(f"{title} - Política PPO - seed {args.seed}")
    font = pygame.font.SysFont(
        "consolas",
        20,
    )
    clock = pygame.time.Clock()
    running = True
    accumulated_time = 0
    render_fps = max(1, args.fps)
    legacy_scale = 2 if reference else (3 if cfg is not None and cfg.weapon_mode == "horizontal_area" else 1)
    quantize = int if camera is None else round
    show_hitboxes = args.hitboxes
    show_magnet = args.magnet
    show_spawn_bounds = args.spawn_bounds

    def sync_followed_playback() -> bool:
        nonlocal playback, sim, cfg, camera, reference, legacy_scale, quantize
        if follower.playback is None or follower.playback is playback:
            return False
        playback = follower.playback
        sim = playback.episode.sim
        cfg = sim.cfg
        camera = cfg.viewport
        reference = "red_eyed_bat" in cfg.enemy_types
        legacy_scale = 2 if reference else (3 if cfg.weapon_mode == "horizontal_area" else 1)
        quantize = int if camera is None else round
        return True

    def world_to_screen(x: float, y: float) -> tuple[int, int]:
        sx, sy = viewport.world_to_screen(x, y)
        return quantize(sx), quantize(sy)

    def update_merchant() -> None:
        if track_arrival:
            merchant.update(sim.player.x, sim.player.y, sim.t)

    if dev is not None:
        def export_report() -> None:
            try:
                dev.export(args.dev_report_dir)
            except OSError as exc:
                dev.status = f"Falha na exportação {exc.strerror or exc}"

        dev_keys = {
            pygame.K_F1: dev.toggle_invulnerability,
            pygame.K_F2: dev.toggle_automatic,
            pygame.K_F3: dev.cycle_speed,
            pygame.K_F4: dev.toggle_pause,
            pygame.K_F5: lambda: dev.single_step(_movement(pygame), update_merchant),
            pygame.K_F6: dev.restart,
            pygame.K_F7: dev.start_wave,
            pygame.K_F8: dev.trigger_event,
            pygame.K_F9: dev.add_xp,
            pygame.K_F10: export_report,
            pygame.K_r: dev.restart,
        }
        dev_keys[pygame.K_F11] = dev.toggle_auto_upgrades
        dev_keys[pygame.K_F12] = dev.toggle_equipment_panel
        equipment_keys = {
            pygame.K_UP: lambda: dev.select_equipment(-1),
            pygame.K_DOWN: lambda: dev.select_equipment(1),
            pygame.K_LEFT: lambda: dev.edit_equipment("previous_level"),
            pygame.K_RIGHT: lambda: dev.edit_equipment("next_level"),
            pygame.K_RETURN: lambda: dev.edit_equipment("grant"),
            pygame.K_END: lambda: dev.edit_equipment("maximum"),
            pygame.K_DELETE: lambda: dev.edit_equipment("remove"),
            pygame.K_i: lambda: dev.edit_equipment("isolate"),
            pygame.K_h: lambda: dev.edit_equipment("hitbox"),
        }
    else:
        dev_keys = {}

    upgrade_buttons = []
    while running:
        restart_followed = False
        if follower is not None:
            follower.poll()
            restart_followed = sync_followed_playback()
        choice_was_pending = sim is not None and bool(sim.pending_upgrades)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if dev is not None and dev.attribute_input is not None:
                        dev.attribute_input = None
                    elif dev is not None and dev.equipment_panel:
                        dev.toggle_equipment_panel()
                    else:
                        running = False
                elif dev is not None and dev.equipment_panel and event.key == pygame.K_TAB:
                    dev.toggle_attribute_table()
                elif (dev is not None and dev.equipment_panel and not dev.equipment_catalog
                      and event.key == pygame.K_p):
                    config_path = multiweapon_config_path()
                    cfg = load_config(config_path)
                    sim = Simulation(cfg, seed=args.seed)
                    dev.switch_profile(sim, config_path)
                    camera = cfg.viewport
                    screen = pygame.display.set_mode(
                        (round(camera.width * camera.reference_pixels_per_unit),
                         round(camera.height * camera.reference_pixels_per_unit)), pygame.RESIZABLE,
                    )
                    reference, track_arrival, quantize = False, False, round
                    marker_spec = cfg.merchant_marker
                    merchant = None
                    if marker_spec is not None and not args.no_merchant:
                        merchant = MerchantMarker.from_experimental(
                            args.merchant_x if args.merchant_x is not None else marker_spec.offset_x,
                            marker_spec.offset_y, marker_spec.radius, origin=(sim.player.x, sim.player.y),
                        )
                    pygame.display.set_caption(f"{cfg.player_name} - Simulador 2D - {cfg.duration:g} s")
                elif dev is not None and dev.equipment_panel and dev.attribute_table and _attribute_key(pygame, dev, event):
                    pass
                elif (dev is not None and dev.equipment_panel and not dev.attribute_table
                      and dev.equipment_catalog and event.key in equipment_keys):
                    equipment_keys[event.key]()
                elif playback is not None and event.key == pygame.K_SPACE:
                    playback.toggle_pause()
                elif playback is not None and event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    playback.change_speed(1)
                elif playback is not None and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    playback.change_speed(-1)
                elif follower is not None and event.key == pygame.K_t:
                    follower.show_progress = not follower.show_progress
                elif follower is not None and event.key in (pygame.K_l, pygame.K_b):
                    follower.follow(FollowMode.LATEST if event.key == pygame.K_l else FollowMode.BEST)
                    restart_followed = sync_followed_playback() or restart_followed
                elif follower is not None and event.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                    follower.navigate(-1 if event.key == pygame.K_LEFTBRACKET else 1)
                    restart_followed = sync_followed_playback() or restart_followed
                elif (sim is not None and sim.pending_upgrades and pygame.K_1 <= event.key <= pygame.K_9
                      and (dev is None or not dev.equipment_panel)):
                    index = event.key - pygame.K_1
                    if index < len(sim.pending_upgrades):
                        sim.choose_upgrade(sim.pending_upgrades[index].equipment_id)
                elif event.key in dev_keys:
                    dev_keys[event.key]()
                    if sim is not dev.sim:
                        sim = dev.sim
                        if track_arrival:
                            merchant.reset()
                elif event.key == pygame.K_r:
                    if follower is not None:
                        follower.restart()
                        sync_followed_playback()
                        restart_followed = True
                    elif playback is None:
                        sim.reset(args.seed)
                    else:
                        playback.restart()
                    if args.controlled:
                        set_controlled_hp(sim)
                    accumulated_time = 0
                    if track_arrival:
                        merchant.reset()
                elif event.key == pygame.K_h:
                    show_hitboxes = not show_hitboxes
                elif event.key == pygame.K_m:
                    show_magnet = not show_magnet
                elif event.key == pygame.K_g:
                    show_spawn_bounds = not show_spawn_bounds
            elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and sim is not None and sim.pending_upgrades
                  and (dev is None or not dev.equipment_panel)):
                for rect, option in upgrade_buttons:
                    if rect.collidepoint(event.pos) and option in sim.pending_upgrades:
                        sim.choose_upgrade(option.equipment_id)
                        upgrade_buttons = []
                        break
        action = _movement(pygame) if playback is None else (0.0, 0.0)
        frame_ms = clock.tick(render_fps)
        if sim is None:
            screen.fill((18, 24, 20))
            lines = [str(follower.run), *follower.hud(), "R reler | Esc sair"]
            for index, line in enumerate(lines):
                screen.blit(font.render(line, True, (235, 235, 235)), (16, 14 + index * 24))
            pygame.display.flip()
            continue
        if dev is None and camera is None:
            # O visualizador legado limita a recuperação após travamentos.
            frame_ms = min(frame_ms, 50)
        if playback is not None:
            if follower is None or (not follower.loading and not restart_followed):
                playback.advance_frame(frame_ms)
        elif choice_was_pending or sim.pending_upgrades:
            accumulated_time = 0
            if dev is not None:
                dev.credit = 0
        elif dev is not None:
            dev.advance_frame(frame_ms, action, update_merchant)
        elif not sim.done:
            # Milissegundos escalados preservam o saldo sem erro de arredondamento.
            accumulated_time += frame_ms * _SIMULATION_HZ
            while accumulated_time >= 1000 and not sim.done and not sim.pending_upgrades:
                sim.step(action, 1 / _SIMULATION_HZ)
                accumulated_time -= 1000
                update_merchant()
        width, height = screen.get_size()
        world_size = ((camera.width, camera.height) if camera is not None
                      else (width / legacy_scale, height / legacy_scale))
        viewport = OrthographicViewport((width, height), world_size, (sim.player.x, sim.player.y))
        scale = viewport.scale
        left, top, right, bottom = map(round, viewport.bounds)
        area_visible = pygame.Rect(left, top, right - left, bottom - top)
        screen.set_clip(None)
        screen.fill((8, 12, 10))
        screen.set_clip(area_visible)
        screen.fill((18, 24, 20))

        # A grade calibrada acompanha pontos fixos do mundo.
        if camera is not None:
            spacing = 0.8 * scale
            origin_x, origin_y = viewport.world_to_screen(0.0, 0.0)
        else:
            spacing = 80
            origin_x, origin_y = -sim.player.x * scale, -sim.player.y * scale
        x = left + (origin_x - left) % spacing
        y = top + (origin_y - top) % spacing
        while x < right:
            sx = quantize(x)
            pygame.draw.line(screen, (28, 38, 31), (sx, top), (sx, bottom))
            x += spacing
        while y < bottom:
            sy = quantize(y)
            pygame.draw.line(screen, (28, 38, 31), (left, sy), (right, sy))
            y += spacing
        if sim.obstacles is not None:
            _draw_obstacles(pygame, screen, sim.obstacles, world_to_screen, (sim.player.x, sim.player.y), world_size)
        attack = sim.last_horizontal_attack
        if attack is not None and not sim.done and sim.t - attack.time < _ATTACK_FLASH_SECONDS:
            x0, y0 = world_to_screen(attack.x, attack.y - cfg.weapon_area_width / 2)
            x1, y1 = world_to_screen(
                attack.x + attack.side * cfg.weapon_range,
                attack.y + cfg.weapon_area_width / 2,
            )
            area = pygame.Rect(min(x0, x1), y0, max(1, abs(x1 - x0)), max(1, y1 - y0))
            if reference:
                # Arte própria: faixa do golpe e contorno da hitbox real do modelo.
                overlay = pygame.Surface(area.size, pygame.SRCALPHA)
                overlay.fill((250, 205, 128, 35))
                screen.blit(overlay, area.topleft)
                pygame.draw.rect(screen, (170, 121, 61), area, width=1)
                mid = area.centery
                edge = area.right if attack.side > 0 else area.left
                origin = area.left if attack.side > 0 else area.right
                pygame.draw.lines(screen, (255, 232, 175), False,
                    [(origin, mid), (origin + (edge-origin)//3, mid-14),
                     (origin + 2*(edge-origin)//3, mid+10), (edge, mid)], 5)
            else:
                pygame.draw.rect(screen, (100, 70, 24), area)
                pygame.draw.rect(screen, (255, 195, 75), area, width=2)
        if sim.slash is not None:
            slash_debug = show_hitboxes or (dev is not None and sim.slash.equipment_id in dev.weapon_hitboxes)
            for slash in sim.slash.attacks:
                _draw_slash(pygame, screen, slash, world_to_screen, sim.t, slash_debug)
        if sim.progression is not None:
            for weapon in sim.progression.active_weapons():
                if isinstance(weapon, CircularWeapon):
                    debug = show_hitboxes or (dev is not None and weapon.equipment_id in dev.weapon_hitboxes)
                    _draw_circular_weapon(pygame, screen, weapon, world_to_screen, scale, debug)
        # Orbes legados e círculos físicos usam dimensões independentes.
        orb_radius = round(0.025 * scale) if camera is not None else 4
        for orb in sim.orbs:
            sx, sy = world_to_screen(orb.x, orb.y)
            if left - orb_radius <= sx <= right + orb_radius and top - orb_radius <= sy <= bottom + orb_radius:
                pygame.draw.circle(screen, (80, 170, 255), (sx, sy), orb_radius)
        if sim.progression is not None:
            for gem in sim.progression.gems.entities.values():
                sx, sy = world_to_screen(gem.x, gem.y)
                radius = max(1, round(gem.radius * scale))
                if left - radius <= sx <= right + radius and top - radius <= sy <= bottom + radius:
                    pygame.draw.polygon(screen, _GEM_COLORS[gem.appearance], [
                        (sx, sy - radius), (sx + radius, sy), (sx, sy + radius), (sx - radius, sy),
                    ])
        palette = {
            "bat": (
                150,
                120,
                205,
            ),
            "zombie": (
                100,
                165,
                100,
            ),
            "ghost": (
                190,
                205,
                220,
            ),
            "skeleton": (
                220,
                215,
                185,
            ),
        }
        for enemy in sim.enemies:
            sx, sy = world_to_screen(enemy.x, enemy.y)
            radius = quantize(enemy.radius * scale)
            margin = 30 if camera is None else max(radius, 3)
            if not (left - margin <= sx <= right + margin and top - margin <= sy <= bottom + margin):
                continue
            if camera is not None and enemy.kind.startswith("FlyingEnemy"):
                flying_color = ((156, 126, 206) if sim.encounter is None
                                else _ENCOUNTER_COLORS.get(enemy.kind, (156, 126, 206)))
                pygame.draw.polygon(screen, flying_color, [
                    (sx - radius, sy - radius // 2), (sx, sy - radius // 4),
                    (sx + radius, sy - radius // 2), (sx + radius // 2, sy + radius // 2),
                    (sx, sy + radius // 3), (sx - radius // 2, sy + radius // 2),
                ])
            elif reference and enemy.kind == "red_eyed_bat":
                size = max(3, radius)
                pygame.draw.polygon(screen, (118, 87, 151), [
                    (sx-size, sy-size//2), (sx-size//3, sy),
                    (sx, sy-size//2), (sx+size//3, sy),
                    (sx+size, sy-size//2), (sx+size//2, sy+size//2),
                    (sx, sy+size//4), (sx-size//2, sy+size//2)])
                pygame.draw.circle(screen, (247, 80, 72), (sx-3, sy), 2)
                pygame.draw.circle(screen, (247, 80, 72), (sx+3, sy), 2)
            elif sim.encounter is not None:
                _draw_encounter_enemy(pygame, screen, enemy.kind, sx, sy, radius, enemy.heading_degrees == 180)
            else:
                pygame.draw.circle(screen, palette.get(enemy.kind, (200, 100, 100)), (sx, sy), radius)
            if show_hitboxes:
                _draw_hitbox(pygame, screen, *world_to_screen(*enemy.body_center), radius)
        if track_arrival:
            mx, my = world_to_screen(merchant.x, merchant.y)
            color = (110, 231, 185) if merchant.arrived_at is not None else (241, 178, 83)
            if 25 <= mx <= width - 25 and 25 <= my <= height - 25:
                pygame.draw.circle(screen, color, (mx, my), int(merchant.radius * scale), 2)
                pygame.draw.circle(screen, color, (mx, my), 7)
                label = font.render("Mercador (referencia)", True, color)
                screen.blit(label, (max(0, min(width - label.get_width(), mx - label.get_width() // 2)), my - 58))
            else:
                dx, dy = mx - width / 2, my - height / 2
                factor = min((width / 2 - 40) / max(abs(dx), 1), (height / 2 - 40) / max(abs(dy), 1))
                ex, ey = int(width / 2 + dx * factor), int(height / 2 + dy * factor)
                pygame.draw.circle(screen, color, (ex, ey), 9, 2)
                label = font.render("M", True, color)
                screen.blit(label, (ex - label.get_width() // 2, ey - label.get_height() // 2))
        elif merchant is not None:
            mx, my = world_to_screen(merchant.x, merchant.y)
            size = round(merchant.radius * scale)
            pygame.draw.polygon(screen, (241, 178, 83), [
                (mx, my - size), (mx + size, my), (mx, my + size), (mx - size, my),
            ])
            if show_hitboxes:
                _draw_hitbox(pygame, screen, mx, my, size)

        # Jogador fica centralizado na camera.
        sx, sy = world_to_screen(sim.player.x, sim.player.y)
        physical_radius = quantize(sim.player.radius * scale)
        visual_radius = quantize((sim.player.visual_radius or sim.player.radius) * scale)
        if camera is None:
            pygame.draw.circle(screen, (255, 220, 60), (sx, sy), visual_radius)
            pygame.draw.circle(screen, (90, 110, 90), (sx, sy), int(sim.player.collect_radius * scale), 1)
        else:
            pygame.draw.polygon(screen, (255, 220, 110), [
                (sx, sy - visual_radius), (sx + visual_radius, sy - visual_radius // 3),
                (sx + visual_radius // 2, sy + visual_radius), (sx - visual_radius // 2, sy + visual_radius),
                (sx - visual_radius, sy - visual_radius // 3),
            ])
            fx, fy = sim.player.facing
            pygame.draw.line(screen, (95, 62, 38), (sx, sy),
                             (sx + round(fx * visual_radius * 0.65), sy + round(fy * visual_radius * 0.65)), 2)
        if show_magnet and sim.player.magnetic_radius > 0:
            pygame.draw.circle(screen, (133, 188, 128), (sx, sy), quantize(sim.player.magnetic_radius * scale), 1)
        if show_hitboxes:
            _draw_hitbox(pygame, screen, *world_to_screen(*sim.player.body_center), physical_radius)

        duration = min(playback.episode.settings.horizon_s, sim.cfg.duration) if playback else sim.cfg.duration
        lines = [f"tempo {sim.t:6.1f}/{duration:.0f}s", f"HP {sim.player.hp:6.1f}/{sim.player.max_hp:.0f}"]
        if playback is not None:
            lines.extend(playback.hud())
            if args.playback_config is not None:
                lines.append(f"Perfil de reprodução {args.playback_config.name}")
        if follower is not None:
            lines.extend(follower.hud())
        if dev is not None:
            lines.extend(line for line in dev.hud() if line)
        if args.controlled:
            lines.append("Teste de sobrevivencia")
        if camera is None:
            lines.extend([
                f"nivel {sim.player.level}  XP {sim.player.xp}/{sim.player.xp_to_next}",
                f"inimigos {len(sim.enemies)}  orbes {len(sim.orbs)}  kills {sim.kills}",
                "WASD/setas: mover | R: reiniciar | ESC: sair",
                "Antonio / Whip | 00:00-01:00 | aproximacao nao calibrada" if reference
                else "MVP APROXIMADO - valores ainda nao validados",
            ])
        if track_arrival:
            lines.append(f"Posicao: ({sim.player.x:.1f}, {sim.player.y:.1f}) | Mercador: {merchant.distance(sim.player.x, sim.player.y):.1f} u")
            arrival = "--" if merchant.arrived_at is None else f"{merchant.arrived_at:.3f} s"
            lines.append(f"Chegada: {arrival} | X={merchant.x:g} u PROVISORIO")
        encounter = sim.encounter
        if encounter is not None and show_spawn_bounds:
            _draw_spawn_bounds(pygame, screen, font, area_visible, sim)
        if encounter is not None and show_hitboxes:
            wave = sim.wave_at()
            wave_number = str(cfg.waves.index(wave) + 1) if wave is not None else "—"
            minute = int(min(sim.t, sim.cfg.duration - 1e-9) // 60) + 1
            event = encounter.next_event
            upcoming = f"{event.time:g}s {event.kind} ×{event.count}" if event is not None and not sim.done else "—"
            lines.extend([
                f"Minuto {minute} | Onda {wave_number} | Ativos {len(sim.enemies)}",
                f"Proximo evento  {upcoming}",
                f"Gerados {encounter.regular_spawned + encounter.special_spawned}"
                f" | Mortes {sim.kills} | Remocoes {encounter.removed}",
            ])
            lines.extend(f"{kind}  {count}" for kind, count in sorted(Counter(e.kind for e in sim.enemies).items()))
        for (
            index,
            line,
        ) in enumerate(lines):
            screen.blit(
                font.render(
                    line,
                    True,
                    (
                        235,
                        235,
                        235,
                    ),
                ),
                (
                    left + 16,
                    top + 14
                    + index * 24,
                ),
            )
        if sim.done or (playback is not None and playback.episode.termination is not None):
            if not sim.done:
                message = "FIM: horizonte"
            elif sim.victory:
                message = (
                    "FIM: sobreviveu"
                )
            else:
                message = (
                    "FIM: morreu"
                )
            text = font.render(
                message,
                True,
                (
                    255,
                    230,
                    120,
                ),
            )
            screen.blit(
                text,
                (
                    width // 2
                    - text.get_width() // 2,
                    top + 40 if playback is None else height // 2,
                ),
            )
        if sim.progression is not None:
            _draw_progression(pygame, screen, font, area_visible, sim)
        if dev is not None and dev.equipment_panel:
            _draw_equipment_panel(pygame, screen, font, area_visible, dev)
            upgrade_buttons = []
        elif sim.progression is not None:
            upgrade_buttons = _draw_upgrade_choices(pygame, screen, font, area_visible, sim)
        pygame.display.flip()
    if follower is not None:
        follower.close()
    pygame.quit()

if __name__ == "__main__":
    main()
