"""Figuras estáticas dos dados consolidados, sem executar partidas."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np


OUTPUT = Path("reports/rl-human-benchmark-and-arm-e")
BLUE, GREEN, ORANGE, RED, GRAY = "#1765aa", "#177c64", "#d89026", "#ba4351", "#6c7785"
ARMS = dict(zip("ABCDE", ("#85838f", "#9a6d60", "#ca8828", "#657aac", "#126e5a"), strict=True))


def _load(path, name):
    return json.loads((path / name).read_bytes())


def _finish(fig, path):
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=145, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def learning_curve(comparison, output):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.4), sharex=True, layout="constrained")
    for arm, rows in comparison["training_curves"].items():
        for ax, field, title in zip(axes, ("survival", "xp"), ("Sobrevivência média (s)", "XP médio"), strict=True):
            x = [r["steps"] / 1e6 for r in rows]
            y = [r[field]["mean"] for r in rows]
            ax.plot(x, y, color=ARMS[arm], label=arm, linewidth=2.1 if arm == "E" else 1.05, alpha=1 if arm == "E" else .7)
            ax.set_ylabel(title)
    for ax, field in zip(axes, ("survival", "xp"), strict=True):
        rows = comparison["training_curves"]["E"]
        nominal = {99840, 249856, 499712, 999936, 1999872, 2999808}
        ax.scatter([r["steps"]/1e6 for r in rows if r["steps"] in nominal],
                   [r[field]["mean"] for r in rows if r["steps"] in nominal], color=ARMS["E"], s=18, zorder=4)
        best = next(r for r in rows if r["steps"] == 2372608)
        ax.scatter([best["steps"]/1e6], [best[field]["mean"]], marker="*", color=ARMS["E"], s=110, zorder=4)
        ax.grid(alpha=.18)
    axes[0].legend(loc="upper left", ncols=5, frameon=False)
    axes[1].set_xlabel("Milhões de transições")
    fig.suptitle("Avaliações de desenvolvimento de A a E · 5 seeds")
    _finish(fig, output / "01-curvas-aprendizado.png")


def _camera(ax, box):
    if box:
        l, b, r, t = box
        ax.add_patch(Rectangle((l, b), r-l, t-b, linewidth=1.0, linestyle=":", edgecolor=GRAY, facecolor="none"))


def _scene(ax, row, snapshot, *, limits=None, labels=False):
    track = np.array(row["trajectory"])
    x, y = row["anchor"]
    ax.add_patch(Circle((x, y), 1.25, alpha=.12, color=GREEN))
    old = track[:, 0] <= min(row["turn_s"], snapshot["time_s"])
    back = (track[:, 0] >= row["turn_s"]) & (track[:, 0] <= snapshot["time_s"])
    ax.plot(track[:, 1], track[:, 2], linewidth=.65, color=GRAY, alpha=.35, zorder=1)
    ax.plot(track[old, 1], track[old, 2], color=BLUE, linewidth=2.0, zorder=2)
    ax.plot(track[back, 1], track[back, 2], color=GREEN, linewidth=2.0, zorder=2)
    followed = set(map(str, row["threat_effect"]["following_alive"]))
    for key, values in snapshot["enemies"].items():
        ex, ey, _, radius = values
        ax.scatter(ex, ey, color=RED if key in followed else GRAY, s=max(9, radius*120), alpha=.75, zorder=3)
        if key in followed and labels:
            ax.text(ex + .05, ey + .05, key, fontsize=6, color=RED)
    focus = set(map(str, row["gem_ids"]))
    for key, (gx, gy, _, _) in snapshot["gems"].items():
        ax.scatter(gx, gy, marker="D" if key in focus else ".", color=ORANGE, s=25 if key in focus else 8, alpha=.9)
        if key in focus and labels:
            ax.text(gx + .04, gy - .08, key, fontsize=6, color="#905318")
    ax.scatter(*snapshot["player"], marker="o", edgecolor="white", linewidth=.6, color=BLUE, s=60, zorder=5)
    _camera(ax, snapshot["camera"])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (u)")
    if limits:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
    ax.grid(alpha=.13)


def _map_limits(row):
    track = np.asarray(row["trajectory"])
    return [(track[:, i].min() - 1.5, track[:, i].max() + 1.5) for i in (1, 2)]


def maneuvers(bench, output):
    by_gem = {i: row for row in bench["human"]["maneuvers"] for i in row["gem_ids"]}
    for case, ident in (("02-humano-no-horizonte", 1340), ("03-humano-cruza-horizonte", 2147)):
        row = by_gem[ident]
        fig, axes = plt.subplots(2, 3, figsize=(12.7, 6.7), gridspec_kw={"height_ratios": (1.7, 1)},
                                layout="constrained")
        limits = _map_limits(row)
        for ax, idx, stage in zip(axes[0], (1, 2, 3), ("Antes de sair", "Ponto mais distante", "Retorno"), strict=True):
            snapshot = row["snapshots"][idx]
            _scene(ax, row, snapshot, limits=limits, labels=True)
            ax.set_title(f"{stage} · {snapshot['time_s']:.2f} s")
        axes[0, 0].set_ylabel("Y (u)")
        track = np.asarray(row["trajectory"])
        for ax, col, title, color in zip(axes[1], (3, 4, 5), ("HP", "XP acumulado", "Inimigos a ≤1,25 u do XP"),
                                         (BLUE, GREEN, RED), strict=True):
            ax.step(track[:, 0], track[:, col], where="post", color=color, linewidth=1.5)
            ax.set_title(title)
            ax.set_xlabel("Tempo (s)")
            for t in (row["departure_s"], row["turn_s"], row["return_s"]):
                ax.axvline(t, color=GRAY, linewidth=.8, alpha=.6)
            for take in row["take_events"]:
                ax.axvline(take["time_s"], color=ORANGE, linewidth=.9)
            ax.grid(alpha=.15)
        fig.suptitle(f"Retorno humano · IDs {', '.join(map(str, row['gem_ids']))} · {row['xp_recovered']:g} XP recuperado")
        _finish(fig, output / f"{case}.png")

    labels = ("C-latest", "D-latest", "E-latest")
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.0), gridspec_kw={"height_ratios": (1.7, 1)}, layout="constrained")
    for col, label in enumerate(labels):
        rows = [r for g in bench["policy"][label].values() for r in g["maneuvers"] if "snapshots" in r]
        row = max(rows, key=lambda r: (r["displacement_confirmed"], r["xp_recovered"]))
        _, mode, seed = row["episode"]
        ax = axes[0, col]
        _scene(ax, row, row["snapshots"][3], limits=_map_limits(row), labels=True)
        ax.set_title(f"{label[0]} · seed {seed} · {'determinístico' if mode == 'deterministic' else 'estocástico'}")
        track = np.asarray(row["trajectory"])
        ax = axes[1, col]
        ax.step(track[:, 0], track[:, 3], where="post", color=BLUE, label="HP")
        ax.step(track[:, 0], track[:, 4] - track[0, 4], where="post", color=GREEN, label="XP na janela")
        ax.step(track[:, 0], track[:, 5], where="post", color=RED, label="Inimigos na região")
        for p in row["take_events"]:
            ax.axvline(p["time_s"], color=ORANGE, linewidth=.8)
        ax.grid(alpha=.15)
        ax.set_xlabel("Tempo (s)")
        ax.set_title(f"{row['xp_recovered']:g} XP recuperado")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Retornos das políticas · exemplos com deslocamento observado")
    _finish(fig, output / "04-retornos-agentes.png")


def fidelity_figures(root, output):
    fidelity = _load(root, "fidelity-summary.json")
    agent = _load(root, "simulated-full-coverage.json")
    rows = _load(root, "horde-snapshots.json")
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 5.6), sharex=True, layout="constrained")
    for payload, name, color in ((fidelity["native"], "Humano", BLUE), (agent["census"], "E · chegou a 315 s", ORANGE)):
        series = [r for r in payload["series_1s"] if r["time_s"] <= 315.001]
        for ax, f, name_y in zip(axes, ("population", "near_2u"), ("Inimigos vivos", "Inimigos a ≤2 u"), strict=True):
            ax.plot([r["time_s"] for r in series], [r[f] for r in series], label=name, color=color, linewidth=1.15, alpha=.9)
            ax.set_ylabel(name_y)
            ax.grid(alpha=.15)
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Tempo ativo (s)")
    fig.suptitle("Populações em trajetórias distintas · mesma janela temporal")
    _finish(fig, output / "05-populacoes.png")

    rows = [row for row in rows if any(abs(row["start_s"] - t) < .4 for t in (65, 295, 310))]
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 9.6), squeeze=False, layout="constrained")
    for row, pair in zip(rows, axes, strict=True):
        px, py = row["player_end"]
        for ax, domain, title, color in zip(pair, ("real", "sim"), ("Jogo observado", "Núcleo inicializado"), (BLUE, ORANGE), strict=True):
            for i, origin in row["start"].items():
                now = row[domain][i]
                if abs(now[0]-px) <= 4 and abs(now[1]-py) <= 2.6:
                    ax.plot([origin[0], now[0]], [origin[1], now[1]], color=color, alpha=.6, linewidth=.85)
                    ax.add_patch(Circle(tuple(now[:2]), now[3], color=color, alpha=.4))
            for gem in row["gems"].values():
                ax.scatter(*gem[:2], color=GREEN, s=6, alpha=.4)
            _camera(ax, row["camera"])
            ax.scatter(px, py, color=RED, s=23)
            ax.set_xlim(px-4.15, px+4.15)
            ax.set_ylim(py-2.6, py+2.6)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{title} · {row['start_s']:.2f}–{row['end_s']:.2f} s")
            ax.grid(alpha=.12)
    fig.suptitle("Mesmos perseguidores observados · comparação local de cerca de 0,5 s")
    _finish(fig, output / "06-hordas-janelas-pareadas.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    root = args.output
    output = root / "figuras"
    output.mkdir()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    learning_curve(_load(root, "comparison.json"), output)
    maneuvers(_load(root, "kiting-maneuvers.json"), output)
    fidelity_figures(root, output)


if __name__ == "__main__":
    main()
