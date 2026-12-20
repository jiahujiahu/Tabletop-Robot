"""Regenerate the report tables and plots from simulation logs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from tabletop.config import MODELS, ROOT
from tabletop.records import read_run

from .analysis import tables, write_tables
from .run import LEARNING_SEEDS, METHODS, RADII

INK = "#152E46"
TEAL = "#087B75"
BLUE = "#3F659E"
RUST = "#B74824"
MUTED = "#4C6276"
GRID = "#DDE5EB"
COLORS = [INK, TEAL, BLUE]


def canvas(title, caption, size=(11, 5.4)):
    fig = plt.figure(figsize=size, facecolor="white", dpi=150)
    fig.text(0.04, 0.925, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.04, 0.865, caption, fontsize=10.5, color=MUTED)
    return fig


def finish(fig, path):
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


def bars(ax, title, labels, values, colors, limit):
    ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=14)
    ax.barh(labels, values, color=colors, height=0.52)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=MUTED, pad=7)
    ax.spines[:].set_visible(False)


def performance(data, path):
    rows = {r["policy"]: r for r in data["holdout"]}
    labels = ["Geometry", "Forest", "Q-learning"]
    series = [rows[p] for p in ("geometry", "ml", "rl")]
    fig = canvas(
        "Picking the first grasp to try",
        "12 held-out seeds  /  8 matched tasks per seed  /  3 mm hand clearance",
        (11, 4.5),
    )
    for column, (title, metric, limit) in enumerate(
        [
            ("Placements out of 96", "placed", 109),
            ("Mean candidates checked", "mean_candidates", 20),
        ]
    ):
        ax = fig.add_axes([0.14 + column * 0.48, 0.16, 0.34, 0.55])
        vals = [r[metric] for r in series]
        bars(ax, title, labels, vals, COLORS, limit)
        for i, v in enumerate(vals):
            ax.text(
                v + 0.02 * limit,
                i,
                str(v) if not column else f"{v:.2f}",
                va="center",
                color=INK,
                weight="bold",
            )
    finish(fig, path)


def learning(root, path):
    fig = canvas(
        "How the Q policy changed during training",
        "Three exploration seeds  /  same 16 scenes  /  trailing four episodes for reward and success",
        (12, 5),
    )
    for i, (key, title) in enumerate(
        [
            ("reward", "Episode return"),
            ("success", "Placement success"),
            ("epsilon", "Exploration schedule"),
        ]
    ):
        ax = fig.add_axes([0.08 + i * 0.32, 0.20, 0.245, 0.50])
        for j, seed in enumerate(LEARNING_SEEDS):
            records, _ = read_run(root / "q_repeats" / str(seed) / "train")
            y = np.asarray([r[key] for r in records], float)
            x = np.arange(1, len(y) + 1)
            if key != "epsilon":
                y = np.convolve(y, np.ones(4) / 4, "valid")
                x = x[3:]
            elif j:
                continue
            ax.plot(x, y, "o-", ms=3.5, lw=2, color=COLORS[j], label=f"Seed {seed}")
        ax.grid(axis="y", color=GRID)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=MUTED)
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=16)
        ax.set_xticks([4, 8, 12, 16])
        ax.set_xlabel("Episode", color=MUTED, labelpad=6)
        if i:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(0, 1.05 if i == 1 else 0.4)
        else:
            ax.legend(
                ncol=3, loc="upper left", bbox_to_anchor=(0, -0.27), frameon=False
            )
    finish(fig, path)


def heatmap(path):
    q = json.loads((MODELS / "q.json").read_text())["q"]
    # An unavailable action is blank. Zero is a possible learned value.
    actions = ["top", "side", "push"]
    labels = []
    for s in q:
        obj, n, gap, pushed, retry, allowed = s.split("|")
        label = f"{obj.title()}   /   {n}   /   {gap}"
        if pushed == "1":
            label += "   /   pushed"
        if retry == "1":
            label += "   /   retry"
        labels.append(label + "   /   " + allowed.replace(",", " + "))
    values = np.array([[v.get(a, np.nan) for a in actions] for v in q.values()])
    fig = canvas(
        "What the original Q policy learned",
        "State labels show object, obstacle count, gap and available actions. Blank cells have no learned value.",
        (11, 8),
    )
    ax = fig.add_axes([0.43, 0.065, 0.52, 0.71])
    palette = LinearSegmentedColormap.from_list(
        "policy", [RUST, "#F7ECE3", "white", "#CBE9E5", TEAL]
    )
    palette.set_bad("#F2F5F8")
    ax.imshow(values, cmap=palette, aspect="auto", vmin=-1.5, vmax=1.5)
    ax.set_xticks(range(3), ["Top", "Side", "Push"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.tick_params(length=0, pad=9, labelcolor=INK)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if abs(v) > 1.15 else INK,
            )
    finish(fig, path)


def paths(data, path):
    fig = canvas(
        "Joint travel during cup transfer",
        "Sum of commanded carry segments from measured starts, in radians. Each trial can choose a different grasp.",
        (11, 5.5),
    )
    ax = fig.add_axes([0.09, 0.16, 0.85, 0.54])
    colors = [INK, BLUE, TEAL, "#DB9251"]
    for i, m in enumerate(METHODS):
        rows = [r for r in data["planners"] if r["planner"] == m]
        y = [r["carry_rad"] for r in rows]
        x = np.arange(len(rows)) + (i - 1.5) * 0.2
        ax.bar(
            x,
            [v or 0 for v in y],
            width=0.17,
            label=["Direct", "RRT", "RRT*", "RRT* + shortcut"][i],
            color=colors[i],
        )
        for u, v in zip(x, y, strict=True):
            ax.text(
                u,
                (v or 0) + 0.10,
                "Stop" if v is None else f"{v:.2f}",
                ha="center",
                color=RUST if v is None else INK,
                fontsize=9,
            )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncol=4)
    ax.set_xticks(np.arange(3), [f"{r} mm radius" for r in RADII])
    ax.set_ylim(0, 4.9)
    ax.tick_params(length=0, pad=8, labelcolor=INK)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    finish(fig, path)


def switches(data, path):
    fig = canvas(
        "What changes when one setting changes?",
        "Four bottle scenes and four blocked boxes. Test lift uses bottles only. Push uses boxes only.",
        (11, 6.6),
    )
    labels = [
        "Full system",
        "No recovery",
        "First feasible pose",
        "No test lift",
        "No hand margin",
        "No push",
        "Direct carry only",
        "Noisy camera",
        "Changed dimensions",
    ]
    rows = data["switches"]
    ax = fig.add_axes([0.26, 0.13, 0.65, 0.64])
    bars(
        ax,
        "Placement success",
        labels,
        [r["success_pct"] for r in rows],
        [TEAL if r["placed"] == r["full_placed"] else RUST for r in rows],
        112,
    )
    for i, r in enumerate(rows):
        ax.text(
            103, i, f"{r['placed']}/{r['n']}", color=INK, va="center", weight="bold"
        )
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    finish(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "summary")
    args = parser.parse_args()
    data = tables(args.root)
    write_tables(args.root, args.out)
    performance(data, args.out / "holdout.png")
    learning(args.root, args.out / "learning.png")
    heatmap(args.out / "q_values.png")
    paths(data, args.out / "planners.png")
    switches(data, args.out / "switches.png")
    print(f"Tables and figures saved to {args.out}")


if __name__ == "__main__":
    main()
