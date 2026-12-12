"""Regenerate the study figures using archived measurements, without training."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

from check_paths import route
from exact import HERE, OUT
from matched import design

INK = "#132b40"
MUTED = "#435d72"
PALE = "#dce5eb"
BG = "#faf9f5"
TEAL = "#007970"
RED = "#b34030"
BLUE = "#245e9f"
GOLD = "#a86906"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def header(fig, title, subtitle):
    fig.text(0.048, 0.938, title, fontsize=20, weight="bold", va="top")
    fig.text(0.048, 0.858, subtitle, color=MUTED, fontsize=11, va="top")


def save(fig, name):
    fig.savefig(HERE / (name + ".png"), dpi=125, facecolor=BG)
    plt.close(fig)


def grid(ax):
    ax.grid(axis="y", color=PALE, zorder=0)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))


def illustration():
    d = pd.read_csv(OUT / "matched.csv.gz")
    z = d[(d.seed == 4000) & (d.col == 24) & (d.coupling == "exchanged")]
    by = z.pivot(index="rep", columns="layout", values="oracle")
    rep = int(by.index[(by.tree < 0) & (by.full >= 0)][0])
    s = 24
    g = 48 * 64 + 24
    values = np.random.default_rng([21719, 4000, 1]).random((16, 4096))[rep]
    values[[s, g]] = np.inf
    noise = values <= np.partition(values, 204)[204]
    for name, clean, perm in design(4000):
        if name in ("tree", "full"):
            lost = (noise[perm] & clean).astype(bool)
            path = route(clean & ~lost, s, g)
            record = z[(z.rep == rep) & (z.layout == name)].iloc[0]
            assert (len(path) - 1 if path else -1) == record.oracle
            yield name, clean, lost, path, s, g, rep


def matched_routes():
    fig = plt.figure(figsize=(12, 6.5))
    header(
        fig,
        "The same number of wrong tiles, two different trips",
        "Both maps have 1,955 open tiles, 205 changes and a 48-step clean route. Start and goal are reliable.",
    )
    scores = pd.read_csv(OUT / "matched_summary.csv")
    scores = scores[(scores.coupling == "exchanged") & (scores.policy == "infinite")].set_index(
        "layout"
    )
    for i, (name, clean, lost, path, s, g, rep) in enumerate(illustration()):
        left = 0.047 + i * 0.478
        ax = fig.add_axes([left, 0.205, 0.298, 0.555])
        value = clean.copy()
        value[lost] = 2
        ax.imshow(
            value.reshape(64, 64),
            cmap=ListedColormap(["#e0e5e6", "#748da2", "#ba3d29"]),
            interpolation="nearest",
            vmin=0,
            vmax=2,
        )
        if path:
            y, x = np.divmod(path, 64)
            ax.plot(x, y, color="#fff", lw=4)
            ax.plot(x, y, color="#004b42", lw=2.4)
        else:
            ax.plot([24, 24], [0, 48], ls=(0, (3, 3)), lw=2, color=INK)
            bad = np.flatnonzero(lost.reshape(64, 64)[:49, 24])
            ax.scatter(
                np.full(len(bad), 24),
                bad,
                c=RED,
                marker="X",
                s=85,
                zorder=5,
                edgecolors="white",
                linewidths=0.9,
            )
        ax.scatter(
            [24, 24],
            [0, 48],
            s=54,
            color=INK if i == 0 else TEAL,
            edgecolors="#fff",
            zorder=6,
            clip_on=False,
        )
        ax.set_axis_off()
        tag = "One route" if i == 0 else "Many routes"
        fig.text(left, 0.778, tag, weight="bold", fontsize=14)
        color = TEAL if i else RED
        fig.text(left + 0.31, 0.66, "Completed", fontsize=10, color=MUTED)
        fig.text(
            left + 0.31,
            0.59,
            f"{scores.loc[name, 'mean']:.2%}",
            fontsize=20,
            weight="bold",
            color=color,
        )
        fig.text(
            left + 0.31, 0.45, "Required\ninterior tiles", color=MUTED, fontsize=10, linespacing=1.3
        )
        fig.text(
            left + 0.31, 0.387, str(int(scores.loc[name, "mandatory"])), fontsize=18, weight="bold"
        )
        fig.text(
            left + 0.31,
            0.26,
            "Detour\npossible" if i else "No valid\ndetour",
            color=color,
            weight="bold",
        )
    fig.text(
        0.048,
        0.118,
        "Red marks open tiles shown as closed. The green line follows one valid detour. The side room keeps total area equal.",
        fontsize=10,
    )
    fig.text(
        0.048,
        0.064,
        f"Example from seed 4000, column 24, draw {rep}. Rates use 64 randomizations × 25 trips × 16 draws, with unlimited replanning.",
        fontsize=9.5,
        color=MUTED,
    )
    save(fig, "routes")


def repeat():
    d = pd.read_csv(OUT / "exact.csv").query("visits==6")
    fig = plt.figure(figsize=(11.6, 5.6))
    header(
        fig,
        "What can a repeat visitor predict?",
        "Six readings of the same tile. The underlying label stays fixed while the display error may change.",
    )
    for i, (law, title) in enumerate(
        [("A", "Stress case  ·  25% faithful"), ("Q95", "Quality case  ·  95% faithful")]
    ):
        ax = fig.add_axes([0.09 + 0.49 * i, 0.222, 0.37, 0.484])
        a = d[d.law == law]
        for col, name, color, marker in [
            ("hidden", "Underlying label", BLUE, "o"),
            ("next_display", "Next display", TEAL, "s"),
        ]:
            ax.plot(a.retain, a[col], lw=2.6, c=color, label=name, marker=marker, ms=4)
        ax.set_xlim(-0.025, 1.025)
        ax.set_ylim((0.18, 1.03) if i == 0 else (0.93, 1.003))
        ax.set_yticks([0.25, 0.5, 0.75, 1] if not i else [0.94, 0.96, 0.98, 1])
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["Fresh", "25%", "50%", "75%", "Fixed"])
        grid(ax)
        ax.set_title(title, fontsize=12.5, loc="left", pad=14)
        ax.set_xlabel("Chance of keeping the previous error", labelpad=9, fontsize=10)
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.042, 0.018),
        frameon=False,
    )
    fig.text(
        0.96,
        0.058,
        "Exact probabilities  ·  Vertical scales differ",
        color=MUTED,
        fontsize=9.5,
        ha="right",
    )
    save(fig, "repeat")


def doses():
    d = pd.read_csv(OUT / "feedback_summary.csv")
    d = d[(d.kind == "length") & (d.protected == 1) & (d.policy == "infinite")]
    fig = plt.figure(figsize=(11.5, 5.8))
    header(
        fig,
        "How much does a detour help?",
        "All trips take 48 clean steps. The maze layouts share origins and vary the number of extra links.",
    )
    ax = fig.add_axes([0.092, 0.215, 0.62, 0.51])
    for name, desc, color, marker in [
        ("maze0", "Spanning tree", RED, "o"),
        ("maze10", "10% of extra links", GOLD, "s"),
        ("maze40", "40% of extra links", BLUE, "^"),
        ("maze100", "All links", TEAL, "d"),
    ]:
        z = d[d.layout == name]
        ax.errorbar(
            z.rate,
            z["mean"],
            [z["mean"] - z.lo, z.hi - z["mean"]],
            color=color,
            marker=marker,
            markersize=6,
            capsize=3,
            linewidth=2.1,
            label=desc,
        )
    grid(ax)
    ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1], ["0.5%", "1%", "2%", "5%", "10%"])
    ax.set_ylim(-0.03, 1.04)
    ax.set_xlim(0, 0.103)
    ax.set_xlabel("Share of tiles with incorrect passability", labelpad=10)
    ax.set_title("Completion after replanning", loc="left", pad=12, fontsize=12)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.025, 0.56), labelspacing=1.3)
    fig.text(
        0.05,
        0.051,
        "Endpoints are reliable. Error bars show 95% intervals across 64 maze seeds. Open area varies here and is held fixed in the paired study.",
        fontsize=9.5,
        color=MUTED,
    )
    save(fig, "dose")


if __name__ == "__main__":
    matched_routes()
    repeat()
    doses()
