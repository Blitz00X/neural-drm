"""Create graphics for the generic prediction bound, local and functional tests."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from exact import OUT
from figures import BLUE, INK, MUTED, PALE, RED, TEAL, grid, header, save


def proof():
    d = pd.read_csv(OUT / "finite_limits.csv").query(
        "alphabet==8 and fidelity==0.95 and objective=='average'"
    )
    fig = plt.figure(figsize=(11.8, 5.95))
    header(
        fig,
        "How low can the observer's score go?",
        "The intended label stays fixed. On each visit the display is correct at least 95% of the time.",
    )
    ax = fig.add_axes([0.055, 0.215, 0.39, 0.492])
    ax.set_xlim(-0.5, 7.15)
    ax.set_ylim(-0.82, 4.65)
    ax.axis("off")
    ax.set_title("Four visits · a distribution at the limit", loc="left", pad=14, fontsize=12)
    for j in range(4):
        ax.text(j + 0.5, 4.35, str(j + 1), ha="center", color=MUTED)
    for i in range(5):
        for j in range(4):
            a = TEAL if j != i - 1 else RED
            ax.add_patch(Rectangle((j + 0.075, 3.36 - 0.82 * i), 0.85, 0.66, color=a, lw=0))
            ax.text(
                j + 0.5,
                3.69 - 0.82 * i,
                "Y" if a == TEAL else "X",
                color="white",
                ha="center",
                va="center",
                weight="bold",
            )
        ax.text(
            4.3,
            3.69 - 0.82 * i,
            "80% of cases" if i == 0 else "5% of cases",
            ha="left",
            va="center",
        )
    ax.text(0.07, -0.55, "Y = correct label       X = a different label", fontsize=10, color=MUTED)
    ax = fig.add_axes([0.565, 0.245, 0.38, 0.47])
    ax.set_title("Minimum mean on return visits", loc="left", pad=14, fontsize=12)
    ax.plot(d.visits, d.upper, "o-", lw=2.7, c=BLUE, ms=6)
    ax.set_ylim(0.896, 0.953)
    ax.set_xlim(1.65, 8.5)
    ax.set_yticks([0.90, 0.91, 0.92, 0.93, 0.94, 0.95])
    ax.set_xticks(d.visits)
    ax.set_xlabel("Total visits, including the first", labelpad=9)
    grid(ax)
    ax.axhline(0.95, ls="--", color=TEAL, lw=1.3)
    for n in (4, 8):
        y = d[d.visits == n].upper.iloc[0]
        ax.annotate(
            f"{y:.3%}",
            (n, y),
            xytext=(-4 if n == 4 else -18, 10),
            textcoords="offset points",
            ha="center",
            color=BLUE,
            weight="bold",
            fontsize=10,
        )
    fig.text(
        0.055,
        0.09,
        "In the four-visit example the best forecasts score 90%, 90% and 95%. Their mean is 91.67%.",
        weight="bold",
    )
    fig.text(
        0.055,
        0.043,
        "Eight possible labels. Each point minimizes over all allowed joint distributions at that horizon. The line only connects the points.",
        fontsize=9.5,
        color=MUTED,
    )
    save(fig, "floor")


def spatial():
    df = pd.read_csv(OUT / "local_summary.csv").query("model=='mlp'").set_index("arm")
    fig = plt.figure(figsize=(11.9, 6.15))
    header(
        fig,
        "Can a model learn the wrong answer?",
        "Only the 38 altered cells among 768 unvisited locations are scored here. The input always includes 13 altered cells.",
    )
    ax = fig.add_axes([0.30, 0.26, 0.65, 0.48])
    arms = ["p0m0", "p0m6", "p6m0", "p6m6", "p6gate"]
    names = [
        "Scattered · random types",
        "Scattered · grouped types",
        "Clustered · random types",
        "Clustered · grouped types",
        "Clustered · one type",
    ]
    ax.set_yticks(np.arange(5), names)
    base = np.zeros(5)
    for metric, name, color in [
        ("clean_label", "Recovered true label", BLUE),
        ("wrong_display", "Matched wrong display", RED),
        ("third_label", "Chose another label", "#cedade"),
    ]:
        vals = df.loc[arms, metric].to_numpy()
        ax.barh(range(5), vals, left=base, color=color, height=0.63, label=name)
        for i, x in enumerate(vals):
            if x >= 0.076:
                ax.text(
                    base[i] + x / 2,
                    i,
                    f"{x:.1%}",
                    va="center",
                    ha="center",
                    color=INK if metric == "third_label" else "white",
                    fontsize=10,
                    weight="bold",
                )
        base += vals
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.41, -0.38), frameon=False, fontsize=10)
    fig.text(
        0.048,
        0.052,
        "128 new worlds. Types refer to the nonzero label changes. A single type always toggles passability. Small segments are left unlabeled.",
        fontsize=9.3,
        color=MUTED,
    )
    save(fig, "spatial")


def functional():
    first = (
        pd.read_csv(OUT / "task_effects.csv")
        .query(
            "policy=='binary' and metric=='success' and estimand=='gap_change' and arm=='gate205'"
        )
        .iloc[0]
    )
    more = pd.read_csv(OUT / "confirm_effects.csv")
    df = more[(more.metric == "success") & (more.estimand == "gap_change")]
    gate = df[(df.arm == "gate205")].set_index("sample")
    secondary = df[(df.arm == "cluster205")].iloc[0]
    vals = [first, gate.loc["independent"], gate.loc["pooled"], secondary]
    fig = plt.figure(figsize=(11.9, 6.1))
    header(
        fig,
        "How much did errors change the gap?",
        "We compare full and partial players on the same trips, then subtract the difference already present on a clean map.",
    )
    ax = fig.add_axes([0.304, 0.255, 0.61, 0.465])
    labels = [
        "Initial · 96 worlds",
        "Replication · 256 worlds",
        "Combined · 352 worlds",
        "Clustered · 256 worlds",
    ]
    xmin = min(0, *[100 * x.lo for x in vals])
    xmax = max(0, *[100 * x.hi for x in vals])
    margin = max(1, (xmax - xmin) * 0.12)
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(3.45, -0.55)
    ax.axvline(0, c=INK, lw=1, ls="--")
    ax.axhline(2.52, c=PALE)
    for i, r in enumerate(vals):
        c = BLUE if i < 2 else TEAL if i == 2 else RED
        ax.errorbar(
            100 * r["mean"],
            i,
            xerr=np.array([[100 * (r["mean"] - r.lo)], [100 * (r.hi - r["mean"])]]),
            color=c,
            fmt="o",
            lw=2.8,
            capsize=6,
            ms=8,
        )
        ax.text(
            100 * r["mean"],
            i - 0.19,
            f"{100 * r['mean']:+.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            weight="bold",
            color=c,
        )
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("Change in the full player’s lead, percentage points", labelpad=11)
    ax.grid(axis="x", c=PALE, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(
        0.05,
        0.096,
        "Positive values favor full observation. Bars show paired 95% bootstrap intervals over worlds.",
        fontsize=10.5,
    )
    fig.text(
        0.05,
        0.049,
        "The first three estimates use uniformly placed changes. The separate clustered condition uses the replication worlds only.",
        color=MUTED,
        fontsize=9.6,
    )
    save(fig, "task")


if __name__ == "__main__":
    proof()
    spatial()
    if (OUT / "confirm_effects.csv").is_file():
        functional()
