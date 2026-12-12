"""Re-score the fixed policies across all budget combinations in BUDGET_PLAN.md."""

import numpy as np
import pandas as pd

from summarize import OUT, interval, store

LIMITS = (0, 1, 2, 3, 5, -1)
ACTIONS = (48, 54, 60, 72, -1)


def block(root, source, arm):
    t = pd.read_csv(root / f"{source}_trials.csv.gz")
    t = t[t.policy.isin(["full", "binary"]) & t.arm.isin(["clean", arm])]
    t = t.sort_values(["seed", "arm", "policy", "trip"])

    def values(a, p):
        df = t[(t.arm == a) & (t.policy == p)]
        assert df.groupby("seed").size().eq(24).all()
        assert not df.duplicated(["seed", "trip"]).any()
        return {k: df[k].to_numpy().reshape(-1, 24) for k in ["hits", "moved", "oracle"]}

    arr = [values(a, p) for a in ("clean", arm) for p in ("full", "binary")]
    out = []
    for hits in LIMITS:
        for actions in ACTIONS:
            rates = []
            for x in arr:
                status = x["oracle"] >= 0
                if hits >= 0:
                    status &= x["hits"] <= hits
                if actions >= 0:
                    status &= x["hits"] + x["moved"] <= actions
                rates.append(status.mean(axis=1))
            f0, b0, f1, b1 = rates
            delta = (f1 - b1) - (f0 - b0)
            effect = interval(delta)
            out.append(
                dict(
                    source=source,
                    arm=arm,
                    collisions=hits,
                    actions=actions,
                    full_clean=f0.mean(),
                    partial_clean=b0.mean(),
                    full_noisy=f1.mean(),
                    partial_noisy=b1.mean(),
                    full_change=(f1 - f0).mean(),
                    partial_change=(b1 - b0).mean(),
                    **effect,
                )
            )
    return pd.DataFrame(out)


def analyze(root=OUT):
    blocks = [
        block(root, "task", "gate205"),
        block(root, "confirm", "gate205"),
        block(root, "confirm", "cluster205"),
    ]
    tab = pd.concat(blocks, ignore_index=True)
    assert len(tab) == 90 and np.allclose(tab.full_change - tab.partial_change, tab["mean"])
    for source in ("task", "confirm"):
        effects = pd.read_csv(root / f"{source}_effects.csv")
        if source == "task":
            effects = effects[effects.policy == "binary"]
        else:
            effects = effects[effects["sample"] == "independent"]
        sample = effects[(effects.estimand == "gap_change")]
        for r in tab[tab.source == source].itertuples():
            if r.collisions == 3 and r.actions == 60:
                metric = "success"
            elif r.collisions == 0 and r.actions == -1:
                metric = "direct"
            elif r.collisions == -1 and r.actions == -1:
                metric = "eventual"
            else:
                continue
            ref = sample[(sample.metric == metric) & (sample.arm == r.arm)]
            assert len(ref) == 1
            for col in ("mean", "lo", "hi"):
                assert np.isclose(ref[col].iloc[0], getattr(r, col))
    store(tab, root / "budget_sensitivity.csv")
    print(
        tab[
            (tab.source == "confirm")
            & (
                ((tab.collisions.isin([0, -1])) & (tab.actions == -1))
                | ((tab.collisions == 3) & (tab.actions == 60))
            )
        ][["arm", "collisions", "actions", "full_change", "partial_change", "mean", "lo", "hi"]]
        .round(5)
        .to_string(index=False)
    )
    return tab


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from figures import BG, INK, MUTED, RED, TEAL, header, save

    df = pd.read_csv(OUT / "budget_sensitivity.csv")
    df = df[df.source == "confirm"]
    fig = plt.figure(figsize=(11.95, 6.62))
    header(
        fig,
        "The same trips under different time limits",
        "Change in the full player’s lead after 205 gate changes. Each cell is a percentage-point difference from clean play.",
    )
    maximum = max(abs(100 * df["mean"]))
    norm = TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
    cmap = LinearSegmentedColormap.from_list("effect", [RED, BG, TEAL])
    for i, arm in enumerate(["gate205", "cluster205"]):
        ax = fig.add_axes([0.116 + 0.473 * i, 0.222, 0.343, 0.484])
        values = (
            df[df.arm == arm]
            .pivot(index="collisions", columns="actions", values="mean")
            .loc[list(LIMITS), list(ACTIONS)]
            .values
            * 100
        )
        ax.imshow(values, aspect="auto", cmap=cmap, norm=norm)
        ax.set_xticks(range(5), ["48", "54", "60", "72", "∞"])
        ax.set_yticks(range(6), ["0", "1", "2", "3", "5", "∞"])
        ax.set_title(["Scattered changes", "Clustered changes"][i], loc="left", fontsize=13, pad=12)
        if i == 0:
            ax.set_ylabel("Collisions allowed")
        ax.set_xlabel("Total actions allowed")
        ax.add_patch(plt.Rectangle((1.5, 2.5), 1, 1, fill=False, color=INK, lw=2.5))
        for (row, col), v in np.ndenumerate(values):
            if abs(v) < 0.05:
                v = 0.0
            ax.text(
                col,
                row,
                f"{v:+.1f}" if v else "0.0",
                color="white" if abs(v) > 0.6 * maximum else INK,
                ha="center",
                va="center",
                weight="bold" if row == 3 and col == 2 else "normal",
                fontsize=10,
            )
    fig.text(
        0.05,
        0.082,
        "Positive values widen the full player’s lead. The outlined cell is the original three-collision, 60-action test.",
        fontsize=10.5,
    )
    fig.text(
        0.05,
        0.04,
        "Each panel reuses the same 256 worlds and fixed policies. The cells are sensitivity checks, not independent repetitions.",
        color=MUTED,
        fontsize=9.5,
    )
    save(fig, "budgets")


if __name__ == "__main__":
    analyze()
    plot()
