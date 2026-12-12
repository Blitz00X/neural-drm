"""Summaries and paired control checks for spatial structure and route feedback."""

from argparse import ArgumentParser
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from exact import OUT
from summarize import collect, interval, store

KEY = ["seed", "layout", "mission", "kind"]


def spatial(folder, root):
    if folder is not None:
        data = collect(folder, "{}.csv", range(2000, 2128))
        store(data, root / "spatial.csv.gz")
    d = pd.read_csv(root / "spatial.csv.gz")
    assert set(d.seed) == set(range(2000, 2128))
    assert not d.duplicated(["seed", "scale", "law", "mode", "model", "region"]).any()
    assert d.groupby("seed").size().eq(117).all()
    assert d.teacher.nunique() == 128 and d.groupby("seed").teacher.nunique().eq(1).all()
    assert np.allclose(d.first_view - d.hidden, d.learned_error - d.corrected_error)
    fixed = d["mode"] == "fixed"
    assert np.allclose(d.displayed, np.where(fixed, d.first_view, d.redrawn))
    assert (d.first_view - d.hidden).abs().le(1 - d.view_fidelity + 1e-12)[fixed].all()
    d["gap"] = d.displayed - d.hidden
    d["persistence_gain"] = d.displayed - d.redrawn
    columns = [
        "grid_fidelity",
        "input_fidelity",
        "view_fidelity",
        "hidden",
        "displayed",
        "redrawn",
        "gap",
        "persistence_gain",
        "first_view",
        "learned_error",
        "corrected_error",
    ]
    keys = ["law", "mode", "model", "scale", "region"]
    means = d.groupby(keys)[columns].mean().reset_index()
    store(means, root / "spatial_summary.csv")
    contrasts = []
    for (law, model, mode), df in d[(d.law != "clean") & (d.region == "near")].groupby(
        ["law", "model", "mode"]
    ):
        for metric in [
            "hidden",
            "displayed",
            "gap",
            "persistence_gain",
            "input_fidelity",
            "view_fidelity",
        ]:
            x = df.pivot(index="seed", columns="scale", values=metric)
            for a, b in [(6, 0), (2, 0)]:
                contrasts.append(
                    dict(
                        law=law,
                        model=model,
                        mode=mode,
                        metric=metric,
                        contrast=f"{a}-{b}",
                        **interval(x[a] - x[b]),
                    )
                )
    effects = pd.DataFrame(contrasts)
    store(effects, root / "spatial_effects.csv")
    print(means[(means.region == "near") & (means.model == "mlp")].round(5).to_string(index=False))
    print(
        effects[
            (effects.metric == "gap") & (effects["mode"] == "fixed") & (effects.contrast == "6-0")
        ]
        .round(5)
        .to_string(index=False)
    )


@lru_cache(maxsize=None)
def avoid(rate, required):
    n = 4094
    k = round(4096 * rate)
    return comb(n - int(required), k) / comb(n, k)


def routes(folder, root):
    if folder is not None:
        for name in ("feedback", "trips", "boards"):
            d = collect(folder, name + "_{}.csv", list(range(1000, 1064)) + list(range(3000, 3064)))
            store(d, root / (name + ".csv.gz"))
    d = pd.read_csv(root / "feedback.csv.gz")
    trips = pd.read_csv(root / "trips.csv.gz")
    grids = pd.read_csv(root / "boards.csv.gz", dtype={"cells": str})
    assert len(grids) == 320 and grids.cells.str.fullmatch("[01]{4096}").all()
    assert not grids.duplicated(["seed", "layout"]).any()
    assert len(trips) == 12288 and not trips.duplicated(KEY).any()
    assert trips.loc[trips.kind == "length", "distance"].eq(48).all()
    assert trips.loc[trips.layout == "maze0", "mandatory"].eq(47).all()
    assert trips.loc[trips.layout == "maze100", "mandatory"].eq(0).all()
    assert trips.distance.gt(trips.mandatory).all()
    assert len(d) == 552960 and not d.duplicated([*KEY, "rep", "protected", "rate"]).any()
    assert d[(d.protected == 1)].closed.eq(0).all()
    assert ((d["first"] < 0) == ((d.oracle < 0) & (d.hits == 0))).all()
    assert ((d.oracle < 0) | (d.moved >= d.oracle)).all()
    assert d.loc[d.closed.eq(1), "first"].lt(0).all()
    d = d.merge(trips, on=KEY, validate="many_to_one")
    assert len(d) == 552960 and (d.oracle.lt(0) | d.oracle.ge(d.distance)).all()
    original = pd.read_csv(root / "routes.csv.gz").query("steps==48 and mode=='gate'")
    unprotected = d[d.protected == 0].copy()
    unprotected["bit"] = np.left_shift(1, unprotected.mission.to_numpy())
    for event, indicator in [
        ("endpoint", unprotected.closed),
        ("oracle", unprotected.oracle.ge(0)),
        ("disconnected", unprotected["first"].lt(0) & unprotected.closed.eq(0)),
    ]:
        unprotected[event] = unprotected.bit * indicator
        ix = ["seed", "rep", "rate"]
        a = unprotected.groupby(ix)[event].sum().sort_index()
        b = original.set_index(ix)[event].sort_index()
        assert a.equals(b), event
    d["infinite"] = d.oracle.ge(0)
    for limit in [0, 1, 3]:
        d[f"budget{limit}"] = d.infinite & d.hits.le(limit)
    d["distance_if_done"] = d.distance.where(d.infinite)
    d["extra_if_done"] = (d.moved - d.distance).where(d.infinite)
    d["no_display_path"] = d["first"].lt(0) & d.closed.eq(0)
    d["collision"] = d.hits.gt(0)
    assert np.allclose(
        d[["budget0", "no_display_path", "closed", "collision"]].astype(int).sum(axis=1), 1
    )
    # Bounds pertain to uniform changes with known endpoints. If the endpoints
    # can change, simply leave the two bound columns blank.
    d["lower"] = [
        avoid(r, z - 1) if p else np.nan for r, z, p in zip(d.rate, d.distance, d.protected)
    ]
    d["upper"] = [avoid(r, z) if p else np.nan for r, z, p in zip(d.rate, d.mandatory, d.protected)]
    assert (d.loc[d.protected == 1, "lower"] <= d.loc[d.protected == 1, "upper"]).all()
    metrics = [
        "distance",
        "mandatory",
        "closed",
        "no_display_path",
        "collision",
        "budget0",
        "budget1",
        "budget3",
        "infinite",
        "hits",
        "moved",
        "distance_if_done",
        "extra_if_done",
        "lower",
        "upper",
    ]
    groups = ["layout", "kind", "protected", "rate"]
    by = d.groupby(["seed", *groups])[metrics].mean().reset_index()
    assert len(by) == 64 * 9 * 5 and by.groupby(groups).size().eq(64).all()
    store(by, root / "feedback_by_world.csv.gz")
    rows = []
    contrasts = []
    for key, df in by.groupby(groups):
        for metric in ("budget0", "budget1", "budget3", "infinite"):
            rows.append(
                dict(
                    **dict(zip(groups, key)),
                    policy=metric,
                    **interval(df[metric]),
                    **df[
                        [
                            "distance",
                            "mandatory",
                            "closed",
                            "no_display_path",
                            "collision",
                            "lower",
                            "upper",
                        ]
                    ]
                    .mean()
                    .to_dict(),
                )
            )
    means = pd.DataFrame(rows)
    store(means, root / "feedback_summary.csv")
    for rate, z in by.groupby("rate"):
        original = z[z.layout == "terrain"].pivot(
            index="seed", columns="protected", values="budget0"
        )
        diffs = {"terrain_known_minus_unprotected": original[1] - original[0]}
        for (layout, kind), tmp in z[z.protected == 1].groupby(["layout", "kind"]):
            for policy in ("budget1", "budget3", "infinite"):
                diffs[f"{layout}_{kind}_{policy}_minus_budget0"] = tmp[policy] - tmp.budget0
            if layout == "maze0":
                diffs["tree_observed_minus_exact"] = tmp.infinite - tmp.lower
        for layout in ("maze10", "maze40", "maze100"):
            a = z[(z.layout == layout) & (z.kind == "length")].set_index("seed")
            b = z[(z.layout == "maze0")].set_index("seed")
            diffs[layout + "_minus_tree"] = a.infinite - b.infinite
        for contrast, v in diffs.items():
            contrasts.append(dict(rate=rate, contrast=contrast, **interval(v)))
    # Independent samples. Resample each set of worlds separately.
    for rate, z in by.groupby("rate"):
        a = z[(z.layout == "terrain") & (z.protected == 1)].infinite.to_numpy()
        b = z[z.layout == "maze0"].infinite.to_numpy()
        rng = np.random.default_rng(91073)
        delta = rng.choice(a, (10000, len(a))).mean(axis=1) - rng.choice(b, (10000, len(b))).mean(
            axis=1
        )
        lo, hi = np.quantile(delta, [0.025, 0.975])
        contrasts.append(
            dict(
                rate=rate,
                contrast="terrain_minus_tree_independent",
                worlds=len(a) + len(b),
                mean=a.mean() - b.mean(),
                lo=lo,
                hi=hi,
            )
        )
    effects = pd.DataFrame(contrasts)
    store(effects, root / "feedback_effects.csv")
    view = means[(means.rate == 0.05) & (means.kind == "length")]
    print(view.pivot(index=["layout", "protected"], columns="policy", values="mean").round(5))
    print(
        view[view.policy == "infinite"][
            ["layout", "protected", "mandatory", "lower", "mean", "upper", "lo", "hi"]
        ].round(5)
    )
    print(effects[effects.contrast.eq("tree_observed_minus_exact")].round(5))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--spatial", type=Path)
    p.add_argument("--routes", type=Path)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if args.routes or args.summary:
        routes(args.routes, args.root)
    if args.spatial or args.summary:
        spatial(args.spatial, args.root)
