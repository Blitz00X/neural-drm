"""Bundle per-world measurements. Recompute all intervals with the world as the unit."""

import argparse
import gzip
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from exact import OUT


def store(data, path):
    body = data.to_csv(index=False, lineterminator="\n").encode()
    if path.suffix == ".gz":
        body = gzip.compress(body, compresslevel=9, mtime=0)
    path.write_bytes(body)


def collect(folder, pattern, ids):
    data = []
    for s in ids:
        x = pd.read_csv(folder / pattern.format(s), float_precision="round_trip")
        assert (x.seed == s).all()
        data.append(x)
    return pd.concat(data, ignore_index=True)


@lru_cache(maxsize=2)
def bootstrap_indices(n):
    ids = np.random.default_rng(701).integers(0, n, (10000, n))
    ids.flags.writeable = False
    return ids


def interval(arr):
    x = np.asarray(arr, float)
    assert np.isfinite(x).all() and len(x) > 1
    ids = bootstrap_indices(len(x))
    lo, hi = np.quantile(x[ids].mean(axis=1), [0.025, 0.975])
    return dict(
        worlds=len(x), mean=x.mean(), lo=lo, hi=hi, positive=(x > 0).sum(), negative=(x < 0).sum()
    )


def bundle_terrain(path, root=OUT, ids=range(64)):
    for name in ("terrain", "change"):
        frame = collect(path / name, "{:05}.csv", ids)
        store(frame, root / (name + ".csv.gz"))


def terrain_summary(root=OUT):
    d = pd.read_csv(root / "terrain.csv.gz")
    c = pd.read_csv(root / "change.csv.gz")
    assert d.groupby("seed").size().eq(108).all()
    assert d.groupby("seed").teacher.nunique().eq(1).all()
    assert d.teacher.nunique() == d.seed.nunique()
    assert d.groupby("seed").positions.nunique().eq(1).all()
    assert c.groupby("seed").size().eq(3).all() and (c.seed.nunique() == d.seed.nunique())
    assert not d.duplicated(["seed", "law", "mode", "visits", "region"]).any()
    assert d[d.region == "seen"].last_hidden.notna().all()
    assert d[d.region != "seen"].last_hidden.isna().all()
    clean = d[d.law == "clean"]
    assert (clean.player == 1).all() and np.allclose(clean.mlp_hidden, clean.mlp_boundary_display)
    assert d[(d.visits == 1)].groupby(["seed", "law", "region"]).mlp_hidden.nunique().eq(1).all()
    assert (
        d[(d["mode"] == "fixed")]
        .groupby(["seed", "law", "region"])
        .mlp_hidden.nunique()
        .eq(1)
        .all()
    )
    fields = [
        "player",
        "player_bit",
        "same_in",
        "same_boundary",
        "last_hidden",
        "mlp_hidden",
        "knn_hidden",
        "majority_hidden",
        "mlp_fresh_display",
        "mlp_in_display",
        "mlp_boundary_display",
    ]
    assert ((d[fields].fillna(0.5) >= 0) & (d[fields].fillna(0.5) <= 1 + 1e-10)).all().all()
    s = d.groupby(["law", "mode", "visits", "region"])[fields].mean().reset_index()
    store(s, root / "terrain_summary.csv")
    changes = c.groupby("region").mean(numeric_only=True).drop(columns="seed").reset_index()
    store(changes, root / "changed_worlds.csv")
    effects = []
    for reg in ("seen", "near", "far"):
        for law in ("A", "B", "Q95"):
            for field in ("mlp_hidden", "knn_hidden", "mlp_boundary_display"):
                tmp = d[(d.region == reg) & (d.visits == 16)]
                pivot = tmp[tmp.law == law].pivot(index="seed", columns="mode", values=field)
                pivot["clean"] = tmp[(tmp.law == "clean") & (tmp["mode"] == "fixed")].set_index(
                    "seed"
                )[field]
                for a, b in [
                    ("fresh", "fixed"),
                    ("session", "fixed"),
                    ("fixed", "clean"),
                    ("fresh", "clean"),
                    ("session", "clean"),
                ]:
                    effects.append(
                        dict(
                            region=reg,
                            law=law,
                            metric=field,
                            contrast=a + "-" + b,
                            **interval(pivot[a] - pivot[b]),
                        )
                    )
    store(pd.DataFrame(effects), root / "terrain_effects.csv")
    print(
        "Teacher",
        d.drop_duplicates("seed")[["source_agreement", "classes", "largest_share"]]
        .describe()
        .round(4),
    )
    print(s[(s.visits == 16) & (s.region == "near")].round(4).to_string(index=False))
    print(changes.round(4))


def bundle_nav(path, root=OUT, ids=range(1000, 1064)):
    for name in ("world", "missions", "routes"):
        d = collect(path, name + "_{}.csv", ids)
        store(d, root / (name + ".csv.gz"))
    grids = []
    for i in ids:
        y = np.load(path / f"grid_{i}.npy")
        grids.append(dict(seed=i, labels="".join(str(v) for v in y)))
    store(pd.DataFrame(grids), root / "grids.csv.gz")


def nav_summary(root=OUT):
    raw = pd.read_csv(root / "routes.csv.gz")
    w = pd.read_csv(root / "world.csv.gz")
    missions = pd.read_csv(root / "missions.csv.gz")
    grids = pd.read_csv(root / "grids.csv.gz", dtype={"labels": str})
    assert w.seed.is_unique and grids.seed.is_unique and w.seed.nunique() == raw.seed.nunique()
    assert not raw.duplicated(["seed", "rep", "rate", "mode", "steps"]).any()
    assert not missions.duplicated(["seed", "mission", "steps"]).any()
    assert len(missions) == w.clean_passes.sum()
    for t, labels in zip(w.itertuples(), grids.itertuples()):
        assert labels.seed == t.seed and len(labels.labels) == 4096
        assert sha256(bytes(map(int, labels.labels))).hexdigest()[:20] == t.digest
    assert raw.groupby(["seed", "steps"]).size().eq(8 * 4 * 5).all()
    events = ["endpoint", "disconnected", "collision", "passed", "oracle"]
    total = (1 << raw.missions.to_numpy()) - 1
    assert np.array_equal(raw[events[:4]].sum(axis=1), total)
    assert np.array_equal(raw.passed & raw.oracle, raw.passed)
    assert np.array_equal(raw.changed, (4096 * raw.rate).round())
    for field in events:
        raw[field] = raw[field].map(lambda n: int(n).bit_count()) / raw.missions
    assert np.allclose(raw[events[:4]].sum(axis=1), 1.0)
    assert raw[raw["mode"] == "cosmetic"].passed.eq(1).all()
    raw["detour"] = raw.detour / raw.missions
    raw["gate_fraction"] = raw.gate_changes / 4096
    means = (
        raw.groupby(["seed", "mode", "steps", "rate"])[events + ["detour", "gate_fraction"]]
        .mean()
        .reset_index()
    )
    store(means, root / "nav_by_world.csv.gz")
    estimates = []
    effects = []
    for (steps, rate), frame in means.groupby(["steps", "rate"]):
        by = frame.pivot(index="seed", columns="mode", values="passed")
        for mode, d in frame.groupby("mode"):
            estimates.append(
                dict(
                    steps=steps,
                    rate=rate,
                    mode=mode,
                    **interval(d.passed),
                    **d[["endpoint", "disconnected", "collision", "oracle", "gate_fraction"]]
                    .mean()
                    .to_dict(),
                )
            )
        for a, b in [
            ("gate", "cosmetic"),
            ("mixed", "cosmetic"),
            ("cluster", "gate"),
            ("mixed", "gate"),
        ]:
            effects.append(
                dict(steps=steps, rate=rate, contrast=a + "-" + b, **interval(by[a] - by[b]))
            )
    s = pd.DataFrame(estimates)
    store(s, root / "nav_summary.csv")
    store(pd.DataFrame(effects), root / "nav_effects.csv")
    print("Worlds, missions, trials", len(w), len(missions), raw.missions.sum())
    print(
        s[(s.rate == 0.05) | (s.steps.eq(48) & s["mode"].eq("gate"))]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", type=Path)
    ap.add_argument("--nav", type=Path)
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    if args.terrain:
        bundle_terrain(args.terrain, args.root)
    if args.nav:
        bundle_nav(args.nav, args.root)
    if args.terrain or args.summary:
        terrain_summary(args.root)
    if args.nav or args.summary:
        nav_summary(args.root)
