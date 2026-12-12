"""Equal area, endpoint pairs, shortest distances, and both types of gate error."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label

from exact import OUT
from followups import avoid
from path_kernel import Kernel
from summarize import collect, interval, store

CELL = np.arange(4096).reshape(64, 64)
LEVELS = ("tree", "some", "many", "full", "interior")


def design(seed):
    gen = np.random.default_rng([21719, seed])
    core = np.zeros((64, 64), np.uint8)
    core[:49, :49:2] = 1
    core[24, :51] = 1
    spare = CELL[:, 51:].T.ravel()
    optional = CELL[:49:2, 1:49:2]
    order = gen.permutation(optional[optional // 64 != 24])
    assert len(order) == 576 and 1955 - core.sum() == 704
    base = core.ravel().copy()
    base[spare[:704]] = 1
    for key, k in zip(LEVELS, [0, 58, 230, 576, 528]):
        links = order[:k] if key != "interior" else order[(order // 64 > 0) & (order // 64 < 48)]
        assert len(links) == k
        floor = spare[704 - k : 704][::-1]
        assert not base[links].any() and base[floor].all()
        perm = np.arange(4096)
        perm[links] = floor
        perm[floor] = links
        clean = base[perm]
        assert clean.sum() == 1955 and label(clean.reshape(64, 64))[1] == 1
        if key == "interior":
            assert (clean[CELL[[0, 1, 47, 48], :49]] == base[CELL[[0, 1, 47, 48], :49]]).all()
        yield key, clean, perm


def run(seed, kernel):
    masks = np.random.default_rng([21719, seed, 1]).random((16, 4096)).argsort(axis=1)
    levels = list(design(seed))
    rows = []
    for col in range(0, 49, 2):
        s, g = col, 48 * 64 + col
        meta = {}
        for name, clean, _ in levels:
            length, mandatory = kernel.features(clean, s, g)
            assert length == 48
            if name in ("tree", "full", "interior"):
                assert mandatory == dict(tree=47, full=0, interior=4)[name]
            meta[name] = mandatory
        straight = CELL[1:48, col]
        for rep, order in enumerate(masks):
            err = np.zeros(4096, np.uint8)
            err[order[(order != s) & (order != g)][:205]] = 1
            base_closed = int((levels[0][1] & err).sum())
            for coupling in ("locations", "exchanged"):
                prev = False
                for name, clean, perm in levels:
                    noise = err if coupling == "locations" else err[perm]
                    assert noise.sum() == 205 and (noise[straight] == err[straight]).all()
                    closed = int((clean & noise).sum())
                    if coupling == "exchanged":
                        assert closed == base_closed
                    first, oracle, hits, moved = kernel.play(clean, clean ^ noise, s, g)
                    if name != "interior":
                        assert not prev or oracle >= 0
                        prev = oracle >= 0
                    if name == "tree":
                        assert (oracle >= 0) == (not err[straight].any())
                    if oracle >= 0:
                        assert oracle >= 48
                    if not err[straight].any():
                        assert hits == 0 and moved == 48
                    rows.append(
                        (
                            seed,
                            col,
                            rep,
                            coupling,
                            name,
                            meta[name],
                            closed,
                            int(err[straight].sum()),
                            first,
                            oracle,
                            hits,
                            moved,
                        )
                    )
    return rows


def analyze(folder, root):
    if folder:
        data = collect(folder, "{}.csv", range(4000, 4064))
        store(data, root / "matched.csv.gz")
    d = pd.read_csv(root / "matched.csv.gz")
    keys = ["seed", "col", "rep", "coupling"]
    assert len(d) == 256000 and not d.duplicated([*keys, "layout"]).any()
    assert d.groupby(keys).path_hits.nunique().eq(1).all()
    assert d.query("coupling=='exchanged'").groupby(keys).false_closed.nunique().eq(1).all()
    d["infinite"] = d.oracle.ge(0)
    for i in (0, 1, 3):
        d[f"budget{i}"] = d.infinite & d.hits.le(i)
    tree = d.layout.eq("tree")
    assert d.loc[tree, "infinite"].eq(d.loc[tree, "path_hits"].eq(0)).all()
    assert d.loc[tree, "infinite"].eq(d.loc[tree, "budget0"]).all()
    score = d.pivot(index=keys, columns="layout", values="infinite").astype(int)
    assert (score[list(LEVELS[:4])].diff(axis=1).iloc[:, 1:] >= 0).all().all()
    # The interior layout is a subgraph of full in the core. With the exchanged
    # coupling their common links may have different masks, so test the fixed
    # locations coupling only for this non-nested order.
    fixed = score.xs("locations", level="coupling")
    assert (fixed["interior"] <= fixed.full).all()
    metrics = ["budget0", "budget1", "budget3", "infinite", "false_closed", "mandatory", "upper"]
    d["upper"] = d.mandatory.map(lambda m: avoid(0.05, m))
    by = d.groupby(["seed", "coupling", "layout"])[metrics].mean().reset_index()
    store(by, root / "matched_by_seed.csv.gz")
    summary = []
    contrasts = []
    for coupling, group in by.groupby("coupling"):
        for policy in metrics[:4]:
            x = group.pivot(index="seed", columns="layout", values=policy)
            for name in LEVELS:
                t = group[group.layout == name]
                summary.append(
                    dict(
                        coupling=coupling,
                        policy=policy,
                        layout=name,
                        **interval(x[name]),
                        mandatory=t.mandatory.mean(),
                        upper=t.upper.mean(),
                        lower=avoid(0.05, 47),
                        false_closed=t.false_closed.mean(),
                    )
                )
                if name != "tree":
                    contrasts.append(
                        dict(
                            coupling=coupling,
                            policy=policy,
                            contrast=name + "-tree",
                            **interval(x[name] - x.tree),
                        )
                    )
    a, b = pd.DataFrame(summary), pd.DataFrame(contrasts)
    store(a, root / "matched_summary.csv")
    store(b, root / "matched_effects.csv")
    print(
        a.query("coupling=='exchanged'")
        .pivot(index="layout", columns="policy", values="mean")
        .round(5)
    )
    print(b.query("policy=='infinite'").round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.pilot:
        print("Development records", len(run(30102, Kernel())))
    elif a.summary:
        analyze(None, a.root)
    else:
        assert a.out
        a.out.mkdir(parents=True, exist_ok=True)
        kernel = Kernel()
        for seed in range(4000, 4064):
            data = run(seed, kernel)
            tmp = a.out / f"{seed}.part"
            with tmp.open("w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(
                    "seed col rep coupling layout mandatory false_closed path_hits first oracle hits moved".split()
                )
                w.writerows(data)
            tmp.replace(tmp.with_suffix(".csv"))
            print(seed, len(data), flush=True)
        analyze(a.out, a.root)
