"""Known endpoints, feedback and topology. See ROUTE_CONTROL_PLAN.md."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from exact import OUT
from path_kernel import Kernel

RATES = (0.005, 0.01, 0.02, 0.05, 0.10)
N = 64
L = 32
VERTICES = np.arange(N * N).reshape(N, N)
ROOMS = VERTICES[::2, ::2]
LAYOUTS = (0, 10, 40, 100)


def rng(seed, stream):
    return np.random.default_rng([83103, seed, stream])


def mazes(seed):
    """Kruskal spanning tree with nested additional open links."""
    grid = np.arange(L * L).reshape(L, L)
    left = np.r_[grid[:-1].ravel(), grid[:, :-1].ravel()]
    right = np.r_[grid[1:].ravel(), grid[:, 1:].ravel()]
    parent = np.arange(L * L)

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree, extra = [], []
    for k in rng(seed, 672).permutation(len(left)):
        i, j = left[k], right[k]
        a, b = root(i), root(j)
        tile = (ROOMS.flat[i] + ROOMS.flat[j]) // 2
        if a == b:
            extra.append(tile)
        else:
            tree.append(tile)
            parent[b] = a
    assert len(tree) == L * L - 1 and len(extra) == (L - 1) ** 2
    extra = rng(seed, 673).permutation(extra)
    clean = np.zeros(N * N, np.uint8)
    clean[ROOMS.ravel()] = 1
    clean[tree] = 1
    for pct in LAYOUTS:
        clean[extra[: round(len(extra) * pct / 100)]] = 1
        yield pct, clean.copy()


def lengths(clean, starts):
    a = np.r_[VERTICES[:, :-1].ravel(), VERTICES[:-1].ravel()]
    b = np.r_[VERTICES[:, 1:].ravel(), VERTICES[1:].ravel()]
    enabled = clean[a] & clean[b]
    u, v = a[enabled == 1], b[enabled == 1]
    graph = csr_matrix((np.ones(len(u)), (u, v)), shape=(N * N, N * N))
    return shortest_path(graph, directed=False, unweighted=True, indices=starts, method="D")


def layouts(seed):
    starts = rng(seed, 675).choice(ROOMS.ravel(), size=24, replace=False)
    choice = rng(seed, 676).random(len(starts))
    for pct, clean in mazes(seed):
        d = lengths(clean, starts)
        goals = []
        for row, q in zip(d, choice):
            options = np.flatnonzero(row == 48)
            assert len(options)
            goals.append(options[int(q * len(options))])
        if pct == 0:
            original = goals
        yield f"maze{pct}", clean, starts, goals, original


def run(seed, groups, folder, kernel):
    started = time.perf_counter()
    records = []
    trials = []
    maps = []
    orders = [rng(seed, 910 + rep).normal(size=N * N).argsort()[::-1] for rep in range(8)]
    for layout, clean, starts, goals, original in groups:
        maps.append([seed, layout, "".join(map(str, clean))])
        for mission, (s, g, base) in enumerate(zip(starts, goals, original)):
            pairs = [("length", g)]
            if layout != "terrain" and layout != "maze0":
                pairs.append(("pairs", base))
            for kind, goal in pairs:
                d, m = kernel.features(clean, s, goal)
                assert 0 <= m < d <= 48 and (kind != "length" or d == 48)
                if layout == "maze0":
                    assert m == 47
                if layout == "maze100":
                    assert m == 0
                records.append((seed, layout, mission, kind, s, goal, d, m))
                for rep, order in enumerate(orders):
                    excluded = order[(order != s) & (order != goal)]
                    for protect in [0, 1] if layout == "terrain" else [1]:
                        chosen = excluded if protect else order
                        for rate in RATES:
                            count = round(rate * N * N)
                            display = clean.copy()
                            display[chosen[:count]] ^= 1
                            assert np.count_nonzero(clean != display) == count
                            closed = int(not (display[s] and display[goal]))
                            assert not (protect and closed)
                            first, oracle, hits, moved = kernel.play(clean, display, s, goal)
                            assert oracle < 0 or oracle >= d
                            assert (first < 0) == (oracle < 0 and hits == 0)
                            assert hits <= count
                            trials.append(
                                (
                                    seed,
                                    layout,
                                    mission,
                                    kind,
                                    rep,
                                    protect,
                                    rate,
                                    closed,
                                    first,
                                    oracle,
                                    hits,
                                    moved,
                                )
                            )
    for name, header, data in [
        ("trips", "seed layout mission kind start goal distance mandatory", records),
        (
            "feedback",
            "seed layout mission kind rep protected rate closed first oracle hits moved",
            trials,
        ),
        ("boards", "seed layout cells", maps),
    ]:
        tmp = folder / f"{name}_{seed}.part"
        with tmp.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split())
            w.writerows(data)
        tmp.replace(tmp.with_suffix(".csv"))
    print(seed, len(records), len(trials), round(time.perf_counter() - started, 2), flush=True)


def original_grids(root=OUT):
    grids = pd.read_csv(root / "grids.csv.gz", dtype={"labels": str}).set_index("seed")
    w = pd.read_csv(root / "world.csv.gz").set_index("seed")
    jobs = pd.read_csv(root / "missions.csv.gz").query("steps==48")
    for seed, df in jobs.groupby("seed"):
        y = np.fromiter(map(int, grids.loc[seed, "labels"]), dtype=np.uint8)
        clean = ((y & 4) == w.loc[seed, "safe_bit"]).astype(np.uint8)
        yield (
            seed,
            [("terrain", clean, df.start.to_numpy(), df.goal.to_numpy(), df.goal.to_numpy())],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    kernel = Kernel()
    if a.pilot:
        run(30101, layouts(30101), a.out, kernel)
    else:
        for seed, data in original_grids():
            run(seed, data, a.out, kernel)
        for seed in range(3000, 3064):
            run(seed, layouts(seed), a.out, kernel)
