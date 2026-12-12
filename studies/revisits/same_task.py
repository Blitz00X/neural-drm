"""Simulated players, identical goals and different evidence about a synthetic map."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from navigation import choose_area, missions
from path_kernel import Kernel
from terrain import CELL, digest, features, predict, random, teacher, train

ARMS = ("clean", "cosmetic", "gate20", "gate205", "fresh205")
POLICIES = ("full", "binary", "categorical", "neighbors", "observed", "mapfree")


def views(y, seed):
    order = random(seed, 1201).random((16, len(y))).argsort(axis=1)
    for arm, k, mask in zip(ARMS, (0, 205, 20, 205, 205), (0, 1, 4, 4, 4)):
        n = 16 if arm == "fresh205" else 1
        labels = np.repeat(y[None, :], n, axis=0)
        labels[np.arange(n)[:, None], order[:n, :k]] ^= mask
        assert np.all(np.sum(labels != y, axis=1) == k)
        yield arm, labels


def forecasts(y, state, seed, idx):
    x = features(CELL)
    nearest = cdist(CELL, CELL[idx]).argsort(axis=1)[:, :5]
    cache = {}

    def fit(dist):
        key = (dist.shape, dist.tobytes())
        if key not in cache:
            net = train(x[idx], dist, seed + 572311, 450, 64)
            cache[key] = predict(net, x)
        return cache[key]

    for arm, labels in views(y, seed):
        visible = (labels & 4) == state
        binary = visible[:, idx].mean(axis=0)
        dist = np.column_stack((1 - binary, binary))
        cat = np.eye(8)[labels[:, idx]].mean(axis=0)
        partial = np.ones_like(y, dtype=bool)
        partial[idx] = binary >= 0.5
        maps = dict(
            full=visible.mean(axis=0) >= 0.5,
            binary=fit(dist).astype(bool),
            categorical=(fit(cat) & 4) == state,
            neighbors=binary[nearest].mean(axis=1) >= 0.5,
            observed=partial,
            mapfree=np.ones_like(partial),
        )
        # Independent full-input control with integer votes instead of averages.
        same = 2 * ((labels & 4) == state).sum(axis=0) >= len(labels)
        assert np.array_equal(same, maps["full"])
        if arm == "clean":
            control = maps
        if arm == "cosmetic":
            for name in POLICIES:
                if name != "categorical":
                    assert np.array_equal(maps[name], control[name])
        assert tuple(maps) == POLICIES
        yield arm, maps, same


def pack(view):
    return np.packbits(view.astype(np.uint8)).tobytes().hex()


def run(seed, dest, kernel):
    start = time.perf_counter()
    y, reference = teacher(seed)
    safe, state, loc = choose_area(y)
    starts, ends, lengths = missions(seed, safe, loc)
    assert len(starts) == 24 and (lengths[:, -1] == 48).all()
    goals = ends[:, -1]
    clean = safe.astype(np.uint8)
    idx = random(seed, 1200).choice(len(y), 1024, replace=False)
    seen = np.zeros(len(y), bool)
    seen[idx] = True
    meta = [(seed, state, digest(y), np.mean(y == reference), "".join(map(str, y)), pack(seen))]
    estimates = []
    trips = []
    for arm, maps, same in forecasts(y, state, seed, idx):
        for name, est in maps.items():
            board = est.astype(np.uint8)
            estimates.append(
                (
                    seed,
                    arm,
                    name,
                    pack(board),
                    np.mean(board[seen] == clean[seen]),
                    np.mean(board[~seen] == clean[~seen]),
                    np.sum((1 - board) & clean),
                    np.sum(board & (1 - clean)),
                )
            )
            for i, (s, g) in enumerate(zip(starts, goals)):
                view = board.copy()
                view[[s, g]] = 1
                answer = kernel.play(clean, view, s, g)
                first, oracle, hits, moved = answer
                if name == "full":
                    twin = same.astype(np.uint8)
                    twin[[s, g]] = 1
                    assert kernel.play(clean, twin, s, g) == answer
                    if arm in ("clean", "cosmetic"):
                        assert answer == (48, 48, 0, 48)
                if name == "mapfree":
                    assert oracle == 48
                assert oracle < 0 or moved >= oracle >= 48
                trips.append((seed, arm, name, i, s, g, first, oracle, hits, moved))
    for table, cols, rows in [
        ("task_worlds", "seed state digest source_agreement labels observed", meta),
        ("task_maps", "seed arm policy grid seen unseen false_closed false_open", estimates),
        ("task_trials", "seed arm policy trip start goal first oracle hits moved", trips),
    ]:
        tmp = dest / f"{table}_{seed}.part"
        with tmp.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(cols.split())
            w.writerows(rows)
        tmp.replace(tmp.with_suffix(".csv"))
    print(seed, len(trips), round(time.perf_counter() - start, 2), flush=True)


def batch(args):
    seeds, folder = args
    kernel = Kernel()
    for seed in seeds:
        run(seed, folder, kernel)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, default=5000)
    p.add_argument("--end", type=int, default=5096)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    seeds = range(a.first, a.end)
    if a.workers == 1:
        batch((seeds, a.out))
    else:
        jobs = [(seeds[j :: a.workers], a.out) for j in range(a.workers)]
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(batch, jobs))
