"""Independent repeat of the same-task contrast plus one spatial treatment."""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from same_task import (
    CELL,
    Kernel,
    choose_area,
    digest,
    features,
    missions,
    pack,
    predict,
    random,
    teacher,
    train,
)


@lru_cache(maxsize=1)
def engine():
    return Kernel()


def run(job):
    seed, dest = job
    t0 = time.perf_counter()
    kernel = engine()
    y, ref = teacher(seed)
    safe, state, loc = choose_area(y)
    clean = safe.astype(np.uint8)
    starts, ends, dist = missions(seed, safe, loc)
    assert len(starts) == 24 and (dist[:, -1] == 48).all()
    idx = random(seed, 1200).choice(len(y), 1024, replace=False)
    seen = np.zeros(len(y), bool)
    seen[idx] = True
    field = random(seed, 1201).random((64, 64))
    smooth = gaussian_filter(field, 6, mode="wrap")
    x = features(CELL)
    meta = [(seed, state, digest(y), np.mean(y == ref), "".join(map(str, y)), pack(seen))]
    maps = []
    trips = []
    for arm, scores, k in [
        ("clean", field, 0),
        ("gate205", field, 205),
        ("cluster205", smooth, 205),
    ]:
        full = clean.copy()
        full[scores.ravel().argsort()[:k]] ^= 1
        assert np.sum(full != clean) == k
        observations = np.eye(2)[full[idx]]
        net = train(x[idx], observations, seed + 572311, 450, 64)
        estimate = predict(net, x).astype(np.uint8)
        for policy, board in [("full", full), ("binary", estimate)]:
            maps.append((seed, arm, policy, pack(board)))
            for i, (s, g) in enumerate(zip(starts, ends[:, -1])):
                view = board.copy()
                view[[s, g]] = 1
                answer = kernel.play(clean, view, s, g)
                if arm == "clean" and policy == "full":
                    assert answer == (48, 48, 0, 48)
                trips.append((seed, arm, policy, i, s, g, *answer))
    for name, cols, rows in [
        ("confirm_worlds", "seed state digest source_agreement labels observed", meta),
        ("confirm_maps", "seed arm policy grid", maps),
        ("confirm_trials", "seed arm policy trip start goal first oracle hits moved", trips),
    ]:
        tmp = dest / f"{name}_{seed}.part"
        with tmp.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(cols.split())
            w.writerows(rows)
        tmp.replace(tmp.with_suffix(".csv"))
    return seed, round(time.perf_counter() - t0, 2)


def previous(dest):
    import pandas as pd

    from exact import OUT

    seed = 5000
    run((seed, dest))
    for name in ["worlds", "maps", "trials"]:
        baseline = pd.read_csv(
            OUT / f"task_{name}.csv.gz", dtype={"labels": str, "observed": str, "grid": str}
        )
        old = baseline[baseline.seed == seed]
        replay = pd.read_csv(
            dest / f"confirm_{name}_{seed}.csv", dtype={"labels": str, "observed": str, "grid": str}
        )
        if name != "worlds":
            old = old[old.policy.isin(["full", "binary"]) & old.arm.isin(["clean", "gate205"])]
            replay = replay[replay.arm != "cluster205"]
        pd.testing.assert_frame_equal(
            old[replay.columns].reset_index(drop=True),
            replay.reset_index(drop=True),
            check_exact=True,
        )
    print("Original world matched: teacher, sample, four maps and 96 trips.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, default=7000)
    p.add_argument("--end", type=int, default=7256)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.audit:
        previous(a.out)
    else:
        jobs = [(s, a.out) for s in range(a.first, a.end)]
        if a.workers == 1:
            for j in jobs:
                print(run(j), flush=True)
        else:
            with ProcessPoolExecutor(a.workers) as pool:
                for row in pool.map(run, jobs):
                    print(row, flush=True)
