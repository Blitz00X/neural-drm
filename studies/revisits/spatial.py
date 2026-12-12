"""Paired spatial structure experiment with exact global error histograms."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

from terrain import (
    CELL,
    N,
    digest,
    features,
    positions,
    predict,
    random,
    simple,
    teacher,
    train,
)

SCALES = (0, 2, 6)
PLACES = N * N
q = 205 / PLACES
PROB = {
    "Q95": np.array([1 - q] + [q / 7] * 7),
    "A": np.array([0.25, 0.25, 0.25, 0, 0.25, 0, 0, 0]),
    "clean": np.eye(8)[0],
}


def maps(seed, scale):
    # Coupled innovations across scales. The remaining two labels receive one
    # extra entry each, with uniform random assignment of the two extras.
    gen = random(seed, 2600)
    field = gen.normal(size=(2, 16, N, N))
    if scale:
        field = gaussian_filter(field, (0, 0, scale, scale), mode="wrap")
    order = field[0].reshape(16, -1).argsort(axis=1)[:, ::-1]
    score = field[1].reshape(16, -1)
    for law, k, masks in [("Q95", 205, np.arange(1, 8)), ("A", 3072, np.array([1, 2, 4]))]:
        err = np.zeros((16, PLACES), dtype=np.uint8)
        for j in range(16):
            ids = order[j, :k]
            groups = gen.permutation(masks)
            values = np.repeat(
                groups, [k // len(masks) + (i < k % len(masks)) for i in range(len(masks))]
            )
            err[j, ids[np.argsort(score[j, ids])]] = values
            assert np.count_nonzero(err[j]) == k
            assert np.ptp(np.bincount(err[j], minlength=8)[masks]) <= 1
        yield law, err


def run(job):
    seed, folder = job
    t = time.perf_counter()
    y, ref = teacher(seed)
    areas = positions(seed)
    idx = areas["seen"]
    x = features(CELL)
    # Columns 0,1 are raw coordinates, 2..19 are sines, 20..37 are cosines.
    designs = {"mlp": x, "low": x[:, np.r_[0:8, 20:26]]}
    neighbors = cdist(CELL, CELL[idx]).argsort(axis=1)[:, :5]
    base = dict(seed=seed, teacher=digest(y), source_agreement=np.mean(y == ref))
    rows = []
    for scale in SCALES:
        arms = list(maps(seed, scale))
        if scale == 0:
            arms.append(("clean", np.zeros((16, PLACES), dtype=np.uint8)))
        for law, err in arms:
            p = PROB[law]
            views = y[None, :] ^ err
            for mode in ["fixed"] if law == "clean" else ["fixed", "fresh"]:
                fixed = mode == "fixed"
                labels = views[: 1 if fixed else 16, idx]
                dist = np.eye(8)[labels].mean(axis=0)
                preds = {"knn": simple(dist, neighbors)}
                for name, design in designs.items():
                    fitted = train(design[idx], dist, seed + 572311, 450, 64)
                    preds[name] = predict(fitted, design)
                for region, loc in areas.items():
                    for model, pred in preds.items():
                        z = pred[loc]
                        correct = z == y[loc]
                        shown = z == views[0, loc]
                        redraw = p[z ^ y[loc]].mean()
                        area_fidelity = (views[0, loc] == y[loc]).mean() if fixed else p[0]
                        rows.append(
                            dict(
                                **base,
                                scale=scale,
                                law=law,
                                mode=mode,
                                model=model,
                                region=region,
                                grid_fidelity=p[0],
                                input_fidelity=(labels == y[idx]).mean(),
                                view_fidelity=area_fidelity,
                                hidden=correct.mean(),
                                displayed=shown.mean() if fixed else redraw,
                                redrawn=redraw,
                                first_view=shown.mean(),
                                learned_error=np.mean(shown & ~correct),
                                corrected_error=np.mean(correct & ~shown),
                            )
                        )
    assert len(rows) == 117
    folder.mkdir(exist_ok=True, parents=True)
    tmp = folder / f"{seed}.part"
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(tmp.with_suffix(".csv"))
    return seed, round(time.perf_counter() - t, 2)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=2000)
    ap.add_argument("--end", type=int, default=2128)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    jobs = [(i, a.out) for i in range(a.first, a.end)]
    if a.workers == 1:
        for job in jobs:
            print(run(job), flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            for res in pool.map(run, jobs):
                print(res, flush=True)
