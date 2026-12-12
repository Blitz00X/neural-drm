"""Replication with exact histograms within both the input and scored partitions."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

from terrain import (
    CELL,
    digest,
    features,
    positions,
    predict,
    random,
    simple,
    teacher,
    train,
)


def encode(labels):
    return "".join(map(str, labels))


def error_maps(seed, seen, near):
    outside = np.setdiff1d(np.arange(4096), np.r_[seen, near])
    partitions = [(seen, 13), (near, 38), (outside, 154)]
    gen = random(seed, 2203)
    scores = gen.standard_normal((2, 64, 64))
    ranks = {
        0: scores.reshape(2, 4096),
        6: gaussian_filter(scores, (0, 6, 6), mode="wrap").reshape(2, 4096),
    }
    cycle = np.resize(gen.permutation(np.arange(1, 8)), 205)
    yield "clean", np.zeros(4096, dtype=np.uint8)
    for scale in (0, 6):
        for texture in (0, 6, None):
            errors = np.zeros(4096, dtype=np.uint8)
            offset = 0
            for ids, k in partitions:
                pos = ids[np.argsort(ranks[scale][0, ids])[-k:]]
                if texture is None:
                    errors[pos] = 4
                else:
                    order = np.argsort(ranks[texture][1, pos])
                    errors[pos[order]] = np.sort(cycle[offset : offset + k])
                assert np.count_nonzero(errors[ids]) == k
                offset += k
            if texture is not None:
                assert np.ptp(np.bincount(errors, minlength=8)[1:]) == 1
            name = f"p{scale}m{texture}" if texture is not None else f"p{scale}gate"
            yield name, errors


def run(job):
    seed, dest = job
    started = time.perf_counter()
    y, ref = teacher(seed)
    areas = positions(seed)
    seen, near = areas["seen"], areas["near"]
    x = features(CELL)
    inputs = {"mlp": x, "low": x[:, np.r_[0:8, 20:26]]}
    nbr = cdist(CELL[near], CELL[seen]).argsort(axis=1)[:, :5]
    targets = []
    predictions = []
    for name, errors in error_maps(seed, seen, near):
        z = errors ^ y
        dist = np.eye(8)[z[seen]]
        targets.append(
            (
                seed,
                name,
                digest(y),
                np.mean(ref == y),
                encode(y[near]),
                encode(z[near]),
                encode(errors[seen]),
                encode(errors[near]),
            )
        )
        pred = {"knn": simple(dist, nbr)}
        for key, design in inputs.items():
            fit = train(design[seen], dist, seed + 572311, 450, 64)
            pred[key] = predict(fit, design[near])
        for key, val in pred.items():
            predictions.append((seed, name, key, encode(val)))
    for name, columns, data in [
        (
            "local_targets",
            "seed arm teacher source_agreement hidden display seen_mask near_mask",
            targets,
        ),
        ("local_predictions", "seed arm model prediction", predictions),
    ]:
        tmp = dest / f"{name}_{seed}.part"
        with tmp.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(columns.split())
            w.writerows(data)
        tmp.replace(tmp.with_suffix(".csv"))
    return seed, round(time.perf_counter() - started, 2)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, default=6000)
    p.add_argument("--end", type=int, default=6128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    jobs = [(s, a.out) for s in range(a.first, a.end)]
    if a.workers == 1:
        for job in jobs:
            print(run(job), flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            for row in pool.map(run, jobs):
                print(row, flush=True)
