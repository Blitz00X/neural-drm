"""Small synthetic terrain benchmark. A frozen coordinate network defines the game labels."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from exact import LAWS
from field import warped_world

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
N = 64
CELL = (np.indices((N, N)).reshape(2, -1).T + 0.5) / N
Q = (CELL[:, 0] >= 0.5).astype(int) + 2 * (CELL[:, 1] >= 0.5)


def random(seed, stream):
    return np.random.default_rng([83103, seed, stream])


def features(x):
    w = np.array(
        [
            [1, 0],
            [0, 1],
            [1, 1],
            [1, -1],
            [2, 0],
            [0, 2],
            [2, 1],
            [1, 2],
            [3, 1],
            [1, 3],
            [4, 0],
            [0, 4],
            [4, 2],
            [2, 4],
            [6, 0],
            [0, 6],
            [8, 0],
            [0, 8],
        ]
    )
    phase = 2 * np.pi * x @ w.T
    return torch.tensor(
        np.column_stack([x * 2 - 1, np.sin(phase), np.cos(phase)]), dtype=torch.float32
    )


def train(x, dist, seed, steps, width, batch=None):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.size(1), width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, dist.shape[1]),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    target = torch.tensor(dist, dtype=torch.float32)
    assert len(x) == len(target) and np.allclose(dist.sum(axis=1), 1)
    for step in range(steps):
        if step == int(0.8 * steps):
            for group in opt.param_groups:
                group["lr"] = 0.00075
        idx = slice(None) if batch is None else torch.randint(len(x), (batch,))
        out = model(x[idx])
        loss = -(target[idx] * out.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return model.eval()


def predict(model, x):
    with torch.no_grad():
        return model(x).argmax(1).numpy()


def source(x, key):
    height, b = warped_world(*x.T, key, 3)
    return np.digitize(height, [0.4, 0.5, 0.6]) * 2 + b % 2


def teacher(seed, stream=0):
    key = int(random(seed, 10 + stream).bit_generator.random_raw())
    # Labeled locations are independent of the evaluation grid.
    pos = random(seed, 20 + stream).random((16384, 2))
    clean = source(CELL, key)
    net = train(features(pos), np.eye(8)[source(pos, key)], seed + 100000 * stream, 1400, 96, 384)
    return predict(net, features(CELL)), clean


def positions(seed):
    quad = seed % 4
    a = np.flatnonzero(Q == quad)
    sampled = random(seed, 44).choice(a, 256, replace=False)
    other = np.setdiff1d(a, sampled)
    far = np.flatnonzero(Q == (quad ^ 3))
    assert len(other) == 768 and len(far) == 1024
    assert len(np.unique(np.r_[sampled, other, far])) == 2048
    return {"seen": sampled, "near": other, "far": far}


def history(y, draws, law, mode, n):
    slots = {"fixed": 1, "session": (n + 3) // 4, "fresh": n}[mode]
    noise = np.searchsorted(LAWS[law].cumsum(), draws[:slots])
    obs = noise ^ y[None, :]
    # All conditions have either one visit or a multiple of four.
    if mode == "session":
        obs = np.repeat(obs, 4, axis=0)[:n]
    if mode == "fixed":
        obs = np.repeat(obs, n, axis=0)
    return obs


def simple(dist, idx):
    return dist[idx].mean(axis=1).argmax(axis=1)


def estimate(dist, xy, seed, steps=450):
    return train(features(xy), dist, seed + 572311, steps, 64)


def digest(y):
    return hashlib.sha256(y.astype("uint8").tobytes()).hexdigest()[:20]


def run(seed, dest):
    t = time.perf_counter()
    frozen, clean = teacher(seed)
    other, _ = teacher(seed, 1)
    areas = positions(seed)
    idx = areas["seen"]
    x = CELL[idx]
    xall = features(CELL)
    nbr = cdist(CELL, x).argsort(axis=1)[:, :5]
    draws = random(seed, 77).random((16, len(idx)))
    base = dict(
        seed=seed,
        teacher=digest(frozen),
        positions=digest(idx.astype(">i4").view("uint8")),
        source_agreement=np.mean(frozen == clean),
        classes=len(np.unique(frozen)),
        largest_share=np.bincount(frozen, minlength=8).max() / len(frozen),
    )
    fits = {}
    records = []
    for law in LAWS:
        for mode in ("fixed", "session", "fresh"):
            for n in (1, 4, 16):
                obs = history(frozen[idx], draws, law, mode, n)
                dist = np.eye(8)[obs].mean(axis=0)
                signature = dist.tobytes()
                if signature not in fits:
                    fitted = estimate(dist, x, seed)
                    fits[signature] = predict(fitted, xall)
                pred = fits[signature]
                local = simple(dist, nbr)
                majority = dist.mean(axis=0).argmax()
                p = LAWS[law]
                redraw = float(p @ p)
                # Future noise is independent across cells. A boundary discards
                # session draws while fixed draws persist. Scores are expectations.
                for region, loc in areas.items():
                    seen = region == "seen"
                    row = dict(
                        **base,
                        law=law,
                        mode=mode,
                        visits=n,
                        region=region,
                        player=float(np.mean(obs == frozen[idx])),
                        player_bit=float(np.mean((obs % 2) == (frozen[idx] % 2))),
                        same_in=1.0 if mode != "fresh" else redraw,
                        same_boundary=1.0 if mode == "fixed" else redraw,
                        last_hidden=float(np.mean(obs[-1] == frozen[idx])) if seen else "",
                        mlp_hidden=np.mean(pred[loc] == frozen[loc]),
                        knn_hidden=np.mean(local[loc] == frozen[loc]),
                        majority_hidden=np.mean(majority == frozen[loc]),
                        mlp_fresh_display=np.mean(p[pred[loc] ^ frozen[loc]]),
                        mlp_in_display=np.mean(pred[loc] == obs[-1])
                        if seen and mode != "fresh"
                        else np.mean(p[pred[loc] ^ frozen[loc]]),
                        mlp_boundary_display=np.mean(pred[loc] == obs[-1])
                        if seen and mode == "fixed"
                        else np.mean(p[pred[loc] ^ frozen[loc]]),
                    )
                    records.append(row)
    # Prior clean observations on an independent world vs refitting on the current map.
    prev = predict(estimate(np.eye(8)[other[idx]], x, seed), xall)
    cur = fits[np.eye(8)[frozen[idx]].tobytes()]
    rows = []
    for region, loc in areas.items():
        rows.append(
            dict(
                seed=seed,
                region=region,
                old_teacher=digest(other),
                stable=np.mean(cur[loc] == frozen[loc]),
                previous_on_changed=np.mean(prev[loc] == frozen[loc]),
                previous_on_previous=np.mean(prev[loc] == other[loc]),
                previous_majority=np.mean(frozen[loc] == np.bincount(other[idx]).argmax()),
                current_majority=np.mean(frozen[loc] == np.bincount(frozen[idx]).argmax()),
            )
        )
    for name, table in [("terrain", records), ("change", rows)]:
        folder = dest / name
        folder.mkdir(exist_ok=True, parents=True)
        tmp = folder / f"{seed:05}.part"
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        tmp.replace(tmp.with_suffix(".csv"))
    return seed, len(fits), round(base["source_agreement"], 4), round(time.perf_counter() - t, 2)


def job(x):
    return run(*x)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=64)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [(s, args.out) for s in range(args.start, args.end)]
    if args.workers == 1:
        for x in jobs:
            print(job(x), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(job, jobs):
                print(row, flush=True)
