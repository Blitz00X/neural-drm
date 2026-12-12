"""Synthetic game utility on a frozen categorical map. All probabilities are descriptive."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from terrain import N, digest, random, teacher

RATES = (0.005, 0.01, 0.02, 0.05, 0.10)
LENGTHS = (8, 24, 48)
ID = np.arange(N * N).reshape(N, N)
U = np.r_[ID[:-1, :].ravel(), ID[:, :-1].ravel()]
V = np.r_[ID[1:, :].ravel(), ID[:, 1:].ravel()]


def graph(opened):
    keep = opened[U] & opened[V]
    return csr_matrix(
        (np.ones(2 * keep.sum()), (np.r_[U[keep], V[keep]], np.r_[V[keep], U[keep]])),
        shape=(N * N, N * N),
    )


def choose_area(y):
    opts = []
    for state in (0, 4):
        safe = (y & 4) == state
        comp, n = label(safe.reshape(N, N))
        count = np.bincount(comp.ravel(), minlength=2)
        group = 1 + count[1:].argmax()
        opts.append((int(count[group]), state, safe, np.flatnonzero(comp.ravel() == group)))
    size, state, safe, loc = max(opts, key=lambda r: r[0])
    assert size > 1
    return safe, state, loc


def missions(seed, safe, loc, count=24):
    gen = random(seed, 680)
    order = gen.permutation(loc)
    lengths = LENGTHS
    candidates = []
    clean_graph = graph(safe)
    for offset in range(0, len(order), 64):
        cells = order[offset : offset + 64]
        d = dijkstra(clean_graph, indices=cells, unweighted=True, limit=max(lengths))
        for start, row in zip(cells, d):
            available = [int(n) for n in lengths if np.any(row == n)]
            if available:
                candidates.append((start, available))
        if sum(len(a) == len(lengths) for _, a in candidates) >= count:
            break
    maxlen = max(len(a) for _, a in candidates)
    starts = np.array([v for v, a in candidates if len(a) == maxlen][:count])
    lengths = lengths[:maxlen]
    d = dijkstra(clean_graph, indices=starts, unweighted=True, limit=max(lengths))
    ends = np.array([[gen.choice(np.flatnonzero(row == n)) for n in lengths] for row in d])
    return starts, ends, np.broadcast_to(np.array(lengths), ends.shape)


def evaluate(safe, display, starts, ends, goal_length):
    graph_view = graph(display)
    distance, prev = dijkstra(graph_view, indices=starts, unweighted=True, return_predecessors=True)
    rows = np.arange(len(starts))[:, None]
    cost = distance[rows, ends]
    endpoint = ~(display[starts, None] & display[ends])
    connected = np.isfinite(cost)
    assert not (endpoint & connected).any()
    # Determine exactly whether the selected shortest path visits any blocked cell.
    # Trace the union of paths without assuming a tie-breaking order.
    pos = ends.copy()
    bad = np.zeros(ends.shape, dtype=bool)
    while True:
        step = (pos != starts[:, None]) & connected
        if not step.any():
            break
        bad |= ~safe[pos] & step
        pos = np.where(step, prev[rows, pos], pos)
        assert (pos >= 0).all()
    successful = connected & ~bad
    common = safe & display
    _, component = connected_components(graph(common), directed=False)
    oracle = common[starts, None] & common[ends] & (component[starts, None] == component[ends])
    assert np.all(successful <= oracle) and np.all(oracle <= connected)
    assert np.all(cost[successful] >= goal_length[successful])
    return dict(
        endpoint=endpoint,
        disconnected=(~connected) & (~endpoint),
        collision=bad,
        passed=successful,
        oracle=oracle,
        length=np.where(connected, cost, -1),
    )


def treatments(seed, rep):
    gen = random(seed, 910 + rep)
    field = gen.normal(size=(N, N))
    uniform = field.ravel().argsort()[::-1]
    cluster = gaussian_filter(field, sigma=2.0, mode="reflect").ravel().argsort()[::-1]
    mixed = gen.integers(1, 8, N * N)
    for rate in RATES:
        k = int(round(rate * N * N))
        for name in ("cosmetic", "gate", "mixed", "cluster"):
            sel = (cluster if name == "cluster" else uniform)[:k]
            err = np.zeros(N * N, dtype=int)
            err[sel] = mixed[sel] if name == "mixed" else (1 if name == "cosmetic" else 4)
            assert np.count_nonzero(err) == k
            yield rate, name, err


def simulate(seed, y, reps=8):
    safe, state, loc = choose_area(y)
    starts, ends, lengths = missions(seed, safe, loc)
    clean = evaluate(safe, safe, starts, ends, lengths)
    assert clean["passed"].all() and (clean["length"] == lengths).all()
    tasks = [
        dict(
            seed=seed,
            mission=i,
            start=int(starts[i]),
            goal=int(ends[i, j]),
            steps=int(lengths[i, j]),
        )
        for i, j in np.ndindex(ends.shape)
    ]
    raw = []
    for rep in range(reps):
        for rate, name, err in treatments(seed, rep):
            display = ((y ^ err) & 4) == state
            data = (
                clean
                if np.array_equal(display, safe)
                else evaluate(safe, display, starts, ends, lengths)
            )
            assert (
                sum(
                    data[k].astype(int) for k in ("endpoint", "disconnected", "collision", "passed")
                )
                == 1
            ).all()
            for j, steps in enumerate(lengths[0]):
                row = dict(
                    seed=seed,
                    rep=rep,
                    rate=rate,
                    mode=name,
                    steps=int(steps),
                    missions=len(starts),
                    changed=int(np.count_nonzero(err)),
                    gate_changes=int((safe != display).sum()),
                )
                for k in ("endpoint", "disconnected", "collision", "passed", "oracle"):
                    v = data[k][:, j]
                    row[k] = sum(int(value) << i for i, value in enumerate(v))
                row["detour"] = int(np.sum((data["length"][:, j] - steps) * data["passed"][:, j]))
                raw.append(row)
    world = dict(
        seed=seed,
        digest=digest(y),
        safe_bit=state,
        open_cells=int(safe.sum()),
        component=len(loc),
        starts=len(starts),
        longest=int(lengths.max()),
        clean_passes=len(tasks),
    )
    return world, tasks, raw


def run(args):
    seed, folder, reps = args
    started = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    y, reference = teacher(seed)
    world, tasks, rows = simulate(seed, y, reps)
    world["source_agreement"] = np.mean(y == reference)
    for k, table in [("world", [world]), ("missions", tasks), ("routes", rows)]:
        tmp = folder / f"{k}_{seed}.part"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        tmp.replace(tmp.with_suffix(".csv"))
    np.save(folder / f"grid_{seed}.npy", y.astype("uint8"))
    return seed, world["starts"], world["longest"], round(time.perf_counter() - started, 2)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1000)
    ap.add_argument("--end", type=int, default=1064)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    jobs = [(i, a.out, a.reps) for i in range(a.first, a.end)]
    if a.workers == 1:
        for job in jobs:
            print(run(job), flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            for res in pool.map(run, jobs):
                print(res, flush=True)
