"""Independent Python breadth-first checks of the route records. No compiler or network."""

from collections import deque

import numpy as np
import pandas as pd
from scipy.ndimage import label

from exact import OUT


def neighbors(i):
    if i >= 64:
        yield i - 64
    if i % 64:
        yield i - 1
    if i % 64 != 63:
        yield i + 1
    if i < 4032:
        yield i + 64


ADJ = [tuple(neighbors(i)) for i in range(4096)]


def route(mask, start, goal):
    """Return a list including both endpoints or None."""
    if not mask[start] or not mask[goal]:
        return None
    previous = {start: None}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        if u == goal:
            path = []
            while u is not None:
                path.append(u)
                u = previous[u]
            return path[::-1]
        for v in ADJ[u]:
            if mask[v] and v not in previous:
                previous[v] = u
                queue.append(v)
    return None


def replay(clean, visible, start, goal):
    oracle = route(clean & visible, start, goal)
    initial = route(visible, start, goal)
    view = visible.copy()
    current = start
    d = hits = 0
    path = initial
    while path:
        blocked = next((i for i, p in enumerate(path) if not clean[p]), None)
        if blocked is None:
            current = goal
            d += len(path) - 1
            break
        d += blocked - 1
        hits += 1
        view[path[blocked]] = False
        current = path[blocked - 1]
        path = route(view, current, goal)
    assert (current == goal) == bool(oracle)
    return (len(initial) - 1 if initial else -1, len(oracle) - 1 if oracle else -1, hits, d)


def unpack(string):
    return np.unpackbits(np.frombuffer(bytes.fromhex(string), dtype=np.uint8)).astype(bool)


def check_feedback(root):
    boards = pd.read_csv(root / "boards.csv.gz", dtype={"cells": str})
    grids = {
        (r.seed, r.layout): np.fromiter((c == "1" for c in r.cells), bool)
        for r in boards.itertuples()
    }
    trips = pd.read_csv(root / "trips.csv.gz")
    d = pd.read_csv(root / "feedback.csv.gz").merge(trips, on=["seed", "layout", "mission", "kind"])
    sample = d.groupby(["layout", "kind", "protected", "rate"]).sample(n=4, random_state=163)
    for r in sample.itertuples():
        clean = grids[r.seed, r.layout]
        gen = np.random.default_rng([83103, r.seed, 910 + r.rep])
        z = gen.standard_normal(4096)
        if r.protected:
            z[[r.start, r.goal]] = -np.inf
        k = round(4096 * r.rate)
        mask = z >= np.partition(z, len(z) - k)[-k]
        assert mask.sum() == k
        assert replay(clean, clean ^ mask, r.start, r.goal) == (r.first, r.oracle, r.hits, r.moved)
    # Count single-cell disconnections independently of the C++ queue.
    for r in trips.groupby(["layout", "kind"]).sample(n=7, random_state=123).itertuples():
        clean = grids[r.seed, r.layout]
        path = route(clean, r.start, r.goal)
        assert len(path) - 1 == r.distance
        mandatory = 0
        for v in path[1:-1]:
            opened = clean.copy()
            opened[v] = False
            groups, _ = label(opened.reshape(64, 64))
            mandatory += int(groups.flat[r.start] != groups.flat[r.goal])
        assert mandatory == r.mandatory
    print("Replayed", len(sample), "feedback trials and checked 56 mandatory counts.")


def check_matched(root):
    from matched import design

    d = pd.read_csv(root / "matched.csv.gz")
    sample = d.groupby(["layout", "coupling"]).sample(n=18, random_state=196)
    for r in sample.itertuples():
        _, clean, perm = next(z for z in design(r.seed) if z[0] == r.layout)
        s, g = r.col, r.col + 48 * 64
        values = np.random.default_rng([21719, r.seed, 1]).random((16, 4096))[r.rep]
        values[[s, g]] = np.inf
        errors = values <= np.partition(values, 204)[204]
        if r.coupling == "exchanged":
            errors = errors[perm]
        assert int((clean & errors).sum()) == r.false_closed
        assert replay(clean, clean ^ errors, s, g) == (r.first, r.oracle, r.hits, r.moved)
    print("Replayed", len(sample), "matched-layout trials.")


def check_task(root):
    w = pd.read_csv(root / "task_worlds.csv.gz", dtype={"labels": str, "observed": str})
    grids = {r.seed: ((np.array(list(r.labels), int) & 4) == r.state) for r in w.itertuples()}
    df = pd.read_csv(root / "task_maps.csv.gz", dtype={"grid": str})
    maps = {(r.seed, r.arm, r.policy): unpack(r.grid) for r in df.itertuples()}
    trials = pd.read_csv(root / "task_trials.csv.gz")
    sample = trials.groupby(["arm", "policy"]).sample(n=11, random_state=103)
    for r in sample.itertuples():
        clean = grids[r.seed]
        view = maps[r.seed, r.arm, r.policy].copy()
        view[[r.start, r.goal]] = True
        assert replay(clean, view, r.start, r.goal) == (r.first, r.oracle, r.hits, r.moved)
    print("Replayed", len(sample), "same-task trials.")


def check_navigation(root):
    from scipy.ndimage import gaussian_filter

    m = pd.read_csv(root / "missions.csv.gz").set_index(["seed", "steps", "mission"])
    w = pd.read_csv(root / "world.csv.gz").set_index("seed")
    d = pd.read_csv(root / "routes.csv.gz")
    grid = pd.read_csv(root / "grids.csv.gz", dtype={"labels": str})
    y = {r.seed: np.array(list(r.labels), int) for r in grid.itertuples()}
    sample = d.groupby(["mode", "steps", "rate"]).sample(n=2, random_state=625)
    for r in sample.itertuples():
        gen = np.random.default_rng([83103, r.seed, 910 + r.rep])
        noise = gen.normal(size=(64, 64))
        code = gen.integers(1, 8, 4096)
        if r.mode == "cluster":
            noise = gaussian_filter(noise, sigma=2.0, mode="reflect")
        positions = noise.ravel() >= np.partition(noise.ravel(), 4096 - r.changed)[-r.changed]
        clean = (y[r.seed] & 4) == w.loc[r.seed, "safe_bit"]
        if r.mode == "mixed":
            positions &= (code & 4) > 0
        if r.mode == "cosmetic":
            positions[:] = False
        view = clean ^ positions
        assert int(positions.sum()) == r.gate_changes
        for i in range(24):
            t = m.loc[r.seed, r.steps, i]
            endpoint = not (view[t.start] and view[t.goal])
            visible = route(view, t.start, t.goal)
            possible = route(clean & view, t.start, t.goal)
            assert endpoint == bool(r.endpoint & (1 << i))
            assert (not endpoint and not visible) == bool(r.disconnected & (1 << i))
            assert bool(possible) == bool(r.oracle & (1 << i))
            # Path ties may change collisions. Only check the necessary ordering.
            if r.passed & (1 << i):
                assert len(possible) == len(visible)
    print(
        "Validated endpoint, connectivity and path-length conditions on",
        len(sample) * 24,
        "original routes.",
    )


if __name__ == "__main__":
    check_navigation(OUT)
    check_feedback(OUT)
    check_matched(OUT)
    if (OUT / "task_worlds.csv.gz").exists():
        check_task(OUT)
