"""Independent standard-library replay of the paired full and binary route comparisons."""

import argparse
import csv
import gzip
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

AREA = 4096
ROOT = Path(__file__).resolve().parent / "results"
NEIGHBORS = [
    tuple(
        v
        for v in (u - 64, u - 1, u + 1, u + 64)
        if 0 <= v < AREA and abs(u % 64 - v % 64) + abs(u // 64 - v // 64) == 1
    )
    for u in range(AREA)
]


def rows(name):
    with gzip.open(ROOT / (name + ".csv.gz"), "rt") as f:
        yield from csv.DictReader(f)


def decode(x):
    return bytearray(int(v) for v in format(int(x, 16), "04096b"))


def path(a, s, g):
    back = [-1] * AREA
    back[s] = s
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for v in NEIGHBORS[u]:
            if a[v] and back[v] < 0:
                back[v] = u
                if v == g:
                    route = []
                    while v != s:
                        route.append(v)
                        v = back[v]
                    return route[::-1]
                queue.append(v)
    return None


def replay(job):
    seed, truth, grids, tests = job
    success = defaultdict(int)
    for r in tests:
        s, g = int(r["start"]), int(r["goal"])
        b = grids[r["arm"], r["policy"]].copy()
        b[s] = b[g] = 1
        common = bytearray(x & y for x, y in zip(b, truth))
        good = path(common, s, g)
        assert (len(good) if good else -1) == int(r["oracle"])
        p = path(b, s, g)
        assert (len(p) if p else -1) == int(r["first"])
        h = d = 0
        while p:
            for v in p:
                if not truth[v]:
                    b[v] = 0
                    h += 1
                    break
                s = v
                d += 1
            if s == g:
                break
            p = path(b, s, g)
        assert (s == g) == bool(good)
        assert (h, d) == (int(r["hits"]), int(r["moved"]))
        success[r["arm"], r["policy"]] += int(s == g and h <= 3 and h + d <= 60)
    return seed, len(tests), dict(success)


def prepare(source):
    arms = ["clean", "gate205"] + (["cluster205"] if source == "confirm" else [])
    worlds = {
        r["seed"]: bytearray((int(v) & 4) == int(r["state"]) for v in r["labels"])
        for r in rows(source + "_worlds")
    }
    grids = defaultdict(dict)
    trips = defaultdict(list)
    for r in rows(source + "_maps"):
        if r["arm"] in arms and r["policy"] in ["full", "binary"]:
            grids[r["seed"]][r["arm"], r["policy"]] = decode(r["grid"])
    for r in rows(source + "_trials"):
        if r["arm"] in arms and r["policy"] in ["full", "binary"]:
            trips[r["seed"]].append(r)
    return [(s, worlds[s], grids[s], trips[s]) for s in sorted(worlds)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    assert __debug__
    total = 0
    t = time.time()
    for source in ["task", "confirm"]:
        jobs = prepare(source)
        scores = defaultdict(int)
        with ProcessPoolExecutor(args.workers) as pool:
            for i, (seed, n, s) in enumerate(pool.map(replay, jobs)):
                total += n
                for k, v in s.items():
                    scores[k] += v
                if i % 32 == 31:
                    print(
                        source,
                        i + 1,
                        "worlds",
                        total,
                        "outcomes",
                        round(time.time() - t, 1),
                        "s",
                        flush=True,
                    )
        reference = {
            "task": {
                ("clean", "full"): 2304,
                ("clean", "binary"): 2115,
                ("gate205", "full"): 2295,
                ("gate205", "binary"): 2078,
            },
            "confirm": {
                ("clean", "full"): 6144,
                ("clean", "binary"): 5692,
                ("gate205", "full"): 6127,
                ("gate205", "binary"): 5501,
                ("cluster205", "full"): 5626,
                ("cluster205", "binary"): 5230,
            },
        }
        assert dict(scores) == reference[source]
        print(dict(scores), flush=True)
    assert total == 46080
    print("PASS", total, "outcomes, all four recorded values agree.")
