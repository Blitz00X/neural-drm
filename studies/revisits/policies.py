"""Orientation and fixed neighbor control on the archived same-task trials."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from check_paths import unpack
from path_kernel import Kernel
from summarize import OUT, interval, store

CELL = (np.indices((64, 64)).reshape(2, -1).T + 0.5) / 64
ID = np.arange(4096).reshape(64, 64)
TRANSFORMS = [np.rot90(z, k).ravel().copy() for z in (ID, ID[:, ::-1]) for k in range(4)]


@lru_cache(maxsize=1)
def kernel():
    return Kernel()


def jobs(src, root=OUT):
    w = pd.read_csv(root / f"{src}_worlds.csv.gz", dtype={"labels": str, "observed": str})
    m = pd.read_csv(root / f"{src}_maps.csv.gz", dtype={"grid": str})
    t = pd.read_csv(root / f"{src}_trials.csv.gz")
    arms = ["clean", "gate205"] + (["cluster205"] if src == "confirm" else [])
    m = m[m.arm.isin(arms) & m.policy.isin(["full", "binary", "neighbors"])]
    t = t[t.arm.isin(arms) & t.policy.isin(["full", "binary", "neighbors"])]
    maps = {(r.seed, r.arm, r.policy): r.grid for r in m.itertuples()}
    grouped = {
        key: df.sort_values("trip")[["first", "oracle", "hits", "moved"]].to_numpy()
        for key, df in t.groupby(["seed", "arm", "policy"])
    }
    trips = {
        seed: df.sort_values("trip")[["start", "goal"]].to_numpy()
        for seed, df in t[t.arm.eq("clean") & t.policy.eq("full")].groupby("seed")
    }
    for row in w.itertuples():
        seed = row.seed
        keys = [
            (arm, p)
            for arm in arms
            for p in ["full", "binary", "neighbors"]
            if (seed, arm, p) in maps
        ]
        yield (
            src,
            seed,
            row.observed,
            trips[seed],
            arms,
            {key: maps[seed, *key] for key in keys},
            {key: grouped[seed, *key] for key in keys},
        )


def mask(v):
    return sum(int(item) << j for j, item in enumerate(v))


def evaluate(job):
    src, seed, obs, trips, arms, packed, old = job
    idx = np.random.default_rng([83103, seed, 1200]).choice(4096, 1024, replace=False)
    assert unpack(obs)[idx].all()
    nbr = cdist(CELL, CELL[idx]).argsort(axis=1)[:, :5]
    data = {k: unpack(v).astype(np.uint8) for k, v in packed.items()}
    for arm in arms:
        est = (data[arm, "full"][idx][nbr].sum(axis=1) >= 3).astype(np.uint8)
        if src == "task":
            assert np.array_equal(data[arm, "neighbors"], est)
        data[arm, "neighbors"] = est
    result = []
    for i, perm in enumerate(TRANSFORMS):
        clean = data["clean", "full"][perm]
        points = np.argsort(perm)[trips]
        for (arm, policy), view in data.items():
            base = view[perm]
            rows = []
            for s, g in points:
                display = base.copy()
                display[[s, g]] = 1
                rows.append(kernel().play(clean, display, s, g))
            answers = np.array(rows)
            if (arm, policy) in old:
                assert np.array_equal(answers[:, :2], old[arm, policy][:, :2])
                if i == 0:
                    assert np.array_equal(answers, old[arm, policy])
            _, dist, hits, moved = answers.T
            done = dist >= 0
            result.append(
                dict(
                    sample=src,
                    seed=seed,
                    orientation=i,
                    arm=arm,
                    policy=policy,
                    success=mask(done & (hits <= 3) & (hits + moved <= 60)),
                    direct=mask(done & (hits == 0)),
                    eventual=mask(done),
                )
            )
    return result


def summarize(root=OUT):
    df = pd.read_csv(root / "orientation.csv.gz")
    keys = ["sample", "seed", "orientation", "arm", "policy"]
    assert len(df) == 96 * 8 * 6 + 256 * 8 * 9 and not df.duplicated(keys).any()
    assert df.groupby(["sample", "seed", "arm", "policy"]).eventual.nunique().eq(1).all()
    for col in ("success", "direct", "eventual"):
        assert df[col].between(0, 2**24 - 1).all()
        assert (df[col] & df.eventual).eq(df[col]).all()
        df[col] = df[col].map(int.bit_count) / 24
    rows = []
    scores = []
    for src, sub in df.groupby("sample"):
        orig = pd.read_csv(root / f"{src}_by_world.csv.gz")
        check = sub[sub.orientation == 0].merge(
            orig, on=["seed", "arm", "policy"], suffixes=["_new", "_old"]
        )
        assert len(check) == (96 * 6 if src == "task" else 256 * 6)
        for col in ("success", "direct", "eventual"):
            assert np.allclose(check[col + "_new"], check[col + "_old"])
        for metric in ("success", "direct", "eventual"):
            x = sub.pivot(index=["seed", "orientation"], columns=["arm", "policy"], values=metric)
            for policy in ("binary", "neighbors"):
                for arm in sorted(set(sub.arm) - {"clean"}):
                    g = x[arm, "full"] - x[arm, policy]
                    c = x["clean", "full"] - x["clean", policy]
                    delta = g - c
                    means = delta.groupby(level="orientation").mean()
                    for i, v in means.items():
                        scores.append(
                            dict(
                                sample=src,
                                arm=arm,
                                policy=policy,
                                metric=metric,
                                orientation=i,
                                mean=v,
                            )
                        )
                    for label, func in [
                        ("identity", lambda a: a.xs(0, level="orientation")),
                        ("average", lambda a: a.groupby(level="seed").mean()),
                    ]:
                        rows.append(
                            dict(
                                sample=src,
                                arm=arm,
                                policy=policy,
                                metric=metric,
                                basis=label,
                                **interval(func(delta)),
                                smallest=means.min(),
                                largest=means.max(),
                                partial_clean=func(x["clean", policy]).mean(),
                                partial_noisy=func(x[arm, policy]).mean(),
                                full_noisy=func(x[arm, "full"]).mean(),
                            )
                        )
    a = pd.DataFrame(rows)
    store(a, root / "orientation_effects.csv")
    store(pd.DataFrame(scores), root / "orientation_means.csv")
    print(
        a.query("sample=='confirm' and metric=='success'")[
            [
                "arm",
                "policy",
                "basis",
                "mean",
                "lo",
                "hi",
                "smallest",
                "largest",
                "partial_clean",
                "partial_noisy",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        assert a.out
        a.out.mkdir(exist_ok=True, parents=True)
        blocks = []
        for source in ("task", "confirm"):
            todo = list(jobs(source))
            files = [a.out / f"{job[1]}.csv" for job in todo]
            todo = [job for job, f in zip(todo, files) if not f.exists()]
            with ProcessPoolExecutor(a.workers) as pool:
                for block in pool.map(evaluate, todo):
                    s = block[0]["seed"]
                    tmp = a.out / f"{s}.part"
                    store(pd.DataFrame(block), tmp)
                    tmp.replace(tmp.with_suffix(".csv"))
                    if s % 16 == 0:
                        print("completed", s, flush=True)
            blocks.extend(pd.read_csv(f) for f in files)
        store(pd.concat(blocks, ignore_index=True), OUT / "orientation.csv.gz")
    summarize()
