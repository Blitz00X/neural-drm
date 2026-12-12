"""Audit and summarize simulated players on the same synthetic goal."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from check_paths import unpack
from summarize import OUT, interval, store


def bundle(folder, root, name, strings, seeds):
    parts = []
    for seed in seeds:
        d = pd.read_csv(
            folder / f"{name}_{seed}.csv",
            dtype={key: str for key in strings},
            float_precision="round_trip",
        )
        assert d.seed.eq(seed).all()
        parts.append(d)
    store(pd.concat(parts, ignore_index=True), root / f"{name}.csv.gz")


def summarize(folder, root=OUT, seeds=range(5000, 5096)):
    files = {
        "task_worlds": ["observed", "labels", "digest"],
        "task_maps": ["grid"],
        "task_trials": [],
    }
    if folder:
        for name, fields in files.items():
            bundle(folder, root, name, fields, seeds)
    worlds, maps, trials = [
        pd.read_csv(root / f"{name}.csv.gz", dtype={k: str for k in fields})
        for name, fields in files.items()
    ]
    assert len(worlds) == len(seeds) and set(worlds.seed) == set(seeds)
    assert worlds.digest.is_unique
    assert maps.groupby("seed").size().eq(30).all()
    assert trials.groupby("seed").size().eq(720).all()
    assert trials.groupby(["seed", "trip"])[["start", "goal"]].nunique().eq(1).all().all()
    key = ["seed", "arm", "policy"]
    assert not maps.duplicated(key).any() and not trials.duplicated(key + ["trip"]).any()
    truth = {}
    for w in worlds.itertuples():
        y = np.array(list(w.labels), np.uint8)
        assert len(y) == 4096 and w.digest == sha256(y.tobytes()).hexdigest()[:20]
        seen = unpack(w.observed)
        assert len(seen) == 4096 and seen.sum() == 1024
        truth[w.seed] = ((y & 4) == w.state, seen)
    for row in maps.itertuples():
        est = unpack(row.grid)
        y, seen = truth[row.seed]
        assert (est & ~y).sum() == row.false_open and (~est & y).sum() == row.false_closed
        for flag, acc in [(seen, row.seen), (~seen, row.unseen)]:
            assert abs((est[flag] == y[flag]).mean() - acc) < 1e-12
        if row.policy == "full":
            count = row.false_open + row.false_closed
            if row.arm in ("clean", "cosmetic"):
                assert count == 0
            if row.arm in ("gate20", "gate205"):
                assert count == int(row.arm[4:])
        if row.policy == "mapfree":
            assert est.all()
    paired = maps.pivot(index=["seed", "policy"], columns="arm", values="grid")
    q = paired[paired.index.get_level_values("policy") != "categorical"]
    assert q.clean.eq(q.cosmetic).all()
    assert paired.xs("mapfree", level="policy").nunique(axis=1).eq(1).all()
    t = trials
    t["eventual"] = t.oracle.ge(0)
    t["actions"] = t.moved + t.hits
    t["direct"] = t.eventual & t.hits.eq(0)
    t["three"] = t.eventual & t.hits.le(3)
    t["success"] = t.three & t.actions.le(60)
    t["no_route"] = t["first"].lt(0)
    t["failed_connectivity"] = ~t.eventual
    t["hit_limit"] = t.eventual & ~t.three
    t["time_limit"] = t.three & ~t.success
    assert t.loc[t.policy.eq("mapfree"), "eventual"].all()
    assert (t.moved >= t.oracle).all()
    assert (t["first"].ge(0) | (t.hits.eq(0) & t.moved.eq(0))).all()
    assert t[t.policy.eq("full") & t.arm.isin(["clean", "cosmetic"])].success.all()
    assert (
        t[["success", "failed_connectivity", "hit_limit", "time_limit"]]
        .astype(int)
        .sum(axis=1)
        .eq(1)
        .all()
    )
    t["actions_if_done"] = t.actions.where(t.eventual)
    t["hits_if_done"] = t.hits.where(t.eventual)
    labels = [
        "success",
        "direct",
        "three",
        "eventual",
        "no_route",
        "failed_connectivity",
        "hit_limit",
        "time_limit",
        "actions",
        "hits",
        "actions_if_done",
        "hits_if_done",
    ]
    by = (
        t.groupby(key)[labels]
        .mean()
        .reset_index()
        .merge(maps.drop(columns="grid"), on=key, validate="one_to_one")
    )
    assert len(by) == 30 * len(seeds)
    store(by, root / "task_by_world.csv.gz")
    effects = []
    summary = []
    for (arm, policy), df in by.groupby(["arm", "policy"]):
        summary.append(
            dict(
                arm=arm,
                policy=policy,
                **interval(df.success),
                **df[labels[1:] + ["seen", "unseen", "false_closed", "false_open"]]
                .mean()
                .to_dict(),
            )
        )
    for metric in ("success", "direct", "three", "eventual", "unseen"):
        x = by.pivot(index="seed", columns=["arm", "policy"], values=metric)
        for arm in sorted(by.arm.unique()):
            for policy in sorted(by.policy.unique()):
                values = x[arm, policy]
                g = x[arm, "full"] - values
                base = x["clean", "full"] - x["clean", policy]
                contrasts = {"change_from_clean": values - x["clean", policy]}
                if policy != "full":
                    contrasts["gap"] = g
                    contrasts["gap_change"] = g - base
                for estimand, delta in contrasts.items():
                    effects.append(
                        dict(
                            arm=arm,
                            policy=policy,
                            metric=metric,
                            estimand=estimand,
                            **interval(delta),
                        )
                    )
    a = pd.DataFrame(summary)
    b = pd.DataFrame(effects)
    store(a, root / "task_summary.csv")
    store(b, root / "task_effects.csv")
    print("Worlds, missions, measured policy outcomes", len(seeds), len(seeds) * 24, len(trials))
    print(a.pivot(index="policy", columns="arm", values="mean").round(5))
    print(
        b.query("arm=='gate205' and metric=='success' and estimand=='gap_change'")
        .round(6)
        .to_string(index=False)
    )
    return by


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--task", type=Path)
    p.add_argument("--root", type=Path, default=OUT)
    args = p.parse_args()
    summarize(args.task, args.root)
