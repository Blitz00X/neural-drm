"""Primary independent same-task estimate and secondary spatial comparison."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from check_paths import replay, unpack
from same_summary import bundle
from summarize import OUT, interval, store


def summarize(folder, root=OUT, seeds=range(7000, 7256)):
    files = {
        "confirm_worlds": ["observed", "labels", "digest"],
        "confirm_maps": ["grid"],
        "confirm_trials": [],
    }
    if folder:
        for name, fields in files.items():
            bundle(folder, root, name, fields, seeds)
    w, m, t = [
        pd.read_csv(root / f"{name}.csv.gz", dtype={k: str for k in fields})
        for name, fields in files.items()
    ]
    keys = ["seed", "arm", "policy"]
    assert w.seed.is_unique and w.digest.is_unique and set(w.seed) == set(seeds)
    assert not m.duplicated(keys).any() and not t.duplicated([*keys, "trip"]).any()
    assert len(m) == len(seeds) * 6 and len(t) == len(seeds) * 144
    assert t.groupby(["seed", "trip"])[["start", "goal"]].nunique().eq(1).all().all()
    maps = {(r.seed, r.arm, r.policy): unpack(r.grid) for r in m.itertuples()}
    info = []
    for row in w.itertuples():
        s = row.seed
        y = np.array(list(row.labels), np.uint8)
        assert len(y) == 4096 and sha256(y.tobytes()).hexdigest()[:20] == row.digest
        clean = (y & 4) == row.state
        assert np.array_equal(clean, maps[s, "clean", "full"])
        seen = unpack(row.observed)
        assert seen.sum() == 1024
        r = np.random.default_rng([83103, s, 1200]).choice(4096, 1024, replace=False)
        assert seen[r].all()
        raw = np.random.default_rng([83103, s, 1201]).random(4096)
        smooth = gaussian_filter(raw.reshape(64, 64), 6, mode="wrap").ravel()
        for arm in ("clean", "gate205", "cluster205"):
            full = maps[s, arm, "full"]
            changed = full != clean
            if arm != "clean":
                scores = raw if arm == "gate205" else smooth
                assert np.array_equal(changed, scores <= np.partition(scores, 204)[204])
            for policy in ("full", "binary"):
                pred = maps[s, arm, policy]
                test = changed & ~seen
                info.append(
                    dict(
                        seed=s,
                        arm=arm,
                        policy=policy,
                        unseen=(pred[~seen] == clean[~seen]).mean(),
                        input_errors=int((changed & seen).sum()),
                        unseen_errors=int(test.sum()),
                        display_match=(pred[~seen] == full[~seen]).mean(),
                        error_match=(pred[test] == full[test]).mean() if test.any() else np.nan,
                    )
                )
    t["eventual"] = t.oracle.ge(0)
    t["direct"] = t.eventual & t.hits.eq(0)
    t["success"] = t.eventual & t.hits.le(3) & (t.hits + t.moved).le(60)
    t["connectivity"] = ~t.eventual
    t["feedback"] = t.eventual & t.hits.gt(3)
    t["travel"] = t.eventual & t.hits.le(3) & (t.hits + t.moved).gt(60)
    assert (t.moved >= t.oracle).all()
    assert (t.loc[t.eventual, "oracle"] >= 48).all()
    assert t.query("arm=='clean' and policy=='full'").success.all()
    assert t[["success", "connectivity", "feedback", "travel"]].astype(int).sum(axis=1).eq(1).all()
    for r in t.groupby(["arm", "policy"]).sample(n=48, random_state=1956).itertuples():
        truth = maps[r.seed, "clean", "full"]
        view = maps[r.seed, r.arm, r.policy].copy()
        view[[r.start, r.goal]] = True
        assert replay(truth, view, r.start, r.goal) == (r.first, r.oracle, r.hits, r.moved)
    metrics = [
        "direct",
        "eventual",
        "success",
        "connectivity",
        "feedback",
        "travel",
        "moved",
        "hits",
    ]
    by = (
        t.groupby(keys)[metrics]
        .mean()
        .reset_index()
        .merge(pd.DataFrame(info), on=keys, validate="one_to_one")
    )
    assert len(by) == len(seeds) * 6
    store(by, root / "confirm_by_world.csv.gz")
    means = []
    effects = []
    for (arm, policy), b in by.groupby(["arm", "policy"]):
        extra = (
            b.drop(columns=["seed", "arm", "policy", "success"]).mean(numeric_only=True).to_dict()
        )
        means.append(dict(arm=arm, policy=policy, **interval(b.success), **extra))
    previous = pd.read_csv(root / "task_by_world.csv.gz")
    previous = previous[
        previous.policy.isin(["full", "binary"]) & previous.arm.isin(["clean", "gate205"])
    ]
    assert not set(previous.seed).intersection(by.seed)
    for cohort, frame in [
        ("independent", by),
        ("pooled", pd.concat([previous, by[by.arm != "cluster205"]])),
    ]:
        for metric in ("success", "direct", "eventual", "unseen"):
            x = frame.pivot(index="seed", columns=["arm", "policy"], values=metric)
            base = x["clean", "full"] - x["clean", "binary"]
            for arm in sorted(frame.arm.unique()):
                gap = x[arm, "full"] - x[arm, "binary"]
                diffs = {
                    "gap": gap,
                    "gap_change": gap - base,
                    "full_change": x[arm, "full"] - x["clean", "full"],
                    "binary_change": x[arm, "binary"] - x["clean", "binary"],
                }
                for name, v in diffs.items():
                    effects.append(
                        dict(sample=cohort, arm=arm, metric=metric, estimand=name, **interval(v))
                    )
    a = pd.DataFrame(means)
    b = pd.DataFrame(effects)
    store(a, root / "confirm_summary.csv")
    store(b, root / "confirm_effects.csv")
    print(
        a[
            [
                "arm",
                "policy",
                "mean",
                "lo",
                "hi",
                "direct",
                "eventual",
                "connectivity",
                "feedback",
                "travel",
                "unseen",
                "error_match",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        b.query("metric=='success' and estimand=='gap_change' and arm!='clean'")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--confirm", type=Path)
    p.add_argument("--root", type=Path, default=OUT)
    args = p.parse_args()
    summarize(args.confirm, args.root)
