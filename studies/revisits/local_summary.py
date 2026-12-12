"""Recalculate each spatial agreement from the stored labels and predictions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from exact import OUT
from same_summary import bundle
from summarize import interval, store


def digits(s, n):
    a = np.frombuffer(s.encode(), np.uint8) - 48
    assert len(a) == n and np.all(a < 8)
    return a


def summarize(folder, root=OUT, seeds=range(6000, 6128)):
    files = {
        "local_targets": ["teacher", "hidden", "display", "seen_mask", "near_mask"],
        "local_predictions": ["prediction"],
    }
    if folder:
        for name, fields in files.items():
            bundle(folder, root, name, fields, seeds)
    targets, predictions = [
        pd.read_csv(root / f"{name}.csv.gz", dtype={k: str for k in fields})
        for name, fields in files.items()
    ]
    assert len(targets) == len(seeds) * 7 and len(predictions) == len(seeds) * 21
    assert targets.teacher.nunique() == len(seeds)
    assert targets.groupby("seed")[["teacher", "hidden"]].nunique().eq(1).all().all()
    assert set(targets.seed) == set(seeds)
    assert not targets.duplicated(["seed", "arm"]).any()
    assert not predictions.duplicated(["seed", "arm", "model"]).any()
    for seed, block in targets.groupby("seed"):
        for part, n, k in [("seen_mask", 256, 13), ("near_mask", 768, 38)]:
            masks = {r.arm: digits(getattr(r, part), n) for r in block.itertuples()}
            ref = np.bincount(masks["p0m0"], minlength=8)
            assert np.ptp(ref[1:]) <= 1
            for name, mask in masks.items():
                if name == "clean":
                    assert not mask.any()
                else:
                    assert np.count_nonzero(mask) == k
                    assert np.array_equal(mask > 0, masks[name[:2] + "m0"] > 0)
                    if name.endswith("gate"):
                        assert (mask[mask != 0] == 4).all()
                    else:
                        assert np.array_equal(ref, np.bincount(mask, minlength=8))
    rows = []
    for r in predictions.merge(targets, on=["seed", "arm"], validate="many_to_one").itertuples():
        y = digits(r.hidden, 768)
        z = digits(r.display, 768)
        p = digits(r.prediction, 768)
        assert np.array_equal(y ^ z, digits(r.near_mask, 768))
        altered = y != z
        a = np.mean(p == y)
        b = np.mean(p == z)
        if altered.any():
            u = np.mean((p == z)[altered])
            v = np.mean((p == y)[altered])
            w = np.mean(((p != z) & (p != y))[altered])
            assert np.isclose(u + v + w, 1.0) and np.isclose(b - a, 38 * (u - v) / 768)
        else:
            u = v = w = np.nan
            assert a == b
        rows.append(
            dict(
                seed=r.seed,
                arm=r.arm,
                model=r.model,
                hidden=a,
                displayed=b,
                gap=b - a,
                wrong_display=u,
                clean_label=v,
                third_label=w,
                unchanged=np.mean((p == y)[~altered]),
            )
        )
    by = pd.DataFrame(rows)
    store(by, root / "local_by_world.csv.gz")
    out = by.groupby(["arm", "model"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    store(out, root / "local_summary.csv")
    effects = []
    for model, z in by[by.arm != "clean"].groupby("model"):
        for metric in [
            "hidden",
            "displayed",
            "gap",
            "wrong_display",
            "clean_label",
            "third_label",
            "unchanged",
        ]:
            x = z.pivot(index="seed", columns="arm", values=metric)
            contrasts = {
                "both": x.p6m6 - x.p0m0,
                "locations": x.p6m0 - x.p0m0,
                "masks": x.p0m6 - x.p0m0,
                "interaction": (x.p6m6 - x.p6m0) - (x.p0m6 - x.p0m0),
                "single_mask": x.p6gate - x.p0gate,
                "level_smooth": x.p6m6,
                "level_raw": x.p0m0,
            }
            for name, delta in contrasts.items():
                effects.append(dict(model=model, metric=metric, contrast=name, **interval(delta)))
    effects = pd.DataFrame(effects)
    store(effects, root / "local_effects.csv")
    print(out[out.model == "mlp"].round(5).to_string(index=False))
    print(
        effects.query("metric=='gap' and (model=='mlp' or contrast=='both')")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--local", type=Path)
    p.add_argument("--root", type=Path, default=OUT)
    a = p.parse_args()
    summarize(a.local, a.root)
