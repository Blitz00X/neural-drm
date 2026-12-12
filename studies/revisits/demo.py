"""Build a bilingual, self-contained explanation with real data and matched boards."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from check_paths import route
from exact import HERE, OUT
from matched import design


def examples():
    gen = np.random.default_rng([21719, 4000, 1])
    raw = gen.random((16, 4096))
    s, g = 24, 48 * 64 + 24
    raw[:, [s, g]] = np.inf
    ranks = raw.argsort(axis=1)[:, :410]
    boards = []
    for name, clean, permutation in design(4000):
        if name not in ("tree", "full"):
            continue
        maps = permutation[ranks]
        assert len(np.unique(maps[0])) == 410
        lengths = []
        for row in maps:
            available = clean.copy()
            available[row[:205]] = 0
            p = route(available, s, g)
            lengths.append(len(p) - 1 if p else -1)
        boards.append(
            dict(name=name, grid="".join(map(str, clean)), ranks=maps.tolist(), lengths=lengths)
        )
    return boards


def source():
    rows = []
    with (OUT / "exact.csv").open() as f:
        for r in csv.DictReader(f):
            if r["law"] == "clean":
                continue
            fields = ["retain", "visits", "fidelity", "repeat", "hidden", "next_display"]
            rows.append([r["law"]] + [round(float(r[k]), 12) for k in fields])
    with (OUT / "matched_summary.csv").open() as f:
        scores = {
            r["layout"]: float(r["mean"])
            for r in csv.DictReader(f)
            if r["policy"] == "infinite" and r["coupling"] == "exchanged"
        }
    boards = examples()
    with (OUT / "matched.csv.gz").open("rb") as f:
        import gzip
        import io

        for r in csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=f))):
            if r["seed"] == "4000" and r["col"] == "24" and r["coupling"] == "exchanged":
                for b in boards:
                    if b["name"] == r["layout"]:
                        assert b["lengths"][int(r["rep"])] == int(r["oracle"])
    budgets = []
    with (OUT / "budget_sensitivity.csv").open() as f:
        for r in csv.DictReader(f):
            if r["source"] != "confirm":
                continue
            fields = [
                "collisions",
                "actions",
                "full_clean",
                "partial_clean",
                "full_noisy",
                "partial_noisy",
                "mean",
                "lo",
                "hi",
            ]
            budgets.append([r["arm"]] + [round(float(r[k]), 12) for k in fields])
    assert len(budgets) == 60
    return dict(rows=rows, boards=boards, scores=scores, budgets=budgets)


def render(lang="en"):
    body = (HERE / "demo.template.html").read_text()
    assert body.count("DATA_PLACEHOLDER") == 1
    return body.replace("LANG_PLACEHOLDER", lang).replace(
        "DATA_PLACEHOLDER", json.dumps(source(), separators=(",", ":"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lang", choices=["tr", "en"], default="en")
    p.add_argument("--out", type=Path, default=HERE / "demo.html")
    args = p.parse_args()
    args.out.write_text(render(args.lang))
