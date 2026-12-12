#!/usr/bin/env python3
"""Read-only, stdlib-only arithmetic check over results/matern and results/geometry."""

import csv
import math
import os
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
MATERN_DIR = os.path.join(BASE, "results", "matern")
GEOMETRY_DIR = os.path.join(BASE, "results", "geometry")

MATERN_COLS = (
    "seed,model,layout,history,n,fit_s,validation_s,val_mse,use_history,"
    "target_id,train_id,region,ntest,rmse,r2,biome,r2_raw,clipped,predict_s"
).split(",")
GEOMETRY_COLS = (
    "seed,model,layout,history,n,bits,fit_s,train_rmse,"
    "target_id,train_id,starts,calls,region,ntest,rmse,r2,biome,r2_raw,clipped,predict_s"
).split(",")

SEEDS = list(range(48))
HISTORY_LAYOUT = (("none", "both"), ("fixed", "cross"), ("rotated", "cross"))
REGIONS = ("BC",)
R2_MIN = 0.90
BIOME_MIN = 0.95


def read_rows(path, columns):
    assert os.path.isfile(path), "missing file: %s" % path
    with open(path, newline="", encoding="utf-8-sig") as handle:
        records = [rec for rec in csv.reader(handle) if rec]
    assert records, "empty file: %s" % path
    header = [cell.strip() for cell in records[0]]
    assert header == columns, "unexpected header in %s: %r" % (path, header)
    rows = []
    for rec in records[1:]:
        assert len(rec) == len(columns), "ragged row in %s: %r" % (path, rec)
        row = dict(zip(columns, rec))
        assert all(value != "" for value in row.values()), "blank field in %s: %r" % (path, rec)
        rows.append(row)
    assert rows, "no data rows in %s" % path
    return rows


def number(row, key, path):
    try:
        value = float(row[key])
    except ValueError:
        raise AssertionError("non-numeric %s=%r in %s" % (key, row[key], path))
    assert math.isfinite(value), "non-finite %s in %s" % (key, path)
    return value


def unique_target(rows, path):
    ids = {row["target_id"] for row in rows}
    assert len(ids) == 1, "target_id not identical in all rows of %s: %r" % (path, sorted(ids))
    return ids.pop()


def collect_matern():
    rmse_by_cell = defaultdict(list)
    targets = {}
    for seed in SEEDS:
        path = os.path.join(MATERN_DIR, "%03d.csv" % seed)
        rows = read_rows(path, MATERN_COLS)
        targets[seed] = unique_target(rows, path)
        for row in rows:
            assert float(row["seed"]) == seed, "seed column mismatch in %s" % path
            cell = (seed, ("BC" if row["region"] in ("B","C") else row["region"]), row["history"], row["layout"])
            rmse_by_cell[cell].append(number(row, "rmse", path))
    return rmse_by_cell, targets


def matern_report(rmse_by_cell):
    means = []
    wins = {}
    for region in REGIONS:
        per_seed = {}
        for seed in SEEDS:
            history_means = {}
            for history, layout in HISTORY_LAYOUT:
                values = rmse_by_cell.get((seed, region, history, layout), [])
                assert len(values) == 2, (
                    "region %s seed %d %s/%s: %d rows, expected 2"
                    % (region, seed, history, layout, len(values))
                )
                history_means[history] = (values[0] + values[1]) / 2.0
            per_seed[seed] = history_means
        wins[region] = sum(1 for m in per_seed.values() if m["rotated"] > m["fixed"])
        for history, layout in HISTORY_LAYOUT:
            total = 0.0
            for seed in SEEDS:
                total += per_seed[seed][history]
            means.append((region, "%s/%s" % (history, layout), total / len(SEEDS)))
    return means, wins


def collect_geometry():
    groups = defaultdict(lambda: defaultdict(list))
    targets = {}
    for seed in SEEDS:
        path = os.path.join(GEOMETRY_DIR, "%03d.csv" % seed)
        rows = read_rows(path, GEOMETRY_COLS)
        targets[seed] = unique_target(rows, path)
        for row in rows:
            assert float(row["seed"]) == seed, "seed column mismatch in %s" % path
            if row["region"] != "D":
                continue
            assert int(row["ntest"]) > 0, "empty test set in %s" % path
            key = (row["history"], row["n"], row["bits"])
            groups[key][seed].append((number(row, "r2", path), number(row, "biome", path)))
    return groups, targets


def geometry_report(groups):
    assert groups, "no region D rows found in results/geometry"
    table = []
    for key in sorted(groups, key=lambda k: (k[0], float(k[1]), float(k[2]))):
        by_seed = groups[key]
        assert set(by_seed) == set(SEEDS), (
            "region D group %r covers %d/%d seeds" % (key, len(by_seed), len(SEEDS))
        )
        worst_r2 = min(pair[0] for rows in by_seed.values() for pair in rows)
        worst_biome = min(pair[1] for rows in by_seed.values() for pair in rows)
        passing = 0
        for rows in by_seed.values():
            if min(p[0] for p in rows) >= R2_MIN and min(p[1] for p in rows) >= BIOME_MIN:
                passing += 1
        table.append((key, passing, worst_r2, worst_biome))
    return table


def main():
    rmse_by_cell, matern_targets = collect_matern()
    groups, geometry_targets = collect_geometry()

    for seed in SEEDS:
        assert matern_targets[seed] == geometry_targets[seed], (
            "seed %d: target_id differs, matern=%r geometry=%r"
            % (seed, matern_targets[seed], geometry_targets[seed])
        )

    means, wins = matern_report(rmse_by_cell)
    print("matern: per-world RMSE = mean of 2 rows, then mean over 48 worlds")
    for region, label, value in means:
        print("  region %s  %-14s %10.6f" % (region, label, value))
    print("matern: worlds with rotated mean RMSE > fixed mean RMSE")
    for region in REGIONS:
        print("  region %s  %d/%d" % (region, wins[region], len(SEEDS)))

    print("")
    print("geometry: region D worlds with r2 >= %.2f and biome >= %.2f" % (R2_MIN, BIOME_MIN))
    print("  %-8s %6s %6s %9s %10s %12s" % ("history", "n", "bits", "worlds", "worst_r2", "worst_biome"))
    for (history, n, bits), passing, worst_r2, worst_biome in geometry_report(groups):
        print(
            "  %-8s %6s %6s %5d/%d %10.4f %12.4f"
            % (history, n, bits, passing, len(SEEDS), worst_r2, worst_biome)
        )


if __name__ == "__main__":
    main()
