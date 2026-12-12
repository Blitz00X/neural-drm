"""Run the practical-impossibility experiment.

Usage:
  python3 experiments/practical_impossibility/run.py --smoke
  python3 experiments/practical_impossibility/run.py --config experiments/practical_impossibility/config.json

The runner refuses to overwrite an existing summary in the output directory.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.practical_impossibility.keyed_world import warped_world, world  # noqa: E402
from experiments.practical_impossibility.student import RFFStudent, r2_score  # noqa: E402

SMOKE = {
    "profile": "practical_impossibility_smoke",
    "seeds": [0],
    "n_ladder": [100, 300, 1000],
    "conditions": [
        {"id": "fixed_rough", "key_mode": "fixed", "octaves": 4},
        {"id": "rotated_rough", "key_mode": "rotated", "octaves": 4},
    ],
    "sessions": 2,
    "n_features": 256,
    "gamma_grid": [1.0, 2.0, 4.0],
    "lam_grid": [1e-6, 1e-3, 1e-1, 1.0, 10.0, 100.0],
    "test_size": 500,
    "patch_size": 0.25,
    "output": "results/practical_impossibility/smoke",
}


def quadrant_patch(q, n, rng, patch_size):
    """A patch inside quadrant q (0..3); different q are disjoint regions."""
    qx = 0.0 if q % 2 == 0 else 0.5
    qy = 0.0 if q // 2 == 0 else 0.5
    x = qx + rng.uniform(0.0, patch_size, size=n)
    y = qy + rng.uniform(0.0, patch_size, size=n)
    return np.stack([x, y], axis=1)


def fixed_key_for(seed):
    return (0x5EED0000 + int(seed) * 0x9E3779B1) & ((1 << 64) - 1)


def rotated_key_for(seed, n, session):
    z = (int(seed) * 0x9E3779B97F4A7C15) ^ (int(n) * 0xC2B2AE3D27D4EB4F)
    z ^= (int(session) * 0x165667B19E3779F9) ^ 0xD1B54A32D192ED03
    z &= (1 << 64) - 1
    # splitmix64 finalizer
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return z ^ (z >> 31)


def run_one(cfg, cond, seed, n):
    key_mode = cond["key_mode"]
    octaves = int(cond["octaves"])
    sessions = int(cfg["sessions"])
    patch_size = float(cfg["patch_size"])
    world_fn = warped_world if cfg.get("world_family", "warp") == "warp" else world

    rng = np.random.default_rng(
        seed * 1_000_003 + n * 7_919 + (0 if key_mode == "fixed" else 1) * 104_729 + octaves
    )

    # Fixed key: the analyst can pool S sessions from the same region.
    # Rotated key: only the current session's N points are valid.
    # The test set is a held-out draw from the same region.
    if key_mode == "fixed":
        key = fixed_key_for(seed)
        train_x = np.concatenate(
            [quadrant_patch(0, n, rng, patch_size) for _ in range(sessions)],
            axis=0,
        )
    else:
        key = rotated_key_for(seed, n, 0)
        train_x = quadrant_patch(0, n, rng, patch_size)

    test_rng = np.random.default_rng(seed * 1_000_003 + n * 7_919 + 17)
    test_x = quadrant_patch(0, int(cfg["test_size"]), test_rng, patch_size)

    train_h, train_b = world_fn(train_x[:, 0], train_x[:, 1], key, octaves)
    test_h, test_b = world_fn(test_x[:, 0], test_x[:, 1], key, octaves)

    student = RFFStudent(
        n_features=int(cfg["n_features"]),
        gamma_grid=tuple(cfg["gamma_grid"]),
        lam_grid=tuple(cfg.get("lam_grid", (1e-6, 1e-3, 1e-1, 1.0, 10.0, 100.0))),
        seed=seed,
    )
    student.fit(train_x, train_h, train_b)
    pred_h, pred_b = student.predict(test_x)

    # Player evaluation cost: one world evaluation per query, repeated.
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        world_fn(test_x[:, 0], test_x[:, 1], key, octaves)
    player_seconds = (time.perf_counter() - t0) / (reps * len(test_x))

    return {
        "condition": cond["id"],
        "key_mode": key_mode,
        "octaves": octaves,
        "seed": int(seed),
        "n": int(n),
        "n_train": int(len(train_x)),
        "r2": float(r2_score(test_h, pred_h)),
        "biome_acc": float(np.mean(pred_b == test_b)),
        "fit_seconds": float(student.fit_seconds),
        "player_eval_seconds": float(player_seconds),
        "val_r2": float(student.val_r2) if student.val_r2 is not None else None,
        "best_gamma": float(student.best_gamma) if student.best_gamma is not None else None,
    }


def summarize(rows):
    groups = {}
    for row in rows:
        gid = f"{row['condition']}|{row['n']}"
        g = groups.setdefault(
            gid,
            {
                "condition": row["condition"],
                "n": row["n"],
                "seeds": 0,
                "r2": [],
                "biome_acc": [],
                "fit_seconds": [],
                "player_eval_seconds": [],
                "n_train": [],
                "failures": 0,
            },
        )
        if "error" in row:
            g["failures"] += 1
            continue
        g["seeds"] += 1
        for field in ("r2", "biome_acc", "fit_seconds", "player_eval_seconds", "n_train"):
            g[field].append(row[field])

    out = {}
    for gid, g in groups.items():
        rec = {
            "condition": g["condition"],
            "n": g["n"],
            "seeds": g["seeds"],
            "failures": g["failures"],
        }
        for field in ("r2", "biome_acc", "fit_seconds", "player_eval_seconds", "n_train"):
            vals = g[field]
            if vals:
                rec[f"{field}_mean"] = float(np.mean(vals))
                rec[f"{field}_min"] = float(np.min(vals))
                rec[f"{field}_max"] = float(np.max(vals))
            else:
                rec[f"{field}_mean"] = None
        out[gid] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    if args.smoke:
        cfg = dict(SMOKE)
    elif args.config:
        cfg = json.loads(Path(args.config).read_text())
    else:
        ap.error("pass --smoke or --config")

    out_dir = Path(cfg["output"])
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        raise SystemExit(f"refusing to overwrite {summary_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    rows = []
    started = time.time()
    for cond in cfg["conditions"]:
        for seed in cfg["seeds"]:
            for n in cfg["n_ladder"]:
                t0 = time.perf_counter()
                try:
                    row = run_one(cfg, cond, seed, n)
                except Exception as exc:  # keep failures as evidence
                    row = {
                        "condition": cond["id"],
                        "n": int(n),
                        "seed": int(seed),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                row["wall_seconds"] = time.perf_counter() - t0
                rows.append(row)
                print(
                    f"{cond['id']} N={n} seed={seed} "
                    f"r2={row.get('r2', float('nan')):.4f} "
                    f"fit={row.get('fit_seconds', float('nan')):.2f}s",
                    flush=True,
                )

    groups = summarize(rows)
    summary = {
        "profile": cfg["profile"],
        "config": cfg,
        "elapsed_seconds": time.time() - started,
        "rows": len(rows),
        "groups": groups,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    with (out_dir / "metrics.csv").open("w", newline="") as fh:
        fields = [
            "condition",
            "key_mode",
            "octaves",
            "seed",
            "n",
            "n_train",
            "r2",
            "biome_acc",
            "fit_seconds",
            "player_eval_seconds",
            "val_r2",
            "best_gamma",
            "wall_seconds",
            "error",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"wrote {summary_path} ({len(groups)} groups, {len(rows)} rows)")
    print(f"elapsed {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
