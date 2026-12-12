"""Rebuild published estimates in temporary storage and independently replay routes."""

import shutil
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import bounds
import check_paths
import confirm_summary
import demo
import exact
import followups
import local_summary
import matched
import same_summary
import summarize
import verify_exact
import verify_limits

OUT = exact.OUT
BASE = [
    "terrain",
    "change",
    "grids",
    "world",
    "missions",
    "routes",
    "boards",
    "feedback",
    "trips",
    "matched",
    "spatial",
    "local_targets",
    "local_predictions",
    "task_maps",
    "task_worlds",
    "task_trials",
]
REPLICATION = ["confirm_maps", "confirm_worlds", "confirm_trials"]


def compare(a, b):
    x = pd.read_csv(a)
    y = pd.read_csv(b)
    pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-11, atol=1e-12)


def sessions():
    df = pd.read_csv(OUT / "exact.csv")
    q = pd.read_csv(OUT / "sessions.csv")
    assert len(q) == 24 and not q.duplicated(["law", "sessions"]).any()
    initial = {"A": 0.25, "B": 0.5, "Q95": 0.95, "clean": 1.0}
    fresh = df[df.retain == 0].set_index(["law", "visits"])
    for row in q.itertuples():
        v = fresh.loc[row.law, row.sessions]
        assert np.isclose(row.stable_target, v.hidden) and row.new_target == initial[row.law]
        assert row.within_session_next == 1 and row.new_target_before_first_view == 0.125
        assert np.isclose(row.stable_target_next_session, v.next_display)


def summaries(root, replication):
    raw = [name + ".csv.gz" for name in (BASE + (REPLICATION if replication else []))]
    for name in raw:
        shutil.copyfile(OUT / name, root / name)
    bounds.generate(root)
    with redirect_stdout(StringIO()):
        summarize.terrain_summary(root)
        summarize.nav_summary(root)
        followups.routes(None, root)
        matched.analyze(None, root)
        followups.spatial(None, root)
        local_summary.summarize(None, root)
        same_summary.summarize(None, root)
        if replication:
            confirm_summary.summarize(None, root)
    outputs = sorted({p.name for p in root.iterdir()} - set(raw))
    for name in outputs:
        compare(root / name, OUT / name)
    special = {
        "exact.csv",
        "sessions.csv",
        "finite_limits.csv",
        "entropy_limits.csv",
        "certificates.json.gz",
    }
    expected = {
        p.name
        for p in OUT.iterdir()
        if p.is_file() and (replication or not p.name.startswith("confirm_"))
    }
    confirmed = set(raw) | set(outputs) | special
    assert expected == confirmed, expected ^ confirmed
    print(
        "Recomputed",
        len(outputs),
        "derived tables from",
        len(raw),
        "raw tables. All columns match.",
    )


def selected_replay(root, replication):
    import local_match
    import navigation
    import same_task
    import spatial
    import terrain
    from path_kernel import Kernel

    def check(name, seed, path):
        expected = pd.read_csv(OUT / (name + ".csv.gz"), dtype=str, keep_default_na=False)
        expected = expected[expected.seed == str(seed)].reset_index(drop=True)
        actual = pd.read_csv(path, dtype=str, keep_default_na=False)
        assert list(expected.columns) == list(actual.columns) and len(actual) == len(expected)
        for col in actual:
            if expected[col].equals(actual[col]):
                continue
            x = pd.to_numeric(expected[col].replace("", np.nan), errors="raise")
            y = pd.to_numeric(actual[col].replace("", np.nan), errors="raise")
            assert np.allclose(x, y, atol=1e-12, rtol=1e-11, equal_nan=True), (name, col)

    terrain.run(0, root)
    for name in ("terrain", "change"):
        check(name, 0, root / name / "00000.csv")
    print("Trained teacher and coordinate learners for world 0.")
    navigation.run((1000, root, 8))
    for name in ("world", "missions", "routes"):
        check(name, 1000, root / f"{name}_1000.csv")
    print("Replayed full navigation world 1000 including shortest-path ties.")
    spatial.run((2000, root))
    check("spatial", 2000, root / "2000.csv")
    print("Replayed all spatial models for world 2000.")
    same_task.run(5000, root, Kernel())
    for name in ("task_maps", "task_worlds", "task_trials"):
        check(name, 5000, root / f"{name}_5000.csv")
    local_match.run((6000, root))
    for name in ("local_predictions", "local_targets"):
        check(name, 6000, root / f"{name}_6000.csv")
    print("Replayed all same-task and local-control models for worlds 5000 and 6000.")
    if replication:
        import confirm

        confirm.previous(root)
        confirm.run((7000, root))
        for name in REPLICATION:
            check(name, 7000, root / f"{name}_7000.csv")
        print("Replayed independent world 7000.")


def main():
    p = ArgumentParser()
    p.add_argument("--full", action="store_true", help="also solve the small labeled programs")
    p.add_argument("--train", action="store_true", help="retrain the first world of each family")
    p.add_argument("--only-training", action="store_true")
    args = p.parse_args()
    replication = (OUT / "confirm_summary.csv").is_file()
    assert __debug__, "Do not run this check with Python optimizations enabled."
    with TemporaryDirectory() as temp:
        root = Path(temp)
        if not args.only_training:
            verify_exact.verify()
            sessions()
            verify_limits.check(full=args.full)
            check_paths.check_navigation(OUT)
            check_paths.check_feedback(OUT)
            check_paths.check_matched(OUT)
            check_paths.check_task(OUT)
            summaries(root, replication)
            assert demo.render() == (exact.HERE / "demo.html").read_text()
            print("Offline example matched 32 reference routes and the saved HTML.")
        if args.train or args.only_training:
            selected_replay(root, replication)
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
