"""Check December results in an isolated scratch directory. Run with Python -B."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

def run(folder, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=folder, check=True)

def unpack(folder):
    for table in (folder / "results").glob("raw_*.csv"):
        group = table.stem[4:]
        out = table.parent / group
        out.mkdir()
        with table.open() as handle:
            data = csv.DictReader(handle)
            buckets = {}
            for row in data:
                buckets.setdefault(int(row["seed"]), []).append(row)
            for seed, rows in buckets.items():
                with (out / f"{seed:03}.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, data.fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)

def verify():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        info = ROOT / "information"
        for name in ("study.py", "check.py"):
            run(info, name, str(work))
        for path in (info / "results").glob("*.csv"):
            with path.open() as a, (work/path.name).open() as b:
                expected, actual = list(csv.reader(a)), list(csv.reader(b))
                assert len(expected) == len(actual)
                for left, right in zip(expected, actual):
                    assert len(left) == len(right)
                    for x, y in zip(left, right):
                        if x != y:
                            assert abs(float(x)-float(y)) < 1e-9, (path,x,y)
        transfer = shutil.copytree(ROOT / "transfer",work / "transfer")
        unpack(transfer)
        for args in [("test_pilot.py",), ("verify_counts.py",), ("analyze.py",),
                     ("verify_sensitivity.py",), ("verify_sensitivity.py","--group","coverage"),
                     ("verify_landscapes.py",), ("route_control.py","--summary-only"),
                     ("landscapes.py","--summary-only"), ("replay_check.py",)]:
            run(transfer, *args)
        for name in ("coverage_summary.csv","landscape_summary.csv"):
            def counts(base):
                with (base / "results" / name).open() as f:
                    return {(r["region"],r["arm"]):int(r["success"]) for r in csv.DictReader(f)}
            assert counts(transfer) == counts(ROOT/"transfer")
        print("December checks passed.")

if __name__ == "__main__":
    verify()
