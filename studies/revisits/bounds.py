"""Exact finite-population path probabilities, computed using integers."""

import csv
from fractions import Fraction
from math import comb
from pathlib import Path

N = 4094


def no_hit(k, r, n=N):
    assert 0 <= k <= n and 0 <= r <= n
    return Fraction(comb(n - k, r), comb(n, r))


def maximum_errors(r, target, n=N):
    # Monotone in k. Use integer comparisons, including at equality.
    lo, hi = 0, n + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if no_hit(mid, r, n) >= target:
            lo = mid
        else:
            hi = mid
    assert no_hit(lo, r, n) >= target
    assert lo == n or no_hit(lo + 1, r, n) < target
    return lo


def rows():
    for r in range(0, 96):
        for goal in (90, 95, 99):
            k = maximum_errors(r, Fraction(goal, 100))
            assert no_hit(205, r) == Fraction(comb(N - r, 205), comb(N, 205))
            yield dict(
                required=r,
                eligible=N,
                target=goal / 100,
                max_errors=k,
                fraction_of_grid=k / 4096,
                at_max=float(no_hit(k, r)),
                at_next=float(no_hit(k + 1, r)) if k < N else "",
                avoid_205=float(no_hit(205, r)),
            )


def generate(folder):
    data = list(rows())
    with (folder / "route_bounds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    return data


if __name__ == "__main__":
    for row in generate(Path(__file__).resolve().parent / "results"):
        if row["required"] in [4, 47] and row["target"] == 0.95:
            print(row)
