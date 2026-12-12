"""Analytic four-visit bound, exact certificates, and optional labeled LP checks."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import isclose

from exact import OUT
from limits import assess, check_channel, construct, entropy_table


def witness(m, epsilon):
    # Choose one actual label, then one different label uniformly. Use at most
    # one error. Given a split on draws 1 and 2, either label may be the truth.
    distribution = Counter()
    for y, z in product(range(m), repeat=2):
        if y == z:
            continue
        mass = F(1, m * (m - 1))
        distribution[(y, y, y, y, y)] += mass * (1 - 4 * epsilon)
        for j in range(4):
            s = [y] * 5
            s[j] = z
            distribution[tuple(s)] += epsilon * mass
    assert sum(distribution.values()) == 1
    assert all(
        sum(p for w, p in distribution.items() if w[t] != w[-1]) == epsilon for t in range(4)
    )
    scores = []
    for t in range(1, 4):
        groups = defaultdict(Counter)
        for w, p in distribution.items():
            groups[w[:t]][w[t]] += p
        scores.append(sum(max(v.values()) for v in groups.values()))
    assert scores == [1 - 2 * epsilon, 1 - 2 * epsilon, 1 - epsilon]
    return sum(scores) / 3


def pathwise():
    # Use twice the loss so that every comparison is integral. Five distinct
    # symbols suffice to cover every equality pattern in this five-coordinate proof.
    count = 0
    for a, b, c, d, y in product(range(8), repeat=5):
        error2 = 2 * (a != b)
        error3 = (a != c) + (b != c)
        if a == b:
            error4 = 2 * (a != d)
        elif c == a or c == b:
            error4 = 2 * (c != d)
        else:
            error4 = (a != d) + (b != d)
        limit = 3 * ((a != y) + (b != y)) + 2 * ((c != y) + (d != y))
        assert error2 + error3 + error4 <= limit
        count += 1
    for m in (2, 3, 8):
        for e in (F(1, 100), F(1, 20), F(1, 5)):
            assert witness(m, e) == 1 - 5 * e / 3
    print("Four visits:", count, "pointwise inequalities and 9 exact witnesses.")


def check(root=OUT, full=False):
    pathwise()
    with gzip.open(root / "certificates.json.gz", "rt") as f:
        certs = json.load(f)
    with (root / "finite_limits.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(certs) == len(records) == 84
    expected = set(product((2, 8), range(2, 9), (80, 95, 99), (False, True)))
    checked = {}
    maxgap = 0
    for data, row in zip(certs, records):
        key = (data["m"], data["n"], data["goal"], data["peak"])
        expected.remove(key)
        a = assess(data)
        for name, value in a.items():
            if name == "objective":
                assert value == row[name]
            else:
                assert isclose(value, float(row[name]), rel_tol=1e-13, abs_tol=1e-14)
        m, n, f, peak = key
        reference = 1 - 2 * (1 - f / 100)
        assert a["upper"] >= reference - 1e-10
        if n == 4 and not peak:
            target = 1 - 5 * (100 - f) / 300
            assert a["lower"] - 1e-12 <= target <= a["upper"] + 1e-12
        if peak:
            assert checked[m, n, f, False]["lower"] <= a["upper"] + 1e-11
        checked[key] = a
        maxgap = max(a["certified_gap"], maxgap)
    assert not expected
    with (root / "entropy_limits.csv").open() as f:
        table = list(csv.DictReader(f))
    for computed, saved in zip(entropy_table(), table, strict=True):
        for field, v in computed.items():
            assert isclose(v, float(saved[field]), abs_tol=1e-13)
    print(
        len(certs),
        "integer certificate pairs. Largest gap",
        maxgap,
        "and",
        check_channel(),
        "information increments.",
    )
    if full:
        cases = 0
        for m, end in ((2, 8), (3, 5), (8, 4)):
            for n in range(2, end + 1):
                for peak in (False, True):
                    r = construct(m, n, 95, peak, False)[0]
                    if m == 3:
                        s = construct(m, n, 95, peak, True)[0]
                        assert abs(r - s) < 1e-8
                    else:
                        a = checked[m, n, 95, peak]
                        assert a["lower"] - 1e-8 <= r <= a["upper"] + 1e-8
                    cases += 1
        print("Validated symmetry with", cases, "full labeled LPs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    check(full=p.parse_args().full)
