"""Independent verification with integer likelihoods, conditioning on first report 000."""

import csv
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


def check(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), (a, b)


def verify():
    law = {
        "A": [2, 2, 2, 0, 2, 0, 0, 0],
        "B": [4, 1, 1, 0, 1, 0, 0, 1],
        "Q95": [133] + [1] * 7,
        "clean": [1] + [0] * 7,
    }
    data = {(row["law"], row["retain"], int(row["visits"])): row for row in read("exact.csv")}
    assert len(data) == 192
    for name, p in law.items():
        total = sum(p)
        for rate in sorted({r for _, r, _ in data}):
            f = Fraction(rate)
            scale = total * f.denominator
            keep = total * f.numerator
            fresh = f.denominator - f.numerator
            # Each vector is indexed by latent state XOR most recent display.
            states = Counter({tuple(p): 1})
            for t in range(1, 7):
                row = data[name, rate, t]
                next_states = Counter()
                z = correct = list4 = right = same = forecast = 0
                entropy = 0.0
                for weights, mult in states.items():
                    n = sum(weights)
                    z += mult * n
                    correct += mult * max(weights)
                    list4 += mult * sum(sorted(weights)[-4:])
                    for j in (1, 2, 4):
                        v = sum(w for i, w in enumerate(weights) if i & j)
                        right += mult * max(v, n - v)
                    entropy += mult * sum(w * math.log2(n / w) for w in weights if w)
                    prob = []
                    for change in range(8):
                        nxt = tuple(
                            weights[change ^ i] * (fresh * p[i] + (keep if change == 0 else 0))
                            for i in range(8)
                        )
                        prob.append(sum(nxt))
                        if t < 6 and prob[-1]:
                            next_states[nxt] += mult
                    assert sum(prob) == scale * n
                    forecast += mult * max(prob)
                    same += mult * prob[0]
                assert z == total * scale ** (t - 1)
                for key, expected in [
                    ("fidelity", p[0] / total),
                    ("hidden", correct / z),
                    ("top4", list4 / z),
                    ("bit_accuracy", right / (3 * z)),
                    ("info", 3 - entropy / z),
                    ("repeat", same / (scale * z)),
                    ("next_display", forecast / (scale * z)),
                ]:
                    check(row[key], expected)
                assert float(row["hidden"]) + 1e-10 >= float(row["fidelity"])
                assert float(row["next_display"]) + 1e-10 >= float(row["repeat"])
                states = next_states
    prior = ROOT.parent / "decision" / "results" / "dynamics.csv"
    if prior.is_file():
        with prior.open() as f:
            for r in csv.DictReader(f):
                if r["mode"] == "reset":
                    continue
                now = data[r["law"], "0.0" if r["mode"] == "fresh" else "1.0", int(r["step"])]
                check(now["hidden"], r["top1"])
                check(now["info"], r["information"])
    print("Verified 192 exact rows and the fidelity and repeatability bounds.")


if __name__ == "__main__":
    verify()
