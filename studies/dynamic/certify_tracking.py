"""Reproducible exact-arithmetic tests for TRACKING.md. No third-party packages."""

import csv
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from pathlib import Path

from tracking import (
    HALF, ZERO, conditioned_up, envelope, forecast, hit_probability,
    minimizing_index, round_fractions, time_fractions, transition, vertex,
)

OUT = Path(__file__).resolve().parent / "results"


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def all_steps(m, j):
    """All sorted integer vectors including ones unreachable from the start."""
    states = {(0,) + xs: forecast((0,) + xs, j)
              for xs in combinations_with_replacement(range(j + 1), m - 1)}
    counts = Counter()
    for x, f in states.items():
        assert sum(f.probability) == 1 and min(f.probability) >= 0
        assert f.potential >= 0
        for i, p in enumerate(f.probability):
            if i and x[i] == x[i - 1]:
                assert p == f.probability[i - 1]
                continue
            state, cost = transition(x, i, j)
            new = states[tuple(sorted(state))]
            slack = Q((j + 1) * cost, 2 * j) - (1 - p + new.potential - f.potential)
            assert slack >= 0, (m, j, x, i, slack)
            counts[f.case] += 1
            counts["tight"] += int(slack == 0)
    return dict(m=m, j=j, states=len(states), ordinary=counts["ordinary"],
                pair=counts["half_integer_pair"], endpoint=counts["saturated"],
                tight=counts["tight"])


def short_paths():
    """Independent path comparison using a brute-force minimum over comparators."""
    checked = 0
    for m, horizon in [(2, 7), (3, 5), (4, 4)]:
        seqs = list(product(range(m), repeat=horizon))
        switches = {y: sum(a != b for a, b in zip(y, y[1:])) for y in seqs}
        for ds in seqs:
            scores = [(2 * sum(a != b for a, b in zip(ds, y)), switches[y]) for y in seqs]
            for j in range(1, 8):
                x = (0,) * m
                loss = cost = 0
                start = forecast(x, j).potential
                for d in ds:
                    loss += 1 - forecast(x, j).probability[d]
                    x, inc = transition(x, d, j)
                    cost += inc
                assert cost == min(x0 + j * x1 for x0, x1 in scores)
                assert loss <= Q((j + 1) * cost, 2 * j) + start
                checked += 1
    return checked


def round_check(n):
    """Balance equations of the destination-first sampler, from exact flows."""
    # Occupation before a toss, conditional only on the type of round.
    mass = {}
    for h in range(n):
        for t in [0, 1]:
            if h:
                mass[h, t] = Q(n - h, n) * hit_probability(n, h, t)
            else:
                mass[h, t] = Q(1, 2 * n) if t else 1 - Q(1, 2 * n)
    incoming = Counter()
    error = crossed = ended = ZERO
    for (h, t), weight in mass.items():
        up = conditioned_up(n, h, t)
        for step, prob in [(1, up), (0, 1 - up)]:
            hh = max(0, h + 2 * step - 1)
            flow = weight * prob
            error += flow * (step != t)
            if 0 < hh < n:
                incoming[hh, t] += flow
            else:
                assert not flow or hh == n * t
                ended += flow
                crossed += flow * t
    for h in range(n):
        for t in [0, 1]:
            if h:
                assert mass[h, t] == incoming[h, t]
        assert sum(mass[h, t] * (conditioned_up(n, h, t) - HALF)
                   for t in [0, 1]) == 0
    duration = sum(mass.values())
    assert ended == 1 and duration == Q(n + 1, 2)
    assert (error / duration, crossed / duration) == vertex(n)
    return dict(width=n, duration=duration, crossing=crossed, mistakes=error,
                e=error / duration, q=crossed / duration)


def mixture_check(e, q):
    b = envelope(e, q)
    j = minimizing_index(e, q)
    weights = time_fractions(e, q)
    draws = round_fractions(weights)
    actual = {n: w * (Q(n + 1, 2) if n else 1) for n, w in draws.items()}
    total = sum(actual.values())
    assert weights == {n: w / total for n, w in actual.items()}
    assert sum(weights.values()) == 1 and min(weights.values()) >= 0
    used = tuple(sum(w * vertex(n)[c] for n, w in weights.items() if n)
                 for c in (0, 1))
    assert used[0] <= e and used[1] <= q
    assert b > HALF or used == (e, q)
    assert (1 - weights.get(0, ZERO)) / 2 == min(HALF, b)
    assert j * (j - 1) * q <= 2 * e <= j * (j + 1) * q
    return dict(e=e, q=q, j=j, envelope=b, last_error=min(HALF, b),
                time_weights=" ".join(f"{n}={w}" for n, w in weights.items()),
                round_weights=" ".join(f"{n}={w}" for n, w in draws.items()))


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    assert envelope(Q(1, 20), 0) == Q(1, 20)
    assert envelope(0, 0) == 0
    rows = [all_steps(m, j) for m in range(2, 9) for j in range(1, 13)]
    write("tracking_steps.csv", rows)
    write("tracking_rounds.csv", [round_check(n) for n in range(1, 129)])
    for e, q in product(range(51), range(1, 51)):
        mixture_check(Q(e, 50), Q(q, 50))
    for n in range(1, 501):
        mixture_check(*vertex(n))
    write("tracking_examples.csv", [mixture_check(Q(1, 20), Q(q))
          for q in ("0.0001", "0.001", "0.005", "0.01", "0.02", "0.05", "0.1")])
    print("Exact checks passed.")
    print("states", sum(r["states"] for r in rows))
    print("steps", sum(r[k] for r in rows for k in ("ordinary", "pair", "endpoint")))
    print("paths", short_paths())


if __name__ == "__main__":
    main()
