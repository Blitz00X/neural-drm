"""Revisit prediction for arbitrary joint laws. All certified bounds use integers."""

import csv
import gzip
import json
import warnings
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import lcm, log2

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix

from exact import OUT


def patterns(n, m, prefix=(0,)):
    if len(prefix) == n:
        yield prefix
        return
    for tag in range(min(max(prefix) + 2, m)):
        yield from patterns(n, m, prefix + (tag,))


def rows_for(m, n, compressed=True):
    # The last coordinate is the intended state. Other coordinates are displays.
    words = list(patterns(n + 1, m) if compressed else product(range(m), repeat=n + 1))
    heads = sorted({w[:j] for w in words for j in range(1, n)}, key=lambda h: (len(h), h))
    edges = {}
    for h in heads:
        groups = max(h) + 1 if compressed else m
        for option in range(min(m, groups + 1)):
            edges[h + (option,)] = m - groups if option == groups else 1
    return words, heads, edges


def construct(m, n, goal, peak, compressed=True):
    words, heads, edges = rows_for(m, n, compressed)
    edge_ix = {e: n + i for i, e in enumerate(edges)}
    head_ix = {h: len(words) + i for i, h in enumerate(heads)}
    last = len(words) + len(heads)
    variables = last + int(peak)
    depth = n + len(edges)
    budget = depth + (n - 1 if peak else 0)
    i = []
    j = []
    v = []

    def put(a, b, c):
        i.append(a)
        j.append(b)
        v.append(c)

    for ix, w in enumerate(words):
        for t in range(n):
            if w[t] != w[-1]:
                put(t, ix, 1)
            if t > 0:
                put(edge_ix[w[: t + 1]], ix, 1)
    for e, multiplicity in edges.items():
        put(edge_ix[e], head_ix[e[:-1]], -multiplicity)
    if peak:
        for h, ix in head_ix.items():
            put(depth + len(h) - 1, ix, 1)
        for t in range(n - 1):
            put(depth + t, last, -1)
    mat = coo_matrix((v, (i, j)), shape=(budget, variables)).tocsr()
    rhs = np.zeros(budget)
    rhs[:n] = (100 - goal) / 100
    cost = np.zeros(variables)
    if peak:
        cost[-1] = 1
    else:
        cost[len(words) : last] = 1
    lhs = np.zeros((1, variables))
    lhs[:, : len(words)] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=OptimizeWarning, message=".*Unrecognized options.*"
        )
        result = linprog(
            cost,
            A_ub=mat,
            b_ub=rhs,
            A_eq=lhs,
            b_eq=[1.0],
            method="highs-ds",
            options={
                "threads": 1,
                "dual_feasibility_tolerance": 1e-9,
                "primal_feasibility_tolerance": 1e-9,
            },
        )
    assert result.success, result.message
    score = result.fun / (1 if peak else n - 1)
    return score, words, heads, edges, result


def ticks(x, scale):
    return max(0, round(float(x) * scale))


def trim(weights, indices, unit, limit):
    excess = sum(weights[k] * unit[k] for k in indices) - limit
    for k in sorted(indices, key=lambda a: -weights[a]):
        if excess <= 0:
            return
        cut = min(weights[k], (excess + unit[k] - 1) // unit[k])
        weights[k] -= cut
        excess -= cut * unit[k]
    assert excess <= 0


def certificate(m, n, goal, peak):
    optimum, words, heads, edges, result = construct(m, n, goal, peak)
    scale = 10**12
    # Round the primal distribution and repair any fidelity violation by adding
    # mass to the always-correct word. Forecast maxima are recomputed from it.
    prob = [ticks(x, scale) for x in result.x[: len(words)]]
    mass = sum(prob)
    err = max(sum(v for w, v in zip(words, prob) if w[t] != w[-1]) for t in range(n))
    denom = 100 - goal
    prob[0] += max(0, (err * 100 + denom - 1) // denom - mass)
    # Negative LP marginals encode nonnegative fidelity penalties and prediction
    # weights. Repair rounding directly against the action budget for each history.
    dual = [ticks(-x, scale) for x in result.ineqlin.marginals]
    penalties = dual[:n]
    actions = dict(zip(edges, dual[n : n + len(edges)]))
    budgets = dual[n + len(edges) :] if peak else [scale] * (n - 1)
    if peak:
        trim(budgets, list(range(n - 1)), [1] * (n - 1), scale)
    by = defaultdict(list)
    for e in edges:
        by[e[:-1]].append(e)
    for h, ee in by.items():
        trim(actions, ee, edges, budgets[len(h) - 1])
    cert = dict(
        m=m,
        n=n,
        goal=goal,
        peak=peak,
        scale=scale,
        penalties=penalties,
        budgets=budgets,
        action=[[i, actions[e]] for i, e in enumerate(edges) if actions[e]],
        support=[[i, v] for i, v in enumerate(prob) if v],
    )
    record = assess(cert)
    assert record["lower"] - 1e-8 <= optimum <= record["upper"] + 1e-8
    return record, cert


def assess(data):
    m = data["m"]
    n = data["n"]
    goal = data["goal"]
    peak = data["peak"]
    scale = data["scale"]
    words, heads, edges = rows_for(m, n)
    prob = dict(data["support"])
    assert all(0 <= i < len(words) and type(v) is int and v > 0 for i, v in prob.items())
    assert len(prob) == len(data["support"])
    total = sum(prob.values())
    masses = defaultdict(int)
    errors = [0] * n
    for i, v in prob.items():
        w = words[i]
        for t in range(n):
            if w[t] != w[-1]:
                errors[t] += v
            if t:
                masses[w[: t + 1]] += v
    assert max(errors) * 100 <= (100 - goal) * total
    # Multiplicity is the number of still-unseen symbols for a new-tag event.
    factor = lcm(*range(1, m + 1))
    best = defaultdict(int)
    for e, v in masses.items():
        h = e[:-1]
        best[h] = max(best[h], v * (factor // edges[e]))
    scores = [0] * (n - 1)
    for h, v in best.items():
        scores[len(h) - 1] += v
    z = 1 if peak else n - 1
    upper = Fraction(max(scores) if peak else sum(scores), z * factor * total)
    # A valid dual gives a lower bound for all joint laws, not just the witness.
    penalties = data["penalties"]
    budgets = data["budgets"]
    weights = dict(data["action"])
    assert len(budgets) == n - 1 and len(penalties) == n and scale > 0
    assert all(type(v) is int and v >= 0 for v in [*penalties, *budgets, *weights.values()])
    assert all(0 <= i < len(edges) for i in weights)
    assert sum(budgets) <= scale if peak else budgets == [scale] * (n - 1)
    by = defaultdict(int)
    actions = {}
    for index, (e, count) in enumerate(edges.items()):
        actions[e] = weights.get(index, 0)
        by[e[:-1]] += actions[e] * count
    assert all(by[h] <= budgets[len(h) - 1] for h in heads)
    guaranteed = min(
        sum(penalties[t] for t in range(n) if w[t] != w[-1])
        + sum(actions[w[: t + 1]] for t in range(1, n))
        for w in words
    )
    lower = Fraction(100 * guaranteed - (100 - goal) * sum(penalties), 100 * z * scale)
    assert 0 <= upper - lower < Fraction(1, 10**8), (lower, upper)
    return dict(
        alphabet=m,
        visits=n,
        fidelity=goal / 100,
        objective="peak" if peak else "average",
        patterns=len(words),
        support=len(prob),
        lower=float(lower),
        upper=float(upper),
        certified_gap=float(upper - lower),
    )


def write_table(rows, path):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def divergence(p, q):
    if p <= q:
        return 0.0
    return p * log2(p / q) + (1 - p) * log2((1 - p) / (1 - q))


def entropy_table():
    for m in (2, 8):
        for f in (0.8, 0.95, 0.99):
            entropy = -f * log2(f) - (1 - f) * log2((1 - f) / (m - 1))
            for n in (1, 2, 4, 8, 16, 32, 64, 100, 256, 1000, 10000, 100000):
                low = 1 / m
                high = f
                for _ in range(70):
                    mid = (low + high) / 2
                    if n * divergence(f, mid) > entropy:
                        low = mid
                    else:
                        high = mid
                yield dict(
                    alphabet=m,
                    fidelity=f,
                    revisits=n,
                    entropy_ceiling=entropy,
                    kl_floor=low,
                    combined_floor=max(1 / m, 2 * f - 1, low),
                )


def check_channel():
    # The entropy increment in the next observation must pay for its
    # optimal forecast deficit. The two quantities come from different columns.
    with (OUT / "exact.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["law"], r["retain"], int(r["visits"])): r for r in rows}
    tested = 0
    for (law, retain, j), row in data.items():
        if j == 6:
            continue
        cost = divergence(float(row["fidelity"]), float(row["next_display"]))
        gain = float(data[law, retain, j + 1]["info"]) - float(row["info"])
        assert cost <= gain + 1e-9, (law, retain, j)
        tested += 1
    assert tested == 160
    return tested


def run(root=OUT):
    rows = []
    certs = []
    for m in (2, 8):
        for n in range(2, 9):
            for goal in (80, 95, 99):
                for peak in (False, True):
                    record, c = certificate(m, n, goal, peak)
                    rows.append(record)
                    certs.append(c)
                    if goal == 95:
                        print(m, n, record["objective"], record["upper"], flush=True)
    write_table(rows, root / "finite_limits.csv")
    write_table(list(entropy_table()), root / "entropy_limits.csv")
    raw = json.dumps(certs, separators=(",", ":")).encode()
    (root / "certificates.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    print("Checked increments", check_channel())


if __name__ == "__main__":
    run()
