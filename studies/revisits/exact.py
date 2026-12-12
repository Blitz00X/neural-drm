"""Bayes risks for a hidden static tile with correlated visible noise."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
LABELS = np.arange(8)
LAWS = {
    "A": np.array([2, 2, 2, 0, 2, 0, 0, 0]) / 8,
    "B": np.array([4, 1, 1, 0, 1, 0, 0, 1]) / 8,
    "Q95": np.array([0.95] + [0.05 / 7] * 7),
    "clean": np.eye(8)[0],
}
RATES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
BIT = (LABELS[:, None] >> np.arange(3)) & 1


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def entropy(p):
    q = p[p > 0]
    return -q @ np.log2(q)


def evaluate(law, r, steps=6):
    p = LAWS[law]
    transition = p[LABELS[:, None] ^ LABELS]
    # Row j holds the joint mass of a visible history and each latent label.
    weights = transition / 8
    last = LABELS.copy()
    for k in range(1, steps + 1):
        mass = weights.sum(axis=1)
        assert np.allclose(weights.sum(axis=0), 1 / 8)
        forecast = (1 - r) * (weights @ transition)
        idx = np.arange(len(last))
        forecast[idx, last] += r * mass
        repeat = forecast[idx, last].sum()
        assert np.isclose(repeat, r + (1 - r) * (p @ p))
        bit_one = weights @ BIT
        correct = np.maximum(bit_one, mass[:, None] - bit_one).sum() / 3
        yield dict(
            law=law,
            retain=r,
            visits=k,
            fidelity=p[0],
            repeat=repeat,
            hidden=weights.max(axis=1).sum(),
            next_display=forecast.max(axis=1).sum(),
            bit_accuracy=correct,
            info=3 + entropy(mass) - entropy(weights),
            top4=np.sort(weights, axis=1)[:, -4:].sum(),
            histories=len(mass),
        )
        if k == steps or r == 1:
            continue
        # No refresh indicator is revealed. Marginalize before maximizing.
        new = (1 - r) * weights[:, None, :] * transition[None, :, :]
        new[idx, last, :] += r * weights
        first, second = np.nonzero(new.sum(axis=2))
        weights = new[first, second]
        last = second


def main():
    rows = [row for law in LAWS for r in RATES for row in evaluate(law, r)]
    write("exact.csv", rows)
    for row in rows:
        if row["visits"] == 6 and row["law"] != "clean":
            print(
                row["law"],
                row["retain"],
                *[round(float(row[k]), 6) for k in ["hidden", "next_display", "repeat", "info"]],
            )
    # Observable session boundaries: one fresh symbol per session, fixed within.
    cross = []
    for law in LAWS:
        for row in evaluate(law, 0):
            s = row["visits"]
            cross.append(
                dict(
                    law=law,
                    sessions=s,
                    stable_target=row["hidden"],
                    new_target=LAWS[law].max(),
                    within_session_next=1,
                    stable_target_next_session=row["next_display"],
                    new_target_before_first_view=1 / 8,
                )
            )
    write("sessions.csv", cross)


if __name__ == "__main__":
    main()
