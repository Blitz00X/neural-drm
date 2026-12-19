"""Pathwise forecasting bounds and matching stationary low-error laws."""

from dataclasses import dataclass
from fractions import Fraction as Q
from math import isqrt

ZERO = Q(0)
HALF = Q(1, 2)


def minimizing_index(e, q):
    """Smallest minimizing index. None denotes the limit j -> infinity."""
    e, q = Q(e), Q(q)
    if not (0 <= e <= 1 and 0 <= q <= 1):
        raise ValueError("budgets must be probabilities")
    if q == 0:
        return None
    j = max(1, (isqrt(1 + int(8 * e / q)) - 1) // 2)
    return j + int(j * (j + 1) * q < 2 * e)


def envelope(e, q):
    e, q = Q(e), Q(q)
    j = minimizing_index(e, q)
    return e if j is None else (1 + Q(1, j)) * e + Q(j + 1, 2) * q


def vertex(width):
    """Mismatch and turnover for fair rounds of a given walk width."""
    if width < 1:
        raise ValueError("positive width required")
    return Q(width - 1, 2 * (width + 1)), Q(1, width * (width + 1))


def time_fractions(e, q):
    """Keys are walk widths. Width 0 denotes a quiet step."""
    e, q = Q(e), Q(q)
    j = minimizing_index(e, q)
    if j is None:
        raise ValueError("zero turnover uses a constant label")
    lo, hi = vertex(j), vertex(j + 1)
    det = hi[0] * lo[1] - lo[0] * hi[1]
    x = (hi[0] * q - hi[1] * e) / det
    y = (lo[1] * e - lo[0] * q) / det
    norm = max(Q(1), x + y)
    weights = {0: max(ZERO, 1 - x - y), j: x / norm, j + 1: y / norm}
    return {k: w for k, w in weights.items() if w}


def round_fractions(weights):
    raw = {k: w * (1 if k == 0 else Q(2, k + 1)) for k, w in weights.items()}
    total = sum(raw.values())
    return {k: r / total for k, r in raw.items()}


def hit_probability(width, height, target):
    """0/1 target indicates the starting/opposite end, including current hit."""
    if not (0 <= height <= width and target in (0, 1) and width >= 1):
        raise ValueError("invalid round")
    return Q(height if target else width - height, width)


def conditioned_up(width, height, target):
    """Conditional report probability, height 0 denotes a new round."""
    if not (0 <= height < width and target in (0, 1) and width >= 1):
        raise ValueError("invalid pre-toss state")
    down = hit_probability(width, max(0, height - 1), target)
    up = hit_probability(width, height + 1, target)
    return up / (down + up)


def transition(x, i, j):
    """Return normalized discrepancies for the next step and integer cost."""
    cost = min(2, x[i])
    return tuple(min(j, v + 2 * (h != i) - cost) for h, v in enumerate(x)), cost


@dataclass(frozen=True)
class Forecast:
    probability: tuple
    potential: Q
    case: str


def forecast(x, j):
    """One threshold pass after sorting. Input and output respect label order."""
    if len(x) < 2 or min(x) != 0 or max(x) > j or j < 1:
        raise ValueError("normalized state and positive integer j required")
    b, m = j + 1, len(x)
    ordered = sorted(x)
    k, total, squares = 0, b, 0
    for v in ordered:
        if v * k >= total:
            break
        total += v
        squares += v * v
        k += 1
    probs = tuple(Q(max(0, total - k * v - 1), k * j) for v in x)
    raw = Q(b * b + squares, 2) - Q(total * total, 2 * k)
    if ordered[1] == j:
        correction = Q(m - 1, 2 * m)
        case = "saturated"
    elif k == 2 and (j - ordered[1]) % 2 == 0:
        correction = Q(1, 4)
        case = "half_integer_pair"
    else:
        correction = ZERO
        case = "ordinary"
    return Forecast(probs, (raw - correction) / (2 * j), case)
