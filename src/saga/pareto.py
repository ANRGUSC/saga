"""Composition and Pareto analysis for finite minimization costs."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from saga import Schedule
from saga.objectives import Metric, Objective, checked

Point = tuple[float, ...]


def weighted_sum(
    metrics: Sequence[Metric],
    weights: Sequence[float],
    bounds: Sequence[tuple[float, float]] | None = None,
) -> Objective:
    """Combine costs using optional fixed min/max bounds, without clipping."""
    if not metrics or len(metrics) != len(weights) or not any(weights):
        raise ValueError(
            "Supply one weight per metric and at least one positive weight"
        )
    if any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("Expected finite nonnegative weights")
    if bounds is None:
        bounds = [(0.0, 1.0)] * len(metrics)
    if len(bounds) != len(metrics) or any(
        not isfinite(a) or not isfinite(b) or a >= b for a, b in bounds
    ):
        raise ValueError("Each metric needs finite increasing bounds")
    terms = tuple(zip(metrics, weights, bounds))
    return Objective(
        lambda s: sum(w * (checked(f(s)) - a) / (b - a) for f, w, (a, b) in terms if w)
    )


@dataclass(frozen=True)
class Limit:
    """Inclusive upper bound. Negate a benefit and its threshold for a lower bound."""

    metric: Metric
    maximum: float

    def __call__(self, s: Schedule) -> bool:
        return checked(self.metric(s)) <= checked(self.maximum)


def minimize(
    schedules: Iterable[Schedule], metric: Metric, limits: Sequence[Limit] = ()
) -> Schedule:
    """Select the cheapest feasible candidate from a finite collection."""
    feasible = (s for s in schedules if all(limit(s) for limit in limits))
    best = min(feasible, key=lambda s: checked(metric(s)), default=None)
    if best is None:
        raise ValueError("No feasible candidate")
    return best


def dominates(a: Point, b: Point) -> bool:
    """Weakly better in every coordinate and strictly better in at least one."""
    if not a or len(a) != len(b) or not all(map(isfinite, a + b)):
        raise ValueError("Expected equal, positive dimensions and finite costs")
    return a != b and all(x <= y for x, y in zip(a, b))


def frontier(points: Iterable[Point]) -> list[Point]:
    """Return unique nondominated cost vectors in lexicographic order."""
    result: list[Point] = []
    for p in sorted(set(points)):
        if not p or not all(map(isfinite, p)):
            raise ValueError("Expected nonempty finite vectors")
        if not any(dominates(q, p) for q in result):
            result.append(p)
    return result


def supported_weights(
    points: Iterable[Point],
) -> dict[Point, tuple[Fraction, Fraction] | None]:
    """Exact weight intervals on the two-cost frontier, or None if unsupported.

    Min-max normalize over all supplied points. Solve J(p) <= J(q) for
    every competitor q. A single tie weight counts as supported.
    """
    data = list(points)
    if not data or any(len(p) != 2 for p in data):
        raise ValueError("Expected at least one pair of costs")
    front = frontier(data)
    spans = [
        Fraction(max(col)) - Fraction(min(col)) or Fraction(1) for col in zip(*data)
    ]
    result: dict[Point, tuple[Fraction, Fraction] | None] = {}
    for p in front:
        low, high = Fraction(0), Fraction(1)
        for q in front:
            # At weight zero the cost difference is dy, at one it is dx.
            dx, dy = [
                (Fraction(a) - Fraction(b)) / span for a, b, span in zip(p, q, spans)
            ]
            if dx > dy:
                high = min(high, dy / (dy - dx))
            elif dx < dy:
                low = max(low, dy / (dy - dx))
        result[p] = (low, high) if low <= high else None
    return result


def plot_frontier(points: Iterable[Point], *, ax=None, labels=("Cost 1", "Cost 2")):
    """Draw a two-cost scatter plot and distinguish unsupported efficient points."""
    import matplotlib.pyplot as plt

    data = list(points)
    weights = supported_weights(data)
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(*zip(*data), color="0.65", s=14, label="Candidates")
    ax.scatter(*zip(*weights), color="#16456b", s=26, label="Pareto frontier")
    supported = [p for p, v in weights.items() if v is not None]
    ax.scatter(
        *zip(*supported),
        facecolors="none",
        edgecolors="#ba4c00",
        s=90,
        label="Supported",
    )
    ax.set(xlabel=labels[0], ylabel=labels[1])
    ax.legend()
    return ax


def hypervolume_2d(points: Iterable[Point], reference: Point) -> float:
    """Compute the area dominated by a two-cost frontier up to a common reference.

    Args:
        points: Finite objective pairs to minimize.
        reference: A weakly worse point in both coordinates.

    Returns:
        The union area of rectangles from each point to the reference.
    """
    data = list(points)
    if (
        len(reference) != 2
        or not all(map(isfinite, reference))
        or any(len(p) != 2 or p[0] > reference[0] or p[1] > reference[1] for p in data)
    ):
        raise ValueError("Expected two costs and a weakly worse reference point")
    area = 0.0
    right, top = reference
    for x, y in frontier(data):
        area += (right - x) * (top - y)
        top = y
    return area


def coverage(points: Iterable[Point], reference: Iterable[Point]) -> float:
    """Measure the fraction of a reference frontier attained or dominated.

    Args:
        points: Candidate cost vectors.
        reference: Nonempty collection of reference vectors.

    Returns:
        Fraction of distinct nondominated reference vectors weakly dominated.
    """
    target = frontier(reference)
    if not target:
        raise ValueError("Empty reference set")
    found = frontier(points)
    return sum(any(a == b or dominates(a, b) for a in found) for b in target) / len(
        target
    )
