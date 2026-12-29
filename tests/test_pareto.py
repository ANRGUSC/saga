from fractions import Fraction
from pathlib import Path
from runpy import run_path
import pytest

from saga.pareto import (
    Limit,
    dominates,
    frontier,
    minimize,
    supported_weights,
    weighted_sum,
)


def test_ties_duplicates_and_scaling():
    pts = [(0, 4), (1, 2), (2, 0), (1, 2), (0, 6)]
    assert frontier(pts) == [(0, 4), (1, 2), (2, 0)]
    assert supported_weights(pts)[(1, 2)] == (Fraction(2, 5), Fraction(2, 5))
    assert supported_weights([(3, 4), (3, 1)]) == {(3, 1): (0, 1)}
    assert not dominates((0, 1), (0, 1))
    assert frontier([(1, 1, 1), (2, 1, 1), (0, 2, 2)]) == [(0, 2, 2), (1, 1, 1)]
    for bad in [[], [(1,)], [(1, float("nan"))]]:
        with pytest.raises(ValueError):
            supported_weights(bad)


def test_composition_and_limits():
    assert (
        weighted_sum([lambda s: 3, lambda s: 6], [0.5, 0.5], [(1, 5), (0, 6)])(None)
        == 0.75
    )
    with pytest.raises(ValueError):
        weighted_sum([lambda s: 0], [-1])
    with pytest.raises(ValueError):
        weighted_sum([lambda s: 0], [1], [(1, 1)])
    with pytest.raises(ValueError, match="No feasible"):
        minimize([2, 3], float, [Limit(float, 1)])
    assert minimize([2, 3], float, [Limit(float, 2)]) == 2


def test_exact_frontier_tutorial():
    import matplotlib

    matplotlib.use("Agg")
    module = run_path(
        str(
            Path(__file__).resolve().parents[1] / "scripts/examples/pareto/fork_join.py"
        )
    )
    ax = module["example"]()
    assert [len(c.get_offsets()) for c in ax.collections] == [81, 7, 5]
