"""Run with uv run python scripts/examples/pareto/nsga2_demo.py."""

from time import perf_counter
from fork_join import instance, enumerate_plans
from saga.pareto import coverage, frontier, hypervolume_2d, weighted_sum, minimize
from saga.schedulers import MOHEFT, NSGAII


def compare():
    net, g, metrics = instance()
    plans = list(enumerate_plans())

    def point(s):
        return tuple(f(s) for f in metrics)

    all_points = list(map(point, plans))
    exact = frontier(all_points)
    bounds = [(min(c), max(c)) for c in zip(*all_points)]
    reference = (10, 0.3)

    def weighted():
        return [
            minimize(plans, weighted_sum(metrics, [i / 100, 1 - i / 100], bounds))
            for i in range(101)
        ]

    def measure(method, run):
        start = perf_counter()
        found = frontier(map(point, run()))
        elapsed = perf_counter() - start
        return (
            method,
            len(found),
            coverage(found, exact),
            hypervolume_2d(found, reference),
            elapsed,
        )

    yield measure("Exact", lambda: list(enumerate_plans()))
    yield measure("Weighted (precomputed candidates)", weighted)
    yield measure("MOHEFT", lambda: MOHEFT(metrics=metrics, width=16).frontier(net, g))
    for steps in (0, 5, 20):
        solver = NSGAII(metrics=metrics, population=16, generations=steps, seed=7)
        yield measure(f"NSGA-II ({steps})", lambda: solver.frontier(net, g))


if __name__ == "__main__":
    print("Method, distinct points, coverage, hypervolume, seconds")
    for row in compare():
        print(*row, sep=", ")
