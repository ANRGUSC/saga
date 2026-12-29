"""Exact 81-placement benchmark. Run this file to save the Pareto scatter plot."""

from itertools import product

from saga import Network, Schedule, TaskGraph
from saga.objectives import makespan, reliability_loss, throughput
from saga.pareto import Limit, minimize, plot_frontier, supported_weights, weighted_sum
from saga.schedulers.parametric.components import GreedyInsert


def instance():
    net = Network.create(
        [("1", 1), ("2", 2), ("3", 2)], [("1", "2", 2), ("1", "3", 2), ("2", "3", 1)]
    )
    graph = TaskGraph.create(
        list(zip("1234", [1, 3, 2, 1])),
        [("1", "2", 1), ("1", "3", 1), ("2", "4", 5), ("3", "4", 5)],
    )
    # Illustrative success probabilities per thousand, rows are tasks.
    rows = [[936, 949, 922], [999, 939, 971], [999, 922, 976], [960, 993, 929]]
    failure = reliability_loss(
        {
            (str(i), str(p)): v / 1000
            for i, row in enumerate(rows, 1)
            for p, v in enumerate(row, 1)
        }
    )
    return net, graph, (makespan(), failure)


def enumerate_plans():
    net, graph, metrics = instance()
    for placement in product("123", repeat=4):
        choices = []
        for order in ("1234", "1324"):
            s = Schedule(graph, net)
            for task in order:
                GreedyInsert().call(
                    net, graph, s, task, nodes=[placement[int(task) - 1]]
                )
            choices.append(s)
        yield min(choices, key=metrics[0])


def age_example(plans):
    """Estimate continuous-time age for one fresh sample per periodic start."""
    latency = makespan()
    period = throughput()  # Bottleneck time per input, in the same units as latency.
    mean_age = weighted_sum([latency, period], [1, 0.5])
    peak_age = weighted_sum([latency, period], [1, 1])

    # A bottleneck bound can rule out a period but cannot certify a pipeline.
    best_mean = minimize(plans, mean_age)
    best_peak = minimize(plans, peak_age)
    limited = minimize(plans, mean_age, [Limit(period, 3)])
    print(f"Minimum mean AoI estimate: {mean_age(best_mean):.2f}")
    print(f"Minimum peak AoI estimate: {peak_age(best_peak):.2f}")
    print(f"Minimum mean AoI estimate with bottleneck <= 3: {mean_age(limited):.2f}")
    assert mean_age(best_mean) == 5.25
    assert peak_age(best_peak) == 7
    assert (latency(limited), period(limited), mean_age(limited)) == (4.5, 3, 6)


def example():
    plans = list(enumerate_plans())
    age_example(plans)
    time, failure = instance()[2]
    points = [(time(s), failure(s)) for s in plans]
    weights = supported_weights(points)
    assert len(points) == 81 and len(weights) == 7
    assert {p[0] for p, w in weights.items() if w is None} == {4.5, 8}
    best = minimize(plans, failure, [Limit(time, 8)])
    assert time(best) == 8
    bounds = [(min(col), max(col)) for col in zip(*points)]
    score = weighted_sum([time, failure], [0.5, 0.5], bounds)
    assert time(minimize(plans, score)) == 3.5
    return plot_frontier(points, labels=("Makespan", "Failure probability"))


if __name__ == "__main__":
    example().figure.savefig("fork_join.pdf", bbox_inches="tight")
