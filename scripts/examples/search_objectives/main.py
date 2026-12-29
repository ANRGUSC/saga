"""Run from the checkout with uv run python scripts/examples/search_objectives/main.py."""

from saga import Network, TaskGraph
from saga.objectives import makespan, energy, throughput, reliability_loss
from saga.schedulers import (
    GeneticScheduler,
    ParticleSwarmScheduler,
    SimulatedAnnealingScheduler,
    SteepestDescentScheduler,
)


def compare():
    net = Network.create([("a", 2), ("b", 1)], [("a", "b", 2)])
    graph = TaskGraph.create(
        [("x", 1), ("y", 3), ("z", 2)], [("x", "y", 1), ("y", "z", 2)]
    )
    failure = reliability_loss(
        {(t, p): r for t in "xyz" for p, r in [("a", 0.95), ("b", 0.99)]}
    )
    metrics = {
        "seconds": makespan(),
        "joules": energy({"a": 6, "b": 1}, 0.25),
        "period": throughput(),
        "failure": failure,
    }
    for cls in (
        GeneticScheduler,
        ParticleSwarmScheduler,
        SimulatedAnnealingScheduler,
        SteepestDescentScheduler,
    ):
        for name, metric in metrics.items():
            solver = (
                cls(objective=metric)
                if cls is SteepestDescentScheduler
                else cls(objective=metric, seed=7, evaluations=64)
            )
            result = solver.schedule(net, graph)
            yield (
                cls.__name__,
                name,
                {key: round(f(result), 6) for key, f in metrics.items()},
            )


if __name__ == "__main__":
    for method, goal, scores in compare():
        print(method, goal, scores)
