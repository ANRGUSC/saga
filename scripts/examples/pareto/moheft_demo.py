"""Run with uv run python scripts/examples/pareto/moheft_demo.py."""

from fork_join import instance, enumerate_plans
from saga.pareto import plot_frontier, weighted_sum
from saga.schedulers import MOHEFT
from saga.schedulers.parametric import ParametricScheduler
from saga.schedulers.parametric.components import GreedyInsert, UpwardRanking


def compare():
    net, dag, metrics = instance()
    solver = MOHEFT(metrics=metrics, width=16)
    data = list(enumerate_plans())
    vectors = [solver.point(s) for s in data]
    bounds = [(min(v), max(v)) for v in zip(*vectors)]
    weighted = []
    for i in range(11):
        obj = weighted_sum(metrics, [i / 10, 1 - i / 10], bounds)
        greedy = ParametricScheduler(
            initial_priority=UpwardRanking(),
            insert_task=GreedyInsert(score=obj.score_placement),
        )
        weighted.append(greedy.schedule(net, dag))
    groups = {
        "Exact": solver.witnesses(data),
        "Weighted HEFT": solver.witnesses(weighted),
        "MOHEFT": solver.frontier(net, dag),
    }
    for label, plans in groups.items():
        print(label, [solver.point(s) for s in plans])
    ax = plot_frontier(vectors, labels=("Makespan", "Failure probability"))
    for label, marker in [("Weighted HEFT", "x"), ("MOHEFT", "+")]:
        ax.scatter(
            *zip(*(solver.point(s) for s in groups[label])),
            marker=marker,
            s=70,
            label=label,
        )
    ax.legend()
    return ax


if __name__ == "__main__":
    compare().figure.savefig("moheft.pdf", bbox_inches="tight")
