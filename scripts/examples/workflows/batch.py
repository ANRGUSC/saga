"""Compare HEFT insertion orders on two processors shared by two DAGs."""

from saga import Network, TaskGraph
from saga.workflows import WorkflowBatch


def example():
    network = Network.create([("P1", 1), ("P2", 1)], [("P1", "P2", 1)])
    graphs = {
        "A": TaskGraph.create(
            [("1", 1), ("2", 4), ("3", 2), ("4", 1)],
            [("1", "2"), ("1", "3"), ("2", "4"), ("3", "4")],
        ),
        "B": TaskGraph.create([("1", 2), ("2", 2)], [("1", "2")]),
    }
    batch = WorkflowBatch(graphs)
    isolated = {
        key: WorkflowBatch({key: graph}).schedule(network).makespan
        for key, graph in graphs.items()
    }

    rows = {}
    for label, priority in [
        ("A first", ["A", "B"]),
        ("B first", ["B", "A"]),
        ("Joint", None),
    ]:
        schedule = batch.schedule(network, priority=priority)
        times = batch.completion_times(schedule)
        rows[label] = (
            times["A"],
            times["B"],
            schedule.makespan,
            batch.mean_flow_time(schedule),
            batch.max_slowdown(schedule, isolated),
        )
    return rows


if __name__ == "__main__":
    print("Policy       A      B    Batch    Mean flow   Max slowdown")
    for policy, (a, b, total, mean, worst) in example().items():
        print(f"{policy:8} {a:5g} {b:6g} {total:8g} {mean:12g} {worst:14.3f}")
