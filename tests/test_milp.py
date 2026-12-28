"""Cross-check the MILP scheduler against exhaustive enumeration."""

from itertools import combinations
from math import inf
from random import Random
from types import SimpleNamespace

import pytest

from saga import EPS, ConstraintViolation, Network, Schedule, ScheduledTask, TaskGraph
from saga.schedulers import BruteForceScheduler, MILPScheduler


def _check_feasible(schedule: Schedule) -> None:
    graph, network = schedule.task_graph, schedule.network
    for task in graph.tasks:
        run = schedule.get_scheduled_task(task.name)
        assert run.start >= 0
        assert run.end - run.start == pytest.approx(
            task.cost / network.get_node(run.node).speed
        )
    for edge in graph.dependencies:
        src = schedule.get_scheduled_task(edge.source)
        dst = schedule.get_scheduled_task(edge.target)
        assert (
            dst.start + EPS
            >= src.end + edge.size / network.get_edge(src.node, dst.node).speed
        )
    for _, runs in schedule.items():
        assert all(left.end <= right.start + EPS for left, right in zip(runs, runs[1:]))


@pytest.mark.parametrize("seed", range(250))
def test_matches_brute_force(seed: int) -> None:
    # Each additional task multiplies the enumeration cost. Bound CI time with
    # tiny DAGs, varying both the task topology and available bandwidth.
    rng = Random(seed)
    nodes = list("xyz"[: rng.randint(2, 3)])
    network = Network.create(
        [(p, rng.randint(1, 5)) for p in nodes],
        [(p, q, rng.randint(1, 5)) for p, q in combinations(nodes, 2)],
    )
    tasks = list("abcde"[: 5 if seed >= 100 else rng.randint(2, 4)])
    arcs = {(i, j) for i, j in combinations(tasks, 2) if rng.random() < 0.4}
    # Keep a single entry and exit to avoid adding supernodes in brute force.
    for task in tasks[1:]:
        if not any(target == task for _, target in arcs):
            arcs.add((tasks[0], task))
    for task in tasks[:-1]:
        if not any(src == task for src, _ in arcs):
            arcs.add((task, tasks[-1]))
    graph = TaskGraph.create(
        [(i, rng.randint(0, 12)) for i in tasks],
        [(i, j, rng.randint(0, 12)) for i, j in sorted(arcs)],
    )
    expected = BruteForceScheduler().schedule(network, graph)
    actual = MILPScheduler().schedule(network, graph)
    _check_feasible(actual)
    assert actual.makespan == pytest.approx(expected.makespan, abs=EPS)


def test_tutorial_diamond() -> None:
    network = Network.create(
        [("1", 1), ("2", 2), ("3", 2)],
        [("1", "2", 2), ("1", "3", 2), ("2", "3", 1)],
    )
    graph = TaskGraph.create(
        [("1", 1), ("2", 3), ("3", 2), ("4", 1)],
        [("1", "2", 1), ("1", "3", 1), ("2", "4", 5), ("3", "4", 5)],
    )
    result = MILPScheduler().schedule(network, graph)
    _check_feasible(result)
    assert result.makespan == pytest.approx(3.5)
    assert result.makespan == BruteForceScheduler().schedule(network, graph).makespan


def test_parallel_components_and_infinite_bandwidth() -> None:
    network = Network.create([("x", 1), ("y", 1)], [("x", "y", inf)])
    graph = TaskGraph.create([("a", 4), ("b", 4)], [])
    result = MILPScheduler().schedule(network, graph)
    _check_feasible(result)
    assert result.makespan == pytest.approx(4)


def test_fixed_successor_and_release_time() -> None:
    network = Network.create([("x", 2), ("y", 1)], [("x", "y", 2)])
    graph = TaskGraph.create([("a", 2), ("b", 1)], [("a", "b", 4)])
    partial = Schedule(graph, network, node_constraints={"a": {"y"}})
    fixed = ScheduledTask(name="b", node="x", start=7, end=7.5)
    partial.add_task(fixed)
    result = MILPScheduler().schedule(network, graph, partial, min_start_time=3)
    _check_feasible(result)
    assert result.get_scheduled_task("b") == fixed
    assert result.get_scheduled_task("a") == ScheduledTask(
        name="a", node="y", start=3, end=5
    )


def test_missing_link_and_placement_restrictions() -> None:
    network = Network.create([("x", 1), ("y", 2)], [])
    graph = TaskGraph.create([("a", 1), ("b", 2)], [("a", "b", 1)])
    result = MILPScheduler().schedule(network, graph)
    _check_feasible(result)
    assert result.makespan == pytest.approx(1.5)
    partial = Schedule(graph, network, node_constraints={"a": {"x"}, "b": {"y"}})
    with pytest.raises(ValueError, match="No feasible"):
        MILPScheduler().schedule(network, graph, partial)
    assert not partial.is_scheduled("a")
    with pytest.raises(ConstraintViolation):
        MILPScheduler().schedule(
            network, graph, Schedule(graph, network, node_constraints={"a": set()})
        )


def test_empty_and_single_node() -> None:
    network = Network.create([("only", 1)], [])
    assert MILPScheduler().schedule(network, TaskGraph.create([], [])).makespan == 0
    graph = TaskGraph.create([("a", 1), ("b", 2)], [("a", "b", 10)])
    result = MILPScheduler().schedule(network, graph, min_start_time=2)
    _check_feasible(result)
    assert result.makespan == pytest.approx(5)


def test_time_limit_rejects_incumbent(monkeypatch: pytest.MonkeyPatch) -> None:
    network = Network.create([("only", 1)], [])
    graph = TaskGraph.create([("a", 1)], [])

    def stop(c, **kwargs):
        assert kwargs["options"]["time_limit"] == 1
        return SimpleNamespace(status=1, x=[1], success=False, message="Time limit")

    monkeypatch.setattr("saga.schedulers.milp.milp", stop)
    with pytest.raises(TimeoutError, match="Time limit"):
        MILPScheduler(time_limit=1).schedule(network, graph)
