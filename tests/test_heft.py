"""Regression tests for HEFT processor selection and start times."""

import math
import sys

import pytest

from saga import (
    ConstraintViolation,
    Network,
    Schedule,
    ScheduledTask,
    TaskGraph,
    TaskGraphNode,
)
from saga.schedulers.heft import HeftScheduler


@pytest.mark.parametrize("allowed_index", [0, 1])
def test_heft_skips_forbidden_nodes_in_either_order(allowed_index: int) -> None:
    network = Network.create(nodes=[("A", 1), ("B", 1)], edges=[])
    graph = TaskGraph.create(tasks=[("task", 1)], dependencies=[])
    # Use the actual frozenset iteration order, independent of PYTHONHASHSEED.
    allowed = list(network.nodes)[allowed_index].name
    schedule = Schedule(graph, network, node_constraints={"task": {allowed}})

    result = HeftScheduler().schedule(network, graph, schedule)

    assert result is schedule
    assert result.get_scheduled_task("task").node == allowed
    assert result.makespan == 1


def test_heft_minimizes_finish_across_allowed_nodes() -> None:
    network = Network.create(nodes=[("fast", 4), ("medium", 2), ("slow", 1)], edges=[])
    graph = TaskGraph.create(tasks=[("task", 4)], dependencies=[])
    schedule = Schedule(graph, network, node_constraints={"task": {"medium", "slow"}})

    HeftScheduler().schedule(network, graph, schedule)

    assert schedule.get_scheduled_task("task").node == "medium"
    assert schedule.makespan == 2


@pytest.mark.parametrize("allowed", [set(), {"missing"}])
def test_heft_rejects_no_eligible_node_without_insertion(allowed: set[str]) -> None:
    network = Network.create(nodes=[("A", 1)], edges=[])
    graph = TaskGraph.create(tasks=[("task", 1)], dependencies=[])
    schedule = Schedule(graph, network, node_constraints={"task": allowed})

    with pytest.raises(ConstraintViolation, match="task"):
        HeftScheduler().schedule(network, graph, schedule)

    assert not schedule.is_scheduled("task")
    assert schedule["A"] == []


def test_heft_preserves_first_minimum_and_exact_start() -> None:
    network = Network.create(nodes=[("A", 1), ("B", 1)], edges=[])
    graph = TaskGraph.create(tasks=[("task", 0.5)], dependencies=[])
    # (0.2 + 0.5) - 0.5 is strictly less than 0.2 in binary64.
    result = HeftScheduler().schedule(network, graph, min_start_time=0.2)
    task = result.get_scheduled_task("task")

    assert task.node == next(iter(network.nodes)).name
    assert task.start == 0.2
    assert task.end == 0.2 + 0.5


@pytest.mark.parametrize("cost", [0, 1])
def test_heft_preserves_positive_duration_at_large_release(cost: int) -> None:
    release = float(2**53)
    network = Network.create(nodes=[("A", 1)], edges=[])
    graph = TaskGraph.create(tasks=[("task", cost)], dependencies=[])

    result = HeftScheduler().schedule(network, graph, min_start_time=release)
    task = result.get_scheduled_task("task")

    assert task.start == release
    assert task.end == (math.nextafter(release, math.inf) if cost else release)


@pytest.mark.parametrize("with_prefix,offset", [(False, 0), (True, 0), (True, -2)])
def test_heft_does_not_insert_into_a_zero_width_gap(
    with_prefix: bool, offset: int
) -> None:
    boundary = float(2**53)
    network = Network.create(nodes=[("A", 1)], edges=[])
    # Exercise both the initial gap and the two adjacent-pair branches.
    existing = [("right", boundary, boundary + 4)]
    if with_prefix:
        existing.insert(0, ("left", boundary - 4, boundary))
    tasks = [
        TaskGraphNode(name=name, cost=end - start) for name, start, end in existing
    ]
    tasks.append(TaskGraphNode(name="new", cost=1))
    graph = TaskGraph(tasks=frozenset(tasks), dependencies=frozenset())
    schedule = Schedule(graph, network)
    for name, start, end in existing:
        schedule.add_task(ScheduledTask(node="A", name=name, start=start, end=end))

    HeftScheduler().schedule(network, graph, schedule, min_start_time=boundary + offset)

    task = schedule.get_scheduled_task("new")
    assert task.start == boundary + 4
    assert task.end > task.start
    assert schedule["A"][-1] is task


def test_heft_rejects_unrepresentable_finish_without_insertion() -> None:
    network = Network.create(nodes=[("A", 1)], edges=[])
    graph = TaskGraph.create(tasks=[("task", 1)], dependencies=[])
    schedule = Schedule(graph, network)

    with pytest.raises(ValueError, match="finite finish"):
        HeftScheduler().schedule(
            network, graph, schedule, min_start_time=sys.float_info.max
        )

    assert schedule["A"] == []
