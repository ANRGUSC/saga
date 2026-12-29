"""Regression cases for the parametric k-depth placement search."""

import pytest
from saga import ConstraintViolation, Network, Schedule, TaskGraph
from saga.schedulers.parametric import ParametricScheduler
from saga.schedulers.parametric.components import (
    ArbitraryTopological,
    GreedyInsert,
    ParametricKDepthScheduler,
)


def lookahead(k):
    base = ParametricScheduler(
        initial_priority=ArbitraryTopological(), insert_task=GreedyInsert()
    )
    return ParametricKDepthScheduler(scheduler=base, k_depth=k)


def test_candidate_comparison_is_independent_of_node_iteration_order():
    # Whichever node the frozenset yields first, require the other one to win.
    for speeds in [(1, 4), (4, 1)]:
        network = Network.create(
            nodes=list(zip(("a", "b"), speeds)), edges=[("a", "b", 1)]
        )
        graph = TaskGraph.create(tasks=[("x", 4)], dependencies=[])
        assert lookahead(0).schedule(network, graph).makespan == 1


def test_successor_changes_the_choice():
    network = Network.create(nodes=[("a", 2), ("b", 1)], edges=[("a", "b", 1)])
    graph = TaskGraph.create(tasks=[("x", 2), ("y", 1)], dependencies=[("x", "y", 10)])
    # x alone finishes at t=1 on a and t=2 on b. With y pinned to b
    # the two completion times are 12 and 3 respectively.
    pins = {"y": {"b"}}
    for k, expected in [(0, 12), (1, 3)]:
        result = lookahead(k).schedule(network, graph, node_constraints=pins)
        assert result.makespan == pytest.approx(expected)
        assert result.get_scheduled_task("y").node == "b"
    with pytest.raises(ConstraintViolation):
        lookahead(1).schedule(network, graph, node_constraints={"x": set()})


def test_fork_join_resumes_without_simulating_an_unready_join():
    network = Network.create(nodes=[("b", 1), ("a", 1)], edges=[("a", "b", 1)])
    graph = TaskGraph.create(
        tasks=[(i, 1) for i in "wxyz"],
        dependencies=[("w", "x", 1), ("w", "y", 1), ("x", "z", 1), ("y", "z", 1)],
    )
    start = Schedule(graph, network)
    GreedyInsert().call(network, graph, start, "w", nodes=["a"])
    result = lookahead(1).schedule(network, graph, schedule=start)
    assert not start.is_scheduled("z")
    assert result.get_scheduled_task("z").start >= max(
        result.get_scheduled_task(i).end for i in "xy"
    )
    assert sum(len(tasks) for _, tasks in result.items()) == 4
