from itertools import pairwise
from pathlib import Path
from runpy import run_path

import pytest

from saga import ConstraintViolation, Network, Schedule, TaskGraph
from saga.schedulers import HeftScheduler
from saga.workflows import WorkflowBatch


@pytest.fixture
def network():
    return Network.create([("p", 1), ("q", 1)], [("p", "q", 2)])


@pytest.fixture
def graph():
    return TaskGraph.create([("x", 2), ("y", 1)], [("x", "y", 4)])


def test_tutorial_tradeoff():
    script = Path(__file__).resolve().parents[1] / "scripts/examples/workflows/batch.py"
    rows = run_path(str(script))["example"]()
    assert rows == {
        "A first": (6, 7, 7, 6.5, 7 / 4),
        "B first": (7, 4, 7, 5.5, 7 / 6),
        "Joint": (6, 6, 6, 6, 6 / 4),
    }


@pytest.mark.parametrize("priority", [None, ["A", "B"], ["B", "A"]])
def test_local_names_constraints_and_transfer(network, graph, priority):
    batch = WorkflowBatch(
        {"A": graph, "B": graph},
        node_constraints={("A", "x"): {"p"}, ("B", "x"): {"q"}, ("A", "y"): {"q"}},
    )
    schedule = batch.schedule(network, priority=priority)
    ax = schedule.get_scheduled_task(batch.task_name("A", "x"))
    bx = schedule.get_scheduled_task(batch.task_name("B", "x"))
    ay = schedule.get_scheduled_task(batch.task_name("A", "y"))
    assert (ax.node, bx.node, ay.node) == ("p", "q", "q")
    assert ay.start >= ax.end + 4 / 2
    for tasks in schedule.mapping.values():
        assert all(a.end <= b.start for a, b in pairwise(tasks))
    assert {t.name for t in graph.tasks} == {"x", "y"}


def test_multiple_sources_and_sinks_with_ordinary_heft(network):
    independent = TaskGraph.create([("x", 1), ("y", 2)], [])
    batch = WorkflowBatch({"a": independent, "a:b": TaskGraph.create([("x", 7)], [])})
    assert len(batch.task_graph.tasks) == 5  # three real tasks and two shared endpoints
    result = HeftScheduler().schedule(network, batch.task_graph)
    times = batch.completion_times(result)
    assert times["a"] == max(
        result.get_scheduled_task(batch.task_name("a", t)).end for t in ("x", "y")
    )
    assert times["a"] < times["a:b"] == result.makespan


def test_ambiguous_separator(network):
    batch = WorkflowBatch(
        {
            "a:b": TaskGraph.create([("c", 1)], []),
            "a": TaskGraph.create([("b:c", 1)], []),
        }
    )
    assert batch.task_name("a:b", "c") != batch.task_name("a", "b:c")
    assert batch.completion_times(batch.schedule(network)) == {"a:b": 1, "a": 1}


def test_incomplete_or_unrelated_schedule(network, graph):
    batch = WorkflowBatch({"A": graph})
    with pytest.raises(ValueError, match="not in schedule"):
        batch.mean_flow_time(Schedule(batch.task_graph, network))
    with pytest.raises(ValueError, match="another task graph"):
        batch.completion_times(Schedule(graph, network))


@pytest.mark.parametrize("priority", [[], ["A"], ["B", "B"], ["A", "X"]])
def test_invalid_priority(network, graph, priority):
    with pytest.raises(ValueError, match="each workflow"):
        WorkflowBatch({"A": graph, "B": graph}).schedule(network, priority=priority)


@pytest.mark.parametrize(
    "baseline",
    [
        {},
        {"A": 0},
        {"A": -1},
        {"A": float("nan")},
        {"A": float("inf")},
        {"A": 1, "B": 2},
    ],
)
def test_invalid_baseline(network, graph, baseline):
    batch = WorkflowBatch({"A": graph})
    with pytest.raises(ValueError, match="baseline"):
        batch.max_slowdown(batch.schedule(network), baseline)


def test_invalid_inputs(network, graph):
    with pytest.raises(ValueError, match="at least one"):
        WorkflowBatch({})
    with pytest.raises(ValueError, match="no tasks"):
        WorkflowBatch({"A": TaskGraph.create([], [])})
    with pytest.raises(ValueError, match="Unknown"):
        WorkflowBatch({"A": graph}, node_constraints={("A", "z"): {"p"}})
    batch = WorkflowBatch({"A": graph}, node_constraints={("A", "x"): set()})
    with pytest.raises(ConstraintViolation):
        batch.schedule(network)


def test_priority_allows_gap_filling(network, graph):
    batch = WorkflowBatch(
        {"A": graph, "B": TaskGraph.create([("x", 1)], [])},
        node_constraints={("A", "x"): {"p"}, ("A", "y"): {"q"}, ("B", "x"): {"q"}},
    )
    result = batch.schedule(network, priority=["A", "B"])
    assert batch.completion_times(result) == {"A": 5, "B": 1}
