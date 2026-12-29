from pathlib import Path
from runpy import run_path
import pytest
from saga import ConstraintViolation, Network, TaskGraph, Schedule, ScheduledTask
from saga.schedulers import NSGAII
from saga.pareto import hypervolume_2d, coverage
from saga.objectives import makespan, cost


def test_metrics():
    points = [(1, 3), (2, 1), (3, 3), (1, 3)]
    assert hypervolume_2d(points, (4, 4)) == 7
    assert coverage([(1, 3)], points) == 0.5
    assert coverage([(0, 0)], points) == 1
    with pytest.raises(ValueError):
        hypervolume_2d(points, (2, 2))
    with pytest.raises(ValueError):
        coverage(points, [])


def test_nsga2_seed_and_constraints():
    net = Network.create([("a", 2), ("b", 1)], [("a", "b", 1)])
    g = TaskGraph.create([("x", 1), ("y", 2)], [("x", "y", 1)])
    solver = NSGAII(
        metrics=(makespan(), cost({"a": 6, "b": 1})),
        population=8,
        generations=3,
        seed=5,
    )
    expected = [(1.5, 9.0), (3.0, 3.0)]
    for _ in range(2):
        assert list(map(solver.point, solver.frontier(net, g))) == expected
    assert solver.schedule(net, g).makespan == 1.5
    s = Schedule(g, net, node_constraints={"y": {"a"}})
    s.add_task(ScheduledTask(name="x", node="b", start=0, end=1))
    result = solver.schedule(net, g, s, min_start_time=9)
    assert result.get_scheduled_task("y").start == 9
    assert not s.is_scheduled("y")
    with pytest.raises(ConstraintViolation):
        solver.frontier(net, g, node_constraints={"y": set()})
    with pytest.raises(ConstraintViolation):
        solver.frontier(
            Network.create([("a", 2), ("b", 1)], []),
            g,
            node_constraints={"x": {"a"}, "y": {"b"}},
        )
    assert solver.schedule(net, TaskGraph.create([], [])).makespan == 0


def test_comparison(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "scripts/examples/pareto"
    monkeypatch.syspath_prepend(str(folder))
    module = run_path(str(folder / "nsga2_demo.py"))
    rows = list(module["compare"]())
    assert rows[0][1:3] == (7, 1)
    assert rows[1][1] == 5
    assert all(0 < row[2] <= 1 and row[3] <= rows[0][3] + 1e-9 for row in rows)
