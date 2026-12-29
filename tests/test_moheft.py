from pathlib import Path
from runpy import run_path
import pytest
from saga import ConstraintViolation
from saga.schedulers import MOHEFT
from saga.pareto_search import rank_and_distance


def test_fronts_and_distance():
    ranks = rank_and_distance([(0, 2), (1, 1), (2, 0), (2, 2), (3, 3)])
    assert [r for r, d in ranks] == [0, 0, 0, 1, 2]
    assert ranks[0] == ranks[2] < ranks[1]


def test_fork_join(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "scripts/examples/pareto"
    monkeypatch.syspath_prepend(str(folder))
    demo = run_path(str(folder / "moheft_demo.py"))
    net, g, metrics = demo["instance"]()
    full = MOHEFT(metrics=metrics, width=81)
    plans = full.frontier(net, g)
    exact = full.witnesses(list(demo["enumerate_plans"]()))
    assert list(map(full.point, plans)) == list(map(full.point, exact))
    assert len(plans) == 7
    small = MOHEFT(metrics=metrics, width=3)
    pinned = small.frontier(net, g, node_constraints={"3": {"2"}})
    assert 1 <= len(pinned) <= 3 and all(
        p.get_scheduled_task("3").node == "2" for p in pinned
    )
    with pytest.raises(ConstraintViolation):
        small.frontier(net, g, node_constraints={"3": set()})
    with pytest.raises(ValueError):
        MOHEFT(metrics=metrics, width=0)
    assert len(demo["compare"]().collections) == 5


def test_sparse_network_keeps_local_routes():
    from saga import Network, TaskGraph
    from saga.objectives import communication, makespan

    net = Network.create([("a", 1), ("b", 2)], [])
    g = TaskGraph.create([("x", 1), ("y", 1)], [("x", "y", 1)])
    solver = MOHEFT(metrics=(makespan(), communication()))
    assert solver.schedule(net, g).makespan == 1
    with pytest.raises(ConstraintViolation):
        solver.frontier(net, g, node_constraints={"x": {"a"}, "y": {"b"}})
