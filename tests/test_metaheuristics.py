import random

import pytest
from saga import EPS, Network, Schedule, ScheduledTask, TaskGraph, ConstraintViolation
from saga.schedulers import (
    SteepestDescentScheduler,
    GeneticScheduler,
    ParticleSwarmScheduler,
    SimulatedAnnealingScheduler,
)
from saga.schedulers._population import _solve


@pytest.fixture(
    params=[
        SteepestDescentScheduler,
        GeneticScheduler,
        ParticleSwarmScheduler,
        SimulatedAnnealingScheduler,
    ]
)
def solver(request):
    if request.param is SteepestDescentScheduler:
        return request.param()
    return request.param(seed=5, evaluations=256)


def diamond():
    return TaskGraph.create(
        [("a", 1), ("b", 3), ("c", 2), ("d", 1)],
        [("a", "b", 1), ("a", "c", 1), ("b", "d", 5), ("c", "d", 5)],
    )


def validate(out):
    g = out.task_graph
    assert len(g.tasks) == sum(len(v) for _, v in out.items())
    for t in g.tasks:
        s = out.get_scheduled_task(t.name)
        assert s.start >= 0
        assert s.end - s.start == pytest.approx(
            t.cost / out.network.get_node(s.node).speed
        )
        for e in g.in_edges(t):
            a = out.get_scheduled_task(e.source)
            assert (
                a.end + e.size / out.network.get_edge(a.node, s.node).speed
                <= s.start + EPS
            )
    for _, row in out.items():
        assert all(a.end <= b.start + EPS for a, b in zip(row, row[1:]))


def test_known_improvement(solver):
    net = Network.create(
        [("0", 1), ("1", 2), ("2", 2)], [("0", "1", 2), ("0", "2", 2), ("1", "2", 1)]
    )
    g = diamond()
    state = random.getstate()
    result = solver.schedule(net, g)
    validate(result)
    # The optimum is 3.5. The initial HEFT schedule has length 6.
    assert 3.5 - EPS <= result.makespan < 6 - EPS
    assert result.mapping == solver.schedule(net, g).mapping
    assert random.getstate() == state


def test_partial(solver):
    net = Network.create([("x", 2), ("y", 1)], [("x", "y", 3)])
    g = diamond()
    out = Schedule(g, net, node_constraints={"b": {"y"}})
    a = ScheduledTask(name="a", node="x", start=0, end=0.5)
    out.add_task(a)
    assert solver.schedule(net, g, out, min_start_time=4) is out
    validate(out)
    assert out.get_scheduled_task("a") == a
    assert out.get_scheduled_task("b").node == "y"
    assert all(out.get_scheduled_task(t).start >= 4 for t in "bcd")
    assert solver.schedule(net, g, out).mapping == out.mapping


def test_degenerate(solver):
    net = Network.create([("x", 2)], [])
    assert solver.schedule(net, TaskGraph.create([], [])).makespan == 0
    g = TaskGraph.create([("a", 0), ("b", 1), ("c", 0)], [("a", "b"), ("b", "c")])
    result = solver.schedule(net, g)
    validate(result)
    assert result.makespan == 0.5
    with pytest.raises(ConstraintViolation):
        solver.schedule(net, g, Schedule(g, net, node_constraints={"b": set()}))
    sparse = Network.create([("x", 2), ("y", 1)], [])
    validate(solver.schedule(sparse, diamond()))


@pytest.mark.parametrize("method", ["annealing", "genetic", "swarm"])
@pytest.mark.parametrize("budget", [1, 2, 16, 17, 100])
def test_budget(method, budget):
    seen = []

    def cost(x):
        seen.append(x)
        assert x[0] == 0 and 0 <= x[1] < 3
        return 1 + sum(x)

    answer = _solve(method, (0, 2), (1, 3), cost, budget, 7, EPS)
    assert len(seen) == budget + 1
    assert sum(answer) == min(map(sum, seen))


def test_steepest_full_pass_and_local_optimum():
    # First improvement would take 10. Best improvement must take 01 first.
    values = {(0, 0): 10, (1, 0): 9, (0, 1): 5, (1, 1): 3}
    seen = []

    def cost(x):
        seen.append(x)
        return values[x]

    result = SteepestDescentScheduler()._optimize((0, 0), (2, 2), cost)
    assert result == (1, 1)
    assert seen == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 0), (0, 1), (1, 0)]


def test_steepest_rejects_tiny_improvement():
    assert SteepestDescentScheduler()._optimize(
        (0,), (2,), lambda x: 1 - x[0] * EPS / 2
    ) == (0,)


def test_objective_changes_assignment_even_with_zero_initial_cost(solver):
    net = Network.create([("x", 2), ("y", 1)], [("x", "y", 1)])
    graph = TaskGraph.create([("a", 2)], [])

    def metric(s):
        return -float(s.get_scheduled_task("a").node == "y")

    assert solver.schedule(net, graph).makespan == 1
    solver.objective = metric
    assert solver.schedule(net, graph).makespan == 2


def test_full_objective_isolated_and_default_equivalent(solver):
    from saga.objectives import makespan

    net = Network.create([("x", 2), ("y", 1)], [("x", "y", 1)])
    g = diamond()
    baseline = solver.schedule(net, g)
    solver.objective = makespan()
    assert solver.schedule(net, g).mapping == baseline.mapping
    partial = Schedule(g, net, node_constraints={"b": {"y"}})

    def objective(trial):
        assert not partial.is_scheduled("d")
        assert trial.get_scheduled_task("b").node == "y"
        return trial.makespan

    solver.objective = objective
    validate(solver.schedule(net, g, partial))
    solver.objective = lambda s: float("nan")
    with pytest.raises(ValueError, match="finite"):
        solver.schedule(net, g)


def test_cross_objective_tutorial():
    from pathlib import Path
    from runpy import run_path

    compare = run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "scripts/examples/search_objectives/main.py"
        )
    )["compare"]
    rows = list(compare())
    assert len(rows) == 16
    for _, target, values in rows:
        if target == "joules":
            assert values["joules"] == pytest.approx(6)
