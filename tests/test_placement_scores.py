import itertools
import json

import pytest
from saga import Network, Schedule, ScheduledTask, TaskGraph
from saga.schedulers.parametric import ParametricScheduler
from saga.schedulers.parametric.components import (
    GreedyInsert,
    GreedyInsertCompareFuncs as Rule,
    ParametricSufferageScheduler,
    UpwardRanking,
    initial_priority_funcs,
)
from saga.schedulers.parametric.objectives import (
    cost,
    communication,
    device_energy,
    energy,
    peak_memory,
    register_objective,
)


@pytest.fixture
def problem():
    network = Network.create(nodes=[("a", 2), ("b", 1)], edges=[("a", "b", 2)])
    graph = TaskGraph.create(
        tasks=[("w", 1), ("x", 3), ("y", 2), ("z", 1)],
        dependencies=[("w", "x", 1), ("w", "y", 1), ("x", "z", 5), ("y", "z", 5)],
    )
    return network, graph


def placements(s):
    return sorted(
        (t.name, t.node, t.start, t.end) for _, tasks in s.items() for t in tasks
    )


LEGACY = {
    Rule.EFT: lambda s, c: c.end,
    Rule.EST: lambda s, c: c.start,
    Rule.Quickest: lambda s, c: c.end - c.start,
    Rule.Makespan: lambda s, c: s.makespan_if_added(c),
    Rule.Throughput: lambda s, c: s.bottleneck_if_added(c),
}


@pytest.mark.parametrize(
    "rule,priority,append,pin,sufferage",
    list(
        itertools.product(
            LEGACY, initial_priority_funcs, [False, True], [False, True], [False, True]
        )
    ),
)
def test_callable_matches_legacy_placement(
    problem, rule, priority, append, pin, sufferage
):
    def run(**kwargs):
        insert = GreedyInsert(append_only=append, critical_path=pin, **kwargs)
        base = ParametricScheduler(
            initial_priority=initial_priority_funcs[priority], insert_task=insert
        )
        scheduler = ParametricSufferageScheduler(scheduler=base) if sufferage else base
        return placements(scheduler.schedule(*problem))

    assert run(compare=rule) == run(score=LEGACY[rule])


def test_default_and_named_config(problem):
    assert json.loads(GreedyInsert().model_dump_json()) == {
        "compare": "EFT",
        "critical_path": False,
        "append_only": False,
    }

    @register_objective("test_prefer_b")
    def prefer_b(schedule, candidate):
        return float(candidate.node != "b")

    with pytest.raises(ValueError, match="duplicate"):
        register_objective("test_prefer_b")(prefer_b)
    for kwargs in [
        dict(score="test_prefer_b"),
        dict(score="cost", score_params={"rates": {"a": 4, "b": 1}}),
    ]:
        insert = GreedyInsert.model_validate_json(
            GreedyInsert(**kwargs).model_dump_json()
        )
        result = ParametricScheduler(
            initial_priority=UpwardRanking(), insert_task=insert
        ).schedule(*problem)
        assert result.get_scheduled_task("w").node == "b"


def test_constraints_ties_and_dry_run(problem):
    schedule = Schedule(problem[1], problem[0])
    visits = []

    def score(s, t):
        assert s is schedule
        visits.append(t.node)
        return 0

    insert = GreedyInsert(score=score)
    assert insert.call(*problem, schedule, "w", dry_run=True).node == "a"
    assert visits == ["a", "b"] and not schedule.is_scheduled("w")
    visits.clear()
    schedule.node_constraints = {"w": {"b"}}
    assert insert.call(*problem, schedule, "w").node == "b"
    assert visits == ["b"]


def test_accounting(problem):
    s = Schedule(problem[1], problem[0])
    GreedyInsert().call(*problem, s, "w", nodes=["a"])
    x = ScheduledTask(name="x", node="b", start=1, end=4)
    y = ScheduledTask(name="y", node="a", start=0.5, end=1.5)
    params = dict(power={"a": 4, "b": 2}, per_unit=0.25)
    assert communication(s, x) == 1 and communication(s, y) == 0
    assert energy(s, x, **params) == 6.5
    assert device_energy(s, x, device="a", **params) == 0.25
    assert device_energy(s, x, device="b", **params) == 6.25
    assert energy(s, y, **params) == device_energy(s, y, device="a", **params) == 4
    assert cost(s, x, rates={"b": 3}) == 9
    memory = {"w": 7, "x": 5, "y": 4}
    assert peak_memory(s, y, memory=memory) == 7  # w ends exactly at y's start
    s.add_task(x)
    assert peak_memory(s, y, memory=memory) == 9
    assert not s.is_scheduled("y")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(score="typo"),
        dict(score="cost"),
        dict(score_params={"rates": {}}),
        dict(score="communication", compare=Rule.Throughput),
        dict(score="communication", score_params={"extra": True}),
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        GreedyInsert(**kwargs)


def test_invalid_score_even_for_one_candidate(problem):
    with pytest.raises(ValueError, match="finite"):
        GreedyInsert(score=lambda s, c: float("nan")).call(
            *problem, Schedule(problem[1], problem[0]), "w", nodes=["a"]
        )


def test_tutorial_runs_in_fresh_process():
    from pathlib import Path
    import re
    import subprocess
    import sys

    path = (
        Path(__file__).resolve().parents[1]
        / "scripts/examples/placement_scores/README.md"
    )
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.S)
    assert len(blocks) == 6
    subprocess.run([sys.executable, "-c", "\n".join(blocks)], check=True)


def test_peak_memory_ignores_synthetic_source_and_sink(problem):
    network, _ = problem
    graph = TaskGraph.create(tasks=[("a", 1), ("b", 1)], dependencies=[])
    policy = GreedyInsert(
        score="peak_memory", score_params={"memory": {"a": 2, "b": 3}}
    )
    result = ParametricScheduler(
        initial_priority=UpwardRanking(), insert_task=policy
    ).schedule(network, graph)
    assert result.is_scheduled("a") and result.is_scheduled("b")
