import pytest
from saga import Network, Schedule, ScheduledTask, TaskGraph
from saga import objectives as o


def test_import_objectives_before_schedulers():
    import subprocess, sys

    subprocess.run(
        [sys.executable, "-c", "import saga.objectives; import saga.schedulers"],
        check=True,
    )


def test_metrics_and_insertion():
    n = Network.create(nodes=[("a", 1), ("b", 1)], edges=[("a", "b", 1)])
    g = TaskGraph.create(tasks=[("x", 1), ("y", 2)], dependencies=[("x", "y", 3)])
    s = Schedule(g, n)
    x = ScheduledTask(name="x", node="a", start=0, end=1)
    y = ScheduledTask(name="y", node="b", start=4, end=6)
    assert o.throughput()(s) == 0
    s.add_task(x)
    failure = o.reliability_loss({("x", "a"): 0.8, ("y", "b"): 0.9})
    assert failure.score_placement(s, y) == pytest.approx(0.28)
    assert not s.is_scheduled("y")
    s.add_task(y)
    power = {"a": 2, "b": 3}
    for obj, value in [
        (o.makespan(), 6),
        (o.throughput(), 3),
        (o.cost(power), 8),
        (o.energy(power, 1), 14),
        (o.device_energy("a", power, 1), 5),
        (o.communication(), 3),
        (o.peak_memory({"x": 3, "y": 4}), 4),
        (failure, 0.28),
    ]:
        assert obj(s) == pytest.approx(value)
    with pytest.raises(ValueError):
        o.reliability_loss({("x", "a"): 2, ("y", "b"): 1})(s)
    with pytest.raises(ValueError):
        o.Objective(lambda s: float("nan"))(s)
