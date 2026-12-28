"""GCN learner, checkpoint and end-to-end scheduler tests."""

import numpy as np
import pytest
from saga import Network, TaskGraph, Schedule, ConstraintViolation
from saga.schedulers import GCNScheduler, HeftScheduler
from saga.learning import train_gcn, load_model, fit_gcn, label_dataset
from saga.learning.features import encode
from saga.learning.models.gcn import forward, backward, initialize
from saga.learning.training import _ce
from saga.utils.random_graphs import (
    get_network,
    get_chain_dag,
    get_fork_dag,
    get_diamond_dag,
)


def sample():
    n = Network.create([("a", 1), ("b", 2)], [("a", "b", 3)])
    g = TaskGraph.create([("x", 4), ("y", 2)], [("x", "y", 6)])
    return n, g


def test_features():
    n, g = sample()
    f = encode(n, g)
    np.testing.assert_allclose(f.x, [[1, 0.5], [0.5, 0.25]])
    np.testing.assert_allclose(f.e, [[0, 0.5, 0.5, 0]])


@pytest.mark.parametrize("make", [get_chain_dag, get_fork_dag, get_diamond_dag])
def test_shapes_and_replay(make, tmp_path):
    n = get_network(4)
    g = make()
    ds = [(n, get_chain_dag()), (n, g)]
    m = train_gcn(ds, HeftScheduler(), epochs=2, validation=ds)
    p = tmp_path / "model.npz"
    m.save(p)
    out = GCNScheduler.from_checkpoint(p).schedule(n, g)
    assert out.mapping == GCNScheduler(model=m).schedule(n, g).mapping
    assert len(g.tasks) == sum(len(ts) for _, ts in out.items())
    for d in g.dependencies:
        u, v = out.get_scheduled_task(d.source), out.get_scheduled_task(d.target)
        assert v.start + 1e-9 >= u.end + d.size / n.get_edge(u.node, v.node).speed


def test_constraints_and_partial():
    n, g = sample()
    model = train_gcn([(n, g)], HeftScheduler(), epochs=2)
    solver = GCNScheduler(model=model)
    s = solver.schedule(n, g, node_constraints={"x": {"a"}, "y": {"b"}})
    x = s.get_scheduled_task("x")
    assert x.node == "a" and s.get_scheduled_task("y").start == 6
    p = Schedule(g, n, mapping={"a": [x], "b": []}, node_constraints={"y": {"b"}})
    assert solver.schedule(n, g, p, 12) is p
    assert p.get_scheduled_task("x") == x and p.get_scheduled_task("y").start == 12
    with pytest.raises(ConstraintViolation):
        solver.schedule(n, g, node_constraints={"y": set()})
    with pytest.raises(ValueError, match="processors"):
        solver.schedule(get_network(3), g)


def test_singleton_and_empty():
    n = Network.create([("a", 1)], [])
    g = TaskGraph.create([("T", 0)], [])
    out = GCNScheduler(model=train_gcn([(n, g)], HeftScheduler(), epochs=1))
    assert out.schedule(n, g).get_scheduled_task("T").end == 0
    assert out.schedule(n, TaskGraph.create([], [])).makespan == 0


def test_invalid_training_and_checkpoint(tmp_path):
    n, g = sample()
    with pytest.raises(ValueError):
        train_gcn([], HeftScheduler())
    rows = label_dataset([(n, g)], HeftScheduler())
    rows[0].labels[1] = 10
    with pytest.raises(ValueError):
        fit_gcn(rows)
    p = tmp_path / "bad.npz"
    np.savez(p, version=5)
    with pytest.raises(ValueError):
        load_model(p)


def test_gradient():
    rng = np.random.default_rng(70)
    params = [p.astype(float) for p in initialize(3, rng)]
    x, e = rng.random((4, 3)), rng.random((4, 9))
    s, t = np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3])
    y = np.array([2, 0, 1, 1])

    def evaluate(cache=None):
        a, b = forward(params, x, e, s, t, cache)
        u, dx = _ce(a, y)
        v, de = _ce(b, y[s])
        return u + v, dx, de

    cache = []
    _, dx, de = evaluate(cache)
    for j, grad in enumerate(backward(params, cache, s, t, dx, de)):
        a = params[j]
        z = rng.normal(size=a.shape)
        z /= np.linalg.norm(z)
        params[j] = a + 1e-7 * z
        plus = evaluate()[0]
        params[j] = a - 1e-7 * z
        minus = evaluate()[0]
        params[j] = a
        assert abs((plus - minus) / 2e-7 - (grad * z).sum()) < 1e-6
