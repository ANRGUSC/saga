"""Generate fixed-network benchmark splits and four assignment teachers."""

import random
import ctypes
import json
import multiprocessing as mp
import numpy as np
import policies as c
from saga import TaskGraph, Network
from saga.schedulers import HeftScheduler
from saga.schedulers.cpop import upward_rank

families = ["Random", "Fork", "Montage", "RIoT"]
teachers = ["HEFT", "Best72", "Descent", "Exact"]


def inputs(data):
    pred, w = data
    g = TaskGraph.create(
        [(f"{i:03}", v) for i, v in enumerate(w)],
        [(f"{i:03}", f"{j:03}", d) for j, row in enumerate(pred) for i, d in row],
    )
    n = Network.create(
        [(str(i), v) for i, v in enumerate(c.speeds)],
        [(str(i), str(j), c.rates[i][j]) for i in range(4) for j in range(i)],
    )
    assert len(g.tasks) == len(w)
    return n, g


def validate(s, data):
    a = {int(k.name): (int(k.node), k.start, k.end) for _, ts in s.items() for k in ts}
    assert len(a) == sum(len(ts) for _, ts in s.items()) == len(data[1])
    c.check(data, a)
    return a


def synth(family, seed, full):
    rng = random.Random(seed)
    pred = [[]]
    if family == "Fork":
        if full:
            rows, w = c.instance(seed)
            return [[(i, 2 * d) for i, d in row] for row in rows], w
        for k in [0, 4]:
            pred.extend([[(k, 2 * rng.randint(1, 12))] for _ in range(3)])
            pred.append([(i, 2 * rng.randint(1, 12)) for i in range(k + 1, k + 4)])
    else:
        m = 41 if full else 9
        for j in range(1, m - 1):
            u = [i for i in range(j) if rng.random() < 2 / (m**0.5 + 3)] or [
                rng.randrange(j)
            ]
            pred.append([(i, 2 * rng.randint(1, 12)) for i in u])
        nonterminal = {i for row in pred for i, d in row}
        pred.append(
            [(i, 2 * rng.randint(1, 12)) for i in range(m - 1) if i not in nonterminal]
        )
    return pred, [rng.randint(1, 10) for _ in pred]


def exact(data):
    pred, w = data
    n = len(w)
    assert n <= 12 and all(v > 0 for v in w)
    d = np.zeros((n, n), np.int32)
    for i, row in enumerate(pred):
        for j, a in row:
            assert j < i and a > 0
            d[i, j] = a
    x = np.zeros(n, np.int32)
    t = x.copy()
    w = np.array(w, np.int32)
    fn = ctypes.CDLL("./exact.so").solve
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
    z = fn(n, *[a.ctypes.data for a in (w, d, x, t)])
    p = {
        i: (int(x[i]), t[i] / 1386, t[i] / 1386 + w[i] / c.speeds[x[i]])
        for i in range(n)
    }
    assert abs(c.check(data, p) - z / 1386) < 1e-7
    return p


def descend(data, initial):
    pred, w = data
    order = sorted(initial, key=lambda i: (initial[i][1], i))

    def decode(x):
        free = [0.0] * 4
        out = {}
        for i in order:
            p = x[i]
            s = free[p]
            for j, d in pred[i]:
                s = max(s, out[j][2] + (d / c.rates[x[j]][p] if p != x[j] else 0))
            free[p] = s + w[i] / c.speeds[p]
            out[i] = p, s, free[p]
        return max(free), out

    x = [initial[i][0] for i in range(len(w))]
    while True:
        v, plan = decode(x)
        best = x
        for i in range(len(w)):
            for p in range(4):
                if x[i] == p:
                    continue
                y = x.copy()
                y[i] = p
                u, _ = decode(y)
                if u < v - 1e-9:
                    v, best = u, y
        if best is x:
            return plan
        x = best


def label(row):
    family, split, seed, data = row
    if split == "full":
        return [*row, [], []]
    n, g = inputs(data)
    h = validate(HeftScheduler().schedule(n, g), data)
    upward_rank.cache_clear()
    best = min(
        (c.schedule(data, conf) for conf in c.configs),
        key=lambda p: max(a[2] for a in p.values()),
    )
    plans = [h, best, descend(data, h), exact(data)]
    T = [float(c.check(data, p)) for p in plans]
    assert min(T) >= T[-1] - 1e-7
    return [*row, [[p[i][0] for i in range(len(p))] for p in plans], T]


if __name__ == "__main__":
    rows = []
    draws = {(f, s): data for f, s, data in map(json.loads, open("workflows.jsonl"))}
    for f in families:
        seen = set()
        for split, start, count in [
            ("test", 2000, 40),
            ("valid", 12000, 24),
            ("train", 10000, 224),
            ("full", 40000, 40),
        ]:
            s = start
            added = 0
            while added < count:
                data = (
                    draws[f, s] if f in families[2:] else synth(f, s, split == "full")
                )
                if split == "full" or str(data) not in seen:
                    rows.append((f, split, s, data))
                    added += 1
                    seen.add(str(data))
                s += 1
            print(f, split, s, flush=True)
    with mp.Pool(5) as pool, open("data.jsonl", "w") as out:
        for row in pool.imap(label, rows, chunksize=5):
            print(json.dumps(row), file=out)
