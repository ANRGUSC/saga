"""Independent implementation of the five switches. Python 3.10+, no dependencies."""

import itertools
import random
from pathlib import Path

base = Path(__file__).resolve().parent
speeds = (1, 1.4, 1.8, 2.2)
machines = range(4)
rates = ((0, 2, 1, 3), (2, 0, 3, 1), (1, 3, 0, 2), (3, 1, 2, 0))
configs = list(itertools.product("AUC", "FSD", "IA", "01", "01"))


def instance(seed):
    rng = random.Random(seed)
    pred = [[]]
    for stage in range(8):
        root = 5 * stage
        pred.extend([[(root, rng.randint(1, 12))] for _ in range(4)])
        pred.append([(root + i, rng.randint(1, 12)) for i in range(1, 5)])
    return pred, [rng.randint(1, 10) for _ in pred]


def schedule(data, config):
    pred, w = data
    order, obj, policy, res, suf = config
    n = len(w)
    succ = [[] for _ in pred]
    for j, row in enumerate(pred):
        for i, d in row:
            succ[i].append((j, d))
    cp = set()
    priority = [0] * n
    if order != "A" or res == "1":
        avg = sum(1 / f for f in speeds) / 4
        transfer = sum(1 / rates[p][q] for p in machines for q in range(p)) / 10
        up = [0] * n
        down = [0] * n
        for i in reversed(range(n)):
            up[i] = w[i] * avg + max(
                (transfer * d + up[j] for j, d in succ[i]), default=0
            )
        if order == "U":
            priority = up
        if order == "C":
            for j in range(n):
                down[j] = max(
                    (down[i] + avg * w[i] + transfer * d for i, d in pred[j]), default=0
                )
            priority = [round(a + b, 10) for a, b in zip(up, down)]
        if res == "1":
            i = 0
            while True:
                cp.add(i)
                if not succ[i]:
                    break
                i = max(succ[i], key=lambda e: (transfer * e[1] + up[e[0]], -e[0]))[0]
    slots = [[] for _ in machines]
    placed = {}

    def choose(i):
        options = []
        for p in [3] if i in cp else machines:
            length = w[i] / speeds[p]
            t = 0
            for j, d in pred[i]:
                q, _, end = placed[j]
                t = max(t, end + (d / rates[q][p] if p != q else 0))
            row = slots[p]
            if policy == "A":
                if row:
                    t = max(t, row[-1][1])
            else:
                for a, b in row:
                    if t + length <= a:
                        break
                    t = max(t, b)
            cost = t + length if obj == "F" else t if obj == "S" else length
            options.append((cost, p, t, t + length))
        options.sort()
        gap = options[1][0] - options[0][0] if len(options) > 1 else float("inf")
        return gap, i, options[0][1:]

    ready = [0]
    missing = list(map(len, pred))
    while ready:
        ready.sort(key=lambda i: (-priority[i], i))
        gap, i, win = choose(ready[0])
        if suf == "1" and len(ready) > 1:
            alt = choose(ready[1])
            if alt[0] > gap:
                gap, i, win = alt
        placed[i] = win
        p, a, b = win
        slots[p].append((a, b))
        if policy == "I":
            slots[p].sort()
        ready.remove(i)
        for j, _ in succ[i]:
            missing[j] -= 1
            if missing[j] == 0:
                ready.append(j)
    return placed


def check(data, plan):
    pred, w = data
    assert set(plan) == set(range(len(w)))
    for i, (p, a, b) in plan.items():
        assert a >= 0 and abs(b - a - w[i] / speeds[p]) < 1e-8
        for j, d in pred[i]:
            q, _, end = plan[j]
            assert a + 1e-8 >= end + (d / rates[q][p] if p != q else 0)
    for p in machines:
        row = sorted((a, b) for q, a, b in plan.values() if p == q)
        assert all(b <= c + 1e-8 for (_, b), (c, _) in zip(row, row[1:]))
    return max(v[2] for v in plan.values())
