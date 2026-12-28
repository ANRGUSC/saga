"""Check split integrity and compare chronological search to enumeration."""

import itertools
import json
import random
import networkx as nx
import policies as c
from generate import exact, families


def exhaustive(data):
    pred, w = data
    g = nx.DiGraph()
    g.add_nodes_from(range(len(w)))
    g.add_edges_from((i, j) for j, row in enumerate(pred) for i, _ in row)
    best = float("inf")
    for order in nx.all_topological_sorts(g):
        for placement in itertools.product(range(4), repeat=len(w)):
            free = [0.0] * 4
            end = {}
            for i in order:
                p = placement[i]
                t = max(
                    [free[p]]
                    + [
                        end[j]
                        + (0 if p == placement[j] else size / c.rates[placement[j]][p])
                        for j, size in pred[i]
                    ]
                )
                end[i] = free[p] = t + w[i] / c.speeds[p]
            best = min(best, max(free))
    return best


if __name__ == "__main__":
    rows = list(map(json.loads, open("data.jsonl")))
    for f in families:
        seen = set()
        for split, count in [("train", 224), ("valid", 24), ("test", 40), ("full", 40)]:
            xs = [
                str(data) for name, s, _, data, *_ in rows if f == name and split == s
            ]
            assert len(xs) == count and not seen.intersection(xs)
            if split != "full":
                assert len(set(xs)) == count
            seen.update(xs)
    rng = random.Random(7)
    for i in range(24):
        w = [rng.randint(1, 10) for _ in range(5)]
        data = (
            [
                [(j, rng.randint(1, 24)) for j in range(k) if rng.random() < 0.55]
                for k in range(5)
            ],
            w,
        )
        assert abs(exhaustive(data) - c.check(data, exact(data))) < 1e-7
    print(
        "Splits disjoint. Exact solver agrees with exhaustive enumeration on 24 five-task DAGs."
    )
