"""Record paired makespans and single-instance CPU latency, all policies."""

from generate import inputs, families, teachers, validate
from saga.schedulers import (
    GCNScheduler,
    HeftScheduler,
    CpopScheduler,
    FastestNodeScheduler,
)
from saga.schedulers.cpop import upward_rank, cpop_ranks
import csv
import json
import time
import gc
import random
import statistics


def run():
    methods = [
        (n, n, 0, cls())
        for n, cls in [
            ("HEFT", HeftScheduler),
            ("CPOP", CpopScheduler),
            ("Fastest", FastestNodeScheduler),
        ]
    ]
    for source in families:
        for k, teacher in enumerate(teachers):
            for seed in [17, 29, 43]:
                methods.append(
                    (
                        source,
                        teacher,
                        seed,
                        GCNScheduler.from_checkpoint(
                            f"weights/{source}-{k}-{seed}.npz"
                        ),
                    )
                )
    rng = random.Random(452)
    with open("timings.csv", "w") as out:
        writer = csv.writer(out)
        writer.writerow(
            "target split graph source teacher seed tasks T ms fastest opt".split()
        )
        for family, split, key, data, labels, times in map(
            json.loads, open("data.jsonl")
        ):
            if split not in ("test", "full"):
                continue
            n, g = inputs(data)
            _ = g.graph, n.graph, g.topological_sort()
            stat = {}
            values = {}
            for rep in range(4):
                for source, teacher, seed, solver in rng.sample(methods, len(methods)):
                    upward_rank.cache_clear()
                    cpop_ranks.cache_clear()
                    gc.disable()
                    start = time.process_time_ns()
                    s = solver.schedule(n, g)
                    elapsed = (time.process_time_ns() - start) * 1e-6
                    gc.enable()
                    a = validate(s, data)
                    if times:
                        assert s.makespan >= times[-1] - 1e-7
                    row = (source, teacher, seed)
                    value = (s.makespan, sum(v[0] == 3 for v in a.values()) / len(a))
                    assert values.setdefault(row, value) == value
                    if rep:
                        stat.setdefault(row, []).append(elapsed)
            for row, (T, fast) in values.items():
                writer.writerow(
                    [
                        family,
                        split,
                        key,
                        *row,
                        len(g.tasks),
                        T,
                        statistics.median(stat[row]),
                        fast,
                        times[-1] if times else "",
                    ]
                )
            out.flush()


if __name__ == "__main__":
    run()
