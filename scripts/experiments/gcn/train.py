"""Train one policy per source, teacher and independent initialization."""

from generate import inputs, families, teachers
from saga.learning import Example, fit_gcn
from saga.learning.features import encode
import numpy as np
import multiprocessing as mp
import json
import time
import pathlib


def train(args):
    family, k, seed = args
    start = time.time()

    def examples(split):
        return [Example(x, np.array(y[k])) for x, y in rows[family, split]]

    model = fit_gcn(
        examples("train"),
        validation=examples("valid"),
        seed=seed,
        teacher_name=teachers[k],
    )
    model.metadata["source"] = family
    model.save(f"weights/{family}-{k}-{seed}.npz")
    print(
        family,
        k,
        seed,
        model.metadata["epoch"],
        round(time.time() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    pathlib.Path("weights").mkdir(exist_ok=True)
    rows = {}
    for family, split, _, data, y, _ in map(json.loads, open("data.jsonl")):
        if split not in ("train", "valid"):
            continue
        f = encode(*inputs(data))
        assert f.tasks == sorted(f.tasks) and f.nodes == list("0123")
        rows.setdefault((family, split), []).append((f, y))
    with mp.get_context("fork").Pool(6) as pool:
        pool.map(
            train,
            [(f, k, s) for s in [17, 29, 43] for f in families for k in range(4)],
            chunksize=1,
        )
