"""Draw full Montage and RIoTBench workflows and bounded training instances."""

import random
import json
import networkx as nx
import numpy as np
from saga.schedulers.data import wfcommons as wf, riotbench as riot


def montage():
    g = wf.WorkflowGenerator(wf.recipes["montage"](num_tasks=60)).build_workflow()
    for i in g:
        t = g.nodes[i]["task"]
        g.nodes[i]["weight"] = t.runtime
        for j in g[i]:
            inputs = {f.file_id for f in g.nodes[j]["task"].input_files}
            g[i][j]["weight"] = sum(
                f.size for f in t.output_files if f.file_id in inputs
            )
    return g


def quantize(values, limit):
    a = np.log(np.maximum(values, 1e-9))
    return (
        np.rint(1 + (limit - 1) * (a - a.min()) / max(1e-9, np.ptp(a)))
        .astype(int)
        .tolist()
    )


def draw(family, seed, full):
    np.random.seed(seed)
    random.seed(seed)
    rng = random.Random(seed)
    if family == "Montage":
        g = montage()
        if not full:
            # Sample a connected induced subgraph before adding common terminals.
            nodes = {rng.choice(sorted(g))}
            while len(nodes) < 7:
                frontier = {
                    j for i in nodes for j in list(g[i]) + list(g.pred[i])
                } - nodes
                nodes.add(rng.choice(sorted(frontier)))
            g = g.subgraph(nodes).copy()
    else:
        func = (
            [
                riot.get_stats_task_graphs,
                riot.get_predict_task_graphs,
                riot.get_etl_task_graphs,
                riot.get_train_task_graphs,
            ][seed % 4]
            if full
            else riot.get_stats_task_graphs
        )
        g = func(1)[0].graph
    seq = list(nx.lexicographical_topological_sort(g))
    idx = {x: i for i, x in enumerate(seq)}
    edges = sorted(g.edges, key=lambda e: (idx[e[1]], idx[e[0]]))
    w = quantize([g.nodes[i]["weight"] for i in seq], 10)
    d = quantize([g[i][j]["weight"] for i, j in edges], 12)
    pred = [[] for i in seq]
    for (i, j), size in zip(edges, d):
        pred[idx[j]].append([idx[i], 2 * size])
    if family == "Montage":
        pred = (
            [[]]
            + [[[i + 1, s] for i, s in row] or [[0, 2]] for row in pred]
            + [[[idx[i] + 1, 2] for i in seq if not g[i]]]
        )
        w = [1] + w + [1]
    return pred, w


if __name__ == "__main__":
    import multiprocessing as mp

    keys = [
        (fam, seed, seed >= 40000)
        for fam in ("Montage", "RIoT")
        for seed in [
            *range(10000, 10256),
            *range(12000, 12032),
            *range(2000, 2040),
            *range(40000, 40040),
        ]
    ]
    with mp.Pool(5) as pool, open("workflows.jsonl", "w") as f:
        for (fam, seed, full), row in zip(keys, pool.starmap(draw, keys, chunksize=5)):
            print(json.dumps([fam, seed, row]), file=f)
