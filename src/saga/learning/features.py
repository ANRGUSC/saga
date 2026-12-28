"""Encode the task DAG as in Kiamari and Krishnamachari (GNNet 2022)."""

from dataclasses import dataclass
import networkx as nx
import numpy as np
from saga import Network, TaskGraph


@dataclass
class Features:
    """Task and edge features indexed in topological and processor order."""

    tasks: list[str]
    nodes: list[str]
    x: np.ndarray
    e: np.ndarray
    src: np.ndarray
    dst: np.ndarray


def encode(network: Network, task_graph: TaskGraph) -> Features:
    """Encode per-processor durations and ordered-pair transfer costs.

    Sort processors by speed and name. Scale both sets of times together,
    preserving relative costs. Missing links use a finite sentinel in the
    model only. The decoder uses actual link availability.
    """
    nodes = sorted(network.nodes, key=lambda v: (v.speed, v.name))
    if not nodes or any(not np.isfinite(v.speed) or v.speed <= 0 for v in nodes):
        raise ValueError("GCN requires finite positive processor speeds")
    names = [v.name for v in nodes]
    tasks = list(nx.lexicographical_topological_sort(task_graph.graph))
    idx = {v: i for i, v in enumerate(tasks)}
    edges = sorted(task_graph.dependencies, key=lambda e: (e.source, e.target))
    src = np.array([idx[e.source] for e in edges], dtype=int)
    dst = np.array([idx[e.target] for e in edges], dtype=int)
    w = np.array([task_graph.get_task(i).cost for i in tasks], dtype=float)
    d = np.array([e.size for e in edges], dtype=float)
    if not np.isfinite(w).all() or not np.isfinite(d).all():
        raise ValueError("Expected finite task and edge weights")
    rates = np.array(
        [
            network.get_edge(i, j).speed if i != j else np.inf
            for i in names
            for j in names
        ]
    )
    x = w[:, None] / np.array([v.speed for v in nodes])
    e = d[:, None] / np.where(rates > 0, rates, np.inf)
    scale = max(x.max(initial=0.0), e.max(initial=0.0)) or 1.0
    e[:, rates <= 0] = 2 * scale
    return Features(
        tasks, names, (x / scale).astype("f"), (e / scale).astype("f"), src, dst
    )
