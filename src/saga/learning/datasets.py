"""Prepare supervised task assignments once for repeated training."""

from dataclasses import dataclass
from typing import Iterable
import numpy as np
from saga import Network, TaskGraph, Scheduler
from .features import Features, encode


@dataclass
class Example:
    """One graph and a processor index per task."""

    features: Features
    labels: np.ndarray


def label_dataset(
    dataset: Iterable[tuple[Network, TaskGraph]], teacher: Scheduler
) -> list[Example]:
    """Obtain task labels from any SAGA teacher on each input pair."""
    out = []
    for network, graph in dataset:
        f = encode(network, graph)
        policy = teacher.schedule(network, graph)
        ids = {v: i for i, v in enumerate(f.nodes)}
        out.append(
            Example(
                f,
                np.array(
                    [ids[policy.get_scheduled_task(k).node] for k in f.tasks], dtype=int
                ),
            )
        )
    return out


def batch(rows: list[Example]) -> tuple[np.ndarray, ...]:
    """Combine graphs as a disjoint union without cross-graph edges."""
    fs = [r.features for r in rows]
    offsets = np.cumsum([0] + [len(f.tasks) for f in fs[:-1]])
    return (
        np.concatenate([f.x for f in fs]),
        np.concatenate([f.e for f in fs]),
        np.concatenate([f.src + i for i, f in zip(offsets, fs)]),
        np.concatenate([f.dst + i for i, f in zip(offsets, fs)]),
        np.concatenate([r.labels for r in rows]),
    )
