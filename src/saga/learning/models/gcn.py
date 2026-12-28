"""Directed GCN adapted from doi:10.1145/3565473.3569185, section 4.

Edge states here use both endpoint states. Gather/scatter sums avoid
dense adjacency matrices and permit variable graph sizes in one batch.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


def initialize(m: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Initialize three width-32 layers and two classification heads."""
    params = []
    for a, b in [(m, m * m), (32, 32), (32, 32)]:
        for d in [2 * a + 2 * b, 2 * a + b]:
            params.extend(
                [
                    rng.normal(0, 0.65 / np.sqrt(d), (d, 32)).astype("f"),
                    np.zeros(32, "f"),
                ]
            )
    for _ in range(2):
        params.extend([rng.normal(0, 0.15, (32, m)).astype("f"), np.zeros(m, "f")])
    return params


def _sum(values, index, n):
    out = np.zeros((n, values.shape[1]), values.dtype)
    np.add.at(out, index, values)
    return out


def _neighbors(x, s, t):
    return _sum(x[s], t, len(x)) + _sum(x[t], s, len(x))


def forward(
    params: list[np.ndarray],
    x: np.ndarray,
    e: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    cache: list | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return task and outgoing-edge logits, optionally caching training states."""
    for j in range(0, 12, 4):
        b = np.concatenate(
            (x, _neighbors(x, s, t), _sum(e, t, len(x)), _sum(e, s, len(x))), axis=1
        )
        c = np.concatenate((e, x[s], x[t]), axis=1)
        x = b @ params[j] + params[j + 1]
        e = c @ params[j + 2] + params[j + 3]
        x = np.maximum(x, 0.01 * x)
        e = np.maximum(e, 0.01 * e)
        if cache is not None:
            cache.append((b, c, x, e))
    return x @ params[12] + params[13], e @ params[14] + params[15]


def backward(
    params: list[np.ndarray],
    cache: list,
    s: np.ndarray,
    t: np.ndarray,
    dx: np.ndarray,
    de: np.ndarray,
) -> list[np.ndarray]:
    """Differentiate both heads and all message passing layers."""
    grads = [np.empty_like(p) for p in params]

    def dense(j, u, v):
        grads[j] = u.T @ v
        grads[j + 1] = v.sum(0)
        return v @ params[j].T

    dx = dense(12, cache[-1][2], dx)
    de = dense(14, cache[-1][3], de)
    for j in (8, 4, 0):
        b, c, x, e = cache.pop()
        db = dense(j, b, dx * np.where(x >= 0, np.float32(1), np.float32(0.01)))
        dc = dense(j + 2, c, de * np.where(e >= 0, np.float32(1), np.float32(0.01)))
        if j:
            a, v, w, z = np.split(db, 4, axis=1)
            r, u, h = np.split(dc, 3, axis=1)
            dx = a + _neighbors(v, s, t) + _sum(u, s, len(a)) + _sum(h, t, len(a))
            de = r + w[t] + z[s]
    return grads


@dataclass
class GCNModel:
    """A trained model for a fixed processor count and arbitrary DAG sizes."""

    processors: int
    params: list[np.ndarray]
    metadata: dict[str, str]

    def save(self, path: str | Path) -> None:
        """Save a versioned NumPy checkpoint without pickled objects."""
        from ..checkpoints import save_model

        save_model(self, path)
