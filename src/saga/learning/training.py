"""Supervised learning of assignments from a SAGA scheduler."""

from typing import Iterable
import numpy as np
from saga import Network, Scheduler, TaskGraph
from .models.gcn import forward, backward, initialize, GCNModel
from .datasets import Example, batch, label_dataset


def _ce(logits, y):
    if not len(y):
        return 0.0, np.zeros_like(logits)
    z = logits - logits.max(axis=1, keepdims=True)
    r = np.arange(len(y))
    p = np.exp(z)
    s = p.sum(axis=1)
    loss = (np.log(s) - z[r, y]).mean()
    p /= s[:, None]
    p[r, y] -= 1
    return float(loss), p / len(y)


def fit_gcn(
    examples: list[Example],
    *,
    validation: list[Example] | None = None,
    epochs: int = 50,
    seed: int = 0,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    patience: int = 7,
    teacher_name: str = "provided labels",
) -> GCNModel:
    """Fit a GCN with Adam and optional early stopping on validation loss.

    Each minibatch minimizes the sum of mean task and source-edge cross
    entropies. Without a validation set, return the last epoch.
    """
    if (
        not examples
        or min(epochs, batch_size, patience) < 1
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Provide examples and positive training settings")
    count = len(examples[0].features.nodes)
    for row in examples + (validation or []):
        if count != len(row.features.nodes) or not row.features.tasks:
            raise ValueError("Examples must have tasks and a common processor count")
        if (
            row.labels.shape != (len(row.features.tasks),)
            or row.labels.dtype.kind not in "iu"
            or np.any((row.labels < 0) | (row.labels >= count))
        ):
            raise ValueError("Invalid task labels")
    rng = np.random.default_rng(seed)
    params = initialize(count, rng)
    m = [np.zeros_like(p) for p in params]
    v = [a.copy() for a in m]
    best = float("inf")
    step = 0
    at = 0
    weights = []
    val = batch(validation) if validation else None
    for epoch in range(epochs):
        order = rng.permutation(len(examples))
        for pos in range(0, len(order), batch_size):
            step += 1
            x, e, s, t, y = batch([examples[i] for i in order[pos : pos + batch_size]])
            cache: list = []
            a, b = forward(params, x, e, s, t, cache)
            _, dx = _ce(a, y)
            _, de = _ce(b, y[s])
            grads = backward(params, cache, s, t, dx, de)
            alpha = learning_rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for j, g in enumerate(grads):
                m[j] *= 0.9
                m[j] += 0.1 * g
                v[j] *= 0.999
                v[j] += 0.001 * g * g
                params[j] -= alpha * m[j] / (np.sqrt(v[j]) + 1e-8)
        if val is not None:
            x, e, s, t, y = val
            a, b = forward(params, x, e, s, t)
            loss = _ce(a, y)[0] + _ce(b, y[s])[0]
            if not np.isfinite(loss):
                raise ValueError("Nonfinite validation loss")
            if loss < best - 1e-5:
                best = loss
                at = epoch
                weights = [p.copy() for p in params]
            if epoch - at >= patience:
                break
        else:
            weights = params
            at = epoch
    return GCNModel(
        count,
        weights,
        dict(
            teacher=teacher_name,
            seed=str(seed),
            epoch=str(at + 1),
            examples=str(len(examples)),
        ),
    )


def train_gcn(
    dataset: Iterable[tuple[Network, TaskGraph]],
    teacher: Scheduler,
    *,
    epochs: int = 50,
    seed: int = 0,
    validation: Iterable[tuple[Network, TaskGraph]] | None = None,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    patience: int = 7,
) -> GCNModel:
    """Label network/graph pairs with a teacher and train an assignment model."""
    return fit_gcn(
        label_dataset(dataset, teacher),
        validation=label_dataset(validation, teacher)
        if validation is not None
        else None,
        epochs=epochs,
        seed=seed,
        batch_size=batch_size,
        learning_rate=learning_rate,
        patience=patience,
        teacher_name=teacher.name,
    )
