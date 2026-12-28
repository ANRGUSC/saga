"""Versioned array-only checkpoints for SAGA learning."""

import json
from pathlib import Path
import numpy as np
from .models.gcn import initialize, GCNModel


def save_model(model: GCNModel, path: str | Path) -> None:
    """Write the exact requested filename and training metadata."""
    with Path(path).open("wb") as f:
        np.savez(
            f,
            *model.params,
            version=1,
            processors=model.processors,
            metadata=json.dumps(model.metadata),
        )


def load_model(path: str | Path) -> GCNModel:
    """Read a checkpoint and verify the layer dimensions and values."""
    with np.load(path, allow_pickle=False) as f:
        if int(f["version"]) != 1:
            raise ValueError("Unsupported GCN checkpoint version")
        m = int(f["processors"])
        if m < 1 or f["arr_0"].shape != (2 * m + 2 * m * m, 32):
            raise ValueError("Invalid processor count")
        params = [f[f"arr_{j}"] for j in range(16)]
        for p, q in zip(params, initialize(m, np.random.default_rng(0))):
            if p.shape != q.shape or p.dtype != q.dtype or not np.isfinite(p).all():
                raise ValueError("Invalid GCN parameter")
        return GCNModel(m, params, json.loads(str(f["metadata"])))
