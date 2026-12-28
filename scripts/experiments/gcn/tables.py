"""Derive the paired table, confidence intervals and source/target matrices."""

from summarize import read, K
import numpy as np
import pandas as pd


def intervals(d):
    rng = np.random.default_rng(342)
    out = []
    for split in ["test", "full"]:
        for group in ["same", "cross"]:
            data = d[(d["set"] == group) & (d.split == split)]
            ratios = (
                data.groupby(["target", "graph", "teacher"]).relHEFT.mean().unstack()[K]
            )
            x = ratios.to_numpy().reshape(4, 40, 4)
            draws = np.mean(
                [r[rng.integers(0, 40, (5000, 40))].mean(1) for r in x], axis=0
            )
            for teacher, val, lo, hi in zip(
                K, x.mean((0, 1)), *np.quantile(draws, [0.025, 0.975], axis=0)
            ):
                out.append((split, group, teacher, val, lo, hi))
    return pd.DataFrame(
        out, columns=["split", "set", "teacher", "ratio", "lower", "upper"]
    )


if __name__ == "__main__":
    a = intervals(read())
    a.to_csv("intervals.csv", index=False)
    print(a.round(4).to_string(index=False))
