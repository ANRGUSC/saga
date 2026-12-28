"""Aggregate over seeds first. Match every ratio to the same test instance."""

import pandas as pd
import numpy as np

F = ["Random", "Fork", "Montage", "RIoT"]
K = ["HEFT", "Best72", "Descent", "Exact"]
B = ["HEFT", "CPOP", "Fastest"]


def read():
    d = pd.read_csv("timings.csv")
    keys = ["split", "target", "graph"]
    assert len(d) == 320 * 51 and d.groupby(keys).size().eq(51).all()
    assert not d.duplicated(keys + ["source", "teacher", "seed"]).any()
    assert d.ms.gt(0).all() and d["T"].gt(0).all()
    for baseline in B:
        ref = d[d.source == baseline].set_index(keys)["T"]
        d = d.join(ref.rename("base" + baseline), on=keys)
        d["rel" + baseline] = d["T"] / d["base" + baseline]
    d["gap"] = 100 * (d["T"] / d.opt - 1)
    d["group"] = np.where(d.seed == 0, d.source, "GCN-" + d.teacher)
    d["set"] = np.select(
        [d.seed == 0, d.source == d.target], ["base", "same"], default="cross"
    )
    return d


if __name__ == "__main__":
    d = read()
    cols = ["T", "ms", "relHEFT", "relCPOP", "relFastest", "fastest", "gap"]
    detailed = d.groupby(["split", "target", "source", "teacher"])[cols].mean()
    detailed.to_csv("cells.csv")
    avg = d.groupby(["split", "set", "group"])[cols].mean()
    avg.to_csv("summary.csv")
    print(avg.round(4).to_string())
    for split in ["test", "full"]:
        a = d[d.split == split]
        print(a.groupby(["target", "group"])[["T", "ms"]].mean().round(2).unstack())
        print(
            a[a.set == "cross"]
            .groupby(["target", "group"])
            .relHEFT.mean()
            .unstack()
            .round(3)
        )
        print(
            a[a.set == "cross"]
            .groupby(["seed", "group"])
            .relHEFT.mean()
            .unstack()
            .round(3)
        )
