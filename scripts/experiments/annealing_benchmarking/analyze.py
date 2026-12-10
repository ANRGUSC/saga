"""Analyze the parameter-annealing experiment.

For every instance, HEFT and CPoP each contribute one makespan and ParameterAnnealing
contributes a distribution (one makespan per sample). Per dataset we compare the
annealing mean +/- standard deviation with the HEFT and CPoP makespans.

Outputs (in ``outputdir``):
    per_instance.csv                 per-instance annealing mean/std and HEFT/CPoP makespans
    summary.csv / summary.md         per-dataset aggregates (raw and normalized to HEFT)
    makespan_comparison.{pdf,png}    raw makespans per dataset
    normalized_comparison.{pdf,png}  makespans divided by HEFT's makespan per instance
"""

import logging
import pathlib
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import outputdir, resultsdir

DATASET_ORDER = [
    "in_trees", "out_trees", "chains",
    "blast", "bwa", "cycles", "epigenomics",
    "genome", "montage", "seismology", "soykb",
    "srasearch",
    "etl", "predict", "stats", "train",
]

ANNEALING = "ParameterAnnealing"
COLORS = {"HEFT": "#8a8a8a", "CPoP": "#c97b2a", ANNEALING: "#1f4e79"}


def load_data(resultsdir: pathlib.Path, glob: Optional[str] = None) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(resultsdir.glob(glob or "*.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def dataset_key(name: str) -> int:
    return DATASET_ORDER.index(name) if name in DATASET_ORDER else len(DATASET_ORDER)


def per_instance_table(data: pd.DataFrame) -> pd.DataFrame:
    """One row per instance: HEFT, CPoP, and annealing mean/std (raw and HEFT-normalized)."""
    keys = ["Dataset", "Instance"]
    baselines = (
        data[data["Scheduler"].isin(["HEFT", "CPoP"])]
        .groupby(keys + ["Scheduler"])["Makespan"]
        .first()
        .unstack("Scheduler")
        .rename(columns={"HEFT": "heft", "CPoP": "cpop"})
    )
    annealing = data[data["Scheduler"] == ANNEALING].copy()
    stats = annealing.groupby(keys)["Makespan"].agg(
        samples="size", annealing_mean="mean", annealing_std="std"
    )
    table = baselines.join(stats, how="inner").reset_index()
    table["annealing_std"] = table["annealing_std"].fillna(0.0)
    table["annealing_mean_norm"] = table["annealing_mean"] / table["heft"]
    table["annealing_std_norm"] = table["annealing_std"] / table["heft"]
    table["cpop_norm"] = table["cpop"] / table["heft"]
    return table


def per_dataset_summary(instances: pd.DataFrame) -> pd.DataFrame:
    grouped = instances.groupby("Dataset")
    summary = grouped.agg(
        instances=("Instance", "size"),
        heft=("heft", "mean"),
        cpop=("cpop", "mean"),
        annealing_mean=("annealing_mean", "mean"),
        annealing_std=("annealing_std", "mean"),
        cpop_norm=("cpop_norm", "mean"),
        annealing_mean_norm=("annealing_mean_norm", "mean"),
        annealing_std_norm=("annealing_std_norm", "mean"),
    ).reset_index()
    summary["_order"] = summary["Dataset"].map(dataset_key)
    return summary.sort_values("_order").drop(columns="_order")


RAW_CAPTION = (
    "Mean makespan per dataset, averaged over instances. The annealing error bar is the "
    "standard deviation of its 100 samples on each instance, averaged over the dataset's "
    "instances. HEFT and CPoP are deterministic, so they have no error bar."
)
NORM_CAPTION = (
    "Makespan divided by HEFT's makespan on the same instance, then averaged over "
    "instances (HEFT is therefore 1 by definition). The annealing error bar is the "
    "per-instance sample standard deviation of the normalized makespan, averaged over "
    "instances. Values below 1 beat HEFT."
)


def _grouped_bars(summary, heft, cpop, mean, std, ylabel, caption, outputdir, stem,
                  baseline_line=None):
    datasets = list(summary["Dataset"])
    x = np.arange(len(datasets))
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(datasets)), 4.8))
    ax.bar(x - width, heft, width, label="HEFT", color=COLORS["HEFT"])
    ax.bar(x, cpop, width, label="CPoP", color=COLORS["CPoP"])
    ax.bar(x + width, mean, width, yerr=std, capsize=4,
           label="Parameter annealing (mean ± std)", color=COLORS[ANNEALING],
           error_kw={"ecolor": "black", "linewidth": 1})
    if baseline_line is not None:
        ax.axhline(baseline_line, color="#777777", linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.text(0.01, -0.02, caption, ha="left", va="top", wrap=True, fontsize=10,
             color="#52514e")
    for ext in ("pdf", "png"):
        fig.savefig(outputdir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_comparisons(summary: pd.DataFrame, outputdir: pathlib.Path):
    _grouped_bars(
        summary, summary["heft"], summary["cpop"],
        summary["annealing_mean"], summary["annealing_std"],
        "mean makespan", RAW_CAPTION, outputdir, "makespan_comparison",
    )
    _grouped_bars(
        summary, np.ones(len(summary)), summary["cpop_norm"],
        summary["annealing_mean_norm"], summary["annealing_std_norm"],
        "makespan / HEFT makespan", NORM_CAPTION, outputdir, "normalized_comparison",
        baseline_line=1.0,
    )


def to_markdown(df: pd.DataFrame) -> str:
    cells = [
        [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        for row in df.itertuples(index=False)
    ]
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(" --- " for _ in df.columns) + "|"
    return "\n".join([header, sep] + ["| " + " | ".join(r) + " |" for r in cells])


def run_analysis(
    resultsdir: pathlib.Path,
    outputdir: pathlib.Path,
    glob: Optional[str] = None,
) -> None:
    outputdir.mkdir(parents=True, exist_ok=True)
    data = load_data(resultsdir, glob)
    if data.empty:
        logging.info("No data found. Skipping.")
        return

    instances = per_instance_table(data)
    if instances.empty:
        logging.info("No instances with HEFT, CPoP and annealing results. Skipping.")
        return
    summary = per_dataset_summary(instances)

    instances.to_csv(outputdir / "per_instance.csv", index=False)
    summary.to_csv(outputdir / "summary.csv", index=False)
    markdown = to_markdown(summary)
    (outputdir / "summary.md").write_text(markdown + "\n")
    print(markdown)

    plot_comparisons(summary, outputdir)


def main():
    run_analysis(resultsdir=resultsdir, outputdir=outputdir)


if __name__ == "__main__":
    main()
