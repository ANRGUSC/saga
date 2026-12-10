"""Analyze the local-search experiment.

For every (instance, sample) we ask whether ParameterAnnealing / HillClimbing produced a
strictly smaller makespan than HEFT and than CPoP on that instance. Per instance this
gives a win fraction over its samples; per dataset we average those fractions over
instances, with a 95% bootstrap interval resampled over instances (samples within one
instance are not independent, instances are).

Outputs (in ``outputdir``):
    win_probability.{pdf,png}   P(beat HEFT) and P(beat CPoP) per dataset, both searchers
    per_instance.csv            win / tie fractions per instance, searcher and baseline
    summary.csv / summary.md    the same per dataset, with the bootstrap interval
"""

import argparse
import logging
import pathlib
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import outputdir, resultsdir

DATASET_ORDER = [
    "in_trees",
    "out_trees",
    "chains",
    "blast",
    "bwa",
    "cycles",
    "epigenomics",
    "genome",
    "montage",
    "seismology",
    "soykb",
    "srasearch",
    "etl",
    "predict",
    "stats",
    "train",
]

ANNEALING = "ParameterAnnealing"
HILL = "HillClimbing"
SEARCHERS = [ANNEALING, HILL]
BASELINES = ["HEFT", "CPoP"]
LABELS = {ANNEALING: "Parameter annealing", HILL: "Hill climbing"}
COLORS = {ANNEALING: "#1f4e79", HILL: "#c97b2a"}

# A sample "beats" a baseline if its makespan is smaller by more than this relative
# amount, and "ties" if it is within it. Guards against float noise when a search lands
# on the same schedule the baseline found.
TOLERANCE = 1e-9
BOOTSTRAP_RESAMPLES = 2000


def load_data(resultsdir: pathlib.Path, glob: Optional[str] = None) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(resultsdir.glob(glob or "*.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def dataset_key(name: str) -> int:
    return DATASET_ORDER.index(name) if name in DATASET_ORDER else len(DATASET_ORDER)


def per_instance_table(data: pd.DataFrame) -> pd.DataFrame:
    """One row per (instance, searcher, baseline): fraction of samples that beat / tie it."""
    keys = ["Dataset", "Instance"]
    baselines = (
        data[data["Scheduler"].isin(BASELINES)]
        .groupby(keys + ["Scheduler"])["Makespan"]
        .first()
        .unstack("Scheduler")
    )
    searches = data[data["Scheduler"].isin(SEARCHERS)]
    rows = []
    for baseline in BASELINES:
        if baseline not in baselines:
            continue
        merged = searches.merge(
            baselines[[baseline]]
            .rename(columns={baseline: "Baseline_Makespan"})
            .reset_index(),
            on=keys,
            how="inner",
        )
        relative = (merged["Makespan"] - merged["Baseline_Makespan"]) / merged[
            "Baseline_Makespan"
        ]
        merged["beat"] = (relative < -TOLERANCE).astype(float)
        merged["tie"] = (relative.abs() <= TOLERANCE).astype(float)
        merged["Baseline"] = baseline
        rows.append(merged)
    if not rows:
        return pd.DataFrame()
    long = pd.concat(rows, ignore_index=True)
    return (
        long.groupby(keys + ["Scheduler", "Baseline"])
        .agg(samples=("Makespan", "size"), beat=("beat", "mean"), tie=("tie", "mean"))
        .reset_index()
    )


def bootstrap_interval(values: np.ndarray, seed: int = 0) -> tuple:
    """95% percentile bootstrap interval of the mean, resampling instances."""
    if len(values) < 2:
        return float(values.mean()), float(values.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(BOOTSTRAP_RESAMPLES, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def per_dataset_summary(instances: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, scheduler, baseline), group in instances.groupby(
        ["Dataset", "Scheduler", "Baseline"]
    ):
        beat = group["beat"].to_numpy()
        low, high = bootstrap_interval(beat)
        rows.append(
            {
                "Dataset": dataset,
                "Scheduler": scheduler,
                "Baseline": baseline,
                "instances": len(group),
                "min_samples": int(group["samples"].min()),
                "max_samples": int(group["samples"].max()),
                "p_beat": beat.mean(),
                "p_beat_low": low,
                "p_beat_high": high,
                "p_tie": group["tie"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    summary["_order"] = summary["Dataset"].map(dataset_key)
    return (
        summary.sort_values(["_order", "Baseline", "Scheduler"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def plot_win_probability(summary: pd.DataFrame, outputdir: pathlib.Path) -> None:
    datasets = sorted(summary["Dataset"].unique(), key=dataset_key)
    x = np.arange(len(datasets))
    width = 0.36

    fig, axes = plt.subplots(
        1,
        len(BASELINES),
        figsize=(max(9, 1.5 * len(datasets) * len(BASELINES)), 4.8),
        sharey=True,
    )
    for ax, baseline in zip(axes, BASELINES):
        for offset, scheduler in zip((-width / 2, width / 2), SEARCHERS):
            sub = (
                summary[
                    (summary["Baseline"] == baseline)
                    & (summary["Scheduler"] == scheduler)
                ]
                .set_index("Dataset")
                .reindex(datasets)
            )
            beat = 100 * sub["p_beat"].fillna(0).to_numpy()
            tie = 100 * sub["p_tie"].fillna(0).to_numpy()
            low = 100 * sub["p_beat_low"].fillna(0).to_numpy()
            high = 100 * sub["p_beat_high"].fillna(0).to_numpy()
            ax.bar(x + offset, beat, width, color=COLORS[scheduler])
            ax.bar(
                x + offset,
                tie,
                width,
                bottom=beat,
                color="none",
                edgecolor=COLORS[scheduler],
                hatch="////",
                linewidth=0.8,
            )
            ax.errorbar(
                x + offset,
                beat,
                yerr=[beat - low, high - beat],
                fmt="none",
                ecolor="black",
                elinewidth=1,
                capsize=3,
            )
        ax.set_title(f"vs {baseline}", loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha="right")
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("probability of beating baseline (%)")

    handles = [Patch(facecolor=COLORS[s], label=LABELS[s]) for s in SEARCHERS]
    handles.append(
        Patch(
            facecolor="none",
            edgecolor="#555555",
            hatch="////",
            label="tied with baseline (stacked on top)",
        )
    )
    fig.legend(
        handles=handles,
        frameon=False,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 1.0),
        fontsize=9,
    )

    sample_note = _sample_note(summary)
    fig.tight_layout()
    caption = (
        "Solid bar: share of samples whose makespan is strictly below the baseline's on the "
        "same instance, averaged over the dataset's instances. Hatched: share that exactly "
        "match it. Error bars: 95% bootstrap interval over instances. " + sample_note
    )
    fig.text(
        0.01,
        -0.02,
        caption,
        ha="left",
        va="top",
        wrap=True,
        fontsize=10,
        color="#52514e",
    )
    for ext in ("pdf", "png"):
        fig.savefig(outputdir / f"win_probability.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _sample_note(summary: pd.DataFrame) -> str:
    low, high = int(summary["min_samples"].min()), int(summary["max_samples"].max())
    count = f"{low}" if low == high else f"{low}-{high}"
    return f"{count} samples per instance for each searcher; HEFT and CPoP run once."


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
    min_samples: int = 1,
) -> None:
    outputdir.mkdir(parents=True, exist_ok=True)
    data = load_data(resultsdir, glob)
    if data.empty:
        logging.info("No data found. Skipping.")
        return

    instances = per_instance_table(data)
    if instances.empty:
        logging.info("No instances with baseline and search results. Skipping.")
        return

    # Drop instances where any searcher has fewer samples than requested (e.g. a run that
    # was interrupted), so a handful of thin instances cannot skew a dataset's estimate.
    too_few = (
        instances.groupby(["Dataset", "Instance"])["samples"].transform("min")
        < min_samples
    )
    if too_few.any():
        dropped = instances.loc[too_few, ["Dataset", "Instance"]].drop_duplicates()
        print(
            f"Dropping {len(dropped)} instances with fewer than {min_samples} samples."
        )
        instances = instances[~too_few]
    if instances.empty:
        logging.info("No instances left after the sample filter. Skipping.")
        return

    summary = per_dataset_summary(instances)

    instances.to_csv(outputdir / "per_instance.csv", index=False)
    summary.to_csv(outputdir / "summary.csv", index=False)
    markdown = to_markdown(summary)
    (outputdir / "summary.md").write_text(markdown + "\n")
    print(markdown)

    plot_win_probability(summary, outputdir)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--min-samples",
        type=int,
        default=1,
        help="ignore instances where any searcher has fewer samples than this "
        "(use the full count, 30, once the run has finished)",
    )
    args = parser.parse_args()
    run_analysis(
        resultsdir=resultsdir, outputdir=outputdir, min_samples=args.min_samples
    )


if __name__ == "__main__":
    main()
