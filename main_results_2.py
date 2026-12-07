"""Plot saved permutation importance and model runtime results."""

import argparse
from pathlib import Path

from main_results import InsufficientResults, load_saved_forecasts
import matplotlib.pyplot as plt
import pandas as pd

from permutation import PERMUTATION_RESULTS_FILE


DATASET_LABELS = {
    "public": "Public",
    "work": "Workplace",
}


def plot_permutation_importance(results_dir):
    """Plot mean RMSE change across realizations and model runs."""
    path = results_dir / PERMUTATION_RESULTS_FILE
    if not path.is_file():
        raise InsufficientResults(f"Missing {path}. Run permutation.py first.")

    import seaborn as sns

    results = pd.read_csv(path)
    if results.empty:
        raise InsufficientResults(f"No permutation results in {path}.")

    summary = (
        results.groupby(["dataset", "aggregation", "model"])["rmse_change_pct"]
        .mean()
        .reset_index()
    )
    heatmap = summary.pivot(
        index=["dataset", "aggregation"],
        columns="model",
        values="rmse_change_pct",
    )
    if heatmap.empty or heatmap.isna().all().all():
        raise InsufficientResults(f"No valid RMSE changes in {path}.")

    dataset_order = {dataset: index for index, dataset in enumerate(DATASET_LABELS)}
    heatmap = heatmap.sort_index(
        key=lambda index: index.map(dataset_order) if index.name == "dataset" else index
    )
    heatmap.index = heatmap.index.set_levels(
        heatmap.index.levels[0].map(DATASET_LABELS),
        level="dataset",
    )

    fig, ax = plt.subplots(figsize=(15, 5))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".1f",
        cmap="viridis",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "RMSE change (%)"},
        ax=ax,
    )
    ax.set_xlabel("Forecasting model")
    ax.set_ylabel("Charging environment / Aggregation")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    return fig


def plot_model_runtime(results_dir):
    """Compare mean fitting time and inference time per forecast."""
    rows = []
    for model, stored in load_saved_forecasts(results_dir).items():
        for dataset, aggregation_results in stored.items():
            for aggregation, realizations in aggregation_results.items():
                for realization in realizations:
                    for result in realization:
                        elapsed = result["test"].get("inference_time_per_sample")
                        if elapsed is None:
                            continue
                        rows.append({
                            "model": model,
                            "dataset": dataset,
                            "aggregation": int(aggregation),
                            "inference_time_per_sample": elapsed,
                            "training_time": result["time_spent"],
                        })

    if not rows:
        raise InsufficientResults(f"No forecast records with inference timings in {results_dir}.")

    # Average runs within each model, dataset, and aggregation before averaging groups.
    group_means = pd.DataFrame(rows).groupby(["model", "dataset", "aggregation"])[
        ["inference_time_per_sample", "training_time"]
    ].mean()
    model_means = group_means.groupby(level="model").mean()
    mean_inference = model_means["inference_time_per_sample"].mul(1000).sort_values()
    mean_training = model_means["training_time"].drop("Chronos2", errors="ignore").sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, series, label, title in (
        (axes[0], mean_training, "Mean fitting time (s)", "Training / fitting time"),
        (axes[1], mean_inference, "Mean inference time per forecast (ms)", "Inference time"),
    ):
        ax.bar(series.index, series.values)
        ax.set_ylabel(label)
        ax.set_xlabel("Forecasting method")
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(title)

    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--plot", choices=("all", "permutation", "timing"), default="all")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": ["Palatino Linotype", "DejaVu Serif"],
        "figure.dpi": 150,
        "font.size": 16,
    })
    plots = (
        ("permutation", "permutation_importance", plot_permutation_importance),
        ("timing", "model_runtime", plot_model_runtime),
    )
    saved = False
    for selection, name, plot in plots:
        if args.plot not in ("all", selection):
            continue
        try:
            fig = plot(args.results_dir)
        except InsufficientResults as error:
            print(f"Skipped {name}: {error}")
            continue

        output = args.results_dir / f"{name}.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        print(f"Saved {output}")
        saved = True

    if not saved:
        parser.exit(1, "No plots could be generated from the saved results.\n")


if __name__ == "__main__":
    main()
