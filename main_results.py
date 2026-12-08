"""Save PNG figures from benchmark forecasts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


MODELS = (
    "LSTM", "GRU", "TCN", "TiDE", "CatBoost", "XGBoost",
    "NHITS", "TFT", "Autoformer", "Chronos2", "NLinear", "DLinear",
)

MODELS = (
    "LSTM",  "TiDE", "XGBoost",
     "DLinear"
)

class InsufficientResults(ValueError):
    """The saved forecasts do not cover the inputs required by a plot."""


def load_saved_forecasts(results_dir):
    """Load each model's forecasts once."""
    all_stored = {}
    for model in MODELS:
        path = results_dir / f"forecasting_results_{model}.json"
        # Older notebook runs used "Tide" in the filename.
        if model == "TiDE" and not path.is_file():
            path = results_dir / "forecasting_results_Tide.json"
        if path.is_file():
            with path.open(encoding="utf-8") as file:
                all_stored[model] = json.load(file)
    return all_stored


def build_results_table(all_stored):
    rows = []

    for model_name, stored_results in all_stored.items():
        for dataset, aggregation_results in stored_results.items():

            for aggregation_level, realizations in aggregation_results.items():

                for realization_index, realization in enumerate(realizations):

                    for model_result in realization:

                        metrics = model_result["test"]["metrics"]

                        metrics_inv = model_result["test"].get(
                            "metrics_inv",
                            {}
                        )

                        rows.append({
                            "dataset": dataset,
                            "model": model_name,
                            "aggregation": int(aggregation_level),
                            "realization": int(realization_index),
                            "model_index": int(model_result["model_index"]),
                            "seed": int(model_result["seed"]),

                            "mse": metrics.get("mse"),
                            "rmse": metrics.get("rmse"),
                            "mae": metrics.get("mae"),
                            "pme": metrics.get("pme"),
                            "pte": metrics.get("pte"),
                            "cpe": metrics.get("cpe"),
                            "mse_inv": metrics_inv.get("mse", 0)/ (int(aggregation_level)**2),
                            "rmse_inv": metrics_inv.get("rmse", 0)/ int(aggregation_level),
                            "mae_inv": metrics_inv.get("mae",  0)/ int(aggregation_level),
                            "pme_inv": metrics_inv.get("pme", 0)/ int(aggregation_level),
                            "pte_inv": metrics_inv.get("pte", 0),
                            "cpe_inv": metrics_inv.get("cpe", 0)/ int(aggregation_level),

                            "time": model_result.get("time_spent"),
                            "energy": model_result.get("energy_consumed"),
                        })

    if not rows:
        raise InsufficientResults("No saved forecast runs were found.")

    results_df = pd.DataFrame(rows)

    results_df["aggregation"] = results_df["aggregation"].astype(int)
    return results_df


def calculate_normalized_summary(all_stored, forecasting_data, normalization):
    metric = f"NRMSE_{normalization}"
    observed_column = f"Observed_{normalization}"
    records = []
    skipped = []

    for model, stored in all_stored.items():
        for dataset, aggregations in stored.items():
            for agg_str, realizations in aggregations.items():
                agg = int(agg_str)

                for r, entries in enumerate(realizations):
                    normalized_errors = []
                    observed_values = []

                    for s, result in enumerate(entries):
                        try:
                            y_true = np.asarray(
                                result["preds"]["y_true"], dtype=float
                            ).ravel()

                            y_pred = np.asarray(
                                result["preds"]["y_pred"], dtype=float
                            ).ravel()

                            if (
                                    y_true.size == 0
                                    or y_pred.size != y_true.size
                                    or not np.all(np.isfinite(y_true))
                                    or not np.all(np.isfinite(y_pred))
                            ):
                                raise ValueError("Invalid predictions or targets")

                            scaler = forecasting_data[dataset]["sequences"][agg][r]["energy_scaler"]

                            mean = scaler["mean"]
                            std = scaler["std"]

                            # Inverse transform
                            y_true = y_true * std + mean
                            y_pred = y_pred * std + mean

                            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
                            denominator = (
                                np.sqrt(np.mean(y_true ** 2))
                                if normalization == "RMS"
                                else np.std(y_true, ddof=0)
                            )
                            if not np.isfinite(denominator) or denominator <= 0:
                                raise ValueError(f"Invalid {normalization} denominator")

                            normalized_errors.append(rmse / denominator)
                            observed_values.append(denominator)

                        except (KeyError, IndexError, TypeError, ValueError) as e:
                            skipped.append((model, dataset, agg, r, s, str(e)))

                    # Average across runs within each realization
                    if normalized_errors:
                        records.append({
                            "Dataset": dataset,
                            "Model": model,
                            "Aggregation": agg,
                            "Realization": r,
                            metric: np.mean(normalized_errors),
                            observed_column: np.mean(observed_values),
                        })

    df = pd.DataFrame(records)

    if df.empty:
        raise InsufficientResults(f"No valid {normalization}-normalized RMSE results.")

    # Average across realizations
    summary = (
        df.groupby(["Dataset", "Model", "Aggregation"])[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    # Give each realization equal weight after averaging its values across models.
    observed = (
        df.groupby(["Dataset", "Aggregation", "Realization"])[observed_column]
        .mean()
        .groupby(level=["Dataset", "Aggregation"])
        .mean()
        .reset_index()
    )
    summary = summary.merge(observed, on=["Dataset", "Aggregation"])

    print(f"Successful realizations: {len(records)}")
    print(f"Skipped runs: {len(skipped)}")

    for item in skipped:
        print("SKIPPED:", item)

    return summary


def plot_normalized_rmse(summary, models, normalization="RMS"):
    normalization = normalization.upper()
    observed_column = f"Observed_{normalization}"
    observed_label = f"Observed {normalization}"
    titles = {"residential": "Residential", "public": "Public", "work": "Workplace"}
    available = summary.loc[summary["Model"].isin(models), "Dataset"].unique()
    datasets = [dataset for dataset in titles if dataset in available]
    datasets.extend(dataset for dataset in available if dataset not in titles)
    if not datasets:
        raise InsufficientResults("No datasets with normalized RMSE to plot.")

    # 12 distinct colors from Matplotlib's tab20 palette
    cmap = plt.get_cmap("tab20")
    color_indices = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 3, 7]

    colors = {
        model: cmap(i) for model, i in zip(models, color_indices)
    }

    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]
    linestyles = ["-"] * 6 + ["--"] * 6

    fig, axes = plt.subplots(
        1, len(datasets), figsize=(max(8.5, 17 * len(datasets) / 3), 4.8), squeeze=False,
    )
    axes = axes[0]
    axes[0].set_ylabel(f"{normalization}-normalized RMSE")
    legend = {}
    observed_line = None

    for ax, dataset in zip(axes, datasets):
        subset = summary[summary["Dataset"] == dataset]

        for i, model in enumerate(models):
            model_data = subset[
                subset["Model"] == model
                ].sort_values("Aggregation")

            if model_data.empty:
                continue

            ax.plot(
                model_data["Aggregation"],
                model_data["mean"],
                color=colors[model],
                linestyle=linestyles[i],
                marker=markers[i],
                linewidth=1.8,
                markersize=5,
                label=model
            )

        ax.set_title(titles.get(dataset, dataset.capitalize()))
        ax.set_xlabel("Aggregation level")
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))

        # X-axis ticks exactly at the available aggregation levels
        ax.set_xticks(sorted(subset["Aggregation"].unique()))

        # At least 5 y-axis ticks with rounded values
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=6, min_n_ticks=5)
        )

        ax.grid(True, alpha=0.25)

        if observed_column in subset:
            observed = (
                subset.drop_duplicates("Aggregation")
                .set_index("Aggregation")[observed_column]
                .sort_index()
            )
            ax2 = ax.twinx()
            observed_line, = ax2.plot(
                observed.index, observed,
                color="0.35", linestyle=":", marker="D",
                linewidth=1.5, markersize=4, alpha=0.8,
            )
            ax2.grid(False)
            ax2.tick_params(axis="y", colors="0.45")
            ax2.spines["right"].set_color("0.6")
            ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax2.set_ylim(0, observed.max() * 1.15)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            if ax is axes[-1]:
                ax2.set_ylabel(f"Mean observed {normalization} (kW)", color="0.4")

    legend_labels = [model for model in models if model in legend]
    legend_handles = [legend[model] for model in legend_labels]
    if observed_line is not None:
        legend_labels.append(observed_label)
        legend_handles.append(observed_line)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=6,
        frameon=False
    )

    fig.tight_layout(rect=[0, 0.17, 1, 1])

    return fig


def plot_aggregation_benefit(
    results_df,
    metric="rmse_inv",
    figsize=(9, 7)
):
    data = results_df.copy()
    data.columns = data.columns.str.lower()
    metric = metric.lower()

    data["aggregation"] = pd.to_numeric(
        data["aggregation"], errors="coerce"
    )
    data[metric] = pd.to_numeric(
        data[metric], errors="coerce"
    )

    data = data[
        data["aggregation"].notna()
        & np.isfinite(data[metric])
    ].copy()

    # 1. Average repeated runs / seeds first
    realization_mean = (
        data.groupby(
            ["dataset", "aggregation", "realization", "model"],
            as_index=False
        )[metric].mean()
    )

    # 2. Average across realizations
    aggregation_mean = (
        realization_mean.groupby(
            ["dataset", "aggregation", "model"],
            as_index=False
        )[metric].mean()
    )

    # 3. Calculate aggregation benefit using dataset-specific endpoints
    rows = []
    missing = []

    for dataset, subset in aggregation_mean.groupby("dataset"):
        start_N = subset["aggregation"].min()
        end_N = subset["aggregation"].max()
        if start_N == end_N:
            continue

        for model, group in subset.groupby("model"):

            start = group.loc[
                group["aggregation"] == start_N, metric
            ]

            end = group.loc[
                group["aggregation"] == end_N, metric
            ]

            if start.empty or end.empty:
                missing.append((dataset, model, start_N, end_N))
                continue

            start_rmse = start.iloc[0]
            end_rmse = end.iloc[0]

            if start_rmse <= 0:
                missing.append((dataset, model, start_N, end_N))
                continue

            improvement = (
                100 * (start_rmse - end_rmse) / start_rmse
            )

            rows.append({
                "dataset": dataset,
                "model": model,
                "start_N": start_N,
                "end_N": end_N,
                "start_rmse": start_rmse,
                "end_rmse": end_rmse,
                "rmse_reduction_pct": improvement,
            })

    change_df = pd.DataFrame(rows)

    if change_df.empty:
        raise InsufficientResults("No valid aggregation comparisons found.")

    if missing:
        print("Missing aggregation comparisons:")
        for item in missing:
            print(item)

    # 4. Prepare heatmap
    heatmap = change_df.pivot(
        index="model",
        columns="dataset",
        values="rmse_reduction_pct"
    )

    column_order = [
        c for c in ["residential", "public", "work"]
        if c in heatmap.columns
    ]

    column_order.extend(c for c in heatmap.columns if c not in column_order)
    heatmap = heatmap[column_order]

    # Sort models by average aggregation benefit
    heatmap = heatmap.loc[
        heatmap.mean(axis=1)
        .sort_values(ascending=False)
        .index
    ]

    # 5. Plot
    fig, ax = plt.subplots(figsize=figsize)

    limit = max(
        np.nanmax(np.abs(heatmap.values)),
        1e-9
    )

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("lightgray")

    im = ax.imshow(
        np.ma.masked_invalid(heatmap.values),
        aspect="auto",
        cmap=cmap,
        vmin=-limit,
        vmax=limit
    )

    ax.set_xticks(np.arange(len(heatmap.columns)))
    ax.set_xticklabels([
        "Workplace" if c == "work" else c.capitalize()
        for c in heatmap.columns
    ])

    ax.set_yticks(np.arange(len(heatmap.index)))
    ax.set_yticklabels(heatmap.index)

    # Cell annotations
    for i in range(len(heatmap.index)):
        for j in range(len(heatmap.columns)):

            value = heatmap.iloc[i, j]

            if pd.notna(value):
                ax.text(
                    j, i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if abs(value) > 0.7 * limit
                        else "black"
                    )
                )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("RMSE reduction (%)")

    ax.set_title("")
    ax.set_xlabel("Charging environment")
    ax.set_ylabel("Forecasting model")
    ax.grid(False)
    plt.tight_layout()

    return fig


def plot_realization_rank_robustness(
    results_df,
    metric="rmse_inv",
    dataset_order=("public", "residential", "work"),
    figsize=(8, 8),
):
    """
    Evaluate model-ranking robustness across realizations.

    All available aggregation levels are included for each dataset.
    Repeated runs are averaged first. Models are ranked separately
    within each dataset, aggregation level, and realization. A realization
    is eligible if it has scores for all models available for its dataset.

    Rank SD is calculated across realizations and then averaged
    equally across all aggregation levels of each dataset.

    Lower mean rank SD indicates greater ranking stability.
    """

    data = results_df.copy()

    required = [
        "dataset", "aggregation", "realization", "model", metric
    ]

    missing_cols = [c for c in required if c not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    data["aggregation"] = pd.to_numeric(
        data["aggregation"], errors="coerce"
    )
    data[metric] = pd.to_numeric(
        data[metric], errors="coerce"
    )

    # Keep ALL available aggregation levels
    data = data[
        data["dataset"].isin(dataset_order)
        & data["aggregation"].notna()
    ].copy()

    if data.empty:
        raise InsufficientResults("No data available.")

    expected_levels = (
        data[["dataset", "aggregation"]]
        .drop_duplicates()
        .set_index(["dataset", "aggregation"])
        .index
    )

    # Remove invalid errors
    data = data[np.isfinite(data[metric])].copy()

    keys = ["dataset", "aggregation", "realization"]

    # 1. Average repeated training runs / seeds
    model_realization = (
        data.groupby(keys + ["model"], as_index=False)[metric]
        .mean()
    )

    # Rank the same set of available models in every realization of a dataset.
    models_per_dataset = model_realization.groupby("dataset")["model"].nunique()
    counts = model_realization.groupby(keys)["model"].nunique()
    complete = counts == counts.index.get_level_values("dataset").map(models_per_dataset)
    complete_keys = counts[complete].index

    excluded = int((~complete).sum())

    model_realization = model_realization[
        model_realization.set_index(keys).index.isin(complete_keys)
    ].copy()

    print(f"Incomplete realizations excluded: {excluded}")

    # 3. Verify that every aggregation level has at least
    #    two complete realizations for calculating rank SD
    realization_counts = (
        model_realization
        .groupby(["dataset", "aggregation"])["realization"]
        .nunique()
        .reindex(expected_levels, fill_value=0)
    )

    insufficient = realization_counts[realization_counts < 2]

    if not insufficient.empty:
        raise InsufficientResults(
            "Aggregation levels with fewer than two complete "
            f"realizations:\n{insufficient.to_string()}"
        )

    print("\nAggregation levels included:")
    for dataset, group in model_realization.groupby("dataset"):
        levels = sorted(group["aggregation"].unique())
        print(f"{dataset}: {levels}")

    # 4. Rank models within each realization
    model_realization["rank"] = (
        model_realization
        .groupby(keys)[metric]
        .rank(method="average", ascending=True)
    )

    # Split winning credit in case of ties
    best_error = (
        model_realization.groupby(keys)[metric]
        .transform("min")
    )

    model_realization["is_winner"] = (
        model_realization[metric] == best_error
    )

    n_winners = (
        model_realization.groupby(keys)["is_winner"]
        .transform("sum")
    )

    model_realization["win_share"] = (
        model_realization["is_winner"] / n_winners
    )

    # 5. Rank statistics across realizations
    aggregation_stats = (
        model_realization
        .groupby(["dataset", "aggregation", "model"])
        .agg(
            mean_rank=("rank", "mean"),
            rank_sd=("rank", "std"),
            win_rate=("win_share", lambda x: 100 * x.mean()),
            n_realizations=("realization", "nunique"),
        )
        .reset_index()
    )

    # 6. Average equally across ALL aggregation levels
    robustness = (
        aggregation_stats
        .groupby(["dataset", "model"])
        .agg(
            mean_rank=("mean_rank", "mean"),
            mean_rank_sd=("rank_sd", "mean"),
            mean_win_rate=("win_rate", "mean"),
            n_aggregation_levels=("aggregation", "nunique"),
        )
        .reset_index()
    )
    # 7. Prepare the two heatmaps
    available_order = [
        d for d in dataset_order
        if d in robustness["dataset"].unique()
    ]

    mean_rank = robustness.pivot(
        index="model",
        columns="dataset",
        values="mean_rank"
    ).reindex(columns=available_order)

    mean_rank_sd = robustness.pivot(
        index="model",
        columns="dataset",
        values="mean_rank_sd"
    ).reindex(columns=available_order)

    # Keep identical model order in both panels
    # Sort from best to worst average rank
    model_order = (
        mean_rank.mean(axis=1)
        .sort_values()
        .index
    )

    mean_rank = mean_rank.loc[model_order]
    mean_rank_sd = mean_rank_sd.loc[model_order]

    # 8. Plot
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 7),
        sharey=True,
        constrained_layout=True
    )

    panels = [
        (mean_rank, "Mean rank", "Mean rank", 1, int(models_per_dataset.max())),
        (mean_rank_sd, "Mean rank SD", "Mean rank SD", 0, None)
    ]

    labels = [
        "Workplace" if d == "work" else d.capitalize()
        for d in available_order
    ]

    for ax, (table, title, cbar_label, vmin, vmax) in zip(
        axes, panels
    ):
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("lightgray")

        values = np.ma.masked_invalid(
            table.to_numpy(dtype=float)
        )

        im = ax.imshow(
            values,
            cmap=cmap,
            aspect="auto",
            vmin=vmin,
            vmax=vmax
        )

        ax.set_title(title)

        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)

        ax.set_yticks(np.arange(len(model_order)))

        if ax is axes[0]:
            ax.set_yticklabels(model_order)
            ax.set_ylabel("Forecasting model")
        else:
            ax.tick_params(
                axis="y",
                left=False,
                labelleft=False
            )

        # Annotate numerical values
        for i in range(len(model_order)):
            for j in range(len(available_order)):
                value = table.iloc[i, j]

                if pd.notna(value):
                    position = im.norm(value)

                    ax.text(
                        j, i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        color=(
                            "white" if position < 0.45
                            else "black"
                        )
                    )

        # Individual colorbar for each metric
        cbar = fig.colorbar(
            im,
            ax=ax,
            fraction=0.045,
            pad=0.03
        )
        cbar.set_label(cbar_label)

        ax.grid(False)


    return fig


def plot_relative_model_gap(
    gap_df,
    figsize=(17, 6),
    dataset_order=("residential", "public", "work"),
):
    """
    Plot relative model performance gaps across aggregation levels.

    Includes all available aggregation levels for each dataset,
    including N=105 for residential charging.

    Lower relative gap indicates better performance.
    """

    data = gap_df.copy()
    data["aggregation"] = pd.to_numeric(data["aggregation"])
    data["gap_pct"] = pd.to_numeric(data["gap_pct"], errors="coerce")

    datasets = [
        d for d in dataset_order
        if d in data["dataset"].unique()
    ]

    if not datasets:
        raise InsufficientResults("No matching datasets found.")

    # Check that residential N=105 is included
    if "residential" in datasets:
        residential_levels = data.loc[
            data["dataset"] == "residential", "aggregation"
        ].unique()

        if 105 not in residential_levels:
            raise InsufficientResults("Residential aggregation N=105 is missing.")

    # Common color scale across environments
    vmax = max(data["gap_pct"].max(), 1e-9)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")

    fig, axes = plt.subplots(
        1, len(datasets),
        figsize=figsize,
        constrained_layout=True
    )

    axes = np.atleast_1d(axes)

    for ax, dataset in zip(axes, datasets):

        subset = data[data["dataset"] == dataset]

        # Order models by their average relative gap
        model_order = (
            subset.groupby("model")["gap_pct"]
            .mean()
            .sort_values()
            .index
        )

        table = (
            subset.pivot(
                index="model",
                columns="aggregation",
                values="gap_pct"
            )
            .reindex(model_order)
            .sort_index(axis=1)
        )

        values = np.ma.masked_invalid(
            table.to_numpy(dtype=float)
        )

        image = ax.imshow(
            values,
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=vmax
        )

        ax.set_xticks(np.arange(len(table.columns)))
        ax.set_xticklabels(table.columns.astype(int))

        ax.set_yticks(np.arange(len(table.index)))
        ax.set_yticklabels(table.index)

        ax.set_xlabel("Aggregation level")

        title = (
            "Workplace" if dataset == "work"
            else dataset.capitalize()
        )
        ax.set_title(title)

        # Annotate cells
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):

                value = table.iloc[i, j]

                if pd.isna(value):
                    continue

                rgba = image.cmap(image.norm(value))
                r, g, b = rgba[:3]

                brightness = (
                    0.299 * r +
                    0.587 * g +
                    0.114 * b
                )
                ax.grid(False)
                ax.text(
                    j, i,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color=(
                        "black" if brightness > 0.55
                        else "white"
                    ),

                )

    axes[0].set_ylabel("Forecasting model")
    
    # One shared colorbar
    cbar = fig.colorbar(
        image,
        ax=axes,
        shrink=0.85,
        pad=0.02
    )
    cbar.set_label("Relative RMSE gap to best model (%)")


    return fig


def calculate_relative_model_gap(
        results_df,
        metric="rmse_inv",
):
    """
    Calculate model performance relative to the best model
    at each aggregation level.

    Seeds are first averaged within each dataset, aggregation,
    realization, and model. Performance is then averaged across
    realizations. Relative RMSE gap is calculated with respect to
    the best mean-performing model at each aggregation level.

    Parameters
    ----------
    results_df : pandas.DataFrame
        Forecasting results.

    metric : str, default="rmse_inv"
        Forecast error metric.

    Returns
    -------
    pandas.DataFrame
        Mean RMSE and relative performance gap for each dataset,
        aggregation level, and model.
    """

    # Average repeated seeds/runs
    model_realization = (
        results_df
        .groupby(
            [
                "dataset",
                "aggregation",
                "realization",
                "model",
            ],
            as_index=False,
        )[metric]
        .mean()
    )

    # Mean performance across realizations
    model_aggregation = (
        model_realization
        .groupby(
            [
                "dataset",
                "aggregation",
                "model",
            ],
            as_index=False,
        )[metric]
        .mean()
        .rename(
            columns={
                metric: "mean_rmse",
            }
        )
    )

    # Best model at each dataset × aggregation
    model_aggregation["best_rmse"] = (
        model_aggregation
        .groupby(
            [
                "dataset",
                "aggregation",
            ]
        )["mean_rmse"]
        .transform("min")
    )

    # Relative gap from best model
    model_aggregation["gap_pct"] = (
        100
        * (
            model_aggregation["mean_rmse"]
            - model_aggregation["best_rmse"]
        )
        / model_aggregation["best_rmse"]
    )

    return model_aggregation


def plot_peak_performance_by_model(
    results_df,
    magnitude_metric="pme_inv",
    timing_metric="pte_inv",
    models=None,
    dataset_order=("residential", "public", "work"),
    figsize=(17, 8.5),
):
    """
    Plot peak magnitude and peak timing errors across aggregation levels.

    Seeds are averaged first, followed by mean and SD across realizations.
    All available aggregation levels are included for each environment.
    """

    data = results_df.copy()

    required = [
        "dataset", "aggregation", "realization", "model",
        magnitude_metric, timing_metric
    ]

    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["aggregation"] = pd.to_numeric(
        data["aggregation"], errors="coerce"
    )

    for metric in [magnitude_metric, timing_metric]:
        data[metric] = pd.to_numeric(data[metric], errors="coerce")
        data.loc[~np.isfinite(data[metric]), metric] = np.nan

    data = data[
        data["dataset"].isin(dataset_order)
        & data["aggregation"].notna()
    ].copy()

    if models is not None:
        data = data[data["model"].isin(models)].copy()

    # 1. Average repeated seeds/runs
    model_realization = (
        data.groupby(
            ["dataset", "aggregation", "realization", "model"],
            as_index=False
        )[[magnitude_metric, timing_metric]]
        .mean()
    )

    # 2. Statistics across realizations
    stats = (
        model_realization
        .groupby(
            ["dataset", "aggregation", "model"],
            as_index=False
        )
        .agg(
            pme_mean=(magnitude_metric, "mean"),
            pme_sd=(magnitude_metric, "std"),
            pte_mean=(timing_metric, "mean"),
            pte_sd=(timing_metric, "std"),
            n_pme=(magnitude_metric, "count"),
            n_pte=(timing_metric, "count"),
        )
    )

    if stats.empty:
        raise InsufficientResults("No valid results available.")

    datasets = [
        d for d in dataset_order
        if d in stats["dataset"].unique()
    ]

    # Consistent model order across figures
    default_models = [
        "LSTM", "GRU", "TCN", "TiDE", "CatBoost", "XGBoost",
        "NHITS", "TFT", "Autoformer", "Chronos2",
        "NLinear", "DLinear"
    ]

    available_models = stats["model"].unique()

    model_names = (
        [m for m in models if m in available_models]
        if models is not None
        else [m for m in default_models if m in available_models]
    )

    # Include any other models if present
    model_names += sorted(
        set(available_models) - set(model_names)
    )

    # 3. Same 12-color scheme as normalized RMSE plots
    cmap = plt.get_cmap("tab20")

    color_indices = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 3, 7]

    colors = {
        model: cmap(color_indices[i % len(color_indices)])
        for i, model in enumerate(model_names)
    }

    markers = [
        "o", "s", "^", "D", "v", "P",
        "X", "*", "<", ">", "h", "p"
    ]

    linestyles = ["-"] * 6 + ["--"] * 6

    # 4. Create 2 × 3 figure
    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=figsize,
        sharex="col",
        sharey=False
    )

    axes = np.asarray(axes).reshape(2, len(datasets))

    for col, dataset in enumerate(datasets):

        dataset_data = stats[
            stats["dataset"] == dataset
        ]

        for i, model in enumerate(model_names):

            model_data = (
                dataset_data[
                    dataset_data["model"] == model
                ]
                .sort_values("aggregation")
            )

            if model_data.empty:
                continue

            style = dict(
                color=colors[model],
                marker=markers[i % len(markers)],
                linestyle=linestyles[i % len(linestyles)],
                linewidth=1.8,
                markersize=5,
                label=model
            )

            # Peak magnitude error
            axes[0, col].plot(
                model_data["aggregation"],
                model_data["pme_mean"],
                **style
            )

            # Peak timing error
            axes[1, col].plot(
                model_data["aggregation"],
                model_data["pte_mean"],
                **style
            )

        title = (
            "Workplace" if dataset == "work"
            else dataset.capitalize()
        )

        axes[0, col].set_title(title)

        for row in range(2):
            ax = axes[row, col]

            ax.grid(True, linestyle="--", alpha=0.3)

            # Independent automatic y-axis scaling
            ax.set_ylim(bottom=0)

        axes[1, col].set_xlabel(
            "Aggregation level"
        )

    axes[0, 0].set_ylabel("Peak Magnitude Error (kW)")
    axes[1, 0].set_ylabel("Peak Timing Error (h)")

    # 5. Shared legend
    handles = {}
    for ax in axes.flat:
        h, labels = ax.get_legend_handles_labels()
        handles.update(zip(labels, h))

    fig.legend(
        [handles[m] for m in model_names if m in handles],
        [m for m in model_names if m in handles],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=6,
        frameon=False
    )

    fig.suptitle(
        "",
        fontsize=15
    )

    fig.tight_layout(rect=[0, 0.15, 1, 0.95])


    return fig


def build_signal_characteristics_data():
    # Use the signal-analysis data settings and the benchmark forecast hour.
    from aggregation_creation import prepare_forecasting_data
    from functions_ev_data import load_other_ev_data

    cbid_ts_dict_c, weather_df_c, price_df_c = load_other_ev_data(
        file_path="data_sets/EV_data/chinese_public_data_stations.parquet",
        cbid_col="CBID",
        timestamp_col="timestamp",
        start_date="2022-09-1",
        end_date="2023-02-25"
    )

    cbid_ts_dict_du, weather_df_du, price_df_du = load_other_ev_data(
        file_path="data_sets/EV_data/dutch_data/dutch_data_stations.parquet",
        cbid_col="CBID",
        timestamp_col="timestamp",
        start_date="2023-09-1",
        end_date="2024-02-25"
    )

    data_config = {
        "raw_data_list": [
            cbid_ts_dict_c,
            cbid_ts_dict_du,
        ],
        "weather_data_list": [
            weather_df_c,
            weather_df_du,
        ],
        "price_data_list": [
            price_df_c,
            price_df_du,
        ],
        "dataset_tags": [
            "public",
            "work",
        ],
        "aggregation_levels": {
            "public": [15, 30, 45, 60, 75, 90],
            "work": [15, 30, 45, 60, 75, 90],
        },

        "realization_counts": {
            "public": [18, 9, 6, 5, 4, 3],
            "work": [18, 9, 6, 5, 4, 3],
        },
        "history_length": 24,
        "forecast_origin": 13,
        "forecast_horizon": 24,
        "signal_column": "energy",
        "train_fraction": 0.65,
        "validation_fraction": 0.17,
        "make_average": True,
        "drop_columns": ["is_holiday", "could_cover"],
        "excluded_columns": [
            "is_holiday",
            "weekday",
        ],
    }
    return prepare_forecasting_data(**data_config)


def normalized_spectral_entropy(x):
    """Calculate normalized spectral entropy of a time-series signal."""

    from scipy.signal import periodogram

    x = np.asarray(x, dtype=float).ravel()

    if len(x) < 4 or not np.all(np.isfinite(x)):
        return np.nan

    # Periodogram removes the mean by default
    _, power = periodogram(x)

    # Exclude the zero-frequency component
    power = power[1:]

    total_power = power.sum()

    if total_power <= 0 or len(power) < 2:
        return np.nan

    # Normalize spectral power
    p = power[power > 0] / total_power

    # Normalized spectral entropy
    entropy = -np.sum(p * np.log(p)) / np.log(len(power))

    return entropy


def calculate_signal_characteristics(
    forecasting_data,
    load_col="energy",
    split="train",
):
    """Calculate spectral entropy for each aggregation realization."""

    rows = []

    for dataset, dataset_data in forecasting_data.items():

        for aggregation, realizations in dataset_data["dataframes"].items():

            for r, realization_data in enumerate(realizations):

                signal = realization_data[split][load_col].to_numpy()

                rows.append({
                    "dataset": dataset,
                    "aggregation": int(aggregation),
                    "realization": r,
                    "spectral_entropy": normalized_spectral_entropy(signal),
                })

    return pd.DataFrame(rows)


def collect_daily_load_observations(forecasting_data):
    """Collect per-charger training load from dates with 24 observations."""
    frames = []
    for dataset, dataset_data in forecasting_data.items():
        for aggregation, realizations in dataset_data["dataframes"].items():
            for realization in realizations:
                train = realization["train"]
                timestamps = pd.to_datetime(train["timestamp"])
                dates = timestamps.dt.date
                complete_days = dates.groupby(dates).transform("size") == 24
                if not complete_days.any():
                    continue

                scaler = realization["energy_scaler"]
                mean = scaler["mean"] / aggregation
                std = scaler["std"] / aggregation
                load = train.loc[complete_days, "energy"].to_numpy(dtype=float)
                frames.append(pd.DataFrame({
                    "dataset": dataset,
                    "aggregation": aggregation,
                    "hour": timestamps.loc[complete_days].dt.hour.to_numpy(),
                    "load": load * std + mean,
                }))

    if not frames:
        raise InsufficientResults("No complete 24-hour training days were found.")
    return pd.concat(frames, ignore_index=True)


def calculate_normalized_profile_variability(
    daily_profile_data,
):
    """
    Calculate normalized day-to-day variability around the
    representative daily profile.

    Parameters
    ----------
    daily_profile_data : pandas.DataFrame
        Data containing dataset, aggregation, hour, and load.

    Returns
    -------
    pandas.DataFrame
        Normalized variability for each environment and
        aggregation level.
    """
    df = daily_profile_data.copy()

    # Mean load for each hour of the representative day
    df["hourly_mean"] = (
        df.groupby(
            [
                "dataset",
                "aggregation",
                "hour",
            ]
        )["load"]
        .transform("mean")
    )

    # Deviation from representative daily profile
    df["residual"] = (
        df["load"]
        - df["hourly_mean"]
    )

    rows = []

    for (
        dataset,
        aggregation,
    ), group in df.groupby(
        ["dataset", "aggregation"]
    ):

        residual_rms = np.sqrt(
            np.mean(
                group["residual"].to_numpy() ** 2
            )
        )

        signal_rms = np.sqrt(
            np.mean(
                group["load"].to_numpy() ** 2
            )
        )

        normalized_variability = (
            residual_rms
            / signal_rms
        )

        rows.append({
            "dataset": dataset,
            "aggregation": aggregation,
            "residual_rms": residual_rms,
            "signal_rms": signal_rms,
            "normalized_variability":
                normalized_variability,
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["dataset", "aggregation"]
        )
        .reset_index(drop=True)
    )


def plot_signal_characteristics(
    signal_stats,
    variability_df,
    figsize=(12, 4.5),
):
    """Plot spectral entropy and daily-profile variability."""

    entropy_summary = (
        signal_stats
        .groupby(["dataset", "aggregation"], as_index=False)
        .agg(
            entropy_mean=("spectral_entropy", "mean"),
            entropy_sd=("spectral_entropy", "std"),
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    dataset_order = ["residential", "public", "work"]
    dataset_labels = {
        "residential": "Residential",
        "public": "Public",
        "work": "Workplace",
    }

    colors = {}

    # (a) Normalized spectral entropy
    ax = axes[0]

    for dataset in dataset_order:
        group = entropy_summary[
            entropy_summary["dataset"] == dataset
        ].sort_values("aggregation")

        if group.empty:
            continue

        line, = ax.plot(
            group["aggregation"],
            group["entropy_mean"],
            marker="o",
            linewidth=1.8,
            label=dataset_labels[dataset],
        )

        colors[dataset] = line.get_color()
        sd = group["entropy_sd"].fillna(0)

        ax.fill_between(
            group["aggregation"],
            (group["entropy_mean"] - sd).clip(lower=0),
            (group["entropy_mean"] + sd).clip(upper=1),
            color=line.get_color(),
            alpha=0.15,
        )

    ax.set_ylabel("Normalized spectral entropy")
    ax.set_ylim(0, 1)

    # (b) Normalized daily-profile variability
    ax = axes[1]

    for dataset in dataset_order:
        group = variability_df[
            variability_df["dataset"] == dataset
        ].sort_values("aggregation")

        if group.empty:
            continue

        ax.plot(
            group["aggregation"],
            group["normalized_variability"],
            marker="o",
            linewidth=1.8,
            color=colors.get(dataset),
            label=dataset_labels[dataset],
        )

    ax.set_ylabel("Normalized daily-profile variability")

    # Common formatting
    for ax in axes:
        ax.set_xlabel(
            "Aggregation level"
        )
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    return fig


def make_signal_characteristics_figure():
    forecasting_data = build_signal_characteristics_data()
    signal_stats = calculate_signal_characteristics(forecasting_data)
    observations = collect_daily_load_observations(forecasting_data)
    variability = calculate_normalized_profile_variability(observations)
    return plot_signal_characteristics(signal_stats, variability)


def save_plot(results_dir, name, plot, *args, **kwargs):
    """Save a figure as a PNG."""
    try:
        figure = plot(*args, **kwargs)
    except InsufficientResults as error:
        print(f"Skipped {name}: {error}")
        return
    figure.savefig(results_dir / f"{name}.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--signal-characteristics",
        action="store_true",
        help="Save the signal characteristics plot using the original training load data.",
    )
    args = parser.parse_args()
    results_dir = args.results_dir
    plt.rcParams.update({
        "font.family": ["Palatino Linotype", "DejaVu Serif"],
        "figure.dpi": 150,
        "font.size": 16,
    })

    if args.signal_characteristics:
        results_dir.mkdir(parents=True, exist_ok=True)
        save_plot(results_dir, "signal_characteristics", make_signal_characteristics_figure)
        return

    all_stored = load_saved_forecasts(results_dir)
    try:
        results_df = build_results_table(all_stored)
    except InsufficientResults as error:
        parser.exit(1, f"{error} Expected forecasting_results_<model>.json in {results_dir}.\n")

    results_dir.mkdir(parents=True, exist_ok=True)
    save_plot(
        results_dir, "aggregation_benefit", plot_aggregation_benefit,
        results_df, metric="rmse_inv",
    )
    save_plot(
        results_dir, "rank_robustness", plot_realization_rank_robustness,
        results_df, metric="rmse",
    )
    relative_gap = calculate_relative_model_gap(results_df, metric="rmse")
    save_plot(results_dir, "relative_model_gap", plot_relative_model_gap, relative_gap)
    save_plot(
        results_dir, "peak_performance", plot_peak_performance_by_model,
        results_df, models=MODELS,
    )

    from train_models import build_forecasting_data

    forecasting_data = build_forecasting_data()
    for normalization in ("RMS", "SD"):
        name = f"nrmse_{normalization.lower()}"
        summary = calculate_normalized_summary(all_stored, forecasting_data, normalization)
        save_plot(
            results_dir, name, plot_normalized_rmse, summary, MODELS,
            normalization=normalization,
        )


if __name__ == "__main__":
    main()
