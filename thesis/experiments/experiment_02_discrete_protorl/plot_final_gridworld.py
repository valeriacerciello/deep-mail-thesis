"""Reproducible figures for the final held-out gridworld evaluation.

All statistics are obtained from analyze_final_gridworld.py.
No training or modification of raw results is performed.
"""

import matplotlib

# Use a non-interactive backend on the remote server.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .analyze_final_gridworld import (
    FINAL_ROOT,
    SEEDS,
    METHODS,
    BUDGETS,
    COMPARISONS,
    load_validated_results,
    compute_descriptive_statistics,
    compute_paired_comparisons,
    compute_exploration_diagnostics,
)


FIGURE_DIR = FINAL_ROOT / "analysis" / "figures"

LABELS = {
    "dqn": "DQN",
    "uniform": "Uniform",
    "protorl": "ProtoRL",
    "protorl_low_alpha": r"ProtoRL-low-$\alpha$",
}

COLORS = {
    "dqn": "#D18B32",
    "uniform": "#777777",
    "protorl": "#3973AC",
    "protorl_low_alpha": "#198F80",
}

MARKERS = {
    "dqn": "s",
    "uniform": "o",
    "protorl": "^",
    "protorl_low_alpha": "D",
}

METRIC_LABELS = {
    "exploitability_max": "Maximum exploitability",
    "nash_gap": "Nash gap",
}

# Visualization parameter only.
LINEAR_THRESHOLD = 1e-5


def configure_style():
    """Use a consistent publication-oriented figure style."""

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_figure(fig, name):
    """Export a vector PDF and a high-resolution PNG."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    for extension in ("pdf", "png"):

        path = FIGURE_DIR / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            dpi=300,
        )

        print("Saved:", path)

    plt.close(fig)


def method_legend():
    """Create a consistent legend for the four methods."""

    return [
        Line2D(
            [0], [0],
            color=COLORS[method],
            marker=MARKERS[method],
            linewidth=1.5,
            markersize=5,
            label=LABELS[method],
        )
        for method in METHODS
    ]


def plot_performance(results, summary, metric, filename):
    """Plot arithmetic means, individual seeds and medians."""

    fig, (ax_mean, ax_individual) = plt.subplots(
        1, 2,
        figsize=(11, 4.5),
        gridspec_kw={"width_ratios": [1, 1.5]},
    )

    # Panel A: means on the original numerical scale.
    for method in METHODS:

        stats = summary[metric].xs(
            method,
            level="method",
        ).reindex(BUDGETS)

        ax_mean.plot(
            BUDGETS,
            stats["mean"],
            color=COLORS[method],
            marker=MARKERS[method],
            linewidth=1.7,
            markersize=5,
        )

    ax_mean.set_title("(a) Mean performance")
    ax_mean.set_xlabel("Expert labels per player")
    ax_mean.set_ylabel(METRIC_LABELS[metric])
    ax_mean.set_xticks(BUDGETS)
    ax_mean.grid(axis="y", alpha=0.2)

    # Panel B: individual observations and medians.
    # Use deterministic offsets, not random jitter.
    budget_positions = np.arange(len(BUDGETS))

    method_offsets = np.linspace(
        -0.30, 0.30, len(METHODS)
    )

    seed_offsets = np.linspace(
        -0.045, 0.045, len(SEEDS)
    )

    for j, budget in enumerate(BUDGETS):

        for k, method in enumerate(METHODS):

            subset = results.loc[
                (results["budget_per_expert"] == budget)
                & (results["method"] == method)
            ].set_index("seed").reindex(SEEDS)

            values = subset[metric].to_numpy()

            center = (
                budget_positions[j]
                + method_offsets[k]
            )

            ax_individual.scatter(
                center + seed_offsets,
                values,
                color=COLORS[method],
                marker=MARKERS[method],
                alpha=0.65,
                s=19,
                linewidths=0,
            )

            # Horizontal line: median across ten seeds.
            median = np.median(values)

            ax_individual.hlines(
                median,
                center - 0.075,
                center + 0.075,
                color=COLORS[method],
                linewidth=2.5,
            )

    ax_individual.set_yscale(
        "symlog",
        linthresh=LINEAR_THRESHOLD,
    )

    ax_individual.set_title(
        "(b) Individual seeds and medians"
    )

    ax_individual.set_xlabel(
        "Expert labels per player"
    )

    ax_individual.set_ylabel(
        METRIC_LABELS[metric] + " (symlog scale)"
    )

    ax_individual.set_xticks(
        budget_positions,
        BUDGETS,
    )

    ax_individual.grid(axis="y", alpha=0.2)

    handles = method_legend()

    handles.append(
        Line2D(
            [0], [0],
            color="black",
            linewidth=2.5,
            label="Median (panel b)",
        )
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.90))

    save_figure(fig, filename)


def plot_paired_intervals(summary, metric, filename):
    """Plot mean paired differences and bootstrap intervals."""

    fig, ax = plt.subplots(
        figsize=(8, 5.2)
    )

    positions = []
    labels = []

    comparison_colors = [
        "#3973AC",
        "#777777",
        "#198F80",
    ]

    for j, (first, second) in enumerate(COMPARISONS):

        subset = summary.loc[
            (summary["metric"] == metric)
            & (summary["first_method"] == first)
            & (summary["second_method"] == second)
        ].set_index(
            "budget_per_expert"
        ).reindex(BUDGETS)

        for i, budget in enumerate(BUDGETS):

            row = subset.loc[budget]

            position = j * 4 + i

            mean = row["mean_difference"]
            lower = row["ci_lower"]
            upper = row["ci_upper"]

            # Plot the endpoints directly.
            # This does not assume that the interval
            # is symmetric around the observed mean.
            ax.hlines(
                position,
                lower,
                upper,
                color=comparison_colors[j],
                linewidth=1.8,
            )

            ax.vlines(
                [lower, upper],
                position - 0.12,
                position + 0.12,
                color=comparison_colors[j],
                linewidth=1.3,
            )

            ax.scatter(
                mean,
                position,
                color=comparison_colors[j],
                s=30,
                zorder=3,
            )

            positions.append(position)

            labels.append(
                f"{LABELS[first]} - {LABELS[second]}"
                f"   (B={budget})"
            )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.8,
    )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Mean paired difference in "
        + METRIC_LABELS[metric].lower()
    )

    ax.set_title(
        "Pointwise 95% paired bootstrap intervals"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.text(
        0.5, 0.01,
        "Negative differences favour the first method.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    save_figure(fig, filename)


def plot_coverage(summary):
    """Plot state coverage separately for the two experts."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4.2),
        sharey=True,
    )

    for expert, ax in enumerate(axes, start=1):

        metric = f"unique_states_p{expert}"

        for method in METHODS:

            stats = summary[metric].xs(
                method,
                level="method",
            ).reindex(BUDGETS)

            x = np.asarray(BUDGETS)
            mean = stats["mean"].to_numpy()
            std = stats["std"].to_numpy()

            ax.plot(
                x,
                mean,
                color=COLORS[method],
                marker=MARKERS[method],
                linewidth=1.7,
                markersize=5,
            )

            # Descriptive variability, not confidence intervals.
            ax.fill_between(
                x,
                mean - std,
                mean + std,
                color=COLORS[method],
                alpha=0.10,
            )

        ax.set_title(f"Expert {expert}")
        ax.set_xlabel("Expert labels")
        ax.set_xticks(BUDGETS)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Number of distinct states")

    fig.legend(
        handles=method_legend(),
        loc="upper center",
        ncol=4,
        frameon=False,
    )

    fig.text(
        0.5, 0.01,
        "Lines: mean. Shading: one sample standard deviation.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 0.90))

    save_figure(fig, "state_coverage")


def plot_actor_entropy(diagnostics):
    """Show paired actor entropy measurements for each expert."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4.5),
        sharey=True,
    )

    for expert, ax in enumerate(axes, start=1):

        subset = diagnostics.loc[
            (diagnostics["expert"] == expert)
            & diagnostics["method"].isin([
                "protorl",
                "protorl_low_alpha",
            ])
        ]

        pivot = subset.pivot(
            index="seed",
            columns="method",
            values="recent_actor_entropy",
        ).reindex(SEEDS)

        for seed in SEEDS:

            values = [
                pivot.loc[seed, "protorl"],
                pivot.loc[seed, "protorl_low_alpha"],
            ]

            ax.plot(
                [0, 1],
                values,
                color="#AAAAAA",
                alpha=0.6,
                linewidth=0.8,
                zorder=1,
            )

        for i, method in enumerate([
            "protorl",
            "protorl_low_alpha",
        ]):

            values = pivot[method].to_numpy()

            ax.scatter(
                np.full(len(SEEDS), i),
                values,
                color=COLORS[method],
                marker=MARKERS[method],
                s=25,
                alpha=0.8,
                zorder=2,
            )

            ax.hlines(
                np.mean(values),
                i - 0.15,
                i + 0.15,
                color=COLORS[method],
                linewidth=3,
                zorder=3,
            )

        ax.axhline(
            np.log(4),
            color="#777777",
            linestyle="--",
            linewidth=1.2,
            label="Uniform entropy",
        )

        ax.set_title(
            f"Exploration against expert {expert}"
        )

        ax.set_xticks(
            [0, 1],
            [
                LABELS["protorl"],
                LABELS["protorl_low_alpha"],
            ],
        )

        ax.set_xlim(-0.35, 1.35)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel(
        "Recent actor entropy (nats)"
    )

    axes[1].legend(
        loc="lower left",
        frameon=False,
    )

    fig.text(
        0.5, 0.01,
        "Connected observations share the same base seed. "
        "Horizontal bars indicate means.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    save_figure(fig, "actor_entropy")


def main():

    configure_style()

    results = load_validated_results()

    summary = compute_descriptive_statistics(
        results
    )

    _, paired_summary = compute_paired_comparisons(
        results
    )

    diagnostics, _ = compute_exploration_diagnostics(
        results
    )

    plot_performance(
        results,
        summary,
        "exploitability_max",
        "exploitability",
    )

    plot_performance(
        results,
        summary,
        "nash_gap",
        "nash_gap",
    )

    plot_paired_intervals(
        paired_summary,
        "exploitability_max",
        "paired_exploitability",
    )

    plot_paired_intervals(
        paired_summary,
        "nash_gap",
        "paired_nash_gap",
    )

    plot_coverage(summary)

    plot_actor_entropy(diagnostics)

    print("\nAll six figures generated successfully.")


if __name__ == "__main__":
    main()
