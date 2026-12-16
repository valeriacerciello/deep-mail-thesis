"""Export reproducible LaTeX tables for the final gridworld experiment."""

import numpy as np

from .analyze_final_gridworld import (
    FINAL_ROOT,
    METHODS,
    BUDGETS,
    COMPARISONS,
    load_validated_results,
    compute_descriptive_statistics,
    compute_paired_comparisons,
    compute_exploration_diagnostics,
)


TABLE_DIR = FINAL_ROOT / "analysis" / "tables"

LABELS = {
    "dqn": "DQN",
    "uniform": "Uniform",
    "protorl": "ProtoRL",
    "protorl_low_alpha": r"ProtoRL-low-$\alpha$",
}


def format_number(value):
    """Preserve small nonzero values in scientific notation."""

    if not np.isfinite(value):
        return "--"

    if value != 0 and abs(value) < 0.001:

        mantissa, exponent = f"{value:.3e}".split("e")

        return (
            rf"${mantissa}\times10^{{{int(exponent)}}}$"
        )

    return f"{value:.4f}"


def write_table(filename, alignment, headers, rows):
    """Write a booktabs-compatible LaTeX tabular environment."""

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]

    for row in rows:

        lines.append(
            " & ".join(str(value) for value in row)
            + r" \\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
    ])

    path = TABLE_DIR / filename

    path.write_text("\n".join(lines) + "\n")

    print("Saved:", path)


def export_performance(summary, metric, filename):
    """Export mean, sample standard deviation and median."""

    rows = []

    for budget in BUDGETS:

        for method in METHODS:

            stats = summary.loc[
                (budget, method), metric
            ]

            rows.append([
                budget,
                LABELS[method],
                format_number(stats["mean"]),
                format_number(stats["std"]),
                format_number(stats["median"]),
            ])

    write_table(
        filename,
        "rlrrr",
        [
            "Budget",
            "Method",
            "Mean",
            "Std.",
            "Median",
        ],
        rows,
    )


def export_paired(summary, metric, filename):
    """Export paired differences and bootstrap intervals."""

    rows = []

    for first, second in COMPARISONS:

        for budget in BUDGETS:

            subset = summary.loc[
                (summary["metric"] == metric)
                & (summary["first_method"] == first)
                & (summary["second_method"] == second)
                & (summary["budget_per_expert"] == budget)
            ]

            if len(subset) != 1:
                raise ValueError(
                    "Expected exactly one paired summary"
                )

            row = subset.iloc[0]

            interval = (
                f"[{row['ci_lower']:.4f}, "
                f"{row['ci_upper']:.4f}]"
            )

            rows.append([
                f"{LABELS[first]} -- {LABELS[second]}",
                budget,
                format_number(row["mean_difference"]),
                format_number(row["median_difference"]),
                interval,
                f"{int(row['wins'])}/{int(row['num_seeds'])}",
            ])

    write_table(
        filename,
        "lrrrrr",
        [
            "Comparison",
            "Budget",
            "Mean",
            "Median",
            r"95\% CI",
            "Wins",
        ],
        rows,
    )


def export_coverage(summary):
    """Export mean and standard deviation of state coverage."""

    rows = []

    for budget in BUDGETS:

        for method in METHODS:

            first = summary.loc[
                (budget, method), "unique_states_p1"
            ]

            second = summary.loc[
                (budget, method), "unique_states_p2"
            ]

            rows.append([
                budget,
                LABELS[method],
                rf"${first['mean']:.1f}\pm{first['std']:.2f}$",
                rf"${second['mean']:.1f}\pm{second['std']:.2f}$",
            ])

    write_table(
        "state_coverage.tex",
        "rlrr",
        [
            "Budget",
            "Method",
            "Expert 1",
            "Expert 2",
        ],
        rows,
    )


def export_exploration_diagnostics(summary):
    """Export full-collection exploration diagnostics."""

    rows = []

    for expert in (1, 2):

        for method in METHODS:

            stats = summary.loc[(expert, method)]

            rows.append([
                expert,
                LABELS[method],
                format_number(
                    stats["recent_actor_entropy"]["mean"]
                ),
                format_number(
                    stats["recent_actor_entropy"]["std"]
                ),
                format_number(
                    stats["final_alpha"]["mean"]
                ),
                f"{stats['exploration_seconds']['mean']:.2f}",
            ])

    write_table(
        "exploration_diagnostics.tex",
        "rlrrrr",
        [
            "Expert",
            "Method",
            "Entropy",
            "Entropy std.",
            r"Final $\alpha$",
            "Time (s)",
        ],
        rows,
    )


def main():

    results = load_validated_results()

    summary = compute_descriptive_statistics(results)

    _, paired_summary = compute_paired_comparisons(
        results
    )

    _, exploration_summary = (
        compute_exploration_diagnostics(results)
    )

    export_performance(
        summary,
        "exploitability_max",
        "exploitability.tex",
    )

    export_performance(
        summary,
        "nash_gap",
        "nash_gap.tex",
    )

    export_paired(
        paired_summary,
        "exploitability_max",
        "paired_exploitability.tex",
    )

    export_paired(
        paired_summary,
        "nash_gap",
        "paired_nash_gap.tex",
    )

    export_coverage(summary)

    export_exploration_diagnostics(
        exploration_summary
    )

    print("\nAll six LaTeX tables exported successfully.")


if __name__ == "__main__":
    main()
