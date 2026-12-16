"""Analysis of the frozen final gridworld experiment.

The analysis follows FINAL_GRIDWORLD_PROTOCOL.md.
The independent experimental unit is the base seed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run_experiment import derive_seed


REPO_ROOT = Path(__file__).resolve().parents[3]

EXPERIMENT_ROOT = Path(__file__).resolve().parent

RESULTS_ROOT = (
    REPO_ROOT
    / "thesis/results/experiment_02_discrete_protorl"
)

FINAL_ROOT = RESULTS_ROOT / "final_gridworld"

FROZEN_COMMIT = "ff48955"

SEEDS = list(range(2030, 2040))

METHODS = [
    "dqn",
    "uniform",
    "protorl",
    "protorl_low_alpha",
]

BUDGETS = [100, 500, 1000]

BC_UPDATES = 16000

BC_EPOCHS = {
    100: 8000,
    500: 2000,
    1000: 1000,
}

NUMERICAL_TOLERANCE = 1e-4


def read_json(path):
    """Read a saved JSON file."""
    with path.open() as file:
        return json.load(file)


def require(condition, message):
    """Raise an informative error when validation fails."""
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    """Compute the fingerprint of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_completion(completion, seed):
    """Validate the completion counters of one seed."""

    expected = {
        "completed": True,
        "seed": seed,
        "num_methods": 4,
        "num_evaluations": 12,
        "num_exploration_runs": 8,
        "expert_queries": 8000,
        "bc_models_trained": 24,
    }

    for key, value in expected.items():

        require(
            completion.get(key) == value,
            f"Seed {seed}: invalid completion field {key}",
        )


def validate_metadata(
    metadata,
    seed,
    frozen_spec,
    expert_hash,
    reference_game,
):
    """Verify experimental provenance and configuration."""

    require(
        metadata["seed"] == seed,
        f"Seed {seed}: metadata seed mismatch",
    )

    source = metadata["source_information"]

    require(
        source["commit"].startswith(FROZEN_COMMIT),
        f"Seed {seed}: incorrect source commit",
    )

    require(
        source["working_tree_clean"],
        f"Seed {seed}: source working tree was not clean",
    )

    require(
        metadata["spec"] == frozen_spec,
        f"Seed {seed}: configuration mismatch",
    )

    require(
        metadata["expert_file_sha256"] == expert_hash,
        f"Seed {seed}: expert fingerprint mismatch",
    )

    require(
        metadata["game"] == reference_game,
        f"Seed {seed}: game fingerprint mismatch",
    )

    require(
        metadata["collection_budget"] == max(BUDGETS),
        f"Seed {seed}: incorrect collection budget",
    )

    epochs = {
        int(key): value
        for key, value
        in metadata["bc_epochs_by_budget"].items()
    }

    require(
        epochs == BC_EPOCHS,
        f"Seed {seed}: incorrect BC schedule",
    )


def validate_result_rows(df, seed):
    """Validate all evaluation rows belonging to one seed."""

    require(
        len(df) == len(METHODS) * len(BUDGETS),
        f"Seed {seed}: incorrect number of result rows",
    )

    expected = {
        (seed, method, budget)
        for method in METHODS
        for budget in BUDGETS
    }

    actual = set(zip(
        df["seed"],
        df["method"],
        df["budget_per_expert"],
    ))

    require(
        actual == expected,
        f"Seed {seed}: missing or unexpected combinations",
    )

    require(
        not df.duplicated([
            "seed",
            "method",
            "budget_per_expert",
        ]).any(),
        f"Seed {seed}: duplicate evaluations",
    )

    require(
        (df["protocol"] == "cumulative").all(),
        f"Seed {seed}: incorrect collection protocol",
    )

    require(
        (df["collection_budget_per_expert"] == 1000).all(),
        f"Seed {seed}: incorrect collection budget",
    )

    require(
        (
            df["total_expert_labels"]
            == 2 * df["budget_per_expert"]
        ).all(),
        f"Seed {seed}: incorrect expert-label count",
    )

    require(
        (
            df["bc_gradient_updates_per_player"]
            == BC_UPDATES
        ).all(),
        f"Seed {seed}: unmatched BC optimization budget",
    )

    require(
        (
            df["bc_epochs"]
            == df["budget_per_expert"].map(BC_EPOCHS)
        ).all(),
        f"Seed {seed}: incorrect BC epochs",
    )

    # Match BC initialization seeds across methods
    # and budgets, separately for each expert.

    for expert_idx in (0, 1):

        expected_seed = derive_seed(
            seed, 1, expert_idx
        )

        column = f"bc_seed_p{expert_idx + 1}"

        require(
            (df[column] == expected_seed).all(),
            f"Seed {seed}: incorrect BC seed in {column}",
        )

    # Check the numerical validity of evaluation metrics.

    evaluation_columns = [
        "exploitability_max",
        "nash_gap",
        "deviation_gain_mu",
        "deviation_gain_nu",
    ]

    values = df[evaluation_columns].to_numpy()

    require(
        np.isfinite(values).all(),
        f"Seed {seed}: non-finite evaluation metrics",
    )

    require(
        (values >= -NUMERICAL_TOLERANCE).all(),
        f"Seed {seed}: unexpected negative deviation gain",
    )

    # Independently reconstruct the two aggregate metrics.

    gains_mu = df["deviation_gain_mu"].to_numpy()
    gains_nu = df["deviation_gain_nu"].to_numpy()

    expected_max = np.maximum(gains_mu, gains_nu)
    expected_gap = gains_mu + gains_nu

    require(
        np.allclose(
            df["exploitability_max"],
            expected_max,
            rtol=0.0,
            atol=1e-8,
        ),
        f"Seed {seed}: maximum exploitability mismatch",
    )

    require(
        np.allclose(
            df["nash_gap"],
            expected_gap,
            rtol=0.0,
            atol=1e-8,
        ),
        f"Seed {seed}: Nash gap mismatch",
    )


def load_validated_results():
    """Load all ten seeds after validating the frozen protocol."""

    frozen_spec = read_json(
        EXPERIMENT_ROOT
        / "configs/final_gridworld.json"
    )

    pilot_spec = read_json(
        EXPERIMENT_ROOT
        / "configs/pilot_02.json"
    )

    require(
        frozen_spec["base_config"]["seeds"] == SEEDS,
        "Incorrect held-out seed list",
    )

    # The only permitted difference from Pilot 02
    # is the list of random seeds.

    pilot_spec["base_config"]["seeds"] = SEEDS

    require(
        frozen_spec == pilot_spec,
        "Final configuration differs from Pilot 02",
    )

    expert_path = (
        RESULTS_ROOT / "experts/validated_experts.npz"
    )

    expert_hash = file_sha256(expert_path)

    pilot_metadata = read_json(
        RESULTS_ROOT
        / "preliminary/pilot_02/seed_2027/metadata.json"
    )

    require(
        expert_hash == pilot_metadata["expert_file_sha256"],
        "Expert file differs from Pilot 02",
    )

    reference_game = pilot_metadata["game"]

    frames = []

    for seed in SEEDS:

        directory = FINAL_ROOT / f"seed_{seed}"

        completion = read_json(
            directory / "completed.json"
        )

        metadata = read_json(
            directory / "metadata.json"
        )

        df = pd.read_csv(
            directory / "results.csv"
        )

        validate_completion(completion, seed)

        validate_metadata(
            metadata,
            seed,
            frozen_spec,
            expert_hash,
            reference_game,
        )

        validate_result_rows(df, seed)

        frames.append(df)

        print(f"Seed {seed}: all validation checks passed")

    results = pd.concat(
        frames,
        ignore_index=True,
    )

    require(
        len(results) == 120,
        "Expected exactly 120 evaluations",
    )

    require(
        not results.duplicated([
            "seed",
            "method",
            "budget_per_expert",
        ]).any(),
        "Duplicate evaluations in aggregated results",
    )

    return results.sort_values([
        "budget_per_expert",
        "seed",
        "method",
    ]).reset_index(drop=True)


SUMMARY_METRICS = [
    "exploitability_max",
    "nash_gap",
    "deviation_gain_mu",
    "deviation_gain_nu",
    "unique_states_p1",
    "unique_states_p2",
    "bc_ce_p1",
    "bc_ce_p2",
    "accuracy_p1",
    "accuracy_p2",
]


def validate_diagnostic_metrics(results):
    """Check the numerical validity of additional diagnostics."""

    for metric in SUMMARY_METRICS:

        require(
            metric in results.columns,
            f"Missing summary metric: {metric}",
        )

        require(
            np.isfinite(results[metric]).all(),
            f"Non-finite values in {metric}",
        )

    for player in (1, 2):

        coverage = results[f"unique_states_p{player}"]

        require(
            (coverage >= 1).all(),
            f"Invalid coverage for player {player}",
        )

        require(
            (coverage <= results["budget_per_expert"]).all(),
            f"Coverage exceeds label budget for player {player}",
        )

        require(
            (coverage == np.floor(coverage)).all(),
            f"Non-integer coverage for player {player}",
        )

        accuracy = results[f"accuracy_p{player}"]

        require(
            accuracy.between(0, 1).all(),
            f"Invalid accuracy for player {player}",
        )

        require(
            (results[f"bc_ce_p{player}"] >= 0).all(),
            f"Invalid cross-entropy for player {player}",
        )


def compute_descriptive_statistics(results):
    """Summarize each method and budget across independent seeds."""

    validate_diagnostic_metrics(results)

    grouped = results.groupby(
        ["budget_per_expert", "method"]
    )

    counts = grouped["seed"].nunique()

    require(
        len(counts) == len(BUDGETS) * len(METHODS),
        "Incorrect number of method-budget groups",
    )

    require(
        (counts == len(SEEDS)).all(),
        "Each method-budget group must contain ten seeds",
    )

    # Pandas std() uses the sample standard deviation,
    # with denominator n - 1 by default.
    summary = grouped[SUMMARY_METRICS].agg(
        ["mean", "std", "median"]
    )

    # Explicit and consistent ordering.
    ordered_index = pd.MultiIndex.from_product(
        [BUDGETS, METHODS],
        names=["budget_per_expert", "method"],
    )

    summary = summary.reindex(ordered_index)

    require(
        np.isfinite(summary.to_numpy()).all(),
        "Non-finite descriptive statistics",
    )

    return summary


def save_descriptive_results(results, summary):
    """Save aggregate evaluations and descriptive statistics."""

    analysis_dir = FINAL_ROOT / "analysis"

    analysis_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        analysis_dir / "results.csv",
        index=False,
    )

    # Flatten the hierarchical column names to make
    # the exported CSV easier to use in other scripts.
    flat_summary = summary.copy()

    flat_summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in flat_summary.columns
    ]

    flat_summary.insert(
        0,
        "num_seeds",
        len(SEEDS),
    )

    flat_summary.reset_index().to_csv(
        analysis_dir / "summary.csv",
        index=False,
    )

    print("\nSaved aggregate results:")
    print(analysis_dir / "results.csv")
    print(analysis_dir / "summary.csv")


def print_descriptive_results(results, summary):
    """Display individual evaluations and summary statistics."""

    print("\nINDIVIDUAL MAXIMUM EXPLOITABILITY RESULTS")

    individual = results.pivot(
        index=["budget_per_expert", "seed"],
        columns="method",
        values="exploitability_max",
    ).reindex(columns=METHODS)

    print(
        individual.to_string(
            float_format=lambda x: f"{x:.8f}"
        )
    )

    for metric in SUMMARY_METRICS:

        print("\n" + metric.upper())

        print(
            summary[metric].to_string(
                float_format=lambda x: f"{x:.8f}"
            )
        )


BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 98765
CONFIDENCE_LEVEL = 0.95

COMPARISONS = [
    ("protorl", "dqn"),
    ("protorl", "uniform"),
    ("protorl_low_alpha", "protorl"),
]

COMPARISON_METRICS = [
    "exploitability_max",
    "nash_gap",
]


def generate_bootstrap_indices():
    """Generate shared seed-level bootstrap samples."""

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    indices = rng.integers(
        low=0,
        high=len(SEEDS),
        size=(BOOTSTRAP_RESAMPLES, len(SEEDS)),
    )

    return indices


def paired_bootstrap_interval(
    differences,
    bootstrap_indices,
):
    """Compute a percentile interval for a mean difference."""

    differences = np.asarray(
        differences,
        dtype=np.float64,
    )

    require(
        differences.shape == (len(SEEDS),),
        "Expected one paired difference per seed",
    )

    require(
        np.isfinite(differences).all(),
        "Non-finite paired differences",
    )

    require(
        bootstrap_indices.shape
        == (BOOTSTRAP_RESAMPLES, len(SEEDS)),
        "Incorrect bootstrap index shape",
    )

    require(
        np.issubdtype(
            bootstrap_indices.dtype,
            np.integer,
        ),
        "Bootstrap indices must be integers",
    )

    require(
        (
            (bootstrap_indices >= 0)
            & (bootstrap_indices < len(SEEDS))
        ).all(),
        "Bootstrap indices out of range",
    )

    # Each row corresponds to one bootstrap sample.
    resampled_differences = (
        differences[bootstrap_indices]
    )

    bootstrap_means = (
        resampled_differences.mean(axis=1)
    )

    alpha = 1.0 - CONFIDENCE_LEVEL

    lower, upper = np.quantile(
        bootstrap_means,
        [alpha / 2, 1.0 - alpha / 2],
    )

    return float(lower), float(upper)


def compute_paired_comparisons(results):
    """Compare methods using matched base seeds."""

    # Generate the indices once and reuse them for
    # every metric, budget and method comparison.
    bootstrap_indices = (
        generate_bootstrap_indices()
    )

    individual_rows = []
    summary_rows = []

    for metric in COMPARISON_METRICS:

        for budget in BUDGETS:

            subset = results.loc[
                results["budget_per_expert"] == budget
            ]

            pivot = subset.pivot(
                index="seed",
                columns="method",
                values=metric,
            )

            require(
                set(pivot.index) == set(SEEDS),
                f"Incorrect seed set at budget {budget}",
            )

            require(
                set(pivot.columns) == set(METHODS),
                f"Incorrect methods at budget {budget}",
            )

            # Explicit seed ordering is essential.
            pivot = pivot.reindex(
                index=SEEDS,
                columns=METHODS,
            )

            require(
                np.isfinite(pivot.to_numpy()).all(),
                f"Invalid comparison values: {metric}",
            )

            for first, second in COMPARISONS:

                first_values = (
                    pivot[first].to_numpy()
                )

                second_values = (
                    pivot[second].to_numpy()
                )

                differences = (
                    first_values - second_values
                )

                lower, upper = (
                    paired_bootstrap_interval(
                        differences,
                        bootstrap_indices,
                    )
                )

                wins = int(
                    np.sum(differences < 0)
                )

                losses = int(
                    np.sum(differences > 0)
                )

                ties = int(
                    np.sum(differences == 0)
                )

                require(
                    wins + losses + ties == len(SEEDS),
                    "Incorrect paired outcome counts",
                )

                for i, seed in enumerate(SEEDS):

                    individual_rows.append({
                        "metric": metric,
                        "budget_per_expert": budget,
                        "first_method": first,
                        "second_method": second,
                        "seed": seed,
                        "first_value": first_values[i],
                        "second_value": second_values[i],
                        "difference": differences[i],
                    })

                summary_rows.append({
                    "metric": metric,
                    "budget_per_expert": budget,
                    "first_method": first,
                    "second_method": second,
                    "num_seeds": len(SEEDS),
                    "mean_difference": float(
                        differences.mean()
                    ),
                    "std_difference": float(
                        differences.std(ddof=1)
                    ),
                    "median_difference": float(
                        np.median(differences)
                    ),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "bootstrap_resamples":
                        BOOTSTRAP_RESAMPLES,
                    "bootstrap_seed":
                        BOOTSTRAP_SEED,
                    "confidence_level":
                        CONFIDENCE_LEVEL,
                })

    individual = pd.DataFrame(individual_rows)
    summary = pd.DataFrame(summary_rows)

    expected_groups = (
        len(COMPARISON_METRICS)
        * len(BUDGETS)
        * len(COMPARISONS)
    )

    require(
        len(summary) == expected_groups,
        "Incorrect number of comparison summaries",
    )

    require(
        len(individual)
        == expected_groups * len(SEEDS),
        "Incorrect number of paired differences",
    )

    require(
        (summary["ci_lower"] <= summary["ci_upper"]).all(),
        "Invalid confidence interval bounds",
    )

    return individual, summary


def save_paired_comparisons(individual, summary):
    """Export paired differences and bootstrap intervals."""

    analysis_dir = FINAL_ROOT / "analysis"

    analysis_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    individual.to_csv(
        analysis_dir / "paired_differences.csv",
        index=False,
    )

    summary.to_csv(
        analysis_dir / "paired_summary.csv",
        index=False,
    )

    print("\nSaved paired comparisons:")
    print(analysis_dir / "paired_differences.csv")
    print(analysis_dir / "paired_summary.csv")


def print_paired_comparisons(summary):
    """Display the paired analysis for both metrics."""

    columns = [
        "budget_per_expert",
        "mean_difference",
        "std_difference",
        "median_difference",
        "ci_lower",
        "ci_upper",
        "wins",
        "losses",
        "ties",
    ]

    print("\nPAIRED METHOD COMPARISONS")
    print("Negative differences favour the first method.")
    print("Intervals are pointwise 95% percentile intervals.")

    for metric in COMPARISON_METRICS:

        print("\n" + metric.upper())

        for first, second in COMPARISONS:

            subset = summary.loc[
                (summary["metric"] == metric)
                & (summary["first_method"] == first)
                & (summary["second_method"] == second)
            ]

            print(f"\n{first} minus {second}")

            print(
                subset[columns].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.8f}",
                )
            )


FULL_COLLECTION_METRICS = [
    "exploration_seconds",
    "recent_actor_entropy",
    "final_alpha",
]


def compute_exploration_diagnostics(results):
    """Analyze each full exploration run exactly once."""

    groups = results.groupby(["seed", "method"])

    # Verify that full-collection diagnostics were
    # copied consistently across all budget prefixes.
    for player in (1, 2):

        for metric in FULL_COLLECTION_METRICS:

            column = (
                f"full_collection_{metric}_p{player}"
            )

            require(
                column in results.columns,
                f"Missing exploration diagnostic: {column}",
            )

            counts = groups[column].nunique(
                dropna=False
            )

            require(
                (counts == 1).all(),
                f"Inconsistent full-collection values: {column}",
            )

    full_collection = results.loc[
        results["budget_per_expert"] == max(BUDGETS)
    ]

    require(
        len(full_collection) == len(SEEDS) * len(METHODS),
        "Incorrect number of full-collection rows",
    )

    records = []

    for _, row in full_collection.iterrows():

        for expert in (1, 2):

            record = {
                "seed": int(row["seed"]),
                "method": row["method"],
                "expert": expert,
                "explorer": 3 - expert,
            }

            for metric in FULL_COLLECTION_METRICS:

                column = (
                    f"full_collection_{metric}_p{expert}"
                )

                record[metric] = row[column]

            records.append(record)

    diagnostics = pd.DataFrame(records)

    require(
        len(diagnostics) == 80,
        "Expected 80 full exploration runs",
    )

    require(
        not diagnostics.duplicated([
            "seed", "method", "expert"
        ]).any(),
        "Duplicate full exploration runs",
    )

    seconds = diagnostics["exploration_seconds"]

    require(
        np.isfinite(seconds).all()
        and (seconds > 0).all(),
        "Invalid exploration durations",
    )

    # DQN does not have a SAC actor entropy diagnostic.
    dqn = diagnostics["method"] == "dqn"

    uniform = diagnostics["method"] == "uniform"

    proto = diagnostics["method"].isin([
        "protorl",
        "protorl_low_alpha",
    ])

    entropy = diagnostics["recent_actor_entropy"]

    alpha = diagnostics["final_alpha"]

    require(
        entropy.loc[dqn].isna().all(),
        "Unexpected DQN actor entropy",
    )

    require(
        np.isfinite(entropy.loc[~dqn]).all(),
        "Invalid actor entropy",
    )

    require(
        entropy.loc[~dqn].between(
            -1e-6,
            np.log(4) + 1e-6,
        ).all(),
        "Actor entropy outside categorical bounds",
    )

    require(
        np.allclose(
            entropy.loc[uniform],
            np.log(4),
            rtol=0.0,
            atol=1e-6,
        ),
        "Incorrect uniform policy entropy",
    )

    require(
        alpha.loc[~proto].isna().all(),
        "Unexpected SAC temperature for baseline",
    )

    require(
        np.isfinite(alpha.loc[proto]).all()
        and (alpha.loc[proto] > 0).all(),
        "Invalid final SAC temperature",
    )

    diagnostics["normalized_actor_entropy"] = (
        entropy / np.log(4)
    )

    diagnostics["entropy_deficit"] = (
        np.log(4) - entropy
    )

    diagnostics = diagnostics.sort_values([
        "expert",
        "method",
        "seed",
    ]).reset_index(drop=True)

    metrics = FULL_COLLECTION_METRICS + [
        "normalized_actor_entropy",
        "entropy_deficit",
    ]

    grouped = diagnostics.groupby([
        "expert",
        "method",
    ])

    counts = grouped["seed"].nunique()

    require(
        len(counts) == 8
        and (counts == len(SEEDS)).all(),
        "Incorrect diagnostic group sizes",
    )

    summary = grouped[metrics].agg([
        "count",
        "mean",
        "std",
        "median",
    ])

    ordered_index = pd.MultiIndex.from_product(
        [[1, 2], METHODS],
        names=["expert", "method"],
    )

    summary = summary.reindex(ordered_index)

    return diagnostics, summary


def save_exploration_diagnostics(
    diagnostics,
    summary,
):
    """Export full-collection exploration diagnostics."""

    analysis_dir = FINAL_ROOT / "analysis"

    diagnostics.to_csv(
        analysis_dir / "exploration_diagnostics.csv",
        index=False,
    )

    flat_summary = summary.copy()

    flat_summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in flat_summary.columns
    ]

    flat_summary.reset_index().to_csv(
        analysis_dir / "exploration_summary.csv",
        index=False,
    )

    print("\nSaved full-collection diagnostics:")
    print(analysis_dir / "exploration_diagnostics.csv")
    print(analysis_dir / "exploration_summary.csv")


def print_exploration_diagnostics(
    diagnostics,
    summary,
):
    """Display exploration behavior and computation times."""

    print("\nFULL-COLLECTION EXPLORATION DIAGNOSTICS")

    for metric in [
        "recent_actor_entropy",
        "final_alpha",
        "normalized_actor_entropy",
        "entropy_deficit",
        "exploration_seconds",
    ]:

        print("\n" + metric.upper())

        print(
            summary[metric].to_string(
                float_format=lambda x: f"{x:.8f}"
            )
        )

    print("\nINDIVIDUAL PROTORL ACTOR DIAGNOSTICS")

    columns = [
        "seed",
        "method",
        "expert",
        "recent_actor_entropy",
        "final_alpha",
        "exploration_seconds",
    ]

    proto = diagnostics.loc[
        diagnostics["method"].isin([
            "protorl",
            "protorl_low_alpha",
        ])
    ]

    print(
        proto[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )


def main():

    results = load_validated_results()

    print("\nAll held-out experiments validated successfully.")
    print("Number of seeds:", results["seed"].nunique())
    print("Number of methods:", results["method"].nunique())
    print("Number of budgets:", len(BUDGETS))
    print("Number of evaluations:", len(results))
    print("Frozen source commit:", FROZEN_COMMIT)

    summary = compute_descriptive_statistics(results)

    save_descriptive_results(results, summary)

    print_descriptive_results(results, summary)

    paired_individual, paired_summary = (
        compute_paired_comparisons(results)
    )

    save_paired_comparisons(
        paired_individual,
        paired_summary,
    )

    print_paired_comparisons(paired_summary)

    diagnostics, exploration_summary = (
        compute_exploration_diagnostics(results)
    )

    save_exploration_diagnostics(
        diagnostics,
        exploration_summary,
    )

    print_exploration_diagnostics(
        diagnostics,
        exploration_summary,
    )

    print("\nExploration diagnostic analysis completed.")


    print("\nPaired bootstrap analysis completed successfully.")


    print("\nDescriptive analysis completed successfully.")



if __name__ == "__main__":
    main()
