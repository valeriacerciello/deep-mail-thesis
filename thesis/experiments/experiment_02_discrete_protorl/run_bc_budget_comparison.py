
"""Evaluate Pilot 01 datasets using 1000 BC epochs at every budget."""

import copy
import hashlib
import json
import shutil

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .run_experiment import (
    build_game,
    evaluate_budget,
    derive_seed,
    git_information,
    write_json,
)

from .run_bc_convergence import (
    load_dataset,
    add_diagnostics,
)

from thesis.algorithms.discrete_protorl.exploration import (
    ExplorationResult,
)


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
CONVERGENCE = ROOT / "pilot_01_bc_convergence"
OUTPUT = ROOT / "pilot_01_bc_budget_comparison"

SEED = 2026
BUDGETS = (100, 500, 1000)
COLLECTION_BUDGET = 1000
BC_EPOCHS = 1000
METHODS = ("dqn", "protorl")
DEVICE = torch.device("cuda:0")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_prefix(result, budget):
    """Preserve the chronological order of the collected examples."""

    if not 0 < budget <= len(result.examples):
        raise ValueError("Invalid prefix budget")

    return ExplorationResult(
        expert_idx=result.expert_idx,
        examples=result.examples[:budget],
        training_metrics=[],
    )


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with (SOURCE / "config.json").open() as file:
        original_config = json.load(file)

    with (CONVERGENCE / "metadata.json").open() as file:
        convergence_metadata = json.load(file)

    with (CONVERGENCE / "completed.json").open() as file:
        completion = json.load(file)

    assert completion["completed"]
    assert completion["num_evaluations"] == 6

    assert original_config == convergence_metadata["pilot_config"]
    assert original_config["seeds"] == [SEED]
    assert original_config["protocol"] == "cumulative"
    assert original_config["budgets"] == list(BUDGETS)

    config = copy.deepcopy(original_config)
    config["bc"]["epochs"] = BC_EPOCHS

    # Verify that the input datasets have not changed.
    input_hashes = convergence_metadata[
        "input_dataset_sha256"
    ]

    for relative_path, expected_hash in input_hashes.items():

        path = SOURCE / relative_path

        if sha256(path) != expected_hash:
            raise RuntimeError(
                f"Dataset has changed: {path}"
            )

    print("All input dataset hashes verified.")

    previous_results = pd.read_csv(
        CONVERGENCE / "results.csv"
    )

    game = build_game()

    # Preserve the previous experiments.
    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_json(
        OUTPUT / "metadata.json",
        {
            "source": str(SOURCE),
            "convergence_source": str(CONVERGENCE),
            "source_information": git_information(),
            "input_dataset_sha256": input_hashes,
            "convergence_results_sha256": sha256(
                CONVERGENCE / "results.csv"
            ),
            "config": config,
            "additional_expert_queries": 0,
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    rows = []

    for method in METHODS:

        source_directory = (
            SOURCE / f"seed_{SEED}" / method
            / f"collection_{COLLECTION_BUDGET}"
        )

        # Load the full datasets only once per method.
        collected = {
            expert_idx: load_dataset(
                source_directory
                / f"expert_{expert_idx + 1}_dataset.npz",
                expert_idx,
            )
            for expert_idx in (0, 1)
        }

        for budget in BUDGETS:

            print(
                f"\nMethod={method}, budget={budget}, "
                f"BC epochs={BC_EPOCHS}",
                flush=True,
            )

            destination = OUTPUT / method / f"budget_{budget}"

            destination.mkdir(
                parents=True,
                exist_ok=False,
            )

            prefix = {
                expert_idx: dataset_prefix(result, budget)
                for expert_idx, result in collected.items()
            }

            policy_path = (
                destination / f"policies_budget_{budget}.npz"
            )

            if budget == COLLECTION_BUDGET:

                # Reuse the completed 1000-epoch evaluation.
                existing = previous_results[
                    (previous_results["method"] == method)
                    & (previous_results["seed"] == SEED)
                    & (previous_results["bc_epochs"] == BC_EPOCHS)
                    & (
                        previous_results["budget_per_expert"]
                        == budget
                    )
                ]

                assert len(existing) == 1

                row = existing.iloc[0].to_dict()

                existing_policy = (
                    CONVERGENCE / method
                    / f"epochs_{BC_EPOCHS}"
                    / f"policies_budget_{budget}.npz"
                )

                shutil.copy2(existing_policy, policy_path)

                row["reused_evaluation"] = True

            else:

                # Train fresh BC models on the requested prefix.
                row = evaluate_budget(
                    game=game,
                    collected=prefix,
                    method=method,
                    seed=SEED,
                    budget=budget,
                    collection_budget=COLLECTION_BUDGET,
                    device=DEVICE,
                    config=config,
                    directory=destination,
                )

                row["reused_evaluation"] = False

            for expert_idx in (0, 1):

                assert row[f"bc_seed_p{expert_idx + 1}"] == (
                    derive_seed(SEED, 1, expert_idx)
                )

            row["bc_epochs"] = BC_EPOCHS

            # Diagnostics must use the prefix, not the full dataset.
            row = add_diagnostics(
                row,
                policy_path,
                prefix,
            )

            rows.append(row)

            pd.DataFrame(rows).to_csv(
                OUTPUT / "results.csv",
                index=False,
            )

            print("Exploitability:", row["exploitability_max"])
            print("Nash gap:", row["nash_gap"])
            print("BC accuracy P1:", row["accuracy_p1"])
            print("BC accuracy P2:", row["accuracy_p2"])

    assert len(rows) == 6
    assert sum(r["reused_evaluation"] for r in rows) == 2

    write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "num_evaluations": len(rows),
            "new_evaluations": 4,
            "reused_evaluations": 2,
            "new_bc_models": 8,
            "additional_expert_queries": 0,
        },
    )

    print("\nBC budget comparison completed.")


if __name__ == "__main__":
    main()
