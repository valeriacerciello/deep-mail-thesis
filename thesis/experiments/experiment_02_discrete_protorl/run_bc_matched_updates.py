
"""Investigate BC optimization under matched gradient-update budgets."""

import copy
import json
import math

from pathlib import Path

import pandas as pd
import torch

from .run_experiment import (
    build_game,
    evaluate_budget,
    git_information,
    write_json,
)

from .run_bc_convergence import (
    load_dataset,
    add_diagnostics,
)

from .run_bc_budget_comparison import (
    dataset_prefix,
    sha256,
)


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
PREVIOUS = ROOT / "pilot_01_bc_budget_comparison"
OUTPUT = ROOT / "pilot_01_bc_matched_updates"

SEED = 2026
COLLECTION_BUDGET = 1000
TARGET_UPDATES = 16000

METHODS = ("dqn", "protorl")
BUDGETS = (100, 500)

DEVICE = torch.device("cuda:0")


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with (PREVIOUS / "metadata.json").open() as file:
        metadata = json.load(file)

    with (PREVIOUS / "completed.json").open() as file:
        completion = json.load(file)

    assert completion["completed"]
    assert completion["num_evaluations"] == 6

    config = metadata["config"]

    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [SEED]
    assert config["bc"]["batch_size"] == 64
    assert config["bc"]["epochs"] == 1000

    # Verify the original exploration datasets.
    input_hashes = metadata["input_dataset_sha256"]

    for relative_path, expected_hash in input_hashes.items():

        if sha256(SOURCE / relative_path) != expected_hash:
            raise RuntimeError(
                f"Dataset has changed: {relative_path}"
            )

    print("All dataset hashes verified.")

    game = build_game()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_json(
        OUTPUT / "metadata.json",
        {
            "source": str(SOURCE),
            "previous_comparison": str(PREVIOUS),
            "source_information": git_information(),
            "input_dataset_sha256": input_hashes,
            "base_config": config,
            "target_gradient_updates": TARGET_UPDATES,
            "additional_expert_queries": 0,
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    rows = []

    for method in METHODS:

        directory = (
            SOURCE / f"seed_{SEED}" / method
            / f"collection_{COLLECTION_BUDGET}"
        )

        collected = {
            expert_idx: load_dataset(
                directory
                / f"expert_{expert_idx + 1}_dataset.npz",
                expert_idx,
            )
            for expert_idx in (0, 1)
        }

        for budget in BUDGETS:

            batch_size = config["bc"]["batch_size"]

            updates_per_epoch = math.ceil(
                budget / batch_size
            )

            epochs = math.ceil(
                TARGET_UPDATES / updates_per_epoch
            )

            training_config = copy.deepcopy(config)
            training_config["bc"]["epochs"] = epochs

            prefix = {
                expert_idx: dataset_prefix(result, budget)
                for expert_idx, result in collected.items()
            }

            destination = OUTPUT / method / f"budget_{budget}"

            destination.mkdir(
                parents=True,
                exist_ok=False,
            )

            print(
                f"\nMethod={method}, budget={budget}, "
                f"epochs={epochs}",
                flush=True,
            )

            row = evaluate_budget(
                game=game,
                collected=prefix,
                method=method,
                seed=SEED,
                budget=budget,
                collection_budget=COLLECTION_BUDGET,
                device=DEVICE,
                config=training_config,
                directory=destination,
            )

            row["bc_epochs"] = epochs

            row["bc_gradient_updates_per_player"] = (
                epochs * updates_per_epoch
            )

            row = add_diagnostics(
                row,
                destination / f"policies_budget_{budget}.npz",
                prefix,
            )

            rows.append(row)

            pd.DataFrame(rows).to_csv(
                OUTPUT / "results.csv",
                index=False,
            )

            print("Exploitability:", row["exploitability_max"])
            print("BC accuracy P1:", row["accuracy_p1"])
            print("BC accuracy P2:", row["accuracy_p2"])

    assert len(rows) == 4

    write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "num_evaluations": len(rows),
            "new_bc_models": 8,
            "additional_expert_queries": 0,
        },
    )

    print("\nMatched-update BC experiment completed.")


if __name__ == "__main__":
    main()
