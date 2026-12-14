"""Evaluate combined ProtoRL candidates using matched BC updates."""

import copy
import json
import math
import shutil

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import run_experiment as runner

from .run_bc_convergence import (
    load_dataset,
    add_diagnostics,
)

from .run_bc_budget_comparison import dataset_prefix

from .run_prototype_ablation import sha256


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
COMBINED = ROOT / "pilot_01_combined_ablation"
OUTPUT = ROOT / "pilot_01_candidate_evaluation"

BASE_SEED = 2026
BUDGETS = (100, 500, 1000)
COLLECTION_BUDGET = 1000
TARGET_BC_UPDATES = 16000

CANDIDATES = {
    "protorl_padding0_k8": 8,
    "protorl_padding0_k16": 16,
}

DEVICE = torch.device("cuda:0")


def read_json(path):

    with path.open() as file:
        return json.load(file)


def validate_dataset(result, expert_idx, experts):

    assert result.expert_idx == expert_idx
    assert len(result.examples) == COLLECTION_BUDGET

    for example in result.examples:

        expected_action = int(
            np.argmax(
                experts[expert_idx][example.state_idx]
            )
        )

        assert example.expert_action.item() == expected_action


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    config = read_json(SOURCE / "config.json")

    combined_metadata = read_json(
        COMBINED / "metadata.json"
    )

    assert read_json(
        COMBINED / "completed.json"
    )["completed"]

    assert combined_metadata["base_config"] == config
    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [BASE_SEED]
    assert config["budgets"] == list(BUDGETS)

    assert combined_metadata["explorer_idx"] == 0
    assert combined_metadata["expert_idx"] == 1
    assert combined_metadata["budget"] == COLLECTION_BUDGET

    expert_path = SOURCE / "experts.npz"

    assert sha256(expert_path) == (
        combined_metadata["expert_file_sha256"]
    )

    with np.load(
        expert_path,
        allow_pickle=False,
    ) as data:

        experts = [
            data["mu_E_vi"],
            data["nu_E_vi"],
        ]

    game = runner.build_game()

    for policy in experts:

        assert np.allclose(
            policy.max(axis=1),
            1.0,
        )

    expert_evaluation = runner.evaluate_policy_pair(
        game,
        experts[0],
        experts[1],
    )

    assert abs(
        expert_evaluation.exploitability_max
    ) < 1e-4

    batch_size = config["bc"]["batch_size"]

    assert batch_size == 64

    epochs_by_budget = {
        budget: math.ceil(
            TARGET_BC_UPDATES
            / math.ceil(budget / batch_size)
        )
        for budget in BUDGETS
    }

    # Validate all reused datasets before starting exploration.
    candidate_configs = {}
    source_datasets = {}

    for method, num_protos in CANDIDATES.items():

        source_directory = COMBINED / (
            f"padding_0_prototypes_{num_protos}"
        )

        candidate_config = copy.deepcopy(config)

        candidate_config["protorl"]["agent"][
            "augmentation_padding"
        ] = 0

        candidate_config["protorl"]["agent"][
            "num_protos"
        ] = num_protos

        assert read_json(
            source_directory / "config.json"
        ) == candidate_config

        source_metrics = read_json(
            source_directory
            / "expert_2_exploration.json"
        )

        assert source_metrics["expert_idx"] == 1
        assert source_metrics["explorer_idx"] == 0

        assert source_metrics["num_examples"] == (
            COLLECTION_BUDGET
        )

        assert source_metrics["exploration_seed"] == (
            runner.derive_seed(BASE_SEED, 0, 0)
        )

        dataset_path = (
            source_directory / "expert_2_dataset.npz"
        )

        result = load_dataset(dataset_path, 1)

        validate_dataset(result, 1, experts)

        candidate_configs[method] = candidate_config
        source_datasets[method] = dataset_path

    source_information = runner.git_information()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    runner.write_json(
        OUTPUT / "metadata.json",
        {
            "source_information": source_information,
            "base_config": config,
            "base_seed": BASE_SEED,
            "candidates": CANDIDATES,
            "budgets": list(BUDGETS),
            "collection_budget": COLLECTION_BUDGET,
            "target_bc_updates": TARGET_BC_UPDATES,
            "bc_epochs_by_budget": epochs_by_budget,
            "expert_file_sha256": sha256(expert_path),
            "combined_source": str(COMBINED),
            "reused_expert_2_datasets": {
                method: {
                    "path": str(path),
                    "sha256": sha256(path),
                }
                for method, path in source_datasets.items()
            },
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    rows = []

    for method, candidate_config in candidate_configs.items():

        directory = OUTPUT / method

        directory.mkdir(exist_ok=False)

        runner.write_json(
            directory / "config.json",
            candidate_config,
        )

        source_path = source_datasets[method]

        # Reuse the existing expert 2 dataset.
        shutil.copy2(
            source_path,
            directory / "expert_2_dataset.npz",
        )

        shutil.copy2(
            source_path.parent / "expert_2_exploration.json",
            directory / "expert_2_exploration.json",
        )

        assert sha256(
            directory / "expert_2_dataset.npz"
        ) == sha256(source_path)

        expert_2_result = load_dataset(
            directory / "expert_2_dataset.npz",
            1,
        )

        # Collect only the missing expert 1 dataset.
        explorer_idx = 1

        exploration_seed = runner.derive_seed(
            BASE_SEED,
            0,
            explorer_idx,
        )

        print(
            f"\nCollecting expert 1 dataset: {method}",
            flush=True,
        )

        expert_1_result, elapsed = runner.explore(
            method="protorl",
            game=game,
            expert_policies=experts,
            explorer_idx=explorer_idx,
            budget=COLLECTION_BUDGET,
            seed=exploration_seed,
            device=DEVICE,
            config=candidate_config,
        )

        validate_dataset(
            expert_1_result,
            0,
            experts,
        )

        runner.save_exploration(
            expert_1_result,
            directory,
            exploration_seed,
            elapsed,
        )

        collected = {
            0: expert_1_result,
            1: expert_2_result,
        }

        for budget in BUDGETS:

            epochs = epochs_by_budget[budget]

            training_config = copy.deepcopy(
                candidate_config
            )

            training_config["bc"]["epochs"] = epochs

            prefix = {
                expert_idx: dataset_prefix(result, budget)
                for expert_idx, result in collected.items()
            }

            print(
                f"\nEvaluating {method}: "
                f"budget={budget}, epochs={epochs}",
                flush=True,
            )

            row = runner.evaluate_budget(
                game=game,
                collected=prefix,
                method=method,
                seed=BASE_SEED,
                budget=budget,
                collection_budget=COLLECTION_BUDGET,
                device=DEVICE,
                config=training_config,
                directory=directory,
            )

            row["bc_epochs"] = epochs

            row["bc_gradient_updates_per_player"] = (
                epochs * math.ceil(budget / batch_size)
            )

            assert (
                row["bc_gradient_updates_per_player"]
                == TARGET_BC_UPDATES
            )

            row = add_diagnostics(
                row,
                directory / f"policies_budget_{budget}.npz",
                prefix,
            )

            rows.append(row)

            pd.DataFrame(rows).to_csv(
                OUTPUT / "results.csv",
                index=False,
            )

            print(
                "Maximum exploitability:",
                row["exploitability_max"],
                flush=True,
            )

            print(
                "Nash gap:",
                row["nash_gap"],
                flush=True,
            )

    assert len(rows) == (
        len(CANDIDATES) * len(BUDGETS)
    )

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "new_expert_queries": 2000,
            "reused_expert_labels": 2000,
            "bc_models_trained": 12,
            "num_evaluations": len(rows),
        },
    )

    print("\nCandidate evaluation completed.")


if __name__ == "__main__":
    main()
