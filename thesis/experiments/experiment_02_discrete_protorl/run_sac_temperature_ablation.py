"""Evaluate a lower initial SAC temperature for Candidate A."""

import copy
import math

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import run_experiment as runner

from .run_candidate_evaluation import (
    read_json,
    validate_dataset,
)

from .run_augmentation_ablation import FixedProbeAgent

from .run_bc_convergence import add_diagnostics

from .run_bc_budget_comparison import dataset_prefix

from .run_prototype_ablation import sha256


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
CONTROL = ROOT / "pilot_01_candidate_evaluation"

OUTPUT = ROOT / "pilot_01_sac_temperature_ablation"

CONTROL_METHOD = "protorl_padding0_k8"
METHOD = "protorl_padding0_k8_low_alpha"

BASE_SEED = 2026
BUDGETS = (100, 500, 1000)
COLLECTION_BUDGET = 1000
TARGET_BC_UPDATES = 16000

INITIAL_ALPHA = 0.01

DEVICE = torch.device("cuda:0")


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    base_config = read_json(SOURCE / "config.json")

    control_metadata = read_json(
        CONTROL / "metadata.json"
    )

    assert read_json(
        CONTROL / "completed.json"
    )["completed"]

    assert control_metadata["base_config"] == base_config
    assert control_metadata["base_seed"] == BASE_SEED

    control_directory = CONTROL / CONTROL_METHOD

    control_config = read_json(
        control_directory / "config.json"
    )

    expected_config = copy.deepcopy(base_config)

    expected_config["protorl"]["agent"][
        "augmentation_padding"
    ] = 0

    expected_config["protorl"]["agent"][
        "num_protos"
    ] = 8

    assert control_config == expected_config

    assert control_config["protocol"] == "cumulative"
    assert control_config["seeds"] == [BASE_SEED]
    assert control_config["budgets"] == list(BUDGETS)

    params = control_config["protorl"]["agent"]

    assert params["init_temperature"] == 0.1
    assert params["target_entropy"] == 1.0
    assert params["T"] == 0.1

    # Change exactly one hyperparameter.
    config = copy.deepcopy(control_config)

    config["protorl"]["agent"][
        "init_temperature"
    ] = INITIAL_ALPHA

    runner.validate_config(config)

    expert_path = SOURCE / "experts.npz"

    assert sha256(expert_path) == (
        control_metadata["expert_file_sha256"]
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

    # Validate the existing control results.
    control_csv = CONTROL / "results.csv"

    control_rows = pd.read_csv(control_csv)

    control_rows = control_rows[
        control_rows["method"] == CONTROL_METHOD
    ]

    assert len(control_rows) == len(BUDGETS)

    assert set(
        control_rows["budget_per_expert"]
    ) == set(BUDGETS)

    assert (
        control_rows["bc_gradient_updates_per_player"]
        == TARGET_BC_UPDATES
    ).all()

    # Prepare fixed observation panels for both experts.
    # These observations are used only for diagnostics.
    probes = {}
    probe_metadata = {}

    for expert_idx in (0, 1):

        source_dataset = (
            SOURCE / f"seed_{BASE_SEED}"
            / "protorl" / f"collection_{COLLECTION_BUDGET}"
            / f"expert_{expert_idx + 1}_dataset.npz"
        )

        with np.load(
            source_dataset,
            allow_pickle=False,
        ) as data:

            assert int(data["expert_idx"].item()) == expert_idx

            states, indices = np.unique(
                data["state_indices"],
                return_index=True,
            )

            observations = data["observations"][indices]

        assert len(states) >= 2

        probes[expert_idx] = (
            torch.from_numpy(observations)
            .mul(255.0)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .to(device=DEVICE, dtype=torch.float32)
        )

        probe_metadata[str(expert_idx)] = {
            "source": str(source_dataset),
            "sha256": sha256(source_dataset),
            "state_indices": states.tolist(),
        }

    source_information = runner.git_information()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    runner.write_json(
        OUTPUT / "metadata.json",
        {
            "source_information": source_information,
            "control_method": CONTROL_METHOD,
            "control_config": control_config,
            "control_results_sha256": sha256(control_csv),
            "config": config,
            "method": METHOD,
            "base_seed": BASE_SEED,
            "budgets": list(BUDGETS),
            "collection_budget": COLLECTION_BUDGET,
            "target_bc_updates": TARGET_BC_UPDATES,
            "bc_epochs_by_budget": epochs_by_budget,
            "expert_file_sha256": sha256(expert_path),
            "fixed_probes": probe_metadata,
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    directory = OUTPUT / METHOD
    directory.mkdir(exist_ok=False)

    runner.write_json(
        directory / "config.json",
        config,
    )

    collected = {}

    for explorer_idx in (0, 1):

        expert_idx = 1 - explorer_idx

        exploration_seed = runner.derive_seed(
            BASE_SEED,
            0,
            explorer_idx,
        )

        FixedProbeAgent.probe = probes[expert_idx]

        print(
            f"\nExplorer={explorer_idx + 1}, "
            f"expert={expert_idx + 1}, "
            f"initial alpha={INITIAL_ALPHA}",
            flush=True,
        )

        with patch.object(
            runner,
            "ProtoAgent",
            FixedProbeAgent,
        ):

            result, elapsed = runner.explore(
                method="protorl",
                game=game,
                expert_policies=experts,
                explorer_idx=explorer_idx,
                budget=COLLECTION_BUDGET,
                seed=exploration_seed,
                device=DEVICE,
                config=config,
            )

        validate_dataset(
            result,
            expert_idx,
            experts,
        )

        runner.save_exploration(
            result,
            directory,
            exploration_seed,
            elapsed,
        )

        collected[expert_idx] = result

        print(
            "Unique states:",
            len({
                example.state_idx
                for example in result.examples
            }),
            flush=True,
        )

    assert set(collected) == {0, 1}

    rows = []

    for budget in BUDGETS:

        epochs = epochs_by_budget[budget]

        training_config = copy.deepcopy(config)

        training_config["bc"]["epochs"] = epochs

        prefix = {
            expert_idx: dataset_prefix(result, budget)
            for expert_idx, result in collected.items()
        }

        print(
            f"\nEvaluating budget={budget}, "
            f"BC epochs={epochs}",
            flush=True,
        )

        row = runner.evaluate_budget(
            game=game,
            collected=prefix,
            method=METHOD,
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

    assert len(rows) == len(BUDGETS)

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "new_expert_queries": 2000,
            "bc_models_trained": 6,
            "num_evaluations": len(rows),
            "initial_temperature": INITIAL_ALPHA,
        },
    )

    print("\nSAC temperature ablation completed.")


if __name__ == "__main__":
    main()
