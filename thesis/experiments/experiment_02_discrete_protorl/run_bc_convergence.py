
"""Investigate BC convergence using the saved Pilot 01 datasets."""

import copy
import hashlib
import json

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

from thesis.algorithms.discrete_protorl.exploration import (
    ExpertExample,
    ExplorationResult,
)


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
OUTPUT = ROOT / "pilot_01_bc_convergence"

BUDGET = 1000
SEED = 2026
METHODS = ("dqn", "protorl")
EPOCHS = (500, 1000)
DEVICE = torch.device("cuda:0")


def load_dataset(path, expert_idx):
    """Reconstruct the original BC dataset without exploration."""

    with np.load(path, allow_pickle=False) as data:

        observations = data["observations"]
        actions = data["expert_actions"]
        states = data["state_indices"]
        episodes = data["episode_indices"]

        assert int(data["expert_idx"].item()) == expert_idx

    assert observations.shape == (BUDGET, 3, 32, 32)
    assert observations.dtype == np.float32

    assert actions.shape == (BUDGET,)
    assert states.shape == (BUDGET,)
    assert episodes.shape == (BUDGET,)

    assert np.all((actions >= 0) & (actions < 4))
    assert np.all((states >= 0) & (states < 600))
    assert np.all(np.isfinite(observations))

    examples = [
        ExpertExample(
            state=torch.from_numpy(observations[i].copy()),
            expert_action=torch.tensor(
                actions[i],
                dtype=torch.long,
            ),
            state_idx=int(states[i]),
            episode_idx=int(episodes[i]),
        )
        for i in range(BUDGET)
    ]

    return ExplorationResult(
        expert_idx=expert_idx,
        examples=examples,
        training_metrics=[],
    )


def policy_diagnostics(policy, result):
    """Evaluate the final policy on the complete training dataset."""

    states = np.array([
        example.state_idx
        for example in result.examples
    ])

    actions = np.array([
        example.expert_action.item()
        for example in result.examples
    ])

    probabilities = policy[states]

    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0)
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    label_probs = probabilities[
        np.arange(len(actions)), actions
    ]

    with np.errstate(divide="ignore"):
        bc_ce = -np.log(label_probs).mean()

    counts = np.bincount(actions, minlength=4)
    frequencies = counts / len(actions)

    positive = frequencies[frequencies > 0]

    constant_ce = -np.sum(
        positive * np.log(positive)
    )

    predictions = probabilities.argmax(axis=1)

    unique_probs = policy[np.unique(states)]

    mean_policy = unique_probs.mean(axis=0)

    mean_tv = (
        0.5 * np.abs(
            unique_probs - mean_policy
        ).sum(axis=1)
    ).mean()

    right_mask = actions == 1
    up_mask = actions == 2

    return {
        "bc_ce": float(bc_ce),
        "constant_ce": float(constant_ce),
        "ce_improvement": float(constant_ce - bc_ce),
        "accuracy": float(np.mean(predictions == actions)),
        "majority_accuracy": float(frequencies.max()),
        "right_accuracy": float(
            np.mean(predictions[right_mask] == 1)
        ),
        "up_accuracy": float(
            np.mean(predictions[up_mask] == 2)
        ),
        "mean_tv": float(mean_tv),
    }


def add_diagnostics(row, policy_path, collected):

    with np.load(policy_path, allow_pickle=False) as data:

        policies = {
            0: data["mu"],
            1: data["nu"],
        }

    for expert_idx in (0, 1):

        diagnostics = policy_diagnostics(
            policies[expert_idx],
            collected[expert_idx],
        )

        for name, value in diagnostics.items():

            row[f"{name}_p{expert_idx + 1}"] = value

    return row


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with (SOURCE / "config.json").open() as file:
        config = json.load(file)

    with (SOURCE / "completed.json").open() as file:
        completion = json.load(file)

    assert completion["completed"]
    assert completion["num_evaluations"] == 6

    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [SEED]
    assert config["bc"]["epochs"] == 100
    assert config["bc"]["batch_size"] == 64
    assert max(config["budgets"]) == BUDGET

    original_results = pd.read_csv(
        SOURCE / "results.csv"
    )

    game = build_game()

    assert game.num_states == 600

    # Load and verify all input datasets before training.
    datasets = {}
    input_hashes = {}

    with np.load(
        SOURCE / "experts.npz",
        allow_pickle=False,
    ) as data:

        experts = {
            0: data["mu_E_vi"],
            1: data["nu_E_vi"],
        }

    for method in METHODS:

        directory = (
            SOURCE / f"seed_{SEED}"
            / method / f"collection_{BUDGET}"
        )

        collected = {}

        for expert_idx in (0, 1):

            path = (
                directory
                / f"expert_{expert_idx + 1}_dataset.npz"
            )

            result = load_dataset(path, expert_idx)

            # Confirm that all labels match the deterministic expert.
            for example in result.examples:

                probability = experts[expert_idx][
                    example.state_idx,
                    example.expert_action.item(),
                ]

                assert np.isclose(probability, 1.0)

            collected[expert_idx] = result

            input_hashes[str(path.relative_to(SOURCE))] = (
                hashlib.sha256(path.read_bytes()).hexdigest()
            )

        datasets[method] = collected

    # Refuse to overwrite an existing convergence experiment.
    OUTPUT.mkdir(parents=True, exist_ok=False)

    write_json(
        OUTPUT / "metadata.json",
        {
            "source": str(SOURCE),
            "source_information": git_information(),
            "input_dataset_sha256": input_hashes,
            "pilot_config": config,
            "budget_per_expert": BUDGET,
            "seed": SEED,
            "epochs": [100, *EPOCHS],
            "additional_expert_queries": 0,
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    rows = []

    for method in METHODS:

        collected = datasets[method]

        directory = (
            SOURCE / f"seed_{SEED}"
            / method / f"collection_{BUDGET}"
        )

        # Reuse the existing 100-epoch result.
        existing = original_results[
            (original_results["method"] == method)
            & (original_results["seed"] == SEED)
            & (original_results["budget_per_expert"] == BUDGET)
        ]

        assert len(existing) == 1

        row = existing.iloc[0].to_dict()

        for expert_idx in (0, 1):

            assert row[f"bc_seed_p{expert_idx + 1}"] == (
                derive_seed(SEED, 1, expert_idx)
            )

        row["bc_epochs"] = 100

        row = add_diagnostics(
            row,
            directory / f"policies_budget_{BUDGET}.npz",
            collected,
        )

        rows.append(row)

        pd.DataFrame(rows).to_csv(
            OUTPUT / "results.csv",
            index=False,
        )

        for epochs in EPOCHS:

            print(
                f"\nMethod={method}, "
                f"budget={BUDGET}, epochs={epochs}",
                flush=True,
            )

            training_config = copy.deepcopy(config)
            training_config["bc"]["epochs"] = epochs

            destination = (
                OUTPUT / method / f"epochs_{epochs}"
            )

            destination.mkdir(
                parents=True,
                exist_ok=False,
            )

            row = evaluate_budget(
                game=game,
                collected=collected,
                method=method,
                seed=SEED,
                budget=BUDGET,
                collection_budget=BUDGET,
                device=DEVICE,
                config=training_config,
                directory=destination,
            )

            row["bc_epochs"] = epochs

            row = add_diagnostics(
                row,
                destination / f"policies_budget_{BUDGET}.npz",
                collected,
            )

            rows.append(row)

            # Save intermediate results after every evaluation.
            pd.DataFrame(rows).to_csv(
                OUTPUT / "results.csv",
                index=False,
            )

            print(
                "Exploitability:",
                row["exploitability_max"],
            )

            print(
                "BC accuracy:",
                row["accuracy_p1"],
                row["accuracy_p2"],
            )

    assert len(rows) == 6

    write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "num_evaluations": len(rows),
            "new_bc_models": 8,
            "additional_expert_queries": 0,
        },
    )

    print("\nBC convergence experiment completed.")


if __name__ == "__main__":
    main()
