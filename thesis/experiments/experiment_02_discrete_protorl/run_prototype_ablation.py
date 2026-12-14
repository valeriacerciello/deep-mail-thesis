
"""Investigate the effect of prototype count on ProtoRL learning."""

import copy
import hashlib
import json
import math

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import run_experiment as runner

from .run_augmentation_ablation import FixedProbeAgent

from .run_protorl_diagnostics import DIAGNOSTIC_STEPS


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
CONTROL = ROOT / "pilot_01_augmentation_ablation"
OUTPUT = ROOT / "pilot_01_prototype_ablation"

BASE_SEED = 2026
EXPLORER_IDX = 0
BUDGET = 1000

CONTROL_K = 64
PROTOTYPE_COUNTS = (8, 16, 32)

DEVICE = torch.device("cuda:0")


def sha256(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_diagnostics(rows):

    df = pd.DataFrame(rows)

    # Normalize information by the maximum entropy
    # corresponding to each number of prototypes.
    maximum_entropy = np.log(df["num_protos"])

    for name in [
        "prediction",
        "target_assignment",
        "fixed_prediction",
        "fixed_target_assignment",
    ]:

        df[f"diag_{name}_normalized_information"] = (
            df[f"diag_{name}_information"]
            / maximum_entropy
        )

    df["normalized_repr_loss"] = (
        df["repr_loss"] / maximum_entropy
    )

    df = df.sort_values(["num_protos", "step"])

    df.to_csv(
        OUTPUT / "diagnostics.csv",
        index=False,
    )


def dataset_summary(path, num_protos, elapsed):

    with np.load(path, allow_pickle=False) as data:

        states = data["state_indices"]

        assert len(states) == BUDGET
        assert int(data["expert_idx"].item()) == 1

    return {
        "num_protos": num_protos,
        "unique_states_100": len(np.unique(states[:100])),
        "unique_states_500": len(np.unique(states[:500])),
        "unique_states_1000": len(np.unique(states)),
        "exploration_seconds": elapsed,
        "reused_control": num_protos == CONTROL_K,
    }


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with (SOURCE / "config.json").open() as file:
        config = json.load(file)

    with (CONTROL / "metadata.json").open() as file:
        control_metadata = json.load(file)

    with (CONTROL / "completed.json").open() as file:
        completion = json.load(file)

    assert completion["completed"]
    assert control_metadata["base_config"] == config
    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [BASE_SEED]
    assert max(config["budgets"]) == BUDGET

    agent_config = config["protorl"]["agent"]

    assert agent_config["num_protos"] == CONTROL_K
    assert agent_config["queue_size"] == 256
    assert agent_config["augmentation_padding"] == 2

    exploration_seed = runner.derive_seed(
        BASE_SEED, 0, EXPLORER_IDX
    )

    assert control_metadata["exploration_seed"] == (
        exploration_seed
    )

    assert control_metadata["explorer_idx"] == EXPLORER_IDX

    # Reconstruct exactly the same fixed observation panel.
    original_dataset = (
        SOURCE / f"seed_{BASE_SEED}"
        / "protorl" / f"collection_{BUDGET}"
        / "expert_2_dataset.npz"
    )

    assert sha256(original_dataset) == (
        control_metadata["fixed_probe_source_sha256"]
    )

    with np.load(
        original_dataset,
        allow_pickle=False,
    ) as data:

        states, indices = np.unique(
            data["state_indices"],
            return_index=True,
        )

        observations = data["observations"][indices]

    assert states.tolist() == (
        control_metadata["fixed_probe_state_indices"]
    )

    FixedProbeAgent.probe = (
        torch.from_numpy(observations)
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .to(device=DEVICE, dtype=torch.float32)
    )

    # Reuse the original padding-2, 64-prototype control.
    control_csv = CONTROL / "diagnostics.csv"

    control_df = pd.read_csv(control_csv)

    control_df = control_df[
        control_df["padding"] == 2
    ].copy()

    assert len(control_df) == len(DIAGNOSTIC_STEPS)
    assert set(control_df["step"]) == DIAGNOSTIC_STEPS

    control_df["num_protos"] = CONTROL_K

    rows = control_df.to_dict("records")

    control_directory = CONTROL / "padding_2"

    with (control_directory / "summary.json").open() as file:
        control_summary = json.load(file)

    assert all(
        control_summary["dataset_matches_original"].values()
    )

    summaries = [
        dataset_summary(
            control_directory / "expert_2_dataset.npz",
            CONTROL_K,
            control_summary["exploration_seconds"],
        )
    ]

    game = runner.build_game()

    with np.load(
        SOURCE / "experts.npz",
        allow_pickle=False,
    ) as data:

        experts = [
            data["mu_E_vi"],
            data["nu_E_vi"],
        ]

    source_information = runner.git_information()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    runner.write_json(
        OUTPUT / "metadata.json",
        {
            "source_information": source_information,
            "base_config": config,
            "control_source": str(CONTROL),
            "control_diagnostics_sha256": sha256(control_csv),
            "control_num_protos": CONTROL_K,
            "new_prototype_counts": list(PROTOTYPE_COUNTS),
            "queue_size": 256,
            "base_seed": BASE_SEED,
            "exploration_seed": exploration_seed,
            "explorer_idx": EXPLORER_IDX,
            "expert_idx": 1 - EXPLORER_IDX,
            "budget": BUDGET,
            "fixed_probe_state_indices": states.tolist(),
            "fixed_probe_source_sha256": sha256(
                original_dataset
            ),
            "diagnostic_steps": sorted(DIAGNOSTIC_STEPS),
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    save_diagnostics(rows)

    for num_protos in PROTOTYPE_COUNTS:

        ablation_config = copy.deepcopy(config)

        params = ablation_config["protorl"]["agent"]

        params["num_protos"] = num_protos

        assert params["queue_size"] % num_protos == 0

        directory = OUTPUT / f"prototypes_{num_protos}"
        directory.mkdir(exist_ok=False)

        runner.write_json(
            directory / "config.json",
            ablation_config,
        )

        print(
            f"\nNumber of prototypes: {num_protos}",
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
                explorer_idx=EXPLORER_IDX,
                budget=BUDGET,
                seed=exploration_seed,
                device=DEVICE,
                config=ablation_config,
            )

        runner.save_exploration(
            result,
            directory,
            exploration_seed,
            elapsed,
        )

        selected_steps = set()

        for step, metrics in result.training_metrics:

            if step in DIAGNOSTIC_STEPS:

                selected_steps.add(step)

                rows.append({
                    "num_protos": num_protos,
                    "padding": 2,
                    "step": step,
                    **metrics,
                })

        assert selected_steps == DIAGNOSTIC_STEPS

        summary = dataset_summary(
            directory / "expert_2_dataset.npz",
            num_protos,
            elapsed,
        )

        summaries.append(summary)

        runner.write_json(
            directory / "summary.json",
            summary,
        )

        save_diagnostics(rows)

        pd.DataFrame(summaries).to_csv(
            OUTPUT / "summary.csv",
            index=False,
        )

        print("Run summary:", summary)

    assert len(rows) == (
        (1 + len(PROTOTYPE_COUNTS))
        * len(DIAGNOSTIC_STEPS)
    )

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "new_runs": len(PROTOTYPE_COUNTS),
            "reused_controls": 1,
            "num_diagnostic_rows": len(rows),
            "additional_expert_queries": (
                len(PROTOTYPE_COUNTS) * BUDGET
            ),
            "bc_models_trained": 0,
        },
    )

    print("\nPrototype ablation completed.")


if __name__ == "__main__":
    main()
