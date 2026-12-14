"""Combined augmentation and prototype-count ablation."""

import copy
import json

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import run_experiment as runner

from .run_augmentation_ablation import FixedProbeAgent

from .run_prototype_ablation import sha256

from .run_protorl_diagnostics import DIAGNOSTIC_STEPS


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
AUGMENTATION = ROOT / "pilot_01_augmentation_ablation"
PROTOTYPES = ROOT / "pilot_01_prototype_ablation"
OUTPUT = ROOT / "pilot_01_combined_ablation"

BASE_SEED = 2026
EXPLORER_IDX = 0
BUDGET = 1000

NEW_CONFIGURATIONS = [(0, 8), (0, 16)]

DEVICE = torch.device("cuda:0")


def read_json(path):

    with path.open() as file:
        return json.load(file)


def dataset_summary(
    directory,
    padding,
    num_protos,
    elapsed,
    reused,
):

    with np.load(
        directory / "expert_2_dataset.npz",
        allow_pickle=False,
    ) as data:

        states = data["state_indices"]

        assert len(states) == BUDGET
        assert int(data["expert_idx"].item()) == 1

    return {
        "padding": padding,
        "num_protos": num_protos,
        "unique_states_100": len(np.unique(states[:100])),
        "unique_states_500": len(np.unique(states[:500])),
        "unique_states_1000": len(np.unique(states)),
        "exploration_seconds": elapsed,
        "reused_run": reused,
        "dataset_directory": str(directory),
    }


def save_results(rows, summaries):

    df = pd.DataFrame(rows)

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

    assert not df.duplicated(
        ["padding", "num_protos", "step"]
    ).any()

    df.sort_values(
        ["padding", "num_protos", "step"]
    ).to_csv(
        OUTPUT / "diagnostics.csv",
        index=False,
    )

    pd.DataFrame(summaries).sort_values(
        ["padding", "num_protos"]
    ).to_csv(
        OUTPUT / "summary.csv",
        index=False,
    )


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    config = read_json(SOURCE / "config.json")

    augmentation_metadata = read_json(
        AUGMENTATION / "metadata.json"
    )

    prototype_metadata = read_json(
        PROTOTYPES / "metadata.json"
    )

    assert read_json(
        AUGMENTATION / "completed.json"
    )["completed"]

    assert read_json(
        PROTOTYPES / "completed.json"
    )["completed"]

    assert augmentation_metadata["base_config"] == config
    assert prototype_metadata["base_config"] == config

    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [BASE_SEED]
    assert max(config["budgets"]) == BUDGET

    params = config["protorl"]["agent"]

    assert params["T"] == 0.1
    assert params["num_protos"] == 64
    assert params["augmentation_padding"] == 2
    assert params["queue_size"] == 256

    exploration_seed = runner.derive_seed(
        BASE_SEED, 0, EXPLORER_IDX
    )

    original_dataset = (
        SOURCE / f"seed_{BASE_SEED}"
        / "protorl" / f"collection_{BUDGET}"
        / "expert_2_dataset.npz"
    )

    original_hash = sha256(original_dataset)

    for metadata in [
        augmentation_metadata,
        prototype_metadata,
    ]:

        assert metadata["exploration_seed"] == exploration_seed
        assert metadata["explorer_idx"] == EXPLORER_IDX
        assert metadata["budget"] == BUDGET

        assert set(
            metadata["diagnostic_steps"]
        ) == DIAGNOSTIC_STEPS

        assert (
            metadata["fixed_probe_source_sha256"]
            == original_hash
        )

    # Reconstruct the same fixed observation panel.
    with np.load(
        original_dataset,
        allow_pickle=False,
    ) as data:

        states, indices = np.unique(
            data["state_indices"],
            return_index=True,
        )

        observations = data["observations"][indices]

    assert len(states) == 65

    for metadata in [
        augmentation_metadata,
        prototype_metadata,
    ]:

        assert states.tolist() == (
            metadata["fixed_probe_state_indices"]
        )

    FixedProbeAgent.probe = (
        torch.from_numpy(observations)
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .to(device=DEVICE, dtype=torch.float32)
    )

    augmentation_csv = AUGMENTATION / "diagnostics.csv"
    prototype_csv = PROTOTYPES / "diagnostics.csv"

    augmentation_df = pd.read_csv(augmentation_csv)
    prototype_df = pd.read_csv(prototype_csv)

    # Reuse padding=0 and padding=2 with 64 prototypes.
    augmentation_df["num_protos"] = 64

    # Reuse padding=2 with 8 and 16 prototypes.
    prototype_df = prototype_df[
        (prototype_df["padding"] == 2)
        & prototype_df["num_protos"].isin([8, 16])
    ].copy()

    controls = pd.concat(
        [augmentation_df, prototype_df],
        ignore_index=True,
    )

    expected_controls = {
        (0, 64),
        (2, 64),
        (2, 8),
        (2, 16),
    }

    actual_controls = set(
        zip(controls["padding"], controls["num_protos"])
    )

    assert actual_controls == expected_controls

    for _, group in controls.groupby(
        ["padding", "num_protos"]
    ):

        assert len(group) == len(DIAGNOSTIC_STEPS)
        assert set(group["step"]) == DIAGNOSTIC_STEPS

    rows = controls.to_dict("records")
    summaries = []

    for padding, num_protos in sorted(expected_controls):

        if num_protos == 64:

            directory = (
                AUGMENTATION / f"padding_{padding}"
            )

        else:

            directory = (
                PROTOTYPES / f"prototypes_{num_protos}"
            )

        summary = read_json(directory / "summary.json")

        summaries.append(
            dataset_summary(
                directory,
                padding,
                num_protos,
                summary["exploration_seconds"],
                reused=True,
            )
        )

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
            "base_seed": BASE_SEED,
            "exploration_seed": exploration_seed,
            "explorer_idx": EXPLORER_IDX,
            "expert_idx": 1,
            "budget": BUDGET,
            "reused_configurations": [
                list(pair)
                for pair in sorted(expected_controls)
            ],
            "new_configurations": NEW_CONFIGURATIONS,
            "augmentation_source": str(AUGMENTATION),
            "prototype_source": str(PROTOTYPES),
            "augmentation_diagnostics_sha256": sha256(
                augmentation_csv
            ),
            "prototype_diagnostics_sha256": sha256(
                prototype_csv
            ),
            "fixed_probe_state_indices": states.tolist(),
            "fixed_probe_source_sha256": original_hash,
            "diagnostic_steps": sorted(DIAGNOSTIC_STEPS),
            "expert_file_sha256": sha256(
                SOURCE / "experts.npz"
            ),
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    save_results(rows, summaries)

    for padding, num_protos in NEW_CONFIGURATIONS:

        ablation_config = copy.deepcopy(config)

        params = ablation_config["protorl"]["agent"]

        params["augmentation_padding"] = padding
        params["num_protos"] = num_protos

        assert params["queue_size"] % num_protos == 0

        directory = OUTPUT / (
            f"padding_{padding}_prototypes_{num_protos}"
        )

        directory.mkdir(exist_ok=False)

        runner.write_json(
            directory / "config.json",
            ablation_config,
        )

        print(
            f"\nPadding={padding}, prototypes={num_protos}",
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
                    "padding": padding,
                    "num_protos": num_protos,
                    "step": step,
                    **metrics,
                })

        assert selected_steps == DIAGNOSTIC_STEPS

        summary = dataset_summary(
            directory,
            padding,
            num_protos,
            elapsed,
            reused=False,
        )

        summaries.append(summary)

        runner.write_json(
            directory / "summary.json",
            summary,
        )

        save_results(rows, summaries)

        print("Run summary:", summary)

    assert len(summaries) == 6
    assert len(rows) == 6 * len(DIAGNOSTIC_STEPS)

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "new_runs": 2,
            "reused_runs": 4,
            "num_diagnostic_rows": len(rows),
            "additional_expert_queries": 2 * BUDGET,
            "bc_models_trained": 0,
        },
    )

    print("\nCombined ablation completed.")


if __name__ == "__main__":
    main()
