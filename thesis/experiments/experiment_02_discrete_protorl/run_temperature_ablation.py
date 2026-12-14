"""Investigate ProtoRL representation temperature."""

import copy
import hashlib
import json

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import run_experiment as runner

from .run_augmentation_ablation import FixedProbeAgent

from .run_protorl_diagnostics import (
    DIAGNOSTIC_STEPS,
    assignment_statistics,
)


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
CONTROL = ROOT / "pilot_01_augmentation_ablation"
OUTPUT = ROOT / "pilot_01_temperature_ablation"

BASE_SEED = 2026
EXPLORER_IDX = 0
BUDGET = 1000

REFERENCE_T = 0.1
TEMPERATURES = (0.05, 0.02)

DEVICE = torch.device("cuda:0")


def sha256(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


class TemperatureProbeAgent(FixedProbeAgent):
    """Add common-temperature diagnostics without changing training."""

    @torch.no_grad()
    def measure_fixed_probe(self):

        # Preserve all existing fixed-observation diagnostics.
        metrics = super().measure_fixed_probe()

        obs = self.probe

        z = self.encoder(obs)

        predicted_z = self.proto.predictor(z)

        target_z = self.encoder_target(obs)

        weights = F.normalize(
            self.proto.protos.weight,
            dim=1,
        )

        prediction_scores = F.linear(
            F.normalize(predicted_z, dim=1),
            weights,
        )

        target_scores = F.linear(
            F.normalize(target_z, dim=1),
            weights,
        )

        # Evaluate predictions at the common reference temperature.
        reference_predictions = F.softmax(
            prediction_scores / REFERENCE_T,
            dim=1,
        )

        # The existing Sinkhorn method divides scores by self.proto.T.
        # Rescale its input so the effective temperature is REFERENCE_T.
        reference_targets = self.proto.sinkhorn(
            target_scores * (self.proto.T / REFERENCE_T)
        )

        metrics.update(
            assignment_statistics(
                reference_predictions,
                "reference_prediction",
            )
        )

        metrics.update(
            assignment_statistics(
                reference_targets,
                "reference_target_assignment",
            )
        )

        return metrics


def save_diagnostics(rows):

    df = pd.DataFrame(rows)

    df = df.sort_values([
        "temperature",
        "step",
    ])

    df.to_csv(
        OUTPUT / "diagnostics.csv",
        index=False,
    )


def dataset_summary(path, temperature, elapsed):

    with np.load(path, allow_pickle=False) as data:

        states = data["state_indices"]

        assert len(states) == BUDGET
        assert int(data["expert_idx"].item()) == 1

    return {
        "temperature": temperature,
        "unique_states_100": len(np.unique(states[:100])),
        "unique_states_500": len(np.unique(states[:500])),
        "unique_states_1000": len(np.unique(states)),
        "exploration_seconds": elapsed,
        "reused_control": temperature == REFERENCE_T,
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

    params = config["protorl"]["agent"]

    assert params["T"] == REFERENCE_T
    assert params["num_protos"] == 64
    assert params["augmentation_padding"] == 2

    exploration_seed = runner.derive_seed(
        BASE_SEED, 0, EXPLORER_IDX
    )

    assert control_metadata["exploration_seed"] == exploration_seed

    assert control_metadata["explorer_idx"] == EXPLORER_IDX

    assert set(
        control_metadata["diagnostic_steps"]
    ) == DIAGNOSTIC_STEPS

    # Reconstruct the same fixed observation panel.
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

    TemperatureProbeAgent.probe = (
        torch.from_numpy(observations)
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .to(device=DEVICE, dtype=torch.float32)
    )

    # Reuse the existing T=0.1, padding-2 control.
    control_csv = CONTROL / "diagnostics.csv"

    control_df = pd.read_csv(control_csv)

    control_df = control_df[
        control_df["padding"] == 2
    ].copy()

    assert len(control_df) == len(DIAGNOSTIC_STEPS)
    assert set(control_df["step"]) == DIAGNOSTIC_STEPS

    control_df["temperature"] = REFERENCE_T

    # For the control, native and reference temperatures coincide.
    for name in ["prediction", "target_assignment"]:

        for statistic in [
            "entropy",
            "marginal_entropy",
            "information",
            "max_probability",
        ]:

            control_df[
                f"diag_reference_{name}_{statistic}"
            ] = control_df[
                f"diag_fixed_{name}_{statistic}"
            ]

    rows = control_df.to_dict("records")

    control_directory = CONTROL / "padding_2"

    with (
        control_directory / "summary.json"
    ).open() as file:

        control_summary = json.load(file)

    assert all(
        control_summary["dataset_matches_original"].values()
    )

    summaries = [
        dataset_summary(
            control_directory / "expert_2_dataset.npz",
            REFERENCE_T,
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
            "reference_temperature": REFERENCE_T,
            "new_temperatures": list(TEMPERATURES),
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

    for temperature in TEMPERATURES:

        ablation_config = copy.deepcopy(config)

        ablation_config["protorl"]["agent"]["T"] = temperature

        directory = OUTPUT / f"temperature_{temperature}"

        directory.mkdir(exist_ok=False)

        runner.write_json(
            directory / "config.json",
            ablation_config,
        )

        print(
            f"\nRepresentation temperature: {temperature}",
            flush=True,
        )

        with patch.object(
            runner,
            "ProtoAgent",
            TemperatureProbeAgent,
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
                    "temperature": temperature,
                    "padding": 2,
                    "step": step,
                    **metrics,
                })

        assert selected_steps == DIAGNOSTIC_STEPS

        summary = dataset_summary(
            directory / "expert_2_dataset.npz",
            temperature,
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
        (1 + len(TEMPERATURES)) * len(DIAGNOSTIC_STEPS)
    )

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "new_runs": len(TEMPERATURES),
            "reused_controls": 1,
            "num_diagnostic_rows": len(rows),
            "additional_expert_queries": (
                len(TEMPERATURES) * BUDGET
            ),
            "bc_models_trained": 0,
        },
    )

    print("\nTemperature ablation completed.")


if __name__ == "__main__":
    main()
