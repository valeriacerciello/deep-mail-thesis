
"""Investigate the effect of augmentation on ProtoRL representations."""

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

from .run_protorl_diagnostics import (
    DiagnosticProtoAgent,
    DIAGNOSTIC_STEPS,
    embedding_statistics,
    assignment_statistics,
    compare_datasets,
)


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
OUTPUT = ROOT / "pilot_01_augmentation_ablation"

BASE_SEED = 2026
EXPLORER_IDX = 0
BUDGET = 1000

PADDINGS = (2, 0)

DEVICE = torch.device("cuda:0")


class FixedProbeAgent(DiagnosticProtoAgent):
    """Extend existing diagnostics with a fixed observation panel."""

    probe = None

    @torch.no_grad()
    def measure_fixed_probe(self):

        obs = self.probe

        # No augmentation or random sampling.
        h = self.encoder.encode(obs)
        z = self.encoder.projector(h)

        target_z = self.encoder_target(obs)

        predicted_z = self.proto.predictor(z)

        # Normalize without modifying model parameters.
        weights = F.normalize(
            self.proto.protos.weight,
            dim=1,
        )

        predicted_scores = F.linear(
            F.normalize(predicted_z, dim=1),
            weights,
        )

        predicted_assignments = F.softmax(
            predicted_scores / self.proto.T,
            dim=1,
        )

        target_scores = F.linear(
            F.normalize(target_z, dim=1),
            weights,
        )

        target_assignments = self.proto.sinkhorn(
            target_scores
        )

        actor_probabilities = self.actor(h).probs

        metrics = {}

        for name, embeddings in [
            ("fixed_encoder", h),
            ("fixed_projection", z),
            ("fixed_target", target_z),
            ("fixed_predictor", predicted_z),
        ]:

            metrics.update(
                embedding_statistics(embeddings, name)
            )

        for name, probabilities in [
            ("fixed_prediction", predicted_assignments),
            ("fixed_target_assignment", target_assignments),
            ("fixed_actor", actor_probabilities),
        ]:

            metrics.update(
                assignment_statistics(probabilities, name)
            )

        return metrics

    def update(self, replay_buffer, step):

        metrics = super().update(replay_buffer, step)

        if (
            metrics is not None
            and step in DIAGNOSTIC_STEPS
        ):

            metrics.update(
                self.measure_fixed_probe()
            )

        return metrics


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with (SOURCE / "config.json").open() as file:
        config = json.load(file)

    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [BASE_SEED]
    assert max(config["budgets"]) == BUDGET

    assert (
        config["protorl"]["agent"]["augmentation_padding"]
        == 2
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

    original_dataset = (
        SOURCE / f"seed_{BASE_SEED}"
        / "protorl" / f"collection_{BUDGET}"
        / "expert_2_dataset.npz"
    )

    # Select one observation per distinct collected state.
    # This panel is used for diagnostics only.
    with np.load(
        original_dataset,
        allow_pickle=False,
    ) as data:

        states, indices = np.unique(
            data["state_indices"],
            return_index=True,
        )

        observations = data["observations"][indices]

    assert len(states) >= 2

    # Reproduce ProtoRL's uint8 quantization and pixel scale.
    probe = (
        torch.from_numpy(observations)
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .to(device=DEVICE, dtype=torch.float32)
    )

    FixedProbeAgent.probe = probe

    exploration_seed = runner.derive_seed(
        BASE_SEED, 0, EXPLORER_IDX
    )

    source_information = runner.git_information()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    runner.write_json(
        OUTPUT / "metadata.json",
        {
            "source_information": source_information,
            "base_config": config,
            "exploration_seed": exploration_seed,
            "explorer_idx": EXPLORER_IDX,
            "expert_idx": 1 - EXPLORER_IDX,
            "budget": BUDGET,
            "augmentation_paddings": list(PADDINGS),
            "diagnostic_steps": sorted(DIAGNOSTIC_STEPS),
            "fixed_probe_state_indices": states.tolist(),
            "fixed_probe_size": len(states),
            "fixed_probe_source": str(original_dataset),
            "fixed_probe_source_sha256": hashlib.sha256(
                original_dataset.read_bytes()
            ).hexdigest(),
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    rows = []

    for padding in PADDINGS:

        ablation_config = copy.deepcopy(config)

        ablation_config["protorl"]["agent"][
            "augmentation_padding"
        ] = padding

        directory = OUTPUT / f"padding_{padding}"
        directory.mkdir(exist_ok=False)

        runner.write_json(
            directory / "config.json",
            ablation_config,
        )

        print(
            f"\nAugmentation padding={padding}",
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
                    "step": step,
                    **metrics,
                })

        assert selected_steps == DIAGNOSTIC_STEPS

        visited = {
            example.state_idx
            for example in result.examples
        }

        runner.write_json(
            directory / "summary.json",
            {
                "padding": padding,
                "unique_states": len(visited),
                "exploration_seconds": elapsed,
                "dataset_matches_original": compare_datasets(
                    original_dataset,
                    directory / "expert_2_dataset.npz",
                ),
            },
        )

        pd.DataFrame(rows).to_csv(
            OUTPUT / "diagnostics.csv",
            index=False,
        )

        print("Unique states:", len(visited))

    assert len(rows) == len(PADDINGS) * len(DIAGNOSTIC_STEPS)

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "num_runs": len(PADDINGS),
            "num_diagnostic_rows": len(rows),
            "expert_queries": len(PADDINGS) * BUDGET,
            "bc_models_trained": 0,
        },
    )

    print("\nAugmentation ablation completed.")


if __name__ == "__main__":
    main()
