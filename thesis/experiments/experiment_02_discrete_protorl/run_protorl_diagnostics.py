
"""Diagnose ProtoRL learning without changing its learning objectives."""

import json
import math

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import run_experiment as runner

from thesis.algorithms.discrete_protorl.agent import ProtoAgent


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
OUTPUT = ROOT / "pilot_01_protorl_diagnostics"

BASE_SEED = 2026
EXPLORER_IDX = 0
BUDGET = 1000

DIAGNOSTIC_STEPS = {64, 100, 200, 500, 998}

DEVICE = torch.device("cuda:0")


@torch.no_grad()
def entropy(probabilities):

    return -(
        probabilities
        * probabilities.clamp_min(1e-30).log()
    ).sum(dim=-1)


@torch.no_grad()
def assignment_statistics(probabilities, name):

    probabilities = probabilities.detach()

    conditional_entropy = (
        entropy(probabilities).mean()
    )

    marginal_entropy = entropy(
        probabilities.mean(dim=0)
    )

    return {
        f"diag_{name}_entropy":
            conditional_entropy.item(),

        f"diag_{name}_marginal_entropy":
            marginal_entropy.item(),

        f"diag_{name}_information":
            (marginal_entropy - conditional_entropy).item(),

        f"diag_{name}_max_probability":
            probabilities.max(dim=1).values.mean().item(),
    }


@torch.no_grad()
def embedding_statistics(z, name):

    z = z.detach()

    normalized = F.normalize(z, dim=1)

    distances = torch.pdist(normalized, p=2)

    return {
        f"diag_{name}_norm":
            z.norm(dim=1).mean().item(),

        f"diag_{name}_feature_std":
            z.std(dim=0, unbiased=False).mean().item(),

        f"diag_{name}_distance":
            distances.mean().item(),
    }


@torch.no_grad()
def prototype_statistics(weights):

    weights = F.normalize(
        weights.detach(),
        dim=1,
    )

    similarities = weights @ weights.T

    indices = torch.triu_indices(
        weights.shape[0],
        weights.shape[0],
        offset=1,
        device=weights.device,
    )

    off_diagonal = similarities[
        indices[0], indices[1]
    ]

    return {
        "diag_prototype_cosine_mean":
            off_diagonal.mean().item(),

        "diag_prototype_abs_cosine_mean":
            off_diagonal.abs().mean().item(),

        "diag_prototype_cosine_max":
            off_diagonal.max().item(),
    }


class DiagnosticProtoAgent(ProtoAgent):
    """Original ProtoAgent with additional read-only measurements."""

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.diagnostics = None

    def update(self, replay_buffer, step):

        self.diagnostics = (
            {} if step in DIAGNOSTIC_STEPS else None
        )

        try:

            metrics = super().update(
                replay_buffer,
                step,
            )

            if metrics is not None and self.diagnostics is not None:

                metrics.update(self.diagnostics)

            return metrics

        finally:

            self.diagnostics = None

    def update_repr(self, obs, next_obs, step):

        if self.diagnostics is None:

            return super().update_repr(
                obs, next_obs, step
            )

        captured = {}
        prototype_outputs = []

        def capture_embeddings(module, inputs):

            captured["online"] = inputs[0].detach()
            captured["target"] = inputs[1].detach()

        def capture_scores(module, inputs, output):

            prototype_outputs.append(
                (
                    inputs[0].detach(),
                    output.detach(),
                )
            )

            if len(prototype_outputs) == 1:

                captured["weights"] = (
                    module.weight.detach().clone()
                )

        original_sinkhorn = self.proto.sinkhorn

        def capture_sinkhorn(scores):

            assignments = original_sinkhorn(scores)

            captured["assignments"] = (
                assignments.detach()
            )

            return assignments

        embedding_hook = (
            self.proto.register_forward_pre_hook(
                capture_embeddings
            )
        )

        score_hook = (
            self.proto.protos.register_forward_hook(
                capture_scores
            )
        )

        try:

            # Execute the original representation update.
            # Capture the actual Sinkhorn assignments.
            with patch.object(
                self.proto,
                "sinkhorn",
                side_effect=capture_sinkhorn,
            ):

                loss = super().update_repr(
                    obs, next_obs, step
                )

        finally:

            embedding_hook.remove()
            score_hook.remove()

        assert len(prototype_outputs) == 2

        predicted_embedding, online_scores = (
            prototype_outputs[0]
        )

        with torch.no_grad():

            predicted_assignments = F.softmax(
                online_scores / self.proto.T,
                dim=1,
            )

            self.diagnostics.update(
                embedding_statistics(
                    captured["online"],
                    "online_projection",
                )
            )

            self.diagnostics.update(
                embedding_statistics(
                    captured["target"],
                    "target_projection",
                )
            )

            self.diagnostics.update(
                embedding_statistics(
                    predicted_embedding,
                    "predictor",
                )
            )

            self.diagnostics.update(
                prototype_statistics(
                    captured["weights"]
                )
            )

            self.diagnostics.update(
                assignment_statistics(
                    predicted_assignments,
                    "prediction",
                )
            )

            self.diagnostics.update(
                assignment_statistics(
                    captured["assignments"],
                    "target_assignment",
                )
            )

        return loss

    def compute_reward(self, next_obs, step):

        reward = super().compute_reward(
            next_obs, step
        )

        if self.diagnostics is not None:

            with torch.no_grad():

                self.diagnostics.update({
                    "diag_reward_std":
                        reward.std(unbiased=False).item(),

                    "diag_reward_min":
                        reward.min().item(),

                    "diag_reward_max":
                        reward.max().item(),
                })

                queue = self.proto.queue.detach()

                valid = queue.norm(dim=1) > 0

                self.diagnostics[
                    "diag_queue_nonzero_fraction"
                ] = valid.float().mean().item()

                if valid.sum().item() >= 2:

                    self.diagnostics.update(
                        embedding_statistics(
                            queue[valid],
                            "queue",
                        )
                    )

        return reward

    def update_critic(
        self,
        obs,
        action,
        reward,
        next_obs,
        discount,
        step,
    ):

        if self.diagnostics is not None:

            self.diagnostics.update(
                embedding_statistics(
                    obs,
                    "encoder",
                )
            )

        return super().update_critic(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            discount=discount,
            step=step,
        )

    def update_actor_and_alpha(self, obs, step):

        if self.diagnostics is None:

            return super().update_actor_and_alpha(
                obs, step
            )

        captured = {}

        def capture_actor(module, inputs, output):

            captured["probabilities"] = (
                output.probs.detach()
            )

        def capture_critic(module, inputs, output):

            captured["q1"] = output[0].detach()
            captured["q2"] = output[1].detach()

        alpha_before = self.alpha.detach().item()

        actor_hook = self.actor.register_forward_hook(
            capture_actor
        )

        critic_hook = self.critic.register_forward_hook(
            capture_critic
        )

        try:

            result = super().update_actor_and_alpha(
                obs, step
            )

        finally:

            actor_hook.remove()
            critic_hook.remove()

        with torch.no_grad():

            q = torch.minimum(
                captured["q1"],
                captured["q2"],
            )

            q_range = (
                q.max(dim=1).values
                - q.min(dim=1).values
            )

            self.diagnostics.update({
                "diag_q_range_mean":
                    q_range.mean().item(),

                "diag_q_range_max":
                    q_range.max().item(),

                "diag_q_range_over_alpha":
                    q_range.mean().item() / alpha_before,
            })

            self.diagnostics.update(
                assignment_statistics(
                    captured["probabilities"],
                    "actor",
                )
            )

        return result


def compare_datasets(original_path, new_path):
    """Check whether the instrumented run reproduces Pilot 01."""

    with (
        np.load(original_path, allow_pickle=False) as original,
        np.load(new_path, allow_pickle=False) as new,
    ):

        assert set(original.files) == set(new.files)

        return {
            key: bool(
                np.array_equal(original[key], new[key])
            )
            for key in original.files
        }


def compare_training_metrics(original_path, new_path):

    with original_path.open() as file:
        original = json.load(file)

    with new_path.open() as file:
        new = json.load(file)

    original_metrics = dict(
        original["training_metrics"]
    )

    new_metrics = dict(
        new["training_metrics"]
    )

    same_steps = (
        original_metrics.keys() == new_metrics.keys()
    )

    differences = []
    all_close = same_steps

    for step, metrics in original_metrics.items():

        if step not in new_metrics:

            all_close = False
            continue

        for name, value in metrics.items():

            if name not in new_metrics[step]:

                all_close = False
                continue

            new_value = new_metrics[step][name]

            differences.append(
                abs(value - new_value)
            )

            if not math.isclose(
                value,
                new_value,
                rel_tol=1e-5,
                abs_tol=1e-7,
            ):

                all_close = False

    return {
        "same_training_steps": same_steps,
        "original_metrics_match": all_close,
        "max_absolute_difference":
            max(differences) if differences else None,
    }


def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is unavailable")

    with (SOURCE / "config.json").open() as file:

        config = json.load(file)

    runner.validate_config(config)

    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [BASE_SEED]
    assert max(config["budgets"]) == BUDGET

    game = runner.build_game()

    with np.load(
        SOURCE / "experts.npz",
        allow_pickle=False,
    ) as data:

        experts = [
            data["mu_E_vi"],
            data["nu_E_vi"],
        ]

    exploration_seed = runner.derive_seed(
        BASE_SEED,
        0,
        EXPLORER_IDX,
    )

    original_directory = (
        SOURCE / f"seed_{BASE_SEED}"
        / "protorl" / f"collection_{BUDGET}"
    )

    original_metrics_path = (
        original_directory
        / "expert_2_exploration.json"
    )

    with original_metrics_path.open() as file:

        original_metrics = json.load(file)

    assert original_metrics["exploration_seed"] == (
        exploration_seed
    )

    assert original_metrics["num_examples"] == BUDGET

    OUTPUT.mkdir(parents=True, exist_ok=False)

    runner.write_json(
        OUTPUT / "metadata.json",
        {
            "source": str(SOURCE),
            "source_information":
                runner.git_information(),
            "config": config,
            "base_seed": BASE_SEED,
            "exploration_seed": exploration_seed,
            "explorer_idx": EXPLORER_IDX,
            "expert_idx": 1 - EXPLORER_IDX,
            "budget": BUDGET,
            "diagnostic_steps":
                sorted(DIAGNOSTIC_STEPS),
            "device": str(DEVICE),
            "device_name":
                torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    print(
        f"Explorer={EXPLORER_IDX + 1}, "
        f"Expert={2 - EXPLORER_IDX}, "
        f"Seed={exploration_seed}",
        flush=True,
    )

    # Substitute the instrumented subclass only during this run.
    # The original runner and algorithm files remain unchanged.
    with patch.object(
        runner,
        "ProtoAgent",
        DiagnosticProtoAgent,
    ):

        result, elapsed = runner.explore(
            method="protorl",
            game=game,
            expert_policies=experts,
            explorer_idx=EXPLORER_IDX,
            budget=BUDGET,
            seed=exploration_seed,
            device=DEVICE,
            config=config,
        )

    runner.save_exploration(
        result,
        OUTPUT,
        exploration_seed,
        elapsed,
    )

    rows = []

    for step, metrics in result.training_metrics:

        if step in DIAGNOSTIC_STEPS:

            rows.append({
                "step": step,
                **metrics,
            })

    assert len(rows) == len(DIAGNOSTIC_STEPS)

    df = pd.DataFrame(rows).sort_values("step")

    df.to_csv(
        OUTPUT / "diagnostics.csv",
        index=False,
    )

    reproducibility = {
        "datasets": compare_datasets(
            original_directory / "expert_2_dataset.npz",
            OUTPUT / "expert_2_dataset.npz",
        ),

        "training_metrics": compare_training_metrics(
            original_metrics_path,
            OUTPUT / "expert_2_exploration.json",
        ),
    }

    runner.write_json(
        OUTPUT / "reproducibility.json",
        reproducibility,
    )

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "num_diagnostic_steps": len(rows),
            "expert_queries": BUDGET,
            "bc_models_trained": 0,
        },
    )

    print("\nREPRODUCIBILITY")
    print(json.dumps(reproducibility, indent=4))

    print("\nProtoRL diagnostic experiment completed.")


if __name__ == "__main__":
    main()
