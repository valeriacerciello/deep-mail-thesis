
"""Uniform random exploration baseline for Pilot 01."""

import copy
import hashlib
import json
import math
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import run_experiment as runner

from .run_bc_convergence import add_diagnostics

from .run_bc_budget_comparison import dataset_prefix


ROOT = Path(
    "thesis/results/experiment_02_discrete_protorl"
    "/preliminary"
)

SOURCE = ROOT / "pilot_01"
OUTPUT = ROOT / "pilot_01_uniform_baseline"

BASE_SEED = 2026
BUDGETS = (100, 500, 1000)
COLLECTION_BUDGET = 1000
TARGET_BC_UPDATES = 16000

DEVICE = torch.device("cuda:0")


class UniformAgent:
    """Minimal agent interface for uniform random exploration."""

    def __init__(self, num_actions):

        self.num_actions = num_actions
        self.num_seed_steps = 0
        self.training = True

    def train(self, training=True):

        self.training = training

    def update(self, replay_buffer, step):

        # Uniform exploration requires no learning.
        return None

    def act(self, obs, sample=True):

        # All actions must be selected by the collector's
        # uniform random exploration branch.
        raise RuntimeError(
            "Unexpected call to UniformAgent.act()"
        )


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with (SOURCE / "config.json").open() as file:
        config = json.load(file)

    assert config["protocol"] == "cumulative"
    assert config["seeds"] == [BASE_SEED]
    assert config["budgets"] == list(BUDGETS)
    assert config["bc"]["batch_size"] == 64

    game = runner.build_game()

    expert_path = SOURCE / "experts.npz"

    with np.load(expert_path, allow_pickle=False) as data:

        experts = [
            data["mu_E_vi"],
            data["nu_E_vi"],
        ]

    expert_evaluation = runner.evaluate_policy_pair(
        game, experts[0], experts[1]
    )

    assert abs(expert_evaluation.exploitability_max) < 1e-4

    source_information = runner.git_information()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    epochs_by_budget = {
        budget: math.ceil(
            TARGET_BC_UPDATES
            / math.ceil(budget / config["bc"]["batch_size"])
        )
        for budget in BUDGETS
    }

    runner.write_json(
        OUTPUT / "metadata.json",
        {
            "source": str(SOURCE),
            "source_information": source_information,
            "source_pilot_config": config,
            "method": "uniform",
            "protocol": "cumulative",
            "base_seed": BASE_SEED,
            "budgets": list(BUDGETS),
            "collection_budget": COLLECTION_BUDGET,
            "num_random_steps": COLLECTION_BUDGET,
            "target_bc_updates": TARGET_BC_UPDATES,
            "bc_epochs_by_budget": epochs_by_budget,
            "expert_file_sha256": hashlib.sha256(
                expert_path.read_bytes()
            ).hexdigest(),
            "device": str(DEVICE),
            "device_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": torch.__version__,
        },
    )

    directory = (
        OUTPUT / f"seed_{BASE_SEED}"
        / "uniform" / f"collection_{COLLECTION_BUDGET}"
    )

    directory.mkdir(parents=True, exist_ok=False)

    collected = {}

    for explorer_idx in (0, 1):

        expert_idx = 1 - explorer_idx

        exploration_seed = runner.derive_seed(
            BASE_SEED, 0, explorer_idx
        )

        runner.set_seed(exploration_seed)

        env = runner.InducedGridMDP(
            grid_game=game.grid_game,
            transition_P=game.transitions,
            expert_policy=experts[expert_idx],
            explorer_idx=explorer_idx,
            initial_state_sampler=game.sample_initial_state,
            horizon=game.horizon,
        )

        print(
            f"\nUniform exploration: "
            f"explorer={explorer_idx + 1}, "
            f"expert={expert_idx + 1}",
            flush=True,
        )

        runner.synchronize(DEVICE)
        start = time.perf_counter()

        agent = UniformAgent(env.num_actions)

        buffer = runner.ReplayBuffer(
            obs_shape=runner.OBS_SHAPE,
            num_actions=env.num_actions,
            capacity=config["protorl"]["replay_capacity"],
            device=DEVICE,
        )

        result = runner.collect_expert_data(
            env,
            agent,
            buffer,
            budget=COLLECTION_BUDGET,
            num_random_steps=COLLECTION_BUDGET,
        )

        runner.synchronize(DEVICE)
        elapsed = time.perf_counter() - start

        assert len(result.examples) == COLLECTION_BUDGET
        assert result.expert_idx == expert_idx
        assert not result.training_metrics

        collected[expert_idx] = result

        runner.save_exploration(
            result,
            directory,
            exploration_seed,
            elapsed,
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
            f"\nEvaluating uniform exploration: "
            f"budget={budget}, BC epochs={epochs}",
            flush=True,
        )

        row = runner.evaluate_budget(
            game=game,
            collected=prefix,
            method="uniform",
            seed=BASE_SEED,
            budget=budget,
            collection_budget=COLLECTION_BUDGET,
            device=DEVICE,
            config=training_config,
            directory=directory,
        )

        row["bc_epochs"] = epochs

        row["bc_gradient_updates_per_player"] = (
            epochs * math.ceil(
                budget / config["bc"]["batch_size"]
            )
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

        print("Exploitability:", row["exploitability_max"])
        print("BC accuracy P1:", row["accuracy_p1"])
        print("BC accuracy P2:", row["accuracy_p2"])

    assert len(rows) == 3

    runner.write_json(
        OUTPUT / "completed.json",
        {
            "completed": True,
            "num_evaluations": len(rows),
            "expert_queries": 2 * COLLECTION_BUDGET,
            "bc_models_trained": 6,
            "exploration_learning_updates": 0,
        },
    )

    print("\nUniform baseline completed.")


if __name__ == "__main__":
    main()
