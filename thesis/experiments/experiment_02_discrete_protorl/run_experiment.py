
"""Reproducible fixed-budget comparison of MAIL exploration methods."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import subprocess
import time

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .game_setup import (
    build_game,
    validate_policy,
)

from .evaluation import evaluate_policy_pair
from .dqn_baseline import collect_dqn_expert_data

from thesis.algorithms.discrete_protorl.agent import ProtoAgent

from thesis.algorithms.discrete_protorl.induced_mdp import (
    InducedGridMDP,
)

from thesis.algorithms.discrete_protorl.observation import OBS_SHAPE

from thesis.algorithms.discrete_protorl.replay_buffer import ReplayBuffer

from thesis.algorithms.discrete_protorl.exploration import (
    collect_expert_data,
)

from thesis.algorithms.discrete_protorl.imitation import (
    train_bc_policy,
)


def write_json(path, data):

    with Path(path).open("w") as file:
        json.dump(data, file, indent=4, allow_nan=False)


def validate_config(config):

    if config["protocol"] not in ("cumulative", "independent"):
        raise ValueError("Unknown dataset protocol")

    for name in ("seeds", "budgets", "methods"):

        values = config[name]

        if not isinstance(values, list) or not values:
            raise ValueError(f"{name} must be a non-empty list")

        if len(set(values)) != len(values):
            raise ValueError(f"{name} must not contain duplicates")

    if not set(config["methods"]) <= {"dqn", "protorl"}:
        raise ValueError("Unknown exploration method")

    for budget in config["budgets"]:

        if type(budget) is not int or budget <= 0:
            raise ValueError("Budgets must be positive integers")

    for seed in config["seeds"]:

        if type(seed) is not int or seed < 0:
            raise ValueError("Seeds must be non-negative integers")

    for name in ("epochs", "batch_size"):

        value = config["bc"][name]

        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid BC {name}")


def derive_seed(seed, *components):
    """Create separate reproducible random streams."""

    sequence = np.random.SeedSequence(
        [seed, *components]
    )

    return int(sequence.generate_state(1)[0])


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def array_hash(array):
    """Fingerprint a numerical game component."""

    array = np.ascontiguousarray(array)

    digest = hashlib.sha256()

    digest.update(str(array.shape).encode())
    digest.update(array.dtype.str.encode())
    digest.update(array.tobytes())

    return digest.hexdigest()


def git_information():

    root = Path(__file__).resolve().parents[3]

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=root,
        text=True,
    )

    return {
        "commit": commit,
        "working_tree_clean": not bool(status.strip()),
        "working_tree_status": status,
    }


def load_experts(game, path):
    """Load and validate the previously computed experts."""

    with np.load(path, allow_pickle=False) as data:

        mu_E = data["mu_E_vi"]
        nu_E = data["nu_E_vi"]

        if float(data["gamma"]) != game.gamma:
            raise ValueError("Expert discount mismatch")

        if int(data["horizon"]) != game.horizon:
            raise ValueError("Expert horizon mismatch")

        np.testing.assert_array_equal(
            data["initial_dist"],
            game.initial_dist,
        )

    validate_policy(
        mu_E,
        game.num_states,
        game.num_actions_p1,
    )

    validate_policy(
        nu_E,
        game.num_states,
        game.num_actions_p2,
    )

    evaluation = evaluate_policy_pair(
        game,
        mu_E,
        nu_E,
    )

    for gain in (
        evaluation.deviation_gain_mu,
        evaluation.deviation_gain_nu,
    ):

        if not math.isfinite(gain) or abs(gain) > 1e-4:
            raise RuntimeError(
                "Loaded experts failed equilibrium evaluation"
            )

    return mu_E, nu_E, evaluation


def explore(
    method,
    game,
    expert_policies,
    explorer_idx,
    budget,
    seed,
    device,
    config,
):
    """Run one independently initialized explorer."""

    set_seed(seed)

    expert_idx = 1 - explorer_idx

    env = InducedGridMDP(
        grid_game=game.grid_game,
        transition_P=game.transitions,
        expert_policy=expert_policies[expert_idx],
        explorer_idx=explorer_idx,
        initial_state_sampler=game.sample_initial_state,
        horizon=game.horizon,
    )

    synchronize(device)

    start = time.perf_counter()

    if method == "dqn":

        result = collect_dqn_expert_data(
            env,
            budget=budget,
            device=device,
            **config["dqn"],
        )

    elif method == "protorl":

        proto_config = config["protorl"]

        agent = ProtoAgent(
            obs_shape=OBS_SHAPE,
            num_actions=env.num_actions,
            device=device,
            **proto_config["agent"],
        )

        buffer = ReplayBuffer(
            obs_shape=OBS_SHAPE,
            num_actions=env.num_actions,
            capacity=proto_config["replay_capacity"],
            device=device,
        )

        result = collect_expert_data(
            env,
            agent,
            buffer,
            budget=budget,
            num_random_steps=proto_config["num_random_steps"],
        )

    else:
        raise ValueError(f"Unknown method: {method}")

    synchronize(device)

    elapsed = time.perf_counter() - start

    if len(result.examples) != budget:
        raise RuntimeError("Expert-data budget mismatch")

    if result.expert_idx != expert_idx:
        raise RuntimeError("Incorrect expert identity")

    for _, metrics in result.training_metrics:

        if not all(math.isfinite(v) for v in metrics.values()):
            raise RuntimeError("Non-finite exploration metrics")

    return result, elapsed


def save_exploration(result, directory, seed, elapsed):
    """Save every expert example and all exploration diagnostics."""

    expert_number = result.expert_idx + 1

    states = torch.stack([
        example.state
        for example in result.examples
    ]).cpu().numpy()

    expert_actions = np.array([
        example.expert_action.item()
        for example in result.examples
    ], dtype=np.int64)

    state_indices = np.array([
        example.state_idx
        for example in result.examples
    ], dtype=np.int64)

    episode_indices = np.array([
        example.episode_idx
        for example in result.examples
    ], dtype=np.int64)

    np.savez_compressed(
        directory / f"expert_{expert_number}_dataset.npz",
        observations=states,
        expert_actions=expert_actions,
        state_indices=state_indices,
        episode_indices=episode_indices,
        expert_idx=result.expert_idx,
    )

    write_json(
        directory / f"expert_{expert_number}_exploration.json",
        {
            "expert_idx": result.expert_idx,
            "explorer_idx": 1 - result.expert_idx,
            "exploration_seed": seed,
            "num_examples": len(result.examples),
            "exploration_seconds": elapsed,
            "training_metrics": result.training_metrics,
        },
    )


def coverage_statistics(result, budget, num_states):

    examples = result.examples[:budget]

    if len(examples) != budget:
        raise ValueError("Insufficient expert examples")

    unique_states = len({
        example.state_idx
        for example in examples
    })

    episodes = len({
        example.episode_idx
        for example in examples
    })

    return {
        "unique_states": unique_states,
        "state_coverage": unique_states / num_states,
        "unique_label_fraction": unique_states / budget,
        "episodes": episodes,
    }


def save_results(rows, path):
    """Checkpoint completed evaluations."""

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)


def evaluate_budget(
    game,
    collected,
    method,
    seed,
    budget,
    collection_budget,
    device,
    config,
    directory,
):

    imitation_results = []
    bc_seeds = []

    synchronize(device)

    start = time.perf_counter()

    for expert_idx in (0, 1):

        # Same initialization seed across methods and budgets.
        bc_seed = derive_seed(seed, 1, expert_idx)

        set_seed(bc_seed)

        imitation = train_bc_policy(
            game.grid_game,
            collected[expert_idx],
            budget=budget,
            epochs=config["bc"]["epochs"],
            batch_size=config["bc"]["batch_size"],
            device=device,
        )

        imitation_results.append(imitation)
        bc_seeds.append(bc_seed)

    synchronize(device)

    bc_seconds = time.perf_counter() - start

    player_1, player_2 = imitation_results

    assert player_1.expert_idx == 0
    assert player_2.expert_idx == 1

    assert player_1.num_examples == budget
    assert player_2.num_examples == budget

    # Shared evaluation.
    start = time.perf_counter()

    evaluation = evaluate_policy_pair(
        game,
        player_1.policy_table,
        player_2.policy_table,
    )

    evaluation_seconds = time.perf_counter() - start

    if not all(
        math.isfinite(v)
        for v in asdict(evaluation).values()
    ):
        raise RuntimeError("Non-finite evaluation results")

    if min(
        evaluation.deviation_gain_mu,
        evaluation.deviation_gain_nu,
    ) < -1e-4:
        raise RuntimeError("Invalid negative deviation gain")

    # Preserve learned policies for future analysis.
    np.savez_compressed(
        directory / f"policies_budget_{budget}.npz",
        mu=player_1.policy_table,
        nu=player_2.policy_table,
    )

    row = {
        "method": method,
        "seed": seed,
        "protocol": config["protocol"],
        "budget_per_expert": budget,
        "total_expert_labels": 2 * budget,
        "collection_budget_per_expert": collection_budget,
        "bc_seed_p1": bc_seeds[0],
        "bc_seed_p2": bc_seeds[1],
        "bc_seconds": bc_seconds,
        "evaluation_seconds": evaluation_seconds,
        "bc_final_minibatch_loss_p1": (
            player_1.final_minibatch_loss
        ),
        "bc_final_minibatch_loss_p2": (
            player_2.final_minibatch_loss
        ),
    }

    row.update(asdict(evaluation))

    # Coverage is calculated using only the evaluated prefix.
    for expert_idx in (0, 1):

        coverage = coverage_statistics(
            collected[expert_idx],
            budget,
            game.num_states,
        )

        for name, value in coverage.items():

            row[f"{name}_p{expert_idx + 1}"] = value

    return row


def run_experiment(config, expert_path, device, output):

    validate_config(config)

    device = torch.device(device)
    output = Path(output)
    expert_path = Path(expert_path)

    if device.type == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")

        device_name = torch.cuda.get_device_name(device)

    else:
        device_name = "CPU"

    source_information = git_information()

    # Refuse to overwrite an existing experiment.
    output.mkdir(parents=True, exist_ok=False)

    write_json(
        output / "config.json",
        config,
    )

    game = build_game()

    mu_E, nu_E, expert_evaluation = load_experts(
        game,
        expert_path,
    )

    expert_policies = (mu_E, nu_E)

    shutil.copy2(
        expert_path,
        output / "experts.npz",
    )

    metadata = {
        "source": source_information,
        "device": str(device),
        "device_name": device_name,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "cuda_version": torch.version.cuda,
        "expert_file_sha256": hashlib.sha256(
            expert_path.read_bytes()
        ).hexdigest(),
        "game": {
            "num_states": game.num_states,
            "num_actions_p1": game.num_actions_p1,
            "num_actions_p2": game.num_actions_p2,
            "gamma": game.gamma,
            "horizon": game.horizon,
            "initial_state_idx": game.initial_state_idx,
            "initial_dist": game.initial_dist.tolist(),
            "states": game.grid_game.all_states,
            "movements_p1": (
                game.grid_game.get_player_0().movements
            ),
            "movements_p2": (
                game.grid_game.get_player_1().movements
            ),
            "reward_sha256": array_hash(game.rewards),
            "transition_sha256": array_hash(game.transitions),
        },
        "expert_evaluation": asdict(expert_evaluation),
    }

    write_json(
        output / "metadata.json",
        metadata,
    )

    budgets = sorted(config["budgets"])

    if config["protocol"] == "cumulative":

        collection_groups = [
            (max(budgets), budgets)
        ]

    else:

        collection_groups = [
            (budget, [budget])
            for budget in budgets
        ]

    rows = []

    for seed in config["seeds"]:

        for method in config["methods"]:

            for collection_budget, evaluation_budgets in (
                collection_groups
            ):

                directory = (
                    output
                    / f"seed_{seed}"
                    / method
                    / f"collection_{collection_budget}"
                )

                directory.mkdir(
                    parents=True,
                    exist_ok=False,
                )

                collected = {}

                for explorer_idx in (0, 1):

                    # Common seeds across methods.
                    # Independent runs use a budget-specific stream.
                    seed_components = (
                        [0, explorer_idx]
                        if config["protocol"] == "cumulative"
                        else [0, explorer_idx, collection_budget]
                    )

                    exploration_seed = derive_seed(
                        seed,
                        *seed_components,
                    )

                    print(
                        f"\nMethod={method}, seed={seed}, "
                        f"explorer={explorer_idx + 1}, "
                        f"budget={collection_budget}",
                        flush=True,
                    )

                    result, elapsed = explore(
                        method=method,
                        game=game,
                        expert_policies=expert_policies,
                        explorer_idx=explorer_idx,
                        budget=collection_budget,
                        seed=exploration_seed,
                        device=device,
                        config=config,
                    )

                    collected[result.expert_idx] = result

                    save_exploration(
                        result,
                        directory,
                        exploration_seed,
                        elapsed,
                    )

                for budget in evaluation_budgets:

                    print(
                        f"\nEvaluating {method}, "
                        f"seed={seed}, budget={budget}",
                        flush=True,
                    )

                    row = evaluate_budget(
                        game=game,
                        collected=collected,
                        method=method,
                        seed=seed,
                        budget=budget,
                        collection_budget=collection_budget,
                        device=device,
                        config=config,
                        directory=directory,
                    )

                    rows.append(row)

                    save_results(
                        rows,
                        output / "results.csv",
                    )

                    print(
                        f"Exploitability: "
                        f"{row['exploitability_max']:.6f}"
                    )

                    print(
                        f"Nash gap: "
                        f"{row['nash_gap']:.6f}"
                    )

    expected_rows = (
        len(config["seeds"])
        * len(config["methods"])
        * len(budgets)
    )

    if len(rows) != expected_rows:
        raise RuntimeError("Incomplete experiment results")

    write_json(
        output / "completed.json",
        {
            "completed": True,
            "num_evaluations": len(rows),
        },
    )

    print(f"\nExperiment completed: {output}")

    return rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--experts",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--device",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    with args.config.open() as file:
        config = json.load(file)

    run_experiment(
        config=config,
        expert_path=args.experts,
        device=args.device,
        output=args.output,
    )


if __name__ == "__main__":
    main()
