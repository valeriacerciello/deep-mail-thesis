"""Reusable cumulative-budget runner for exploration comparisons.

Each invocation evaluates one base seed independently.
"""

import argparse
import copy
import json
import math
import re
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import run_experiment as runner

from .run_uniform_baseline import UniformAgent
from .run_bc_convergence import add_diagnostics
from .run_bc_budget_comparison import dataset_prefix
from .run_prototype_ablation import sha256


def validate_spec(spec):

    base = spec["base_config"]
    variants = spec["variants"]
    updates = spec["bc_gradient_updates"]

    runner.validate_config(base)

    if base["protocol"] != "cumulative":
        raise ValueError("Only cumulative collection is supported")

    if type(updates) is not int or updates <= 0:
        raise ValueError("Invalid BC gradient-update budget")

    if not isinstance(variants, dict) or not variants:
        raise ValueError("At least one variant is required")

    agent_params = base["protorl"]["agent"]

    for name, variant in variants.items():

        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"Invalid variant name: {name}")

        algorithm = variant["algorithm"]

        if algorithm not in {"dqn", "uniform", "protorl"}:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        overrides = variant.get("agent_overrides", {})

        if overrides and algorithm != "protorl":
            raise ValueError(
                "Agent overrides require ProtoRL"
            )

        if not set(overrides) <= set(agent_params):
            raise ValueError(
                f"Unknown ProtoRL parameter in {name}"
            )

    batch_size = base["bc"]["batch_size"]

    epochs_by_budget = {}

    for budget in base["budgets"]:

        batches = math.ceil(budget / batch_size)

        if updates % batches != 0:

            raise ValueError(
                f"Cannot match exactly {updates} BC updates "
                f"at budget {budget}"
            )

        epochs_by_budget[budget] = updates // batches

    return epochs_by_budget


def effective_config(base, variant):
    """Construct an independent configuration for a variant."""

    config = copy.deepcopy(base)

    if variant["algorithm"] == "protorl":

        config["protorl"]["agent"].update(
            variant.get("agent_overrides", {})
        )

    return config


def explore_uniform(
    game,
    experts,
    explorer_idx,
    budget,
    seed,
    device,
):

    runner.set_seed(seed)

    env = runner.InducedGridMDP(
        grid_game=game.grid_game,
        transition_P=game.transitions,
        expert_policy=experts[1 - explorer_idx],
        explorer_idx=explorer_idx,
        initial_state_sampler=game.sample_initial_state,
        horizon=game.horizon,
    )

    runner.synchronize(device)
    start = time.perf_counter()

    agent = UniformAgent(env.num_actions)

    buffer = runner.ReplayBuffer(
        obs_shape=runner.OBS_SHAPE,
        num_actions=env.num_actions,
        capacity=budget,
        device=device,
    )

    result = runner.collect_expert_data(
        env,
        agent,
        buffer,
        budget=budget,
        num_random_steps=budget,
    )

    runner.synchronize(device)
    elapsed = time.perf_counter() - start

    assert not result.training_metrics

    return result, elapsed


def collect(
    algorithm,
    game,
    experts,
    explorer_idx,
    budget,
    seed,
    device,
    config,
):

    if algorithm == "uniform":

        result, elapsed = explore_uniform(
            game,
            experts,
            explorer_idx,
            budget,
            seed,
            device,
        )

    else:

        result, elapsed = runner.explore(
            method=algorithm,
            game=game,
            expert_policies=experts,
            explorer_idx=explorer_idx,
            budget=budget,
            seed=seed,
            device=device,
            config=config,
        )

    expert_idx = 1 - explorer_idx

    assert result.expert_idx == expert_idx
    assert len(result.examples) == budget

    # The currently supported experts are deterministic.
    for example in result.examples:

        expected = int(
            np.argmax(
                experts[expert_idx][example.state_idx]
            )
        )

        assert example.expert_action.item() == expected

    return result, elapsed


def exploration_diagnostics(
    result,
    algorithm,
    num_actions,
    collection_budget,
):

    if algorithm == "uniform":

        return {
            "recent_actor_entropy": math.log(num_actions),
            "final_alpha": None,
            "num_exploration_metric_records": 0,
        }

    metrics = result.training_metrics

    recent_entropy = [
        values["entropy"]
        for step, values in metrics
        if (
            step >= 0.9 * collection_budget
            and "entropy" in values
        )
    ]

    alpha = [
        values["alpha"]
        for _, values in metrics
        if "alpha" in values
    ]

    return {
        "recent_actor_entropy": (
            float(np.mean(recent_entropy))
            if recent_entropy else None
        ),
        "final_alpha": alpha[-1] if alpha else None,
        "num_exploration_metric_records": len(metrics),
    }


def save_rows(rows, output):

    temporary = output / "results.tmp.csv"

    pd.DataFrame(rows).to_csv(
        temporary,
        index=False,
    )

    temporary.replace(output / "results.csv")


def run_seed(spec, seed, expert_path, device, output):

    epochs_by_budget = validate_spec(spec)

    base = spec["base_config"]

    if seed not in base["seeds"]:
        raise ValueError("Seed is not in the experiment configuration")

    device = torch.device(device)

    expert_path = Path(expert_path)
    output = Path(output)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if output.exists():
        raise FileExistsError(output)

    game = runner.build_game()

    # Reuse the original runner's expert-file validation.
    runner.load_experts(game, expert_path)

    with np.load(
        expert_path,
        allow_pickle=False,
    ) as data:

        experts = [
            data["mu_E_vi"],
            data["nu_E_vi"],
        ]

    for policy in experts:

        if not np.allclose(policy.max(axis=1), 1.0):
            raise ValueError(
                "This runner currently requires deterministic experts"
            )

    budgets = sorted(base["budgets"])
    collection_budget = max(budgets)

    source_information = runner.git_information()

    output.mkdir(parents=True, exist_ok=False)

    runner.write_json(
        output / "metadata.json",
        {
            "source_information": source_information,
            "spec": spec,
            "seed": seed,
            "collection_budget": collection_budget,
            "bc_epochs_by_budget": epochs_by_budget,
            "expert_file": str(expert_path),
            "expert_file_sha256": sha256(expert_path),
            "game": {
                "num_states": game.num_states,
                "gamma": game.gamma,
                "horizon": game.horizon,
                "rewards_sha256": runner.array_hash(
                    game.rewards
                ),
                "transitions_sha256": runner.array_hash(
                    game.transitions
                ),
                "initial_dist_sha256": runner.array_hash(
                    game.initial_dist
                ),
            },
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda" else "CPU"
            ),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
        },
    )

    rows = []

    for method, variant in spec["variants"].items():

        algorithm = variant["algorithm"]

        config = effective_config(base, variant)

        directory = output / method
        directory.mkdir(exist_ok=False)

        runner.write_json(
            directory / "config.json",
            {
                "method": method,
                "algorithm": algorithm,
                "config": config,
            },
        )

        collected = {}
        exploration_stats = {}

        for explorer_idx in (0, 1):

            expert_idx = 1 - explorer_idx

            exploration_seed = runner.derive_seed(
                seed, 0, explorer_idx
            )

            print(
                f"\nSeed={seed}, method={method}, "
                f"explorer={explorer_idx + 1}, "
                f"expert={expert_idx + 1}",
                flush=True,
            )

            result, elapsed = collect(
                algorithm=algorithm,
                game=game,
                experts=experts,
                explorer_idx=explorer_idx,
                budget=collection_budget,
                seed=exploration_seed,
                device=device,
                config=config,
            )

            runner.save_exploration(
                result,
                directory,
                exploration_seed,
                elapsed,
            )

            collected[expert_idx] = result

            diagnostics = exploration_diagnostics(
                result,
                algorithm,
                experts[explorer_idx].shape[1],
                collection_budget,
            )

            exploration_stats[expert_idx] = {
                "exploration_seconds": elapsed,
                **diagnostics,
            }

        assert set(collected) == {0, 1}

        for budget in budgets:

            epochs = epochs_by_budget[budget]

            training_config = copy.deepcopy(config)

            training_config["bc"]["epochs"] = epochs

            prefix = {
                expert_idx: dataset_prefix(result, budget)
                for expert_idx, result in collected.items()
            }

            print(
                f"\nSeed={seed}, method={method}, "
                f"budget={budget}, BC epochs={epochs}",
                flush=True,
            )

            row = runner.evaluate_budget(
                game=game,
                collected=prefix,
                method=method,
                seed=seed,
                budget=budget,
                collection_budget=collection_budget,
                device=device,
                config=training_config,
                directory=directory,
            )

            row["algorithm"] = algorithm
            row["bc_epochs"] = epochs

            row["bc_gradient_updates_per_player"] = (
                epochs
                * math.ceil(
                    budget / config["bc"]["batch_size"]
                )
            )

            assert (
                row["bc_gradient_updates_per_player"]
                == spec["bc_gradient_updates"]
            )

            row = add_diagnostics(
                row,
                directory / f"policies_budget_{budget}.npz",
                prefix,
            )

            # These diagnostics describe the full collection run,
            # not the prefix corresponding to the BC budget.
            for expert_idx, stats in exploration_stats.items():

                for name, value in stats.items():

                    row[
                        f"full_collection_{name}_p{expert_idx + 1}"
                    ] = value

            rows.append(row)

            save_rows(rows, output)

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

        runner.write_json(
            directory / "completed.json",
            {
                "completed": True,
                "method": method,
                "seed": seed,
                "num_evaluations": len(budgets),
                "expert_queries": 2 * collection_budget,
                "bc_models_trained": 2 * len(budgets),
            },
        )

    num_methods = len(spec["variants"])
    expected_rows = num_methods * len(budgets)

    assert len(rows) == expected_rows

    df = pd.DataFrame(rows)

    assert not df.duplicated(
        ["seed", "method", "budget_per_expert"]
    ).any()

    runner.write_json(
        output / "completed.json",
        {
            "completed": True,
            "seed": seed,
            "num_methods": num_methods,
            "num_evaluations": expected_rows,
            "num_exploration_runs": 2 * num_methods,
            "expert_queries": (
                2 * num_methods * collection_budget
            ),
            "bc_models_trained": 2 * expected_rows,
        },
    )

    print(f"\nSeed {seed} completed successfully.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--experts", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    with Path(args.config).open() as file:
        spec = json.load(file)

    run_seed(
        spec=spec,
        seed=args.seed,
        expert_path=args.experts,
        device=args.device,
        output=args.output,
    )


if __name__ == "__main__":
    main()
