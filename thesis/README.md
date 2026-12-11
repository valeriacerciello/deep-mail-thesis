
# Master's Thesis — Deep Multi-Agent Imitation Learning

## Research goal

Investigate whether unsupervised reinforcement learning exploration methods can improve deep multi-agent imitation learning.

## Repository structure

The original MAIL implementation and existing project code remain in their original directories (`additional_experiments/`, `environments/`, `linear/`, etc.).

### Thesis algorithms

`thesis/algorithms/`

- `deep_mail_fixed_budget.py`: Fixed-interaction-budget DQN-Explore-BC adaptation.
- `deep_mail_protorl.py`: ProtoRL novelty reward integrated with DQN.
- `protorl_components.py`: Encoder, prototypes, and novelty-reward components.

### Experiment 1 — ProtoRL-DQN

`thesis/experiments/experiment_01_protorl_dqn/`

- `pilots/`: Main experimental runs.
- `baselines/`: Fixed-budget baseline comparisons.
- `ablations/`: Zero-reward control experiments.
- `diagnostics/`: Representation learning, novelty, and DQN analyses.
- `traces/`: Exploration trajectory comparisons.
- `plot_*.py`: Plot generation.

### Experimental outputs

- `thesis/results/`: Recorded experimental results, organized by experiment.
- `plots/`: Generated figures.
- `logs/`: Local logs (ignored by Git).
- `results_all_algos/`: Previous baseline outputs (ignored by Git).

## Running experiments

Run experiments from the repository root using the project's Python environment and module execution (`python -m`).

Example:

`CUDA_VISIBLE_DEVICES=1 MAIL_SEED=42 python -m thesis.experiments.experiment_01_protorl_dqn.pilots.pilot_protorl_multiseed`

Generate Experiment 1 figures with:

`python -m thesis.experiments.experiment_01_protorl_dqn.plot_experiment1_results`

The plotting script currently uses recorded numerical results.

## Development principles

1. Preserve the original paper implementations.
2. Keep new algorithm variants in separate files.
3. Organize experiments independently.
4. Record parameters, seeds, results, and plots.
5. Preserve completed work with Git commits.

## Git checkpoints

- `badfb96`: Preliminary ProtoRL-DQN experiments and validation.
- `c0d3af4`: Repository reorganization.

## Next experiment

Experiment 2 will investigate replacing DQN exploration with a complete ProtoRL-style exploration agent adapted to discrete actions.

The algorithmic design is not yet finalized.


## Reference implementations

### MAIL — Original paper implementation

Paper: *Multi-agent imitation learning with function approximation:
Linear Markov games and beyond*

- Original paper-code commit: `39c0c7a`
- Git tag: `mail-paper-original`
- Author: Till Freihaut
- Date: January 28, 2026

The original snapshot is preserved in Git history.

The current repository also contains later corrections and
experimental adaptations, so the working branch should not
be treated as an unmodified copy of the paper implementation.

### ProtoRL — Original implementation

Repository: https://github.com/denisyarats/proto

- Commit: `e9899b422e5710d115eb22c13ff32d64cbcaa5c7`
- Author: Denis Yarats
- Date: May 2, 2021
- Local reference: `~/thorv/paper_references/protorl-original/`

This is a separate clone of the authors' implementation.
It should be kept unchanged and used only as a reference.

Our ProtoRL adaptations are developed independently
inside `thesis/algorithms/`.
