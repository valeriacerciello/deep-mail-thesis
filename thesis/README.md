# Master's Thesis — Deep Multi-Agent Imitation Learning

## Research goal

Investigate whether unsupervised reinforcement learning exploration
methods can improve deep multi-agent imitation learning (MAIL).

In particular, this project investigates how the exploration strategy
used to collect expert demonstrations affects state coverage,
imitation quality and the exploitability of the learned policies.

## Current research status

Last updated: December 16, 2026.

| Experiment | Description | Status |
|---|---|---|
| Experiment 1 | Integrate ProtoRL novelty rewards into DQN exploration | Preliminary investigation completed |
| Experiment 2 | Replace DQN exploration with a complete discrete-action ProtoRL agent | 5x5 gridworld evaluation completed |
| Future experiments | More complex and longer-horizon environments | To be discussed |

The current working branch is `experiment-02-discrete-protorl`.

## Repository structure

The original MAIL implementation and existing project code remain
in their original directories (`additional_experiments/`,
`environments/`, `linear/`, etc.).

Thesis-specific implementations and experiments are organized
separately under `thesis/`.

### Thesis algorithms

`thesis/algorithms/`

#### Experiment 1 algorithms

- `deep_mail_fixed_budget.py`: Fixed-interaction-budget
  DQN-Explore-BC adaptation.
- `deep_mail_protorl.py`: ProtoRL novelty reward integrated
  with DQN exploration.
- `protorl_components.py`: Encoder, prototypes and
  novelty-reward components.

#### Experiment 2 algorithms

`thesis/algorithms/discrete_protorl/`

A separate implementation of ProtoRL adapted to discrete actions,
using the original ProtoRL implementation as a reference.

- `actor.py`: Categorical actor for discrete actions.
- `critic.py`: Twin critics returning action-value vectors.
- `losses.py`: Discrete SAC actor, critic and temperature losses.
- `encoder.py`: Visual observation encoder.
- `proto.py`: Prototype-based representation learning and
  intrinsic reward computation.
- `agent.py`: Integration of representation learning,
  intrinsic rewards and discrete SAC.
- `augmentation.py`: Observation augmentation.
- `replay_buffer.py`: Replay buffer for discrete transitions.
- `induced_mdp.py`: Construction of a single-agent exploration
  problem by fixing the opponent to an expert policy.
- `observation.py`: Observation preprocessing.
- `exploration.py`: Exploration and expert-label collection.
- `imitation.py`: Behaviour cloning and policy extraction.
- `utils.py`: Supporting utilities.
- `LICENSE`: Original ProtoRL license.

The Experiment 2 implementation is independent of the
ProtoRL-DQN integration developed in Experiment 1.

## Experiment 1 — ProtoRL-DQN

`thesis/experiments/experiment_01_protorl_dqn/`

The objective is to investigate the effect of introducing a
prototype-based novelty reward into the existing DQN exploration
procedure.

The DQN exploration agent is retained.

### Directory structure

- `pilots/`: Main experimental runs.
- `baselines/`: Fixed-budget baseline comparisons.
- `ablations/`: Zero-reward control experiments.
- `diagnostics/`: Representation learning, novelty and DQN analyses.
- `traces/`: Exploration trajectory comparisons.
- `plot_*.py`: Plot generation.

### Running Experiment 1

Run commands from the repository root using the project's
Python environment.

Example:

```bash
CUDA_VISIBLE_DEVICES=1 MAIL_SEED=42 \
python -m thesis.experiments.experiment_01_protorl_dqn.pilots.pilot_protorl_multiseed
```

Generate Experiment 1 figures:

```bash
python -m thesis.experiments.experiment_01_protorl_dqn.plot_experiment1_results
```

The Experiment 1 plotting script uses recorded numerical results.

## Experiment 2 — Discrete ProtoRL exploration

`thesis/experiments/experiment_02_discrete_protorl/`

### Objective

Replace the complete DQN exploration procedure with a
discrete-action adaptation of ProtoRL.

Unlike Experiment 1, ProtoRL is responsible for both learning
the intrinsic reward and learning the exploration policy.

The expert-querying procedure, behaviour cloning and downstream
policy evaluation are shared across the compared methods.

### Experimental infrastructure

- `game_setup.py`: Gridworld construction and expert policy
  computation.
- `evaluation.py`: Exact policy-pair evaluation and unilateral
  deviation gains.
- `dqn_baseline.py`: DQN exploration reference under the
  matched-label experimental protocol.
- `run_experiment.py`: Basic experimental pipeline.
- `run_multiseed.py`: Matched-budget evaluation of multiple
  exploration variants.
- `configs/`: Experimental configurations.
- `tests/`: Unit and integration tests.

### Development experiments

The development phase includes investigations of behaviour cloning
convergence, representation learning, intrinsic rewards, state
coverage and exploration-policy behaviour.

Relevant scripts include:

- `run_bc_budget_comparison.py`
- `run_bc_convergence.py`
- `run_bc_matched_updates.py`
- `run_uniform_baseline.py`
- `run_protorl_diagnostics.py`
- `run_augmentation_ablation.py`
- `run_prototype_ablation.py`
- `run_temperature_ablation.py`
- `run_combined_ablation.py`
- `run_candidate_evaluation.py`
- `run_sac_temperature_ablation.py`

Pilot 01 uses seed 2026 for development and diagnostics.

Pilot 02 uses seeds 2027–2029 for independent development
validation before freezing the final experimental protocol.

These seeds are excluded from the final held-out evaluation.

### Final held-out gridworld evaluation

The final experimental protocol was frozen before running
the held-out seeds.

See:

- [Final experimental protocol](experiments/experiment_02_discrete_protorl/FINAL_GRIDWORLD_PROTOCOL.md)
- [Final configuration](experiments/experiment_02_discrete_protorl/configs/final_gridworld.json)

| Experimental setting | Value |
|---|---|
| Environment | Original 5x5 GridZeroSum |
| State space | 600 states |
| Actions per player | 4 |
| Game discount factor | 0.9 |
| Exploration episode horizon | 16 |
| Held-out seeds | 2030–2039 |
| Expert-label budgets per player | 100, 500, 1000 |
| Dataset protocol | Cumulative chronological prefixes |
| BC gradient updates per model | 16000 |
| BC batch size | 64 |
| Primary metric | Maximum unilateral deviation gain |
| Secondary metric | Nash gap |

Four exploration methods are compared:

1. DQN-Explore-BC.
2. Uniform-Explore-BC.
3. Discrete ProtoRL-Explore-BC.
4. Discrete ProtoRL-low-alpha-Explore-BC.

The fourth method is a secondary ablation investigating
the effect of reducing the initial SAC temperature from
0.1 to 0.01. Automatic temperature learning remains enabled.

The standard ProtoRL configuration is retained as the primary
proposed method.

All methods use the same expert-label budgets, expert policies,
behaviour cloning architecture and number of BC gradient updates.

The DQN baseline follows the original MAIL exploration algorithm
under the matched-label protocol rather than reproducing the
original paper's trajectory-budget experiment exactly.

### Final evaluation workload

- 10 held-out base seeds.
- 4 exploration methods.
- 80 exploration runs.
- 80,000 expert labels.
- 240 trained behaviour cloning models.
- 120 policy-pair evaluations.
- 3,840,000 behaviour cloning gradient updates.

All 120 evaluations have passed the final validation checks.

### Summary of final results

Mean maximum exploitability across the ten held-out seeds
(lower is better):

| Method | B = 100 | B = 500 | B = 1000 |
|---|---:|---:|---:|
| DQN | 2.050254 | 0.740647 | 0.950692 |
| Uniform | 1.850610 | 0.280615 | 0.173941 |
| ProtoRL | 2.711697 | 0.691330 | 0.324978 |
| ProtoRL-low-alpha | 2.801097 | 0.450349 | 0.123881 |

Main observations:

- Both ProtoRL variants achieve lower mean and median
  exploitability than DQN at the largest budget.
- Standard ProtoRL does not outperform uniform exploration
  in mean exploitability at any of the tested budgets.
- The low-temperature variant achieves the lowest descriptive
  mean and median exploitability at budget 1000.
- Reducing the initial SAC temperature reduces recent actor
  entropy in all 20 corresponding seed–expert comparisons.
- ProtoRL improves mean state coverage at the largest budget,
  particularly in the low-temperature configuration.
- Greater state coverage and high BC training accuracy do not
  necessarily imply lower exploitability.
- All 18 pointwise 95% paired bootstrap confidence intervals
  for the prespecified comparisons contain zero.

The results are therefore promising in some settings but
statistically inconclusive.

The experiment does not establish general superiority of
ProtoRL over DQN or uniform exploration.

The low-temperature variant remains a secondary ablation;
it is not retrospectively selected as the primary method.

### Statistical analysis

The analysis treats each base seed as the independent
experimental unit.

For each method and budget, report:

- Individual seed results.
- Arithmetic mean.
- Sample standard deviation.
- Median.

The prespecified paired comparisons are:

- ProtoRL minus DQN.
- ProtoRL minus uniform exploration.
- ProtoRL-low-alpha minus ProtoRL.

Pointwise 95% percentile bootstrap confidence intervals
are computed using 10,000 seed-level resamples, with
bootstrap seed 98765 and shared resampled seed indices.

The intervals are not adjusted for multiple comparisons.

Cumulative dataset prefixes from the same seed are not
treated as independent observations.

### Reproducible analysis scripts

- `analyze_final_gridworld.py`: Validate saved experimental
  results, calculate descriptive statistics, compute paired
  differences and bootstrap intervals, and summarize
  full-collection exploration diagnostics.
- `plot_final_gridworld.py`: Generate six scientific figures
  in PDF and PNG formats.
- `export_final_gridworld_tables.py`: Generate six LaTeX
  result tables.

These scripts reuse the saved experimental results and do
not require additional agent training.

### Running Experiment 2

The final evaluation was executed using frozen source
commit `ff48955`.

The multiseed runner accepts one base seed per invocation.

Its command-line interface can be inspected with:

```bash
python -m thesis.experiments.experiment_02_discrete_protorl.run_multiseed --help
```

The runner requires an experimental configuration,
a base seed, validated expert policies, a device and a
new output directory.

For an exact reproduction of the held-out experiment,
use the frozen experimental revision and configuration,
together with the original validated expert policies.

Do not overwrite completed experimental runs.

### Reproduce the final analysis

Use analysis commit `e6743ab` or a compatible later revision.

The original archived experimental results must first be
available under their expected repository-relative paths.

Run from the repository root:

```bash
python -m thesis.experiments.experiment_02_discrete_protorl.analyze_final_gridworld

python -m thesis.experiments.experiment_02_discrete_protorl.plot_final_gridworld

python -m thesis.experiments.experiment_02_discrete_protorl.export_final_gridworld_tables
```

Generated analysis outputs are stored in:

`thesis/results/experiment_02_discrete_protorl/final_gridworld/analysis/`

These include:

- `results.csv`
- `summary.csv`
- `paired_differences.csv`
- `paired_summary.csv`
- `exploration_diagnostics.csv`
- `exploration_summary.csv`
- `figures/`
- `tables/`

### Regression tests

Run the complete Experiment 2 test suite:

```bash
python -m unittest discover \
    -s thesis/experiments/experiment_02_discrete_protorl/tests \
    -p "test_*.py"
```

At analysis commit `e6743ab`, all 127 tests passed.

The tests cover the discrete ProtoRL implementation,
exploration pipeline, behaviour cloning, policy evaluation,
experimental runners and final statistical analysis.

The analysis tests use synthetic datasets with known
properties to verify the statistical calculations
independently of the actual experimental results.

## Experimental outputs

- `thesis/results/`: Recorded experimental results organized
  by experiment.
- `plots/`: Generated figures.
- `logs/`: Local logs (ignored by Git).
- `results_all_algos/`: Previous baseline outputs
  (ignored by Git).

### Experiment 2 results structure

```text
thesis/results/experiment_02_discrete_protorl/
├── experts/
├── smoke/
├── preliminary/
│   ├── pilot_01/
│   ├── pilot_01_.../
│   └── pilot_02/
└── final_gridworld/
    ├── seed_2030/
    ├── ...
    ├── seed_2039/
    ├── logs/
    └── analysis/
        ├── figures/
        └── tables/
```

The Experiment 2 results directory is intentionally ignored
by Git. A fresh repository clone therefore does not contain
the experimental datasets required by the final analysis.

The complete Experiment 2 results have been archived,
verified against the original files and independently
backed up.

The archive contains the expert policies, development
experiments, held-out datasets, learned policy tables,
metadata, diagnostics, logs and final analysis outputs.

Archive integrity is verified using SHA-256 checksums.

The archived results can be made available separately
for reproducibility.

## Development principles

1. Preserve the original paper implementations.
2. Keep new algorithm variants in separate files.
3. Organize experiments independently.
4. Record parameters, seeds, results and plots.
5. Validate implementations with regression tests.
6. Separate development seeds from held-out evaluation seeds.
7. Freeze experimental protocols before final evaluation.
8. Preserve all successful runs, including unfavourable results.
9. Distinguish descriptive improvements from statistical evidence.
10. Preserve completed work with Git commits and data backups.

## Git checkpoints

| Commit | Description |
|---|---|
| `39c0c7a` | Original MAIL paper implementation |
| `badfb96` | Preliminary ProtoRL-DQN experiments and validation |
| `c0d3af4` | Repository reorganization |
| `0c185a6` | Induced MDP implementation |
| `dc41934` | Discrete ProtoRL agent |
| `9e5a1b1` | Exploration integration |
| `be80cac` | Experiment 2 runner |
| `a89aaab` | Matched BC gradient-update budgets |
| `217ff24` | Evaluation of combined ProtoRL candidates |
| `a7aef7d` | SAC temperature ablation |
| `37985d4` | Reusable multiseed runner |
| `ff48955` | Frozen final held-out evaluation protocol |
| `e6743ab` | Final analysis, figures, LaTeX tables and regression tests |

The experimental source revision and the analysis source
revision are recorded separately to preserve reproducibility.

## Limitations and next research directions

The final evaluation uses a small gridworld, deterministic
expert policies and ten held-out seeds.

The number of seeds was chosen as a practical computational
compromise rather than through a statistical power analysis.

The results exhibit substantial variability, and bootstrap
intervals may be unstable with only ten observations.

The current findings motivate further investigations of:

- Larger and longer-horizon environments.
- Conditions under which learned exploration provides an
  advantage over uniform exploration.
- Strategically relevant state coverage rather than only
  the number of distinct visited states.
- The relationship between intrinsic rewards, policy entropy,
  exploration behaviour and downstream imitation quality.
- Other unsupervised reinforcement learning exploration methods.

The next experimental design remains to be discussed.

## Reference implementations

### MAIL — Original paper implementation

Paper: *Multi-agent imitation learning with function approximation:
Linear Markov games and beyond*

- Original paper-code commit: `39c0c7a`
- Git tag: `mail-paper-original`
- Author of the referenced commit: Till Freihaut
- Date: January 28, 2026

The original snapshot is preserved in Git history.

The current repository also contains later corrections and
experimental adaptations, so the working branch should not
be treated as an unmodified copy of the paper implementation.

### ProtoRL — Original implementation

Repository: https://github.com/denisyarats/proto

- Commit: `e9899b422e5710d115eb22c13ff32d64cbcaa5c7`
- Author of the referenced commit: Denis Yarats
- Date: May 2, 2021
- Local reference: `~/thorv/paper_references/protorl-original/`

This is a separate clone of the authors' implementation.
It should be kept unchanged and used only as a reference.

Thesis-specific ProtoRL adaptations are developed independently
inside `thesis/algorithms/`.
