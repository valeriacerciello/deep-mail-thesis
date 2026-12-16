# Experiment 2: Final held-out gridworld evaluation

Protocol frozen before held-out evaluation: 2026-12-16.

## Research objective

Investigate whether replacing DQN-based exploration with a
discrete-action adaptation of ProtoRL improves deep multi-agent
imitation learning under matched expert-label budgets.

## Development experiments

Pilot 01 used seed 2026 for algorithm diagnostics, behaviour
cloning convergence analysis and hyperparameter investigation.

Pilot 02 used seeds 2027, 2028 and 2029 for independent
development validation.

These four seeds are excluded from the final held-out evaluation.

## Pilot 02 results

Mean maximum exploitability across three development seeds:

| Method | B=100 | B=500 | B=1000 |
|---|---:|---:|---:|
| DQN | 1.997603 | 0.058012 | 0.068270 |
| Uniform | 3.709574 | 2.887359 | 1.472000 |
| ProtoRL | 1.738232 | 0.001732 | 0.001556 |
| ProtoRL-low-alpha | 3.036965 | 0.313084 | 0.000147 |

The standard ProtoRL candidate achieved lower mean maximum
exploitability than DQN and uniform exploration at every budget.

At budget 500, ProtoRL achieved maximum exploitability below
0.004 for all three development seeds.

ProtoRL outperformed DQN in 6 of 9 seed-budget comparisons
and uniform exploration in 7 of 9 comparisons.

These comparisons are descriptive. Cumulative budgets within
the same seed are not independent observations.

Reducing the initial SAC temperature consistently reduced
actor entropy and increased mean state coverage at the larger
budgets. However, it did not consistently improve imitation
quality.

At budget 1000, the low-temperature candidate achieved the
lowest mean and median exploitability.

The development results also show that greater state coverage
and high BC training accuracy do not guarantee lower
exploitability.

## Configuration selection

The standard ProtoRL configuration is retained as the primary
proposed method because of its promising development performance
across budgets, particularly its robustness at budget 500.

The low-temperature configuration is retained as a secondary
ablation to investigate the relationship between entropy
regularization, coverage and imitation quality.

The following settings are shared by both ProtoRL variants:

- Number of prototypes: 8
- Augmentation padding: 0
- Representation temperature: 0.1
- Target entropy: 1.0
- Queue capacity: 256
- Batch size: 64
- Top-k: 3
- Learning rate: 0.0001
- Intrinsic discount factor: 0.99
- Random warm-up: 64 transitions

Initial SAC temperature:

- Primary ProtoRL: 0.1
- ProtoRL-low-alpha: 0.01

Automatic SAC temperature learning remains enabled.

All remaining parameters are inherited unchanged from Pilot 02.

## Final experimental protocol

Environment: original 5x5 GridZeroSum.

Held-out seeds: 2030 through 2039, inclusive.

Methods:

1. DQN-Explore-BC
2. Uniform-Explore-BC
3. Discrete ProtoRL-Explore-BC
4. Discrete ProtoRL-low-alpha-Explore-BC

For each method and seed, collect 1000 expert labels for
each expert using the corresponding induced MDP.

Evaluate cumulative chronological dataset prefixes of
100, 500 and 1000 labels per expert.

Train a fresh BC model for each expert and budget.

All BC models use the same architecture, optimizer settings,
batch size and number of gradient updates.

BC batch size: 64.

BC optimization schedule:

| Budget | Epochs | Gradient updates per model |
|---|---:|---:|
| 100 | 8000 | 16000 |
| 500 | 2000 | 16000 |
| 1000 | 1000 | 16000 |

The same base seeds and seed-derivation scheme are used
across methods. This does not imply identical trajectories.

Game discount factor: 0.9.

Exploration episode horizon: 16.

The expert policies, environment, BC implementation and
exact policy-pair evaluation remain unchanged.

The DQN reference follows the original MAIL exploration
algorithm under our matched-label and matched-BC-update
protocol, rather than reproducing the original paper's
trajectory-budget experiment exactly.

## Evaluation metrics

Primary metric:

- Maximum unilateral deviation gain (maximum exploitability).

Secondary metric:

- Sum of unilateral deviation gains (Nash gap).

Additional diagnostics:

- Individual unilateral deviation gains.
- Distinct states collected per expert.
- BC training cross-entropy.
- BC training accuracy.
- Exploration and BC computation times.
- Recent actor entropy, when applicable.
- Final learned SAC temperature, when applicable.

Full-collection exploration diagnostics are distinguished
from budget-specific dataset and imitation metrics.

## Analysis plan

Report individual seed results, arithmetic means,
sample standard deviations and medians for each method
and budget.

Primary comparisons at each budget:

- ProtoRL minus DQN.
- ProtoRL minus uniform exploration.

Secondary comparison:

- ProtoRL-low-alpha minus ProtoRL.

For maximum exploitability, negative paired differences
favour the first method.

Report paired differences, their mean and median,
and the number of seeds favouring each method.

Report pointwise 95% paired bootstrap confidence
intervals for mean differences, using 10000 resamples
of the ten seed-level observations.

Use the same resampled seed indices for corresponding
method comparisons.

Use bootstrap random seed 98765.

Analyze Nash gap as a secondary robustness check.

The confidence intervals are descriptive and are not
adjusted for multiple comparisons.

Treat each base seed as the independent experimental unit.
Do not pool cumulative budgets as independent observations.

Evaluate all three budgets rather than selecting only the
budget with the most favourable results.

## Experimental workload

- 10 independent base seeds.
- 4 exploration methods.
- 80 exploration runs.
- 80000 expert labels.
- 240 BC models.
- 120 policy-pair evaluations.
- 3840000 BC gradient updates.

## Reproducibility

Preserve configurations, Git commit information, expert
fingerprints, random seeds, expert datasets, training
diagnostics, learned policies and evaluation results.

Execute all final seeds using the same frozen code revision.

Preserve completed runs and archive incomplete runs
before restarting after an infrastructure failure.

Do not exclude successful runs because of unfavourable
scientific results.

Do not modify hyperparameters or select new methods based
on the held-out evaluation.

Any subsequent modifications must be documented as a
separate exploratory experiment.

## Limitations

The final experiment uses ten seeds as a practical
computational compromise, rather than a sample size
derived from statistical power analysis.

Bootstrap uncertainty estimates may be unstable with
only ten observations, particularly for heavy-tailed
exploitability distributions.

The current environment is a small gridworld with
deterministic expert policies.

Generalization across random seeds does not establish
generalization across different environments.

The results can establish comparative empirical
performance but do not by themselves establish a causal
mechanism linking representation quality, state coverage
and strategic usefulness.
