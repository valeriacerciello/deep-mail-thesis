
"""Shared zero-sum policy evaluation for Experiment 2.

Reuse the original MAIL policy evaluation and
best-response value-iteration routines.
"""

from dataclasses import dataclass

import numpy as np

from additional_experiments.utils import (
    policy_value_zero_sum,
    value_iteration,
)


@dataclass(frozen=True)
class EvaluationResult:
    """Evaluation metrics for a pair of imitation policies."""

    joint_value: float
    best_response_mu: float
    best_response_nu: float
    deviation_gain_mu: float
    deviation_gain_nu: float
    exploitability_max: float
    nash_gap: float


def evaluate_policy_pair(game, mu_pi, nu_pi):
    """Evaluate both players under the true game rewards.

    Player mu maximizes the game reward.
    Player nu maximizes its negative.

    Report both maximum exploitability and the
    sum-based Nash gap.
    """

    mu_pi = np.asarray(mu_pi, dtype=np.float64)
    nu_pi = np.asarray(nu_pi, dtype=np.float64)

    # Validate policy tables without changing probabilities.
    for policy, num_actions in (
        (mu_pi, game.num_actions_p1),
        (nu_pi, game.num_actions_p2),
    ):

        if policy.shape != (game.num_states, num_actions):
            raise ValueError("Invalid policy shape")

        if not np.isfinite(policy).all():
            raise ValueError("Non-finite policy probabilities")

        if (policy < 0).any():
            raise ValueError("Negative policy probabilities")

        if not np.allclose(
            policy.sum(axis=1),
            1.0,
            rtol=0.0,
            atol=1e-6,
        ):
            raise ValueError(
                "Policy probabilities must sum to one"
            )

    # 1. Joint return from player mu's perspective.
    v_joint = policy_value_zero_sum(
        mu_pi=mu_pi,
        nu_pi=nu_pi,
        transition=game.transitions,
        reward=game.rewards,
        initial_dist=game.initial_dist,
        gamma=game.gamma,
    )

    # 2. Best response for player mu against fixed nu.
    r_mu = (
        game.rewards * nu_pi[:, None, :]
    ).sum(axis=2)

    p_mu = (
        game.transitions * nu_pi[:, None, :, None]
    ).sum(axis=2)

    v_br_mu = value_iteration(
        r_mu,
        p_mu,
        initial_dist=game.initial_dist,
        gamma=game.gamma,
    )

    # 3. Best response for player nu against fixed mu.
    # Rewards are negated because nu is the minimizer.
    r_nu = -(
        game.rewards * mu_pi[:, :, None]
    ).sum(axis=1)

    p_nu = (
        game.transitions * mu_pi[:, :, None, None]
    ).sum(axis=1)

    v_br_nu = value_iteration(
        r_nu,
        p_nu,
        initial_dist=game.initial_dist,
        gamma=game.gamma,
    )

    # 4. Unilateral deviation gains.
    delta_mu = v_br_mu - v_joint
    delta_nu = v_br_nu + v_joint

    # 5. Both aggregate metrics.
    exploitability_max = max(delta_mu, delta_nu)
    nash_gap = delta_mu + delta_nu

    return EvaluationResult(
        joint_value=float(v_joint),
        best_response_mu=float(v_br_mu),
        best_response_nu=float(v_br_nu),
        deviation_gain_mu=float(delta_mu),
        deviation_gain_nu=float(delta_nu),
        exploitability_max=float(exploitability_max),
        nash_gap=float(nash_gap),
    )
