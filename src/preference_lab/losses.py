from __future__ import annotations

import numpy as np


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    """log(sigmoid(x)) numerically stable for any x."""
    return np.subtract(0.0, np.logaddexp(0.0, np.negative(x)))


def dpo_loss(
    policy_chosen_logps: np.ndarray,
    policy_rejected_logps: np.ndarray,
    ref_chosen_logps: np.ndarray,
    ref_rejected_logps: np.ndarray,
    beta: float,
) -> float:
    """Compute batch DPO loss from sequence log probabilities.

    IMPLEMENTED: numerically stable DPO loss.
    L_DPO = -E[log σ(β * (policy_diff - ref_diff))]
    """
    # Log-ratio of policy (how much it prefers chosen over rejected)
    policy_diff = policy_chosen_logps - policy_rejected_logps

    # Log-ratio of reference
    ref_diff = ref_chosen_logps - ref_rejected_logps

    # Margin = beta * (improvement over reference)
    margin = beta * (policy_diff - ref_diff)

    # Loss = -mean(log(sigmoid(margin)))
    loss = -np.mean(_log_sigmoid(margin))

    return float(loss)


def _log_odds(logp: np.ndarray) -> np.ndarray:
    """log(p / (1 - p)) computed from log(p)."""
    # Clip to safe range to avoid log(0) issues
    safe_logp = np.clip(logp, -30.0, -1e-7)
    exp_term = np.exp(safe_logp)
    result: np.ndarray = safe_logp - np.log1p(-exp_term)
    return result


def orpo_loss(
    sft_nll: np.ndarray,
    chosen_logps: np.ndarray,
    rejected_logps: np.ndarray,
    lambda_orpo: float,
) -> float:
    """Compute a simplified ORPO-style objective.

    IMPLEMENTED: SFT loss + odds-ratio preference penalty.
    L_ORPO = mean(sft_nll) - lambda_orpo * mean(log_sigmoid(log_odds_diff))
    """
    # SFT loss (negative log-likelihood for chosen responses)
    sft_loss = np.mean(sft_nll)

    # Odds ratio penalty
    log_odds_chosen = _log_odds(chosen_logps)
    log_odds_rejected = _log_odds(rejected_logps)
    log_odds_diff = log_odds_chosen - log_odds_rejected

    # Penalty = -lambda * mean(log_sigmoid(log_odds_diff))
    odds_penalty = -lambda_orpo * np.mean(_log_sigmoid(log_odds_diff))

    return float(sft_loss + odds_penalty)
