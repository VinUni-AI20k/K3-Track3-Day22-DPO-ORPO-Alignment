from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def _log_odds(logp: NDArray[np.floating[Any]], eps: float = 1e-7) -> NDArray[np.floating[Any]]:
    """Compute log odds: log(p / (1 - p)) in a numerically stable way.

    Given sequence log-prob log(p) <= 0:
    odds = p / (1 - p)
    log_odds = log(p) - log(1 - p) = log(p) - log1p(-p)
    """
    p = np.clip(np.exp(logp), eps, 1.0 - eps)
    res: NDArray[np.floating[Any]] = np.log(p) - np.log1p(-p)
    return res


def dpo_loss(
    policy_chosen_logps: np.ndarray,
    policy_rejected_logps: np.ndarray,
    ref_chosen_logps: np.ndarray,
    ref_rejected_logps: np.ndarray,
    beta: float = 0.1,
) -> float:
    """Compute batch DPO loss from sequence log probabilities.

    Formulation:
        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = ref_chosen_logps - ref_rejected_logps
        logits = beta * (pi_logratios - ref_logratios)
        loss = -mean(log_sigmoid(logits)) = mean(log(1 + exp(-logits)))

    Args:
        policy_chosen_logps: Log probabilities of chosen responses under policy model.
        policy_rejected_logps: Log probabilities of rejected responses under policy model.
        ref_chosen_logps: Log probabilities of chosen responses under reference model.
        ref_rejected_logps: Log probabilities of rejected responses under reference model.
        beta: Temperature parameter balancing policy deviation from reference model (beta > 0).

    Returns:
        Scalar DPO loss.
    """
    p_c = np.asarray(policy_chosen_logps, dtype=np.float64)
    p_r = np.asarray(policy_rejected_logps, dtype=np.float64)
    r_c = np.asarray(ref_chosen_logps, dtype=np.float64)
    r_r = np.asarray(ref_rejected_logps, dtype=np.float64)

    if not (p_c.shape == p_r.shape == r_c.shape == r_r.shape):
        raise ValueError(
            f"Shape mismatch: policy_chosen {p_c.shape}, policy_rejected {p_r.shape}, "
            f"ref_chosen {r_c.shape}, ref_rejected {r_r.shape}"
        )

    if p_c.size == 0:
        return 0.0

    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")

    pi_logratios = p_c - p_r
    ref_logratios = r_c - r_r
    logits = beta * (pi_logratios - ref_logratios)

    # Numerically stable: -log(sigmoid(x)) = log(1 + exp(-x)) via logaddexp
    losses = np.logaddexp(0.0, -logits)
    return float(np.mean(losses))


def orpo_loss(
    sft_nll: np.ndarray,
    chosen_logps: np.ndarray,
    rejected_logps: np.ndarray,
    lambda_orpo: float = 0.1,
) -> float:
    """Compute ORPO-style objective: SFT loss + odds-ratio preference penalty.

    Formulation:
        log_odds_chosen = log_odds(chosen_logps)
        log_odds_rejected = log_odds(rejected_logps)
        log_odds_ratio = log_odds_chosen - log_odds_rejected
        or_loss = -log_sigmoid(log_odds_ratio) = log(1 + exp(-log_odds_ratio))
        total_loss = mean(sft_nll) + lambda_orpo * mean(or_loss)

    Args:
        sft_nll: Supervised Fine-Tuning cross-entropy / negative log-likelihood on chosen tokens.
        chosen_logps: Sequence or average log probabilities of chosen response.
        rejected_logps: Sequence or average log probabilities of rejected response.
        lambda_orpo: Weight hyperparameter for odds-ratio penalty (lambda_orpo >= 0).

    Returns:
        Scalar ORPO loss.
    """
    sft = np.asarray(sft_nll, dtype=np.float64)
    c_lp = np.asarray(chosen_logps, dtype=np.float64)
    r_lp = np.asarray(rejected_logps, dtype=np.float64)

    if not (c_lp.shape == r_lp.shape):
        raise ValueError(f"Shape mismatch: chosen_logps {c_lp.shape} vs rejected_logps {r_lp.shape}")

    if c_lp.size == 0:
        return float(np.mean(sft)) if sft.size > 0 else 0.0

    if lambda_orpo < 0:
        raise ValueError(f"lambda_orpo must be non-negative, got {lambda_orpo}")

    log_odds_chosen = _log_odds(c_lp)
    log_odds_rejected = _log_odds(r_lp)
    log_odds_ratio = log_odds_chosen - log_odds_rejected

    or_loss = np.logaddexp(0.0, -log_odds_ratio)
    total_loss = np.mean(sft) + lambda_orpo * np.mean(or_loss)
    return float(total_loss)

