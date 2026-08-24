import math

import numpy as np
import pytest

from preference_lab.losses import dpo_loss, orpo_loss


def test_dpo_loss_policy_equals_ref() -> None:
    # When policy logps == ref logps, logits = 0, loss = ln(2) approx 0.693147
    policy_chosen = np.array([-0.5, -1.0])
    policy_rejected = np.array([-1.5, -2.0])
    ref_chosen = np.array([-0.5, -1.0])
    ref_rejected = np.array([-1.5, -2.0])

    loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1)
    assert math.isclose(loss, math.log(2.0), rel_tol=1e-5)


def test_dpo_loss_direction() -> None:
    # If policy strongly prefers chosen over rejected compared to ref
    # logits > 0 => loss < ln(2)
    loss_good = dpo_loss(
        policy_chosen_logps=np.array([0.0]),
        policy_rejected_logps=np.array([-5.0]),
        ref_chosen_logps=np.array([-2.0]),
        ref_rejected_logps=np.array([-2.0]),
        beta=0.5,
    )
    assert loss_good < math.log(2.0)

    # If policy prefers rejected
    loss_bad = dpo_loss(
        policy_chosen_logps=np.array([-5.0]),
        policy_rejected_logps=np.array([0.0]),
        ref_chosen_logps=np.array([-2.0]),
        ref_rejected_logps=np.array([-2.0]),
        beta=0.5,
    )
    assert loss_bad > math.log(2.0)
    assert loss_bad > loss_good


def test_dpo_loss_numerical_stability() -> None:
    # Extreme values should not produce NaN or Inf
    extreme_large = np.array([500.0])
    extreme_small = np.array([-500.0])
    zeros = np.array([0.0])

    loss_pos = dpo_loss(extreme_large, zeros, zeros, extreme_small, beta=1.0)
    assert not np.isnan(loss_pos)
    assert not np.isinf(loss_pos)
    assert loss_pos >= 0.0

    loss_neg = dpo_loss(extreme_small, zeros, zeros, extreme_large, beta=1.0)
    assert not np.isnan(loss_neg)
    assert not np.isinf(loss_neg)


def test_dpo_loss_validation() -> None:
    # Invalid beta
    with pytest.raises(ValueError, match="beta must be positive"):
        dpo_loss(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), beta=-0.1)

    # Shape mismatch
    with pytest.raises(ValueError, match="Shape mismatch"):
        dpo_loss(np.array([0.0, 1.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), beta=0.1)


def test_orpo_loss_basic() -> None:
    sft = np.array([0.5])
    c_lp = np.array([-0.2])
    r_lp = np.array([-1.8])
    loss = orpo_loss(sft_nll=sft, chosen_logps=c_lp, rejected_logps=r_lp, lambda_orpo=0.1)
    assert isinstance(loss, float)
    assert loss > 0.5  # SFT (0.5) + positive penalty


def test_orpo_loss_numerical_stability_and_validation() -> None:
    # Extreme values
    sft = np.array([1.0])
    c_lp = np.array([-0.000001])
    r_lp = np.array([-100.0])
    loss = orpo_loss(sft, c_lp, r_lp, lambda_orpo=0.2)
    assert not np.isnan(loss)
    assert not np.isinf(loss)

    # Invalid lambda
    with pytest.raises(ValueError, match="lambda_orpo must be non-negative"):
        orpo_loss(np.array([1.0]), np.array([-1.0]), np.array([-2.0]), lambda_orpo=-0.5)

    # Shape mismatch
    with pytest.raises(ValueError, match="Shape mismatch"):
        orpo_loss(np.array([1.0]), np.array([-1.0, -2.0]), np.array([-2.0]), lambda_orpo=0.1)

