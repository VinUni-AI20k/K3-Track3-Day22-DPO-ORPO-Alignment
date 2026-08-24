import numpy as np

from preference_lab.losses import dpo_loss, orpo_loss


def test_dpo_loss_matches_closed_form() -> None:
    """Test DPO loss matches expected closed-form value."""
    loss = dpo_loss(
        np.array([-0.5]),
        np.array([-1.5]),
        np.array([-0.6]),
        np.array([-1.0]),
        beta=0.1,
    )
    # margin = 0.1 * ((-0.5 + 1.5) - (-0.6 + 1.0)) = 0.1 * 0.6 = 0.06
    assert np.isclose(loss, 0.663597, atol=1e-5)


def test_dpo_loss_decreases_as_margin_grows() -> None:
    """DPO loss should decrease when policy improves over reference."""
    ref = (np.array([-0.6]), np.array([-1.0]))
    weak = dpo_loss(np.array([-0.9]), np.array([-1.0]), *ref, beta=0.1)
    strong = dpo_loss(np.array([-0.1]), np.array([-3.0]), *ref, beta=0.1)
    assert strong < weak


def test_dpo_loss_is_stable_for_extreme_inputs() -> None:
    """DPO loss should be finite even with extreme logprobs."""
    loss = dpo_loss(
        np.array([-1e4]),
        np.array([-1.0]),
        np.array([-1.0]),
        np.array([-1.0]),
        beta=1.0,
    )
    assert np.isfinite(loss)


def test_orpo_loss_matches_closed_form() -> None:
    """Test ORPO loss matches expected closed-form value."""
    loss = orpo_loss(
        np.array([1.0]),
        np.array([-0.5]),
        np.array([-1.5]),
        lambda_orpo=0.1,
    )
    assert np.isclose(loss, 1.017086, atol=1e-5)


def test_orpo_loss_lower_when_chosen_better() -> None:
    """ORPO loss should be lower when chosen > rejected."""
    loss_good = orpo_loss(
        np.array([1.0]),
        np.array([-0.5]),
        np.array([-1.5]),
        lambda_orpo=0.1,
    )
    loss_bad = orpo_loss(
        np.array([1.0]),
        np.array([-1.5]),
        np.array([-0.5]),
        lambda_orpo=0.1,
    )
    assert loss_good < loss_bad
