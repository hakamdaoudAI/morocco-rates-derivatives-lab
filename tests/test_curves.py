import numpy as np
import pytest

from rates_lab import (
    Deposit,
    NelsonSiegelCurve,
    ParBond,
    ZeroCurve,
    bond_price,
    bootstrap_curve,
    deposit_rate,
    fit_nelson_siegel,
)

DEPOSITS = [Deposit(30, 0.0230), Deposit(91, 0.0238), Deposit(182, 0.0247)]
BONDS = [
    ParBond(1, 0.0260),
    ParBond(2, 0.0272),
    ParBond(5, 0.0308, frequency=2),
    ParBond(10, 0.0350),
    ParBond(20, 0.0395),
]


@pytest.fixture
def curve() -> ZeroCurve:
    return bootstrap_curve(DEPOSITS, BONDS)


def test_bootstrap_reprices_inputs(curve):
    for dep in DEPOSITS:
        assert deposit_rate(curve, dep.days) == pytest.approx(dep.rate, abs=1e-12)
    for bond in BONDS:
        price = bond_price(curve, bond.coupon, bond.maturity, bond.frequency)
        assert price == pytest.approx(1.0, abs=1e-12)


def test_one_year_annual_bond_matches_hand_calculation(curve):
    assert curve.discount_factor(1.0) == pytest.approx(1.0 / 1.026, abs=1e-13)


def test_discount_factors_decrease(curve):
    dfs = curve.discount_factor(np.linspace(0.0, 30.0, 601))
    assert dfs[0] == 1.0
    assert np.all(np.diff(dfs) < 0.0)


def test_forwards_are_consistent_with_discount_factors(curve):
    simple = curve.forward_rate(3.0, 4.0)
    ratio = curve.discount_factor(3.0) / curve.discount_factor(4.0)
    assert 1.0 + simple == pytest.approx(ratio, abs=1e-13)

    h = 1e-5
    for c in (curve, NelsonSiegelCurve(0.04, -0.015, 0.01, 2.5)):
        numeric = -(np.log(c.discount_factor(4 + h)) - np.log(c.discount_factor(4 - h))) / (2 * h)
        assert c.instantaneous_forward(4.0) == pytest.approx(numeric, abs=1e-9)


def test_zero_rate_at_time_zero_is_the_limit(curve):
    assert curve.zero_rate(0.0) == pytest.approx(curve.zero_rate(1e-6), abs=1e-9)
    ns = NelsonSiegelCurve(0.04, -0.015, 0.01, 2.5)
    assert ns.zero_rate(0.0) == pytest.approx(0.025, abs=1e-15)


def test_parallel_shift_moves_all_zero_rates(curve):
    t = np.array([0.05, 0.7, 4.0, 13.0, 25.0])
    shifted = curve.shifted(lambda x: np.full_like(x, 0.005))
    np.testing.assert_allclose(shifted.zero_rate(t) - curve.zero_rate(t), 0.005, atol=1e-13)


def test_bootstrap_rejects_bad_maturities():
    with pytest.raises(ValueError):
        bootstrap_curve([Deposit(365, 0.025)], [ParBond(1, 0.026)])
    with pytest.raises(ValueError):
        bootstrap_curve([], [ParBond(1.5, 0.026, frequency=1)])


def test_nelson_siegel_recovers_known_parameters():
    true = NelsonSiegelCurve(0.042, -0.018, 0.012, 2.2)
    t = np.array([0.1, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20])
    fit = fit_nelson_siegel(t, true.zero_rate(t))
    assert fit.rmse < 1e-9
    assert fit.curve.beta0 == pytest.approx(true.beta0, abs=1e-6)
    assert fit.curve.beta1 == pytest.approx(true.beta1, abs=1e-6)
    assert fit.curve.beta2 == pytest.approx(true.beta2, abs=1e-6)
    assert fit.curve.tau == pytest.approx(true.tau, abs=1e-4)


def test_nelson_siegel_residuals_on_bootstrapped_curve(curve):
    zeros = curve.zero_rate(curve.times)
    fit = fit_nelson_siegel(curve.times, zeros)
    np.testing.assert_allclose(fit.residuals, fit.curve.zero_rate(curve.times) - zeros)
    assert fit.rmse <= fit.max_abs_error
    assert fit.rmse < 5e-4
    assert fit.max_abs_error < 1e-3
