from dataclasses import fields
from math import sqrt

import pytest

from rates_lab import Greeks, bs_greeks, bs_price, mc_greeks, mc_price

PARAMS = (100.0, 105.0, 1.0, 0.03, 0.20, 0.01)
N = 200_000


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("control_variate", [False, True])
def test_black_scholes_price_is_inside_confidence_interval(
    option_type, antithetic, control_variate
):
    # Fixed seed. With a random seed a correct pricer fails this about 5% of the time.
    res = mc_price(
        option_type,
        *PARAMS,
        n_paths=N,
        seed=42,
        antithetic=antithetic,
        control_variate=control_variate,
    )
    assert res.ci_low <= bs_price(option_type, *PARAMS) <= res.ci_high
    assert res.runtime_seconds > 0.0


def test_confidence_interval_coverage():
    # The standard error is checked, not only the price: about 95% of seeds should cover.
    exact = bs_price("call", *PARAMS)
    for antithetic in (False, True):
        runs = [
            mc_price("call", *PARAMS, n_paths=5_000, seed=s, antithetic=antithetic)
            for s in range(400)
        ]
        coverage = sum(r.ci_low <= exact <= r.ci_high for r in runs) / len(runs)
        assert 0.91 <= coverage <= 0.98


def test_standard_error_scales_with_square_root_of_paths():
    small = mc_price("call", *PARAMS, n_paths=N // 4)
    large = mc_price("call", *PARAMS, n_paths=N)
    assert small.std_error / large.std_error == pytest.approx(2.0, rel=0.03)


def test_same_seed_gives_same_price():
    first = mc_price("call", *PARAMS, n_paths=10_000, seed=7)
    second = mc_price("call", *PARAMS, n_paths=10_000, seed=7)
    other = mc_price("call", *PARAMS, n_paths=10_000, seed=8)
    assert first.price == second.price
    assert first.price != other.price


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_variance_reduction_at_equal_path_count(option_type):
    standard = mc_price(option_type, *PARAMS, n_paths=N)
    antithetic = mc_price(option_type, *PARAMS, n_paths=N, antithetic=True)
    control = mc_price(option_type, *PARAMS, n_paths=N, control_variate=True)
    assert antithetic.std_error < standard.std_error
    assert control.std_error < standard.std_error


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_crn_greeks_match_analytical(option_type):
    exact = bs_greeks(option_type, *PARAMS)
    mc = mc_greeks(option_type, *PARAMS, n_paths=N, seed=42)
    for f in fields(Greeks):
        value = getattr(exact, f.name)
        # Sampling error plus an allowance for finite-difference bias.
        tolerance = 3.0 * getattr(mc.std_errors, f.name) + 0.002 * abs(value)
        assert getattr(mc.values, f.name) == pytest.approx(value, abs=tolerance), f.name


def test_crn_delta_is_less_noisy_than_independent_draws():
    h = 1.0  # default bump: 1% of a spot of 100
    crn_se = mc_greeks("call", *PARAMS, n_paths=N, antithetic=False).std_errors.delta
    price_se = mc_price("call", *PARAMS, n_paths=N).std_error
    independent_se = sqrt(2.0) * price_se / (2.0 * h)
    assert crn_se < 0.1 * independent_se


def test_odd_path_count_rejected_for_antithetic():
    with pytest.raises(ValueError):
        mc_price("call", *PARAMS, n_paths=1_001, antithetic=True)
