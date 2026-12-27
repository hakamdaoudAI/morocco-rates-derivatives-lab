from math import exp

import pytest

from rates_lab import bs_greeks, bs_price, implied_vol

SPOT, RATE, DIV = 100.0, 0.03, 0.01


def test_textbook_values():
    # Hull, "Options, Futures, and Other Derivatives": S=42, K=40, r=10%, vol=20%, T=0.5
    assert bs_price("call", 42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=0.005)
    assert bs_price("put", 42, 40, 0.5, 0.10, 0.20) == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("strike", [50.0, 90.0, 100.0, 110.0, 200.0])
@pytest.mark.parametrize("maturity", [0.02, 1.0, 10.0])
@pytest.mark.parametrize("vol", [0.05, 0.20, 0.80])
def test_put_call_parity(strike, maturity, vol):
    call = bs_price("call", SPOT, strike, maturity, RATE, vol, DIV)
    put = bs_price("put", SPOT, strike, maturity, RATE, vol, DIV)
    forward_value = SPOT * exp(-DIV * maturity) - strike * exp(-RATE * maturity)
    assert call - put == pytest.approx(forward_value, abs=1e-11)


@pytest.mark.parametrize("option_type, sign", [("call", 1), ("put", -1)])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_price_tends_to_intrinsic_at_expiry(option_type, sign, strike):
    intrinsic = max(sign * (SPOT - strike), 0.0)
    assert bs_price(option_type, SPOT, strike, 0.0, RATE, 0.2) == intrinsic
    assert bs_price(option_type, SPOT, strike, 1e-10, RATE, 0.2) == pytest.approx(
        intrinsic, abs=1e-3
    )


def test_deep_itm_and_otm_limits():
    assert bs_price("call", SPOT, 1.0, 1.0, RATE, 0.2) == pytest.approx(SPOT - exp(-RATE))
    assert bs_price("call", SPOT, 1e4, 1.0, RATE, 0.2) == pytest.approx(0.0, abs=1e-12)
    assert bs_greeks("call", SPOT, 1.0, 1.0, RATE, 0.2).delta == pytest.approx(1.0)
    assert bs_greeks("put", SPOT, 1.0, 1.0, RATE, 0.2).delta == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_greeks_match_finite_differences(option_type, strike):
    t, vol = 0.75, 0.25

    def price(s=SPOT, t=t, r=RATE, v=vol):
        return bs_price(option_type, s, strike, t, r, v, DIV)

    g = bs_greeks(option_type, SPOT, strike, t, RATE, vol, DIV)
    h = 1e-5
    assert g.delta == pytest.approx((price(s=SPOT + h) - price(s=SPOT - h)) / (2 * h), abs=1e-7)
    hs = 1e-2
    gamma = (price(s=SPOT + hs) - 2 * price() + price(s=SPOT - hs)) / hs**2
    assert g.gamma == pytest.approx(gamma, abs=1e-6)
    vega = (price(v=vol + h) - price(v=vol - h)) / (2 * h) * 0.01
    assert g.vega == pytest.approx(vega, abs=1e-7)
    theta = -(price(t=t + h) - price(t=t - h)) / (2 * h) / 365
    assert g.theta == pytest.approx(theta, abs=1e-7)
    rho = (price(r=RATE + h) - price(r=RATE - h)) / (2 * h) * 0.01
    assert g.rho == pytest.approx(rho, abs=1e-7)


def test_greeks_reject_zero_maturity_or_vol():
    with pytest.raises(ValueError):
        bs_greeks("call", SPOT, 100.0, 0.0, RATE, 0.2)
    with pytest.raises(ValueError):
        bs_greeks("call", SPOT, 100.0, 1.0, RATE, 0.0)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
@pytest.mark.parametrize("vol", [0.10, 0.25, 1.50])
def test_implied_vol_round_trip(option_type, strike, vol):
    price = bs_price(option_type, SPOT, strike, 1.0, RATE, vol, DIV)
    solved = implied_vol(option_type, price, SPOT, strike, 1.0, RATE, DIV)
    assert solved == pytest.approx(vol, abs=1e-8)


@pytest.mark.parametrize("price", [-1.0, 0.0, 100.0, 150.0, float("nan")])
def test_implied_vol_rejects_prices_outside_bounds(price):
    with pytest.raises(ValueError):
        implied_vol("call", price, SPOT, 100.0, 1.0, RATE)


def test_implied_vol_rejects_unidentifiable_price():
    # Deep ITM, short maturity: the time value is lost to rounding.
    price = bs_price("call", SPOT, 20.0, 0.05, RATE, 0.2)
    with pytest.raises(ValueError, match="time value"):
        implied_vol("call", price, SPOT, 20.0, 0.05, RATE)
