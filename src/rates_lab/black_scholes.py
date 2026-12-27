"""Black-Scholes-Merton prices, Greeks and implied volatility.

Inputs
------
spot, strike : same currency unit
maturity     : years
rate         : continuously compounded risk-free rate, decimal
vol          : annualised volatility, decimal
div_yield    : continuous dividend yield, decimal

Greek units
-----------
delta : per 1.00 move in spot
gamma : change in delta per 1.00 move in spot
vega  : per 1 vol point (vol + 0.01)
theta : per calendar day (annual theta / 365), negative means time decay
rho   : per 1 percentage point move in the rate (rate + 0.01)
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, sqrt
from typing import Literal

from scipy.optimize import brentq
from scipy.stats import norm

OptionType = Literal["call", "put"]

DAYS_PER_YEAR = 365.0
VOL_BRACKET = (1e-4, 5.0)
# Time value below this fraction of max(spot, strike) is treated as rounding
# noise and no implied vol is returned.
MIN_RELATIVE_TIME_VALUE = 1e-12


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def option_sign(option_type: OptionType) -> int:
    """+1 for a call, -1 for a put."""
    if option_type == "call":
        return 1
    if option_type == "put":
        return -1
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def check_inputs(spot: float, strike: float, maturity: float, vol: float) -> None:
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot and strike must be positive")
    if maturity < 0.0 or vol < 0.0:
        raise ValueError("maturity and vol must be non-negative")


def _d1_d2(
    spot: float, strike: float, maturity: float, rate: float, vol: float, div_yield: float
) -> tuple[float, float]:
    total_vol = vol * sqrt(maturity)
    d1 = (log(spot / strike) + (rate - div_yield) * maturity) / total_vol
    d1 += 0.5 * total_vol
    return d1, d1 - total_vol


def bs_price(
    option_type: OptionType,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    div_yield: float = 0.0,
) -> float:
    """European option price. With zero maturity or vol, discounted intrinsic."""
    sign = option_sign(option_type)
    check_inputs(spot, strike, maturity, vol)
    pv_spot = spot * exp(-div_yield * maturity)
    pv_strike = strike * exp(-rate * maturity)
    if maturity == 0.0 or vol == 0.0:
        return max(sign * (pv_spot - pv_strike), 0.0)
    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol, div_yield)
    return float(sign * (pv_spot * norm.cdf(sign * d1) - pv_strike * norm.cdf(sign * d2)))


def bs_greeks(
    option_type: OptionType,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    div_yield: float = 0.0,
) -> Greeks:
    """Analytical Greeks in the units listed in the module docstring.

    Needs maturity > 0 and vol > 0. At zero, gamma and theta are undefined at
    the strike, so an error is raised instead of returning a convention.
    """
    sign = option_sign(option_type)
    check_inputs(spot, strike, maturity, vol)
    if maturity == 0.0 or vol == 0.0:
        raise ValueError("Greeks need maturity > 0 and vol > 0")

    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol, div_yield)
    sqrt_t = sqrt(maturity)
    df_q = exp(-div_yield * maturity)
    pv_strike = strike * exp(-rate * maturity)
    pdf_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(sign * d1)
    cdf_d2 = norm.cdf(sign * d2)

    theta_annual = (
        -spot * df_q * pdf_d1 * vol / (2.0 * sqrt_t)
        - sign * rate * pv_strike * cdf_d2
        + sign * div_yield * spot * df_q * cdf_d1
    )
    return Greeks(
        delta=float(sign * df_q * cdf_d1),
        gamma=float(df_q * pdf_d1 / (spot * vol * sqrt_t)),
        vega=float(spot * df_q * pdf_d1 * sqrt_t * 0.01),
        theta=float(theta_annual / DAYS_PER_YEAR),
        rho=float(sign * maturity * pv_strike * cdf_d2 * 0.01),
    )


def implied_vol(
    option_type: OptionType,
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    div_yield: float = 0.0,
) -> float:
    """Implied volatility by Brent's method on VOL_BRACKET.

    Raises ValueError when the price breaks no-arbitrage bounds, when its time
    value is too small to identify a vol, or when the vol is outside the bracket.
    """
    sign = option_sign(option_type)
    check_inputs(spot, strike, maturity, 0.0)
    if maturity == 0.0:
        raise ValueError("implied vol needs maturity > 0")

    lower = bs_price(option_type, spot, strike, maturity, rate, 0.0, div_yield)
    if sign == 1:
        upper = spot * exp(-div_yield * maturity)
    else:
        upper = strike * exp(-rate * maturity)
    noise = MIN_RELATIVE_TIME_VALUE * max(spot, strike)

    # Written so that a NaN price also fails.
    if not lower - noise <= price < upper:
        raise ValueError(
            f"price {price} is outside no-arbitrage bounds [{lower}, {upper})"
        )
    if price - lower <= noise:
        raise ValueError("time value is too small to identify an implied vol")

    def price_error(vol: float) -> float:
        return bs_price(option_type, spot, strike, maturity, rate, vol, div_yield) - price

    low, high = VOL_BRACKET
    if price_error(low) > 0.0 or price_error(high) < 0.0:
        raise ValueError(f"implied vol is outside the search range [{low}, {high}]")
    return float(brentq(price_error, low, high, xtol=1e-12))
