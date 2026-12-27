"""Monte Carlo pricing of European options under geometric Brownian motion.

The terminal spot is sampled in one exact step. European payoffs depend only
on the terminal value, so time stepping would add cost without changing the
distribution.

n_paths always counts payoff evaluations. An antithetic run with n_paths=100000
uses 50000 normal draws and their negatives, so standard and antithetic runs
are compared at equal payoff count.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from .black_scholes import DAYS_PER_YEAR, Greeks, OptionType, check_inputs, option_sign

FloatArray = NDArray[np.float64]

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    runtime_seconds: float
    n_paths: int


@dataclass(frozen=True)
class MCGreeks:
    """Greeks and their standard errors, same units as black_scholes.Greeks."""

    values: Greeks
    std_errors: Greeks
    runtime_seconds: float
    n_paths: int


def _draw_normals(n_paths: int, seed: int, antithetic: bool) -> FloatArray:
    if n_paths < 4 or (antithetic and n_paths % 2):
        raise ValueError("n_paths must be at least 4, and even if antithetic")
    rng = np.random.default_rng(seed)
    if not antithetic:
        return rng.standard_normal(n_paths)
    z = rng.standard_normal(n_paths // 2)
    return np.concatenate((z, -z))


def _independent_samples(values: FloatArray, antithetic: bool) -> FloatArray:
    """Average each antithetic pair so that the returned samples are i.i.d."""
    return values.reshape(2, -1).mean(axis=0) if antithetic else values


def _mean_and_se(samples: FloatArray) -> tuple[float, float]:
    return float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(samples.size))


def _terminal_spot(
    z: FloatArray, spot: float, maturity: float, rate: float, vol: float, div_yield: float
) -> FloatArray:
    drift = (rate - div_yield - 0.5 * vol**2) * maturity
    return spot * np.exp(drift + vol * np.sqrt(maturity) * z)


def mc_price(
    option_type: OptionType,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    div_yield: float = 0.0,
    *,
    n_paths: int = 100_000,
    seed: int = 42,
    antithetic: bool = False,
    control_variate: bool = False,
) -> MCResult:
    """Price a European option.

    control_variate uses the discounted terminal spot, whose mean is known:
    spot * exp(-div_yield * maturity). The Black-Scholes price is not used in
    the estimator, so it stays an independent check on the result.
    """
    start = perf_counter()
    sign = option_sign(option_type)
    check_inputs(spot, strike, maturity, vol)

    z = _draw_normals(n_paths, seed, antithetic)
    terminal = _terminal_spot(z, spot, maturity, rate, vol, div_yield)
    df = np.exp(-rate * maturity)
    payoff = df * np.maximum(sign * (terminal - strike), 0.0)
    samples = _independent_samples(payoff, antithetic)

    if control_variate:
        control = _independent_samples(df * terminal, antithetic)
        cov = np.cov(samples, control, ddof=1)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0.0 else 0.0
        samples = samples - beta * (control - spot * np.exp(-div_yield * maturity))

    price, se = _mean_and_se(samples)
    return MCResult(
        price=price,
        std_error=se,
        ci_low=price - Z_95 * se,
        ci_high=price + Z_95 * se,
        runtime_seconds=perf_counter() - start,
        n_paths=n_paths,
    )


def mc_greeks(
    option_type: OptionType,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    div_yield: float = 0.0,
    *,
    n_paths: int = 100_000,
    seed: int = 42,
    antithetic: bool = True,
    spot_bump: float = 0.01,
    vol_bump: float = 0.01,
    rate_bump: float = 0.001,
    time_bump_days: float = 1.0,
) -> MCGreeks:
    """Central bump-and-revalue Greeks with common random numbers.

    Every revaluation uses the same normal draws. Differences are taken path by
    path, which gives a standard error for each Greek. spot_bump is relative to
    spot; vol_bump and rate_bump are absolute decimals.
    """
    start = perf_counter()
    sign = option_sign(option_type)
    check_inputs(spot, strike, maturity, vol)
    if min(spot_bump, vol_bump, rate_bump, time_bump_days) <= 0.0:
        raise ValueError("bumps must be positive")
    dt = time_bump_days / DAYS_PER_YEAR
    if maturity <= dt or vol <= vol_bump:
        raise ValueError("maturity and vol must be larger than their bumps")

    z = _draw_normals(n_paths, seed, antithetic)

    def revalue(
        ds: float = 0.0, dvol: float = 0.0, dr: float = 0.0, dmat: float = 0.0
    ) -> FloatArray:
        t = maturity + dmat
        r = rate + dr
        terminal = _terminal_spot(z, spot + ds, t, r, vol + dvol, div_yield)
        return np.exp(-r * t) * np.maximum(sign * (terminal - strike), 0.0)

    h = spot * spot_bump
    base, up, down = revalue(), revalue(ds=h), revalue(ds=-h)
    per_path = {
        "delta": (up - down) / (2.0 * h),
        "gamma": (up - 2.0 * base + down) / h**2,
        "vega": (revalue(dvol=vol_bump) - revalue(dvol=-vol_bump))
        / (2.0 * vol_bump)
        * 0.01,
        # Theta is the change as time passes, so maturity goes down.
        "theta": (revalue(dmat=-dt) - revalue(dmat=dt)) / (2.0 * time_bump_days),
        "rho": (revalue(dr=rate_bump) - revalue(dr=-rate_bump))
        / (2.0 * rate_bump)
        * 0.01,
    }
    stats = {
        name: _mean_and_se(_independent_samples(values, antithetic))
        for name, values in per_path.items()
    }
    return MCGreeks(
        values=Greeks(**{name: mean for name, (mean, _) in stats.items()}),
        std_errors=Greeks(**{name: se for name, (_, se) in stats.items()}),
        runtime_seconds=perf_counter() - start,
        n_paths=n_paths,
    )
