"""Zero curve bootstrapping and Nelson-Siegel calibration.

Conventions
-----------
- Curve time t is in years, ACT/365F. A deposit of d days sits at t = d / 365.
- Deposits pay simple interest, ACT/360: DF = 1 / (1 + rate * d / 360).
- Par bonds pay a coupon of coupon / frequency per period, with equal periods
  of 1 / frequency years (30/360 unadjusted, no holiday calendar).
- Zero rates and instantaneous forwards are continuously compounded.
- Discrete forwards are simply compounded over [t1, t2].
- Rates are decimals: 0.025 means 2.5%.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, least_squares

FloatArray = NDArray[np.float64]

# Search range for a bootstrapped continuously compounded zero rate.
ZERO_RATE_BRACKET = (-0.20, 1.00)

# (beta0, beta1, beta2, tau)
NS_LOWER_BOUNDS = (0.0, -0.20, -0.30, 0.10)
NS_UPPER_BOUNDS = (0.20, 0.20, 0.30, 15.0)
NS_TAU_STARTS = (0.5, 1.5, 3.0, 7.0)


@dataclass(frozen=True)
class Deposit:
    """Money market deposit. Simple rate, ACT/360."""

    days: int
    rate: float

    def __post_init__(self) -> None:
        if self.days <= 0:
            raise ValueError("deposit days must be positive")

    @property
    def maturity(self) -> float:
        return self.days / 365.0


@dataclass(frozen=True)
class ParBond:
    """Bond quoted at par (price 100% of notional), so coupon = par yield."""

    maturity: float
    coupon: float
    frequency: int = 1


class DiscountCurve(Protocol):
    def discount_factor(self, t: ArrayLike) -> FloatArray: ...


@dataclass(frozen=True)
class ZeroCurve:
    """Discount curve on a set of nodes, linear in log discount factor.

    Log-linear DF interpolation makes the instantaneous forward constant
    between nodes. After the last node the last forward is held flat.
    """

    times: FloatArray
    discount_factors: FloatArray

    def __post_init__(self) -> None:
        times = np.array(self.times, dtype=float)
        dfs = np.array(self.discount_factors, dtype=float)
        if times.ndim != 1 or times.size == 0 or times.shape != dfs.shape:
            raise ValueError("times and discount_factors must be 1-D, same size")
        if times[0] <= 0.0 or np.any(np.diff(times) <= 0.0):
            raise ValueError("times must be positive and strictly increasing")
        if np.any(dfs <= 0.0):
            raise ValueError("discount factors must be positive")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "discount_factors", dfs)

    def _segment_forwards(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return node times and log DFs including t=0, and segment forwards."""
        t = np.concatenate(([0.0], self.times))
        log_df = np.concatenate(([0.0], np.log(self.discount_factors)))
        return t, log_df, -np.diff(log_df) / np.diff(t)

    def instantaneous_forward(self, t: ArrayLike) -> FloatArray:
        """Continuously compounded forward. At a node, the right-hand value."""
        t = _check_times(t)
        nodes, _, fwd = self._segment_forwards()
        idx = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, fwd.size - 1)
        return fwd[idx]

    def discount_factor(self, t: ArrayLike) -> FloatArray:
        t = _check_times(t)
        nodes, log_df, fwd = self._segment_forwards()
        idx = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, fwd.size - 1)
        return np.exp(log_df[idx] - fwd[idx] * (t - nodes[idx]))

    def zero_rate(self, t: ArrayLike) -> FloatArray:
        """Continuously compounded zero rate. At t=0, the short forward."""
        t = _check_times(t)
        safe_t = np.where(t > 0.0, t, 1.0)
        zero = -np.log(self.discount_factor(safe_t)) / safe_t
        return np.where(t > 0.0, zero, self.instantaneous_forward(0.0))

    def forward_rate(self, t1: float, t2: float) -> float:
        """Simply compounded forward rate between t1 and t2."""
        return _discrete_forward(self, t1, t2)

    def shifted(self, shift: Callable[[FloatArray], ArrayLike]) -> ZeroCurve:
        """New curve with shift(t) (decimal) added to the zero rate at each node."""
        zeros = self.zero_rate(self.times) + shift(self.times)
        return ZeroCurve(self.times, np.exp(-zeros * self.times))


@dataclass(frozen=True)
class NelsonSiegelCurve:
    """Nelson-Siegel zero curve, continuously compounded, tau in years."""

    beta0: float
    beta1: float
    beta2: float
    tau: float

    def zero_rate(self, t: ArrayLike) -> FloatArray:
        x = _check_times(t) / self.tau
        decay = np.exp(-x)
        # (1 - exp(-x)) / x tends to 1 as x tends to 0.
        loading = np.where(x > 0.0, -np.expm1(-x) / np.where(x > 0.0, x, 1.0), 1.0)
        return self.beta0 + self.beta1 * loading + self.beta2 * (loading - decay)

    def discount_factor(self, t: ArrayLike) -> FloatArray:
        return np.exp(-self.zero_rate(t) * np.asarray(t, dtype=float))

    def instantaneous_forward(self, t: ArrayLike) -> FloatArray:
        x = _check_times(t) / self.tau
        return self.beta0 + (self.beta1 + self.beta2 * x) * np.exp(-x)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Simply compounded forward rate between t1 and t2."""
        return _discrete_forward(self, t1, t2)


@dataclass(frozen=True)
class NelsonSiegelFit:
    """Calibration output. Residual = fitted minus input zero rate, decimal."""

    curve: NelsonSiegelCurve
    residuals: FloatArray
    rmse: float
    max_abs_error: float


def _check_times(t: ArrayLike) -> FloatArray:
    t = np.asarray(t, dtype=float)
    if np.any(t < 0.0):
        raise ValueError("t must be non-negative")
    return t


def _discrete_forward(curve: DiscountCurve, t1: float, t2: float) -> float:
    if t2 <= t1:
        raise ValueError("t2 must be greater than t1")
    ratio = curve.discount_factor(t1) / curve.discount_factor(t2)
    return float((ratio - 1.0) / (t2 - t1))


def _coupon_times(maturity: float, frequency: int) -> FloatArray:
    n_periods = round(maturity * frequency)
    if n_periods < 1 or abs(n_periods - maturity * frequency) > 1e-9:
        raise ValueError("bond maturity must be a whole number of coupon periods")
    return np.arange(1, n_periods + 1) / frequency


def bond_price(
    curve: DiscountCurve, coupon: float, maturity: float, frequency: int = 1
) -> float:
    """Price per unit notional of a fixed-rate bullet bond on a coupon date."""
    dfs = curve.discount_factor(_coupon_times(maturity, frequency))
    return float(coupon / frequency * dfs.sum() + dfs[-1])


def par_yield(curve: DiscountCurve, maturity: float, frequency: int = 1) -> float:
    """Coupon that prices the bond at par on the given curve."""
    dfs = curve.discount_factor(_coupon_times(maturity, frequency))
    return float(frequency * (1.0 - dfs[-1]) / dfs.sum())


def deposit_rate(curve: DiscountCurve, days: int) -> float:
    """Simple ACT/360 deposit rate implied by the curve."""
    df = float(curve.discount_factor(days / 365.0))
    return (1.0 / df - 1.0) * 360.0 / days


def bootstrap_curve(
    deposits: Sequence[Deposit], bonds: Sequence[ParBond]
) -> ZeroCurve:
    """Bootstrap one node per instrument, shortest maturity first.

    Deposits give their DF directly. For each bond, solve for the zero rate at
    its maturity that prices it at par. Coupons falling between the previous
    node and the maturity use the same log-linear interpolation as the final
    curve, so instruments reprice to solver tolerance.
    """
    times: list[float] = []
    dfs: list[float] = []

    for dep in sorted(deposits, key=lambda d: d.maturity):
        times.append(dep.maturity)
        dfs.append(1.0 / (1.0 + dep.rate * dep.days / 360.0))

    for bond in sorted(bonds, key=lambda b: b.maturity):
        if times and bond.maturity <= times[-1]:
            raise ValueError(
                f"bond maturity {bond.maturity} is not after the previous "
                f"curve node {times[-1]:.4f}"
            )

        def par_error(zero: float) -> float:
            trial = ZeroCurve(
                np.array([*times, bond.maturity]),
                np.array([*dfs, np.exp(-zero * bond.maturity)]),
            )
            return bond_price(trial, bond.coupon, bond.maturity, bond.frequency) - 1.0

        zero = brentq(par_error, *ZERO_RATE_BRACKET, xtol=1e-14)
        times.append(bond.maturity)
        dfs.append(float(np.exp(-zero * bond.maturity)))

    return ZeroCurve(np.array(times), np.array(dfs))


def fit_nelson_siegel(times: ArrayLike, zero_rates: ArrayLike) -> NelsonSiegelFit:
    """Bounded, equally weighted least squares fit to zero rates.

    The problem is not convex in tau, so it is started from several tau values
    and the lowest-cost solution is kept. Residuals are minimised in basis
    points: with decimal rates the default-size gradients are small enough to
    trigger the stopping tolerance early.
    """
    t = np.asarray(times, dtype=float)
    z = np.asarray(zero_rates, dtype=float)
    if t.ndim != 1 or t.shape != z.shape:
        raise ValueError("times and zero_rates must be 1-D and the same size")
    if t.size < 4:
        raise ValueError("at least 4 points are needed to fit 4 parameters")

    def residuals_bp(p: FloatArray) -> FloatArray:
        return (NelsonSiegelCurve(*p).zero_rate(t) - z) * 1e4

    long_rate = z[np.argmax(t)]
    slope = z[np.argmin(t)] - long_rate
    fits = []
    for tau in NS_TAU_STARTS:
        start = np.clip(
            [long_rate, slope, 0.0, tau],
            np.array(NS_LOWER_BOUNDS) + 1e-6,
            np.array(NS_UPPER_BOUNDS) - 1e-6,
        )
        fits.append(
            least_squares(
                residuals_bp,
                start,
                bounds=(NS_LOWER_BOUNDS, NS_UPPER_BOUNDS),
                x_scale=[0.01, 0.01, 0.01, 1.0],
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
            )
        )
    best = min(fits, key=lambda f: f.cost)
    if not best.success:
        raise RuntimeError(f"Nelson-Siegel fit failed: {best.message}")

    curve = NelsonSiegelCurve(*(float(p) for p in best.x))
    residuals = curve.zero_rate(t) - z
    return NelsonSiegelFit(
        curve=curve,
        residuals=residuals,
        rmse=float(np.sqrt(np.mean(residuals**2))),
        max_abs_error=float(np.max(np.abs(residuals))),
    )
