"""Curve building, option pricing and stress tests on synthetic inputs."""

from .black_scholes import Greeks, bs_greeks, bs_price, implied_vol
from .curves import (
    Deposit,
    NelsonSiegelCurve,
    NelsonSiegelFit,
    ParBond,
    ZeroCurve,
    bond_price,
    bootstrap_curve,
    deposit_rate,
    fit_nelson_siegel,
    par_yield,
)
from .monte_carlo import MCGreeks, MCResult, mc_greeks, mc_price
from .stress import (
    BondPosition,
    Market,
    OptionPosition,
    Scenario,
    ScenarioResult,
    default_scenarios,
    run_scenarios,
)

__all__ = [
    "BondPosition",
    "Deposit",
    "Greeks",
    "MCGreeks",
    "MCResult",
    "Market",
    "NelsonSiegelCurve",
    "NelsonSiegelFit",
    "OptionPosition",
    "ParBond",
    "Scenario",
    "ScenarioResult",
    "ZeroCurve",
    "bond_price",
    "bootstrap_curve",
    "bs_greeks",
    "bs_price",
    "default_scenarios",
    "deposit_rate",
    "fit_nelson_siegel",
    "implied_vol",
    "mc_greeks",
    "mc_price",
    "par_yield",
    "run_scenarios",
]
