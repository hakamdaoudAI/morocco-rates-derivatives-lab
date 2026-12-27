"""Run the full workflow on synthetic inputs and print the results.

All quotes, spot and vol levels below are made up for illustration.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np

from rates_lab import (
    BondPosition,
    Deposit,
    Greeks,
    Market,
    OptionPosition,
    ParBond,
    ZeroCurve,
    bootstrap_curve,
    bs_greeks,
    bs_price,
    deposit_rate,
    fit_nelson_siegel,
    implied_vol,
    mc_greeks,
    mc_price,
    par_yield,
    run_scenarios,
)
from rates_lab.stress import html_table, markdown_table, stress_table, text_table

DEPOSITS = [Deposit(30, 0.0230), Deposit(91, 0.0238), Deposit(182, 0.0247)]
BONDS = [
    ParBond(1, 0.0260),
    ParBond(2, 0.0272),
    ParBond(3, 0.0285),
    ParBond(5, 0.0308),
    ParBond(7, 0.0327),
    ParBond(10, 0.0350),
    ParBond(15, 0.0378),
    ParBond(20, 0.0395),
]

SPOT, STRIKE, MATURITY, VOL, DIV_YIELD = 100.0, 100.0, 1.0, 0.18, 0.02
N_PATHS = 200_000
SEED = 42


def section(title: str) -> None:
    print(f"\n{title}\n{'=' * len(title)}")


def show_curve() -> ZeroCurve:
    section("1. Zero curve: bootstrap vs Nelson-Siegel (synthetic MAD-style quotes)")
    curve = bootstrap_curve(DEPOSITS, BONDS)
    zeros = curve.zero_rate(curve.times)
    fit = fit_nelson_siegel(curve.times, zeros)

    rows = [
        [
            f"{t:.4f}",
            f"{df:.6f}",
            f"{z * 100:.4f}",
            f"{ns * 100:.4f}",
            f"{res * 1e4:.2f}",
            f"{fwd * 100:.4f}",
        ]
        for t, df, z, ns, res, fwd in zip(
            curve.times,
            curve.discount_factors,
            zeros,
            fit.curve.zero_rate(curve.times),
            fit.residuals,
            curve.instantaneous_forward(curve.times),
        )
    ]
    header = ["t (years)", "DF", "Zero %", "NS zero %", "NS - boot (bp)", "Inst fwd %"]
    print(text_table(header, rows))

    errors = [deposit_rate(curve, d.days) - d.rate for d in DEPOSITS]
    errors += [par_yield(curve, b.maturity, b.frequency) - b.coupon for b in BONDS]
    print(f"\nMax repricing error: {np.max(np.abs(errors)) * 1e4:.1e} bp")
    ns = fit.curve
    print(
        f"Nelson-Siegel: beta0={ns.beta0:.6f} beta1={ns.beta1:.6f} "
        f"beta2={round(ns.beta2, 6) + 0.0:.6f} tau={ns.tau:.4f}"  # + 0.0 avoids "-0.000000"
    )
    print(f"Fit RMSE: {fit.rmse * 1e4:.2f} bp, max abs error: {fit.max_abs_error * 1e4:.2f} bp")
    print(f"5Y-6Y simple forward: {curve.forward_rate(5, 6) * 100:.4f}%")
    return curve


def show_option(curve: ZeroCurve) -> None:
    rate = float(curve.zero_rate(MATURITY))
    args = ("call", SPOT, STRIKE, MATURITY, rate, VOL, DIV_YIELD)
    exact = bs_price(*args)

    section(f"2. European call: Black-Scholes vs Monte Carlo ({N_PATHS:,} payoffs, seed {SEED})")
    print(
        f"S={SPOT:g} K={STRIKE:g} T={MATURITY:g} r={rate:.6f} "
        f"q={DIV_YIELD:g} vol={VOL:g}\n"
    )
    mc_price(*args, n_paths=N_PATHS)  # warm-up, so the first timing is not inflated
    rows = [["Black-Scholes", f"{exact:.6f}", "-", "-", "-", "-", "-"]]
    base_se = None
    for name, antithetic, control in [
        ("MC standard", False, False),
        ("MC antithetic", True, False),
        ("MC control variate", False, True),
        ("MC antithetic + control", True, True),
    ]:
        res = mc_price(
            *args, n_paths=N_PATHS, seed=SEED, antithetic=antithetic, control_variate=control
        )
        base_se = base_se or res.std_error
        rows.append(
            [
                name,
                f"{res.price:.6f}",
                f"{res.price - exact:+.6f}",
                f"{res.std_error:.6f}",
                f"[{res.ci_low:.4f}, {res.ci_high:.4f}]",
                f"{(base_se / res.std_error) ** 2:.2f}",
                f"{res.runtime_seconds * 1e3:.2f}",
            ]
        )
    header = ["Method", "Price", "Error", "Std error", "95% CI", "Var ratio", "Time (ms)"]
    print(text_table(header, rows))
    vol = implied_vol("call", exact, SPOT, STRIKE, MATURITY, rate, DIV_YIELD)
    print(f"\nImplied vol from the Black-Scholes price: {vol:.10f}")

    section("3. Greeks: analytical vs bump-and-revalue with common random numbers")
    analytic = bs_greeks(*args)
    mc = mc_greeks(*args, n_paths=N_PATHS, seed=SEED)
    units = {
        "delta": "per 1.00 spot",
        "gamma": "per 1.00 spot",
        "vega": "per 1 vol point",
        "theta": "per calendar day",
        "rho": "per 1% rate",
    }
    rows = [
        [
            f.name,
            f"{getattr(analytic, f.name):.6f}",
            f"{getattr(mc.values, f.name):.6f}",
            f"{getattr(mc.std_errors, f.name):.6f}",
            units[f.name],
        ]
        for f in fields(Greeks)
    ]
    print(text_table(["Greek", "Analytical", "MC", "MC std error", "Unit"], rows))


def show_stress(curve: ZeroCurve, markdown: Path | None, html: Path | None) -> None:
    section("4. Pre-trade stress grid (MAD)")
    bond = BondPosition(notional=1_000_000, coupon=0.0350, maturity=10)
    option = OptionPosition(quantity=10_000, option_type="call", strike=STRIKE, maturity=MATURITY)
    print(
        f"Long {bond.notional:,.0f} of a {bond.maturity:g}Y {bond.coupon:.2%} bond "
        f"and {option.quantity:,.0f} {option.maturity:g}Y calls, strike {option.strike:g}\n"
    )
    header, rows = stress_table(run_scenarios(Market(curve, SPOT, VOL, DIV_YIELD), bond, option))
    print(text_table(header, rows))
    if markdown:
        markdown.write_text(markdown_table(header, rows) + "\n", encoding="utf-8")
        print(f"\nWrote {markdown}")
    if html:
        html.write_text(
            html_table(header, rows, "Pre-trade stress grid (synthetic inputs, MAD)"),
            encoding="utf-8",
        )
        print(f"\nWrote {html}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", type=Path, help="also write the stress grid as Markdown")
    parser.add_argument("--html", type=Path, help="also write the stress grid as HTML")
    args = parser.parse_args()

    curve = show_curve()
    show_option(curve)
    show_stress(curve, args.markdown, args.html)


if __name__ == "__main__":
    main()
