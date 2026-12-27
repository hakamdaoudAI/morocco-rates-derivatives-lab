"""Pre-trade scenario runner for one bond and one European option position.

Each scenario is a full revaluation from the base market. Shocks are
instantaneous: no time passes and there is no cross effect between rates, spot
and vol beyond what the pricing formulas contain.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Sequence

import numpy as np

from .black_scholes import OptionType, bs_price
from .curves import FloatArray, ZeroCurve, bond_price

# Twist shape: minus half the twist up to 2Y, plus half from 10Y, linear between.
TWIST_SHORT = 2.0
TWIST_LONG = 10.0


@dataclass(frozen=True)
class Market:
    curve: ZeroCurve
    spot: float
    vol: float
    div_yield: float = 0.0


@dataclass(frozen=True)
class BondPosition:
    """Fixed-rate bullet bond. Negative notional is a short position."""

    notional: float
    coupon: float
    maturity: float
    frequency: int = 1

    def value(self, market: Market) -> float:
        return self.notional * bond_price(
            market.curve, self.coupon, self.maturity, self.frequency
        )


@dataclass(frozen=True)
class OptionPosition:
    """European option, discounted at the curve zero rate for its maturity."""

    quantity: float
    option_type: OptionType
    strike: float
    maturity: float

    def value(self, market: Market) -> float:
        return self.quantity * bs_price(
            self.option_type,
            market.spot,
            self.strike,
            self.maturity,
            float(market.curve.zero_rate(self.maturity)),
            market.vol,
            market.div_yield,
        )


@dataclass(frozen=True)
class Scenario:
    """Shock sizes. twist_bp > 0 steepens the 2Y-10Y slope by that amount."""

    name: str
    parallel_bp: float = 0.0
    twist_bp: float = 0.0
    spot_pct: float = 0.0
    vol_points: float = 0.0

    def apply(self, market: Market) -> Market:
        def rate_shift(t: FloatArray) -> FloatArray:
            half = 0.5 * self.twist_bp
            twist = np.interp(t, [TWIST_SHORT, TWIST_LONG], [-half, half])
            return (self.parallel_bp + twist) * 1e-4

        return Market(
            curve=market.curve.shifted(rate_shift),
            spot=market.spot * (1.0 + self.spot_pct / 100.0),
            vol=market.vol + self.vol_points / 100.0,
            div_yield=market.div_yield,
        )


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    bond_pnl: float
    option_pnl: float
    total_value: float

    @property
    def total_pnl(self) -> float:
        return self.bond_pnl + self.option_pnl


def default_scenarios() -> list[Scenario]:
    return [
        Scenario("Base"),
        Scenario("Rates -100 bp", parallel_bp=-100),
        Scenario("Rates -50 bp", parallel_bp=-50),
        Scenario("Rates +50 bp", parallel_bp=50),
        Scenario("Rates +100 bp", parallel_bp=100),
        Scenario("Steepener 2Y-10Y +50 bp", twist_bp=50),
        Scenario("Flattener 2Y-10Y -50 bp", twist_bp=-50),
        Scenario("Spot -20%", spot_pct=-20),
        Scenario("Spot -10%", spot_pct=-10),
        Scenario("Spot +10%", spot_pct=10),
        Scenario("Spot +20%", spot_pct=20),
        Scenario("Vol -5 pts", vol_points=-5),
        Scenario("Vol +5 pts", vol_points=5),
    ]


def run_scenarios(
    market: Market,
    bond: BondPosition,
    option: OptionPosition,
    scenarios: Sequence[Scenario] | None = None,
) -> list[ScenarioResult]:
    """Revalue both positions under each scenario. P&L is against `market`."""
    base_bond = bond.value(market)
    base_option = option.value(market)
    results = []
    for scenario in default_scenarios() if scenarios is None else scenarios:
        shocked = scenario.apply(market)
        bond_value = bond.value(shocked)
        option_value = option.value(shocked)
        results.append(
            ScenarioResult(
                name=scenario.name,
                bond_pnl=bond_value - base_bond,
                option_pnl=option_value - base_option,
                total_value=bond_value + option_value,
            )
        )
    return results


def stress_table(results: Sequence[ScenarioResult]) -> tuple[list[str], list[list[str]]]:
    """Header and formatted rows, for use with the table functions below."""
    header = ["Scenario", "Bond P&L", "Option P&L", "Total P&L", "Total value"]
    rows = [
        [
            r.name,
            f"{r.bond_pnl:,.0f}",
            f"{r.option_pnl:,.0f}",
            f"{r.total_pnl:,.0f}",
            f"{r.total_value:,.0f}",
        ]
        for r in results
    ]
    return header, rows


def text_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Fixed-width table. First column left-aligned, the rest right-aligned."""
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows)]

    def line(cells: Sequence[str]) -> str:
        first = cells[0].ljust(widths[0])
        rest = [cell.rjust(width) for cell, width in zip(cells[1:], widths[1:])]
        return "  ".join([first, *rest])

    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, rows)])


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    align = ["---", *["---:"] * (len(header) - 1)]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in [header, align, *rows])


def html_table(header: Sequence[str], rows: Sequence[Sequence[str]], title: str) -> str:
    """Standalone HTML page with a single table."""

    def row(cells: Sequence[str], tag: str) -> str:
        return "<tr>" + "".join(f"<{tag}>{escape(c)}</{tag}>" for c in cells) + "</tr>"

    body = "\n".join(row(cells, "td") for cells in rows)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{escape(title)}</title>
<style>
body {{ font-family: sans-serif; background: #fff; color: #333; margin: 2em; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #999; padding: 4px 8px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
td {{ font-family: monospace; }}
</style>
</head>
<body>
<h1>{escape(title)}</h1>
<table>
{row(header, "th")}
{body}
</table>
</body>
</html>
"""
