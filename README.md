# morocco-rates-derivatives-lab

A small Python library for building zero curves, pricing European options and running pre-trade stress tests. All market inputs are synthetic, set at MAD-style levels for illustration.

Author: Daoud Hakam, Casablanca, Morocco

## Setup

Python 3.10 or later.

```
pip install -e ".[dev]"
pytest
python scripts/run_demo.py
```

The demo can also write the stress grid to a file:

```
python scripts/run_demo.py --markdown stress.md --html stress.html
```

## Modules

| File | Content |
| --- | --- |
| `src/rates_lab/curves.py` | Bootstrap from deposits and par bonds, Nelson-Siegel fit, discount factors, zero and forward rates |
| `src/rates_lab/black_scholes.py` | European call/put prices, Greeks, implied vol (Brent) |
| `src/rates_lab/monte_carlo.py` | GBM pricer with antithetic and control variates, bump-and-revalue Greeks |
| `src/rates_lab/stress.py` | Rate, twist, spot and vol scenarios on a bond and an option position |
| `scripts/run_demo.py` | Runs everything on synthetic inputs and prints the tables |

## Example

```python
from rates_lab import Deposit, ParBond, bootstrap_curve, bs_price

curve = bootstrap_curve(
    deposits=[Deposit(days=91, rate=0.0238), Deposit(days=182, rate=0.0247)],
    bonds=[ParBond(maturity=1, coupon=0.0260), ParBond(maturity=2, coupon=0.0272)],
)
rate = float(curve.zero_rate(1.0))
price = bs_price("call", spot=100, strike=100, maturity=1.0, rate=rate, vol=0.18)
```

Formulas and units are in [docs/methodology.md](docs/methodology.md). Input notes and numerical edge cases are in [docs/assumptions.md](docs/assumptions.md).

## Limitations

- Inputs are synthetic. Nothing here is calibrated to Moroccan market data.
- One curve is used for both projection and discounting. No OIS discounting, credit spread or funding adjustment.
- Bond schedules use equal periods. No holiday calendar, settlement lag, accrued interest or stub periods.
- Bootstrapped forwards are piecewise constant and jump at the nodes.
- Volatility is constant. No smile, term structure or stochastic vol.
- European exercise only. No path-dependent or early-exercise products.
- Stress scenarios are fixed shocks with no probabilities attached. They are not a VaR or expected shortfall measure.
