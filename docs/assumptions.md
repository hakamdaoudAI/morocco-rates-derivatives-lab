# Assumptions and edge cases

## Data

All deposit rates, par yields, spot, vol and dividend inputs are synthetic. They were typed in by hand to give a plausible upward-sloping curve at MAD-style levels. They are not market quotes and do not come from any employer, client, bank or data vendor.

## Curve

- Instruments are treated as free of default and liquidity risk, and all sit on one curve.
- Bond maturities must be a whole number of coupon periods. Each year counts as 1.0 in curve time.
- Bonds must mature after the last deposit. Overlapping instruments raise an error.
- The solver accepts zero rates between -20% and 100%. Negative rates bootstrap, but discount factors then no longer decrease with maturity.
- Nelson-Siegel has four parameters and does not reprice the inputs exactly. Use the bootstrapped curve for pricing and the fit for a smooth description of the curve.
- b0 has a lower bound of 0, so a curve with a negative long-run rate will not fit well.
- When the curve is close to flat, tau is poorly identified. Different parameter sets can give nearly the same curve.
- On the demo curve the best fit has b2 = 0 to solver precision. This is a real minimum, not a failed fit: at b2 = 0 the sensitivities to b2 and tau are proportional, so both first-order conditions hold together. A search over a fine tau grid gives the same solution. The three remaining parameters are enough for that curve shape.

## Black-Scholes

- Vol, rate and dividend yield are constant to maturity. A single vol misprices options away from the strike it was taken from whenever the market has a smile.
- With T = 0 or vol = 0 the price is the discounted intrinsic value. Greeks raise an error in that case, because gamma and theta are undefined at the strike.

### Short-maturity theta

Near the strike, annual theta behaves like -S vol n(d1) / (2 sqrt(T)) and diverges as T goes to 0. The reported figure is the annual rate divided by 365. With a few days left it is not a good estimate of the actual one-day P&L, and can exceed the remaining option value. Reprice at T - 1/365 instead. Gamma has the same 1 / sqrt(T) behaviour.

### Implied vol

- Deep out of the money, vega is close to zero and a small price error gives a large vol error. A solved vol there is only as good as the price precision.
- Deep in the money, the time value can be smaller than the rounding error on the price. When time value is below 1e-12 of max(S, K), the solver raises an error.
- Prices outside the no-arbitrage bounds, or needing a vol outside [0.0001, 5.0], raise an error. Nothing is clipped to the bounds.

## Monte Carlo

- Results are reproducible for a given seed and NumPy version. NumPy does not guarantee the same random stream across versions.
- The confidence interval relies on the central limit theorem. For deep out-of-the-money options few paths pay off, and the interval can be too narrow.
- Gamma is the noisiest Greek. A smaller spot bump lowers the bias and raises the variance, which grows like 1 / h.
- Runtimes depend on the machine and vary between runs.

## Stress

- Shocks are instantaneous and independent. Spot and vol do not react to rate moves.
- The twist is applied at the nodes only, so between nodes it follows the curve interpolation.
- Negative rates after a downward shift are allowed. A vol shock that makes vol negative raises an error.
