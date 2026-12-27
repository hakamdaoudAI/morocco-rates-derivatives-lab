# Methodology

Rates, vols and yields are decimals in the code (0.025 is 2.5%). Times are in years.

## 1. Curve conventions

| Item | Convention |
| --- | --- |
| Curve time | ACT/365F: a deposit of d days is at t = d / 365 |
| Deposits | Simple interest, ACT/360 |
| Par bonds | Coupon c / f per period, equal periods of 1 / f years, price 1 per unit notional |
| Zero rates | Continuously compounded |
| Instantaneous forwards | Continuously compounded |
| Discrete forwards | Simply compounded |

```
DF(t)      = exp(-z(t) * t)
f(t)       = -d ln DF(t) / dt
F(t1, t2)  = (DF(t1) / DF(t2) - 1) / (t2 - t1)
```

## 2. Bootstrapping

Each instrument adds one node. Deposits give the discount factor directly:

```
DF(d / 365) = 1 / (1 + r * d / 360)
```

For a par bond with maturity T, coupon c and frequency f, solve for z(T) in

```
(c / f) * sum_{k=1..fT} DF(k / f) + DF(T) = 1
```

ln DF is linear between nodes, including between the last known node and T. Coupon dates in that gap depend on the unknown z(T), so the equation is solved with Brent's method instead of the usual closed form. The trial curve and the final curve use the same interpolation, so inputs reprice to solver tolerance.

The forward is constant between nodes. After the last node the last forward is held flat.

## 3. Nelson-Siegel

```
z(t) = b0 + b1 * L(t) + b2 * (L(t) - exp(-t / tau))
L(t) = (1 - exp(-t / tau)) / (t / tau)
f(t) = b0 + b1 * exp(-t / tau) + b2 * (t / tau) * exp(-t / tau)
```

b0 is the long-run zero rate and b0 + b1 is the short rate. b2 sets the curvature and tau its position.

The fit minimises the sum of squared zero rate errors at the bootstrap nodes, equally weighted, with `scipy.optimize.least_squares` and these bounds:

| Parameter | Lower | Upper |
| --- | ---: | ---: |
| b0 | 0 | 0.20 |
| b1 | -0.20 | 0.20 |
| b2 | -0.30 | 0.30 |
| tau | 0.10 | 15 |

The fit starts from tau = 0.5, 1.5, 3 and 7, and keeps the lowest cost. Residuals are fitted minus input:

```
RMSE          = sqrt(mean(residual^2))
max abs error = max(|residual|)
```

## 4. Black-Scholes

w = +1 for a call and -1 for a put. q is the continuous dividend yield, N the normal CDF, n the normal density.

```
d1 = (ln(S / K) + (r - q + vol^2 / 2) * T) / (vol * sqrt(T))
d2 = d1 - vol * sqrt(T)
V  = w * (S * exp(-qT) * N(w d1) - K * exp(-rT) * N(w d2))
```

Put-call parity: `C - P = S * exp(-qT) - K * exp(-rT)`.

### Greeks

Signs are for a long position.

| Greek | Formula | Reported unit |
| --- | --- | --- |
| Delta | w exp(-qT) N(w d1) | per 1.00 move in spot |
| Gamma | exp(-qT) n(d1) / (S vol sqrt(T)) | change in delta per 1.00 move in spot |
| Vega | S exp(-qT) n(d1) sqrt(T) * 0.01 | per 1 vol point |
| Theta | [-S exp(-qT) n(d1) vol / (2 sqrt(T)) - w r K exp(-rT) N(w d2) + w q S exp(-qT) N(w d1)] / 365 | per calendar day |
| Rho | w K T exp(-rT) N(w d2) * 0.01 | per 1 percentage point in r |

Theta is dV / d(calendar time), so it is negative when the option loses value as time passes.

### Implied volatility

Brent's method on vol in [0.0001, 5.0]. Before solving, the price is checked against the no-arbitrage bounds:

```
call: max(S exp(-qT) - K exp(-rT), 0) <= C < S exp(-qT)
put:  max(K exp(-rT) - S exp(-qT), 0) <= P < K exp(-rT)
```

## 5. Monte Carlo

The terminal spot is sampled in one exact step, with Z standard normal:

```
S_T = S * exp((r - q - vol^2 / 2) * T + vol * sqrt(T) * Z)
X   = exp(-rT) * max(w * (S_T - K), 0)
```

With m independent samples:

```
price     = mean(X)
std error = stdev(X, ddof=1) / sqrt(m)
95% CI    = price +/- 1.96 * std error
```

### Antithetic variates

For each Z, -Z is also used, and one sample is the pair average (X(Z) + X(-Z)) / 2. With n payoffs there are m = n / 2 independent samples. The standard error is computed on pair averages, because the two payoffs in a pair are correlated. Call and put payoffs are monotonic in Z, so the correlation is negative and the variance falls.

### Control variate

The control is the discounted terminal spot, Y = exp(-rT) S_T, with known mean S exp(-qT):

```
X_cv = X - beta * (Y - S * exp(-qT)),   beta = Cov(X, Y) / Var(Y)
```

The Black-Scholes price of the same option is not used as the control: it would return the answer by construction. It is only used to check the result. beta is estimated on the same sample, which adds a bias of order 1 / m, small next to the standard error at the path counts used here.

### Bump-and-revalue Greeks

All revaluations use the same Z (common random numbers). Default bumps are h = 1% of spot, 1 vol point, 10 bp in rate and 1 calendar day.

```
delta = (V(S+h) - V(S-h)) / (2h)
gamma = (V(S+h) - 2 V(S) + V(S-h)) / h^2
vega  = (V(vol+dv) - V(vol-dv)) / (2 dv) * 0.01
theta = (V(T-dt) - V(T+dt)) / (2 * days bumped)
rho   = (V(r+dr) - V(r-dr)) / (2 dr) * 0.01
```

Differences are taken path by path, so each Greek has its own standard error. That standard error covers sampling noise only, not finite-difference bias.

## 6. Stress scenarios

Shocks are applied to the zero rates at the curve nodes, then both positions are fully revalued. P&L is shocked value minus base value.

| Scenario | Definition |
| --- | --- |
| Parallel | Same shift at every node: +/- 50 bp, +/- 100 bp |
| Steepener | -25 bp up to 2Y, +25 bp from 10Y, linear in between |
| Flattener | Opposite of the steepener |
| Spot | Relative: +/- 10%, +/- 20% |
| Vol | Absolute: +/- 5 vol points |

The option is discounted at the curve zero rate for its own maturity, so rate shocks affect it through r.
