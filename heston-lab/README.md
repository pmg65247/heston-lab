# hestonlab — Heston stochastic-volatility pricing, calibration, American options & hedging

A from-scratch Python library (NumPy/SciPy only) that prices, simulates, calibrates and hedges under the
**Heston (1993)** model, built the way a derivatives desk would build it: a fast Fourier pricer, an
independent second pricer to validate it, a Monte Carlo engine whose bias is understood, a calibration
routine with **statistical error bars**, American options priced against an independent benchmark, and a
hedging study that measures what the model is actually *for*.

```
dS = (r - q) S dt + sqrt(v) S dW1          d<W1, W2> = rho dt
dv = kappa (theta - v) dt + sigma sqrt(v) dW2
```

Everything runs on synthetic data with known ground truth (see *Limitations*), is seeded, and is reproduced by
one command: `python scripts/run_all.py`.

## Headline results

| Component | Result |
|---|---|
| **COS pricer** (Fang–Oosterlee) | Prices a 45-option surface in **~4 ms**; agrees with an independent Gil-Pelaez quadrature pricer to **1e-8** absolute (≈80× faster than the quadrature, ≈500× faster than 100k-path Monte Carlo per maturity). Analytic delta and ∂C/∂v. |
| **QE Monte Carlo** (Andersen) | Martingale-corrected; stays accurate with 4 steps/year even though the Feller condition is violated. Control variate cuts variance **≈3.1×**. All sample sizes land within 1.3 standard errors of the exact COS price. |
| **Calibration** | 45 quotes with 0.2 vol-pt noise → fit RMSE **0.16 vol pts** in ~2 s (multi-start, bounded least squares). Over **40 noisy surfaces** the median parameter error is 0.4% (v0), 0.8% (rho), 1.5% (theta, sigma) and 4.4% (kappa); asymptotic 95% intervals cover the truth 97.5–100% of the time. |
| **American options** (Longstaff–Schwartz) | Two-pass LSM with a COS-priced European control variate (SE down to ~½). In the Black-Scholes limit it matches an independent binomial-tree Bermudan to **0.006 (0.7 SE)**. |
| **Hedging** | Short 3-month ATM call, 6,000 paths, daily rebalancing: hedging-error std (% of premium) — unhedged 121.2, BS delta 28.3, naive Heston delta 34.6, **Heston minimum-variance delta 24.8** (−12% vs BS, −28% vs naive Heston; 5% CVaR −58% vs −73%). |
| **Tests** | 35 tests, including property tests (martingale, put–call parity, exponential COS convergence, 1/√n hedging error) and cross-method checks. Verified by mutation: deliberately breaking the QE correction, the QE correlation term and the characteristic function each makes tests fail. |

![calibration](docs/figures/calibration_fit.png)
![hedging](docs/figures/hedging_comparison.png)

## Things worth knowing (the interesting parts)

1. **Two independent pricers.** COS and adaptive Gil-Pelaez quadrature share only the characteristic function,
   so agreement validates the numerics; Monte Carlo (which shares nothing) validates the characteristic function
   itself.
2. **A real bug, found by the tests.** My first COS truncation range used only the first two cumulants. Put prices
   were then off by ~5e-6 *independent of strike and N*. Diagnosis: with rho < 0 the left tail is fat enough that
   the range must include the 4th cumulant (as in the original paper) — computed here by Richardson-extrapolated
   finite differences of the log characteristic function, per path, so the range adapts when the variance varies.
3. **Calls are priced as puts + parity.** Integrating a call payoff multiplies round-off by e^b, which explodes for
   wide ranges (high vol-of-vol, long maturity); the put never sees the far right edge.
4. **COS is vectorised over the *current variance*,** so the hedging study prices every path at its own `(S_t, v_t)`
   in one call and gets delta and ∂C/∂v analytically.
5. **Hedging result.** Naive Heston delta (holding v fixed) is *worse* than a flat-vol BS delta here, because with
   rho < 0 variance moves against spot. Adding the correlated-variance term `rho·sigma/S · ∂C/∂v`
   (Bakshi–Cao–Chen minimum-variance delta) is best. Effect sizes are large relative to sampling error
   (≈1% on each std).
6. **Calibration with error bars.** Parameters are not equally identifiable: v0, theta, rho are tight, kappa is
   loose (figure below). The routine returns asymptotic standard errors and the Jacobian condition number rather
   than only a point estimate.

![recovery](docs/figures/parameter_recovery.png)

More figures: `docs/figures/` (COS convergence, MC convergence, American premium, smile sensitivity).

## Quick start

```bash
pip install -r requirements.txt      # numpy, scipy, matplotlib (+ pytest)
pip install -e .
python -m pytest                      # or: python tests/run_tests.py (no pytest needed)
python scripts/run_all.py             # regenerate results/results.json and all figures (~2 min)
```

```python
import numpy as np
from hestonlab import HestonParams, heston_price, heston_implied_vol, calibrate, synthetic_surface

p = HestonParams(v0=0.04, kappa=1.8, theta=0.05, sigma=0.55, rho=-0.72)
heston_price(100, np.array([90, 100, 110]), T=1.0, r=0.03, q=0.01, p=p, is_call=True)
heston_implied_vol(100, np.array([90, 100, 110]), 1.0, 0.03, 0.01, p)

quotes = synthetic_surface(100, 0.03, 0.01, p, maturities=(0.25, 0.5, 1.0), moneyness=(0.9, 1.0, 1.1), noise_sd=0.002)
fit = calibrate(quotes)               # fit.params, fit.se, fit.rmse_vol_pts
```

To calibrate to a **real option chain**, save a CSV with columns `T,strike,iv` and use
`load_quotes_csv(path, S0, r, q)` (use out-of-the-money quotes per expiry).

## Layout

```
src/hestonlab/  blackscholes.py   BS price/greeks, vectorised implied vol (bisection)
                heston.py         params, characteristic function, COS pricer (+greeks), Gil-Pelaez reference
                montecarlo.py     QE scheme with martingale correction, European MC + control variate
                american.py       two-pass Longstaff-Schwartz, CRR tree (Bermudan) benchmark
                calibration.py    surface generation, vega-weighted least squares, standard errors
                hedging.py        discrete delta-hedging study (5 strategies)
tests/          35 tests (pytest-compatible plain asserts; run_tests.py is a no-dependency runner)
scripts/        run_all.py        reproduces every number/figure above
results/        results.json      raw outputs of the last run
```

## Limitations (stated plainly)

* **No live market data.** Calibration is demonstrated on surfaces generated from known parameters plus noise,
  which allows measuring recovery error exactly. A real chain needs forward/dividend handling and cleaning that
  this repository does not do; the CSV loader is the entry point.
* **Hedging uses risk-neutral simulated paths, zero dividend yield, no transaction costs.** It measures
  discretisation and model-incompleteness error, not real-world P&L.
* **Heston is a stylised model.** It cannot fit short-dated skew well (a known weakness); this repository does not
  claim otherwise.
* **LSM is a lower bound** (the exercise policy is sub-optimal); the deep-ITM strike (120) is priced at
  immediate-exercise value.
* COS needs more terms for extreme parameters (e.g. sigma = 0.8, rho = -0.9, T ≥ 2 needs N ≈ 1024).
  The default is N = 512; the tests use 1024 where stress parameters appear.
* Timings are from a single sandbox CPU and will differ on your machine.

## References

Heston (1993); Albrecher, Mayer, Schoutens & Tistaert (2007); Fang & Oosterlee (2008); Andersen (2008);
Longstaff & Schwartz (2001); Bakshi, Cao & Chen (1997).
