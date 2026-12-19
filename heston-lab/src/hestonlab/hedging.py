"""Discrete delta-hedging of a short call when the world is Heston.

Because stochastic volatility makes the market incomplete, no discretely rebalanced
delta hedge is riskless. This module measures the residual hedging error of four
delta rules, each rebalanced on the same simulated paths:

* ``unhedged``        -- sell the option, hold cash at the risk-free rate
* ``bs_flat_vol``     -- Black-Scholes delta using the option's initial implied vol, never updated
* ``bs_spot_vol``     -- Black-Scholes delta using the instantaneous vol sqrt(v_t)
* ``heston_delta``    -- model delta  dC/dS  at the current (S_t, v_t)
* ``heston_min_var``  -- minimum-variance delta  dC/dS + (rho * sigma / S) dC/dv  (Bakshi, Cao & Chen 1997),
                         which also hedges the part of the variance shock correlated with spot
"""
from __future__ import annotations

import numpy as np

from .blackscholes import bs_delta
from .heston import HestonParams, heston_implied_vol, heston_price
from .montecarlo import simulate_qe

STRATEGIES = ("unhedged", "bs_flat_vol", "bs_spot_vol", "heston_delta", "heston_min_var")


def run_hedging_experiment(S0, K, T, r, p: HestonParams, n_steps=63, n_paths=4000, seed=0, N=256):
    """Returns ``{strategy: {mean, std, p5, cvar5, rmse}}`` with errors in % of the option premium
    (discounted to t=0), plus the premium and hedge-delta paths under key ``"_meta"``."""
    S, V = simulate_qe(S0, p, T, r, 0.0, n_steps, n_paths, seed=seed, record=True)
    dt = T / n_steps
    c0 = float(heston_price(S0, K, T, r, 0.0, p, True, N=N))
    iv0 = float(heston_implied_vol(S0, K, T, r, 0.0, p, N=N)[0])

    deltas = {name: np.zeros((n_steps, n_paths)) for name in STRATEGIES}
    for i in range(n_steps):
        tau = T - i * dt
        _, d_h, d_v = heston_price(S[i], K, tau, r, 0.0, p, True, N=N, v=V[i], greeks=True)
        deltas["heston_delta"][i] = d_h
        deltas["heston_min_var"][i] = d_h + p.rho * p.sigma / S[i] * d_v
        deltas["bs_flat_vol"][i] = bs_delta(S[i], K, tau, r, 0.0, iv0, True)
        deltas["bs_spot_vol"][i] = bs_delta(S[i], K, tau, r, 0.0, np.sqrt(np.maximum(V[i], 1e-8)), True)

    growth = np.exp(r * dt)
    payoff = np.maximum(S[n_steps] - K, 0.0)

    def hedge_error(delta):
        cash = c0 - delta[0] * S[0]
        for i in range(1, n_steps):
            cash = cash * growth - (delta[i] - delta[i - 1]) * S[i]
        final = cash * growth + delta[n_steps - 1] * S[n_steps] - payoff
        return 100.0 * np.exp(-r * T) * final / c0

    out = {}
    for name in STRATEGIES:
        e = hedge_error(deltas[name])
        k = max(int(0.05 * len(e)), 1)
        out[name] = dict(mean=float(e.mean()), std=float(e.std(ddof=1)), p5=float(np.percentile(e, 5)),
                         cvar5=float(np.sort(e)[:k].mean()), rmse=float(np.sqrt(np.mean(e ** 2))))
        out[name]["_errors"] = e
    out["_meta"] = dict(premium=c0, iv0=iv0, n_steps=n_steps, n_paths=n_paths)
    return out
