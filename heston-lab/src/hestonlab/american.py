"""American / Bermudan options: Longstaff-Schwartz under Heston, and a CRR tree for validation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .heston import HestonParams, heston_price
from .montecarlo import simulate_qe


# --------------------------------------------------------------------------- #
# Binomial tree (Black-Scholes world) -- used as an independent benchmark
# --------------------------------------------------------------------------- #
def crr_price(S, K, T, r, q, sigma, n=2000, is_call=False, american=True, exercise_every=1):
    """Cox-Ross-Rubinstein tree. ``exercise_every=m`` allows exercise only every m-th step
    (a Bermudan option), which is what a discretely-monitored Monte Carlo actually prices."""
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    pu = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    sign = 1.0 if is_call else -1.0

    j = np.arange(n + 1)
    vals = np.maximum(sign * (S * u ** (2 * j - n) - K), 0.0)
    for i in range(n - 1, -1, -1):
        vals = disc * (pu * vals[1:i + 2] + (1.0 - pu) * vals[:i + 1])
        if american and i % exercise_every == 0:
            nodes = S * u ** (2 * np.arange(i + 1) - i)
            vals = np.maximum(vals, sign * (nodes - K))
    return float(vals[0])


# --------------------------------------------------------------------------- #
# Longstaff-Schwartz
# --------------------------------------------------------------------------- #
def _basis(x, v):
    """Regressors in moneyness x = S/K and instantaneous variance v."""
    return np.column_stack([np.ones_like(x), x, x * x, x ** 3, v, x * v, v * v])


@dataclass
class LSMResult:
    price: float
    se: float
    se_plain: float
    european: float
    early_exercise_premium: float


def lsm_american(S0, K, T, r, q, p: HestonParams, is_call=False, n_steps=50, n_train=50_000,
                 n_test=200_000, seed=0, N_cos=512) -> LSMResult:
    """American/Bermudan option under Heston by two-pass Longstaff-Schwartz.

    Pass 1 (training paths) estimates the continuation-value regressions backwards in
    time. Pass 2 applies the resulting exercise policy to *independent* paths, so the
    estimate is a genuine (low-biased) lower bound with a valid standard error -- it is
    not contaminated by the in-sample optimism of single-pass LSM.

    A control variate is applied on the test paths: the discounted European payoff,
    whose exact mean comes from the COS pricer.
    """
    dt = T / n_steps
    df = np.exp(-r * dt)
    sign = 1.0 if is_call else -1.0

    def payoff(S):
        return np.maximum(sign * (S - K), 0.0)

    # ---- pass 1: regressions ------------------------------------------------
    S, V = simulate_qe(S0, p, T, r, q, n_steps, n_train, seed=seed, record=True)
    coefs = [None] * (n_steps + 1)
    cf = payoff(S[n_steps])
    for t in range(n_steps - 1, 0, -1):
        cf = cf * df
        pay = payoff(S[t])
        itm = np.flatnonzero(pay > 0.0)
        if itm.size < 50:
            continue
        A = _basis(S[t, itm] / K, V[t, itm])
        coef, *_ = np.linalg.lstsq(A, cf[itm], rcond=None)
        coefs[t] = coef
        ex = pay[itm] > A @ coef
        cf[itm[ex]] = pay[itm[ex]]
    del S, V

    # ---- pass 2: apply the policy to independent paths ------------------------
    S, V = simulate_qe(S0, p, T, r, q, n_steps, n_test, seed=seed + 7919, record=True)
    alive = np.ones(n_test, dtype=bool)
    value = np.zeros(n_test)
    for t in range(1, n_steps):
        if coefs[t] is None:
            continue
        pay = payoff(S[t])
        cand = np.flatnonzero(alive & (pay > 0.0))
        if cand.size == 0:
            continue
        cont = _basis(S[t, cand] / K, V[t, cand]) @ coefs[t]
        ex = cand[pay[cand] > cont]
        value[ex] = pay[ex] * np.exp(-r * t * dt)
        alive[ex] = False
    value[alive] = payoff(S[n_steps, alive]) * np.exp(-r * T)

    euro_pay = payoff(S[n_steps]) * np.exp(-r * T)
    euro_exact = float(heston_price(S0, K, T, r, q, p, is_call, N=N_cos))
    beta = np.cov(value, euro_pay)[0, 1] / euro_pay.var(ddof=1)
    adj = value - beta * (euro_pay - euro_exact)
    price = float(adj.mean())
    se = float(adj.std(ddof=1) / np.sqrt(n_test))
    se_plain = float(value.std(ddof=1) / np.sqrt(n_test))
    price = max(price, float(payoff(np.array(S0))))
    return LSMResult(price, se, se_plain, euro_exact, price - euro_exact)
