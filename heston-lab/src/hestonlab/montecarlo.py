"""Monte Carlo for Heston using Andersen's Quadratic-Exponential (QE) scheme.

QE (Andersen 2008) moment-matches the non-central chi-square transition law of the
CIR variance process, so it stays accurate with large time steps even when the
Feller condition is violated (the usual case for calibrated equity parameters),
where Euler schemes with truncation are badly biased. The log-price step includes
Andersen's martingale correction so that E[S_{t+dt} | v_t] is exact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .heston import HestonParams


def simulate_qe(S0, p: HestonParams, T, r, q, n_steps, n_paths, seed=None, record=False, psi_c=1.5):
    """Simulate (S, v) under the risk-neutral measure.

    Returns terminal ``(S_T, v_T)`` arrays, or full ``(n_steps+1, n_paths)`` arrays if
    ``record=True``.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    kappa, theta, sigma, rho = p.kappa, p.theta, p.sigma, p.rho
    e = np.exp(-kappa * dt)
    c_v = sigma ** 2 * e * (1.0 - e) / kappa
    c_t = theta * sigma ** 2 * (1.0 - e) ** 2 / (2.0 * kappa)
    g = kappa * rho / sigma - 0.5
    K1 = 0.5 * dt * g - rho / sigma
    K2 = 0.5 * dt * g + rho / sigma
    K3 = K4 = 0.5 * dt * (1.0 - rho ** 2)
    A = K2 + 0.5 * K4

    x = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, p.v0)
    if record:
        X = np.empty((n_steps + 1, n_paths))
        V = np.empty((n_steps + 1, n_paths))
        X[0], V[0] = x, v

    for i in range(n_steps):
        m = theta + (v - theta) * e
        psi = (v * c_v + c_t) / (m * m)
        U = rng.random(n_paths)
        Zv = rng.standard_normal(n_paths)
        Zs = rng.standard_normal(n_paths)
        use_quad = psi <= psi_c

        with np.errstate(invalid="ignore", divide="ignore"):
            inv = 2.0 / np.minimum(psi, psi_c)
            b2 = inv - 1.0 + np.sqrt(inv * (inv - 1.0))
            a_q = m / (1.0 + b2)
            v_q = a_q * (np.sqrt(b2) + Zv) ** 2

            ps = np.maximum(psi, psi_c)
            pe = (ps - 1.0) / (ps + 1.0)
            beta = (1.0 - pe) / m
            v_e = np.where(U <= pe, 0.0, np.log((1.0 - pe) / (1.0 - U)) / beta)
            vn = np.where(use_quad, v_q, v_e)

            den_q = 1.0 - 2.0 * A * a_q
            den_e = beta - A
            if np.any(np.where(use_quad, den_q, den_e) <= 0.0):
                raise ValueError("QE martingale correction undefined for this dt; increase n_steps")
            M = np.where(use_quad,
                         np.exp(A * b2 * a_q / den_q) / np.sqrt(den_q),
                         pe + beta * (1.0 - pe) / den_e)

        K0 = -np.log(M) - (K1 + 0.5 * K3) * v
        x = x + (r - q) * dt + K0 + K1 * v + K2 * vn + np.sqrt(np.maximum(K3 * v + K4 * vn, 0.0)) * Zs
        v = vn
        if record:
            X[i + 1], V[i + 1] = x, v

    return (np.exp(X), V) if record else (np.exp(x), v)


@dataclass
class MCResult:
    price: np.ndarray
    se: np.ndarray            # standard error with the control variate
    plain_price: np.ndarray
    plain_se: np.ndarray      # standard error of the raw estimator
    variance_reduction: np.ndarray   # (plain_se / se)^2


def mc_european(S0, K, T, r, q, p: HestonParams, is_call=True, n_paths=200_000, n_steps=64, seed=0,
                control_variate=True) -> MCResult:
    """European option prices (vector of strikes) by QE Monte Carlo.

    The control variate is the discounted terminal spot, whose mean S0*exp(-qT) is known
    exactly (the QE scheme is martingale-corrected, so this is consistent).
    """
    K = np.atleast_1d(np.asarray(K, float))
    ST, _ = simulate_qe(S0, p, T, r, q, n_steps, n_paths, seed=seed)
    disc = np.exp(-r * T)
    payoff = np.maximum(ST[None, :] - K[:, None], 0.0) if is_call else np.maximum(K[:, None] - ST[None, :], 0.0)
    pay = disc * payoff
    plain = pay.mean(axis=1)
    plain_se = pay.std(axis=1, ddof=1) / np.sqrt(n_paths)
    if not control_variate:
        return MCResult(plain, plain_se, plain, plain_se, np.ones_like(plain))
    y = disc * ST
    y_c = y - S0 * np.exp(-q * T)
    pay_c = pay - pay.mean(axis=1, keepdims=True)
    beta = (pay_c * (y - y.mean())).mean(axis=1) / y.var()
    adj = pay - beta[:, None] * y_c[None, :]
    price = adj.mean(axis=1)
    se = adj.std(axis=1, ddof=1) / np.sqrt(n_paths)
    return MCResult(price, se, plain, plain_se, (plain_se / se) ** 2)
