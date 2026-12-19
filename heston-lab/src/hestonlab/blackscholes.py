"""Black-Scholes-Merton analytics and a vectorised implied-volatility solver.

All functions broadcast over NumPy arrays. ``q`` is a continuous dividend yield.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _npdf(x):
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def d1_d2(S, K, T, r, q, sigma):
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    vs = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / vs + 0.5 * vs
    return d1, d1 - vs


def bs_price(S, K, T, r, q, sigma, is_call=True):
    """European option price under Black-Scholes-Merton."""
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    ds = np.asarray(S, float) * np.exp(-q * np.asarray(T, float))
    dk = np.asarray(K, float) * np.exp(-r * np.asarray(T, float))
    call = ds * ndtr(d1) - dk * ndtr(d2)
    put = dk * ndtr(-d2) - ds * ndtr(-d1)
    return np.where(is_call, call, put)


def bs_delta(S, K, T, r, q, sigma, is_call=True):
    d1, _ = d1_d2(S, K, T, r, q, sigma)
    eq = np.exp(-q * np.asarray(T, float))
    return np.where(is_call, eq * ndtr(d1), -eq * ndtr(-d1))


def bs_gamma(S, K, T, r, q, sigma):
    d1, _ = d1_d2(S, K, T, r, q, sigma)
    return np.exp(-q * np.asarray(T, float)) * _npdf(d1) / (
        np.asarray(S, float) * np.asarray(sigma, float) * np.sqrt(T))


def bs_vega(S, K, T, r, q, sigma):
    """Price sensitivity to a unit (100 vol-point) change in sigma."""
    d1, _ = d1_d2(S, K, T, r, q, sigma)
    return np.asarray(S, float) * np.exp(-q * np.asarray(T, float)) * _npdf(d1) * np.sqrt(T)


def implied_vol(price, S, K, T, r, q, is_call=True, lo=1e-6, hi=5.0, iters=64):
    """Vectorised implied volatility by bisection (monotone in sigma, so it cannot fail).

    Returns NaN where the price violates no-arbitrage bounds or exceeds the
    price at ``hi`` (500% vol). 64 halvings reach double-precision accuracy.
    """
    price, S, K, T = np.broadcast_arrays(*(np.asarray(x, float) for x in (price, S, K, T)))
    is_call = np.broadcast_to(np.asarray(is_call, bool), price.shape)
    ds = S * np.exp(-q * T)
    dk = K * np.exp(-r * T)
    lower = np.where(is_call, np.maximum(ds - dk, 0.0), np.maximum(dk - ds, 0.0))
    upper = np.where(is_call, ds, dk)
    valid = (price > lower) & (price < upper) & (bs_price(S, K, T, r, q, hi, is_call) > price)

    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        go_up = bs_price(S, K, T, r, q, mid, is_call) < price
        a = np.where(go_up, mid, a)
        b = np.where(go_up, b, mid)
    return np.where(valid, 0.5 * (a + b), np.nan)
