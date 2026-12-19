"""Calibrating Heston to an implied-volatility surface.

Residuals are vega-weighted price errors, (model - market) / vega_BS, which equal
implied-vol errors to first order but avoid inverting a root-finder inside the
optimiser loop. Fit quality is reported afterwards in true implied-vol space.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .blackscholes import bs_price, bs_vega, implied_vol
from .heston import HestonParams, heston_implied_vol, heston_price

PARAM_NAMES = ("v0", "kappa", "theta", "sigma", "rho")
LOWER = np.array([1e-4, 0.1, 1e-3, 0.05, -0.99])
UPPER = np.array([1.0, 15.0, 1.0, 2.5, 0.99])


@dataclass
class OptionQuotes:
    S0: float
    r: float
    q: float
    T: np.ndarray
    K: np.ndarray
    is_call: np.ndarray   # OTM instrument is quoted: calls for K >= forward, puts below
    iv: np.ndarray
    price: np.ndarray
    vega: np.ndarray

    def __len__(self) -> int:
        return len(self.K)


def quotes_from_iv(S0, r, q, T, K, iv) -> OptionQuotes:
    T, K, iv = (np.asarray(x, float).reshape(-1) for x in np.broadcast_arrays(T, K, iv))
    is_call = K >= S0 * np.exp((r - q) * T)
    price = bs_price(S0, K, T, r, q, iv, is_call)
    return OptionQuotes(S0, r, q, T, K, is_call, iv, price, bs_vega(S0, K, T, r, q, iv))


def synthetic_surface(S0, r, q, p: HestonParams, maturities, moneyness, noise_sd=0.0, seed=0) -> OptionQuotes:
    """Quotes generated from known Heston parameters, optionally with Gaussian IV noise
    (``noise_sd`` in vol units, e.g. 0.002 = 0.2 vol points) -- a ground-truth test bed."""
    rng = np.random.default_rng(seed)
    Ts, Ks, ivs = [], [], []
    for T in maturities:
        K = S0 * np.exp((r - q) * T) * np.asarray(moneyness, float)
        iv = heston_implied_vol(S0, K, T, r, q, p)
        ivs.append(iv + noise_sd * rng.standard_normal(iv.shape))
        Ts.append(np.full(K.shape, T))
        Ks.append(K)
    return quotes_from_iv(S0, r, q, np.concatenate(Ts), np.concatenate(Ks), np.concatenate(ivs))


def load_quotes_csv(path, S0, r, q) -> OptionQuotes:
    """Load a real option chain. CSV columns: ``T`` (years), ``strike``, ``iv`` (decimal).
    Quote only out-of-the-money options per expiry for best conditioning."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    return quotes_from_iv(S0, r, q, data["T"], data["strike"], data["iv"])


def model_prices(quotes: OptionQuotes, p: HestonParams, N: int = 160) -> np.ndarray:
    out = np.empty_like(quotes.price)
    for T in np.unique(quotes.T):
        in_T = quotes.T == T
        for flag in (True, False):
            m = in_T & (quotes.is_call == flag)
            if m.any():
                out[m] = heston_price(quotes.S0, quotes.K[m], T, quotes.r, quotes.q, p, flag, N=N)
    return out


def model_ivs(quotes: OptionQuotes, p: HestonParams, N: int = 512) -> np.ndarray:
    return implied_vol(model_prices(quotes, p, N), quotes.S0, quotes.K, quotes.T, quotes.r, quotes.q,
                       quotes.is_call)


@dataclass
class CalibrationResult:
    params: HestonParams
    rmse_vol_pts: float        # root-mean-square implied-vol error, in vol points (1 = 1%)
    max_err_vol_pts: float
    se: np.ndarray             # asymptotic standard errors of (v0, kappa, theta, sigma, rho)
    cond: float                # condition number of the (column-scaled) Jacobian
    n_quotes: int
    n_evals: int
    at_bound: tuple


def calibrate(quotes: OptionQuotes, n_starts: int = 6, seed: int = 0, N: int = 160, x0=None) -> CalibrationResult:
    """Multi-start bounded least squares (trust-region reflective)."""
    weights = 1.0 / np.maximum(quotes.vega, 1e-8)

    def resid(x):
        return (model_prices(quotes, HestonParams.from_array(x), N) - quotes.price) * weights

    rng = np.random.default_rng(seed)
    starts = [np.array([0.04, 2.0, 0.04, 0.5, -0.5]) if x0 is None else np.asarray(x0, float)]
    for _ in range(n_starts - 1):
        starts.append(np.array([rng.uniform(0.01, 0.1), rng.uniform(0.5, 6.0), rng.uniform(0.01, 0.1),
                                rng.uniform(0.2, 1.2), rng.uniform(-0.9, 0.3)]))
    best, n_evals = None, 0
    for s in starts:
        res = least_squares(resid, np.clip(s, LOWER + 1e-6, UPPER - 1e-6), bounds=(LOWER, UPPER),
                            x_scale=np.array([0.05, 2.0, 0.05, 0.5, 0.5]), ftol=1e-10, xtol=1e-10,
                            gtol=1e-10, max_nfev=150)
        n_evals += res.nfev
        if best is None or res.cost < best.cost:
            best = res

    p = HestonParams.from_array(best.x)
    err = (model_ivs(quotes, p) - quotes.iv) * 100.0
    dof = max(len(quotes) - len(best.x), 1)
    s2 = 2.0 * best.cost / dof
    cov = s2 * np.linalg.pinv(best.jac.T @ best.jac)
    se = np.sqrt(np.diag(cov))
    Js = best.jac * np.array([0.05, 2.0, 0.05, 0.5, 0.5])
    at_bound = tuple(n for n, x, lo, hi in zip(PARAM_NAMES, best.x, LOWER, UPPER)
                     if x - lo < 1e-4 * (hi - lo) or hi - x < 1e-4 * (hi - lo))
    return CalibrationResult(p, float(np.sqrt(np.nanmean(err ** 2))), float(np.nanmax(np.abs(err))), se,
                             float(np.linalg.cond(Js)), len(quotes), n_evals, at_bound)
