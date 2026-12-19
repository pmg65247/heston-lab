"""Heston (1993) stochastic-volatility model: parameters, characteristic function,
and two independent European pricers.

    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW^S_t
    dv_t = kappa (theta - v_t) dt + sigma sqrt(v_t) dW^v_t,    d<W^S, W^v>_t = rho dt

Pricers
-------
* ``heston_price``       -- COS method (Fang & Oosterlee 2008), vectorised over
  strikes, spot and *current variance*, with analytic delta and dPrice/dv.
* ``heston_price_quad``  -- Gil-Pelaez / Heston-style Fourier inversion with
  adaptive quadrature. Slow, used as an independent reference in the tests.

The characteristic function uses the "little Heston trap" formulation of
Albrecher, Mayer, Schoutens & Tistaert (2007), which is continuous in the
complex plane and numerically stable for long maturities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from .blackscholes import implied_vol


@dataclass(frozen=True)
class HestonParams:
    v0: float      # initial instantaneous variance
    kappa: float   # mean-reversion speed
    theta: float   # long-run variance
    sigma: float   # vol of vol
    rho: float     # spot/variance correlation

    def __post_init__(self) -> None:
        if self.v0 < 0:
            raise ValueError("v0 must be non-negative")
        if self.kappa <= 0 or self.theta <= 0 or self.sigma <= 0:
            raise ValueError("kappa, theta, sigma must be positive")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie strictly in (-1, 1)")

    @property
    def feller_margin(self) -> float:
        """2*kappa*theta - sigma^2. Non-negative => variance never hits zero."""
        return 2.0 * self.kappa * self.theta - self.sigma ** 2

    @property
    def feller_satisfied(self) -> bool:
        return self.feller_margin >= 0.0

    def to_array(self) -> np.ndarray:
        return np.array([self.v0, self.kappa, self.theta, self.sigma, self.rho])

    @classmethod
    def from_array(cls, x) -> "HestonParams":
        return cls(*(float(t) for t in x))


# --------------------------------------------------------------------------- #
# Characteristic function
# --------------------------------------------------------------------------- #
def cf_coeffs(u, T, p: HestonParams, r: float, q: float):
    """Return (C, D) with E[exp(i u X_T)] = exp(C(u) + D(u) v0), X_T = ln(S_T/S_0).

    ``u`` may be complex (needed for the share-measure probability).
    """
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    beta = p.kappa - p.rho * p.sigma * iu
    d = np.sqrt(beta * beta + p.sigma ** 2 * (iu + u * u))
    g = (beta - d) / (beta + d)
    edT = np.exp(-d * T)
    C = (r - q) * iu * T + (p.kappa * p.theta / p.sigma ** 2) * (
        (beta - d) * T - 2.0 * np.log((1.0 - g * edT) / (1.0 - g)))
    D = (beta - d) / p.sigma ** 2 * (1.0 - edT) / (1.0 - g * edT)
    return C, D


def heston_cf(u, T, p: HestonParams, r: float, q: float, v=None):
    C, D = cf_coeffs(u, T, p, r, q)
    return np.exp(C + D * (p.v0 if v is None else v))


# --------------------------------------------------------------------------- #
# COS pricer
# --------------------------------------------------------------------------- #
def _chi(w, a, c, d):
    """integral_c^d exp(x) cos(w (x - a)) dx"""
    wd, wc = w * (d - a), w * (c - a)
    ed, ec = np.exp(d), np.exp(c)
    return (np.cos(wd) * ed - np.cos(wc) * ec + w * np.sin(wd) * ed - w * np.sin(wc) * ec) / (1.0 + w * w)


def _psi(w, a, c, d):
    """integral_c^d cos(w (x - a)) dx"""
    wd, wc = w * (d - a), w * (c - a)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (np.sin(wd) - np.sin(wc)) / w
    return np.where(w == 0.0, d - c, out)


def _cos_engine(S, K, v, T, r, q, p, is_call, N, L, greeks):
    S, K, v = (np.asarray(x, dtype=float) for x in (S, K, v))
    shape = np.broadcast_shapes(S.shape, K.shape, v.shape)
    Sf = np.broadcast_to(S, shape).reshape(-1)
    Kf = np.broadcast_to(K, shape).reshape(-1)
    v_common = v.size == 1
    vv = v.reshape(-1)[:1] if v_common else np.broadcast_to(v, shape).reshape(-1)

    # Truncation range [c1 -/+ L sqrt(c2 + sqrt(c4))] from the first, second and fourth
    # cumulants of X = ln(S_T/S_0), obtained by finite-differencing the log characteristic
    # function psi(u) = C(u) + D(u) v at u = 0 (Richardson-extrapolated). psi is linear in
    # v, so the range adapts per path when v varies (the hedging use-case). Including c4
    # matters: with rho < 0 the left tail is fat enough that a range based on c2 alone
    # leaves a ~1e-5 error in put prices.
    h = 0.05
    Ch, Dh = cf_coeffs(np.array([h, 2.0 * h, -h, -2.0 * h]), T, p, r, q)
    psi_h = Ch[:, None] + Dh[:, None] * vv[None, :]          # (4, Pv)
    c1 = np.imag(psi_h[0] - psi_h[2]) / (2.0 * h)
    s1 = np.real(psi_h[0] + psi_h[2])
    s2 = np.real(psi_h[1] + psi_h[3])
    c2 = np.maximum((s2 - 16.0 * s1) / (12.0 * h ** 2), 1e-10)
    c4 = (s2 - 4.0 * s1) / h ** 4
    half = L * np.sqrt(c2 + np.sqrt(np.abs(c4)))
    a = (c1 - half)[:, None]
    b = (c1 + half)[:, None]

    w = np.arange(N)[None, :] * np.pi / (b - a)            # (Pv, N)
    C, D = cf_coeffs(w, T, p, r, q)
    phi = np.exp(C + D * vv[:, None])
    rot = np.exp(-1j * w * a)
    F = np.real(phi * rot)
    F[:, 0] *= 0.5

    m = np.log(Kf / Sf)[:, None]
    c = np.clip(m, a, b)
    Sc, Kc = Sf[:, None], Kf[:, None]
    # Always integrate the PUT payoff (it only weights the density by e^X up to the strike,
    # never up to the far right edge e^b) and obtain calls from put-call parity. Pricing
    # calls directly multiplies round-off by e^b, which explodes for wide ranges.
    scale = 2.0 / (b - a)
    chi, psi = _chi(w, a, a, c), _psi(w, a, a, c)
    Vk = scale * (Kc * psi - Sc * chi)
    disc = np.exp(-r * T)
    price = disc * np.sum(F * Vk, axis=1)
    if is_call:
        price = price + Sf * np.exp(-q * T) - Kf * disc
    if not greeks:
        return price.reshape(shape)[()], None, None

    # The put payoff is continuous at the kink, so d(price)/dS only differentiates the e^X term.
    delta = -disc * np.sum(F * scale * chi, axis=1)
    if is_call:
        delta = delta + np.exp(-q * T)
    Fv = np.real(D * phi * rot)
    Fv[:, 0] *= 0.5
    dv = disc * np.sum(Fv * Vk, axis=1)       # identical for calls and puts (parity is v-free)
    return price.reshape(shape)[()], delta.reshape(shape)[()], dv.reshape(shape)[()]


def heston_price(S, K, T, r, q, p: HestonParams, is_call=True, N=512, L=10.0, v=None, greeks=False):
    """European option price under Heston via the COS method.

    ``S``, ``K`` and ``v`` (current variance, default ``p.v0``) broadcast against each
    other; ``T`` is a scalar time to expiry. With ``greeks=True`` returns
    ``(price, delta, dprice_dv)`` where the last term is the sensitivity to the
    instantaneous *variance* (needed for minimum-variance hedging).
    """
    if T <= 0:
        raise ValueError("T must be positive")
    price, delta, dv = _cos_engine(S, K, p.v0 if v is None else v, T, r, q, p, bool(is_call), N, L, greeks)
    return (price, delta, dv) if greeks else price


def heston_implied_vol(S, K, T, r, q, p: HestonParams, N=512):
    """Black-Scholes implied vols of Heston prices (OTM options are inverted for accuracy)."""
    K = np.atleast_1d(np.asarray(K, float))
    fwd = S * np.exp((r - q) * T)
    is_call = K >= fwd
    price = np.empty(K.shape)
    if is_call.any():
        price[is_call] = heston_price(S, K[is_call], T, r, q, p, True, N=N)
    if (~is_call).any():
        price[~is_call] = heston_price(S, K[~is_call], T, r, q, p, False, N=N)
    return implied_vol(price, S, K, T, r, q, is_call)


# --------------------------------------------------------------------------- #
# Independent reference: Gil-Pelaez inversion
# --------------------------------------------------------------------------- #
def heston_price_quad(S, K, T, r, q, p: HestonParams, is_call=True):
    """Scalar European price by Fourier inversion of the two exercise probabilities."""
    k = np.log(K / S)
    fwd_growth = np.exp((r - q) * T)

    def integrand(u, shifted):
        if shifted:
            val = heston_cf(u - 1j, T, p, r, q) / fwd_growth
        else:
            val = heston_cf(u, T, p, r, q)
        return float(np.real(np.exp(-1j * u * k) * val / (1j * u)))

    P1 = 0.5 + quad(integrand, 0, np.inf, args=(True,), limit=500)[0] / np.pi
    P2 = 0.5 + quad(integrand, 0, np.inf, args=(False,), limit=500)[0] / np.pi
    call = S * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2
    if is_call:
        return call
    return call - S * np.exp(-q * T) + K * np.exp(-r * T)


# --------------------------------------------------------------------------- #
# Closed-form moments used as test oracles
# --------------------------------------------------------------------------- #
def expected_variance(t, p: HestonParams):
    """E[v_t]."""
    return p.theta + (p.v0 - p.theta) * np.exp(-p.kappa * t)


def variance_swap_strike(T, p: HestonParams):
    """Fair variance-swap strike (1/T) E[int_0^T v dt]."""
    kt = p.kappa * T
    return p.theta + (p.v0 - p.theta) * (1.0 - np.exp(-kt)) / kt
