import numpy as np

from hestonlab import (HestonParams, bs_price, expected_variance, heston_implied_vol, heston_price,
                       heston_price_quad, variance_swap_strike)

S, R, Q = 100.0, 0.03, 0.01
PARAM_SETS = [
    HestonParams(0.04, 1.8, 0.05, 0.55, -0.72),    # equity-like, Feller violated
    HestonParams(0.02, 4.0, 0.03, 0.30, 0.30),     # positive correlation
    HestonParams(0.09, 1.0, 0.06, 0.80, -0.90),    # stress: high vol-of-vol, strong skew
]
STRIKES = (70.0, 90.0, 100.0, 115.0, 140.0)


def test_cos_matches_independent_fourier_quadrature():
    """COS vs Gil-Pelaez adaptive quadrature -- two unrelated numerical methods."""
    worst = 0.0
    for p in PARAM_SETS:
        for T in (0.05, 0.5, 1.0, 3.0):
            for K in STRIKES:
                for is_call in (True, False):
                    a = heston_price(S, K, T, R, Q, p, is_call, N=1024)
                    b = heston_price_quad(S, K, T, R, Q, p, is_call)
                    worst = max(worst, abs(a - b))
    assert worst < 1e-7, worst


def test_put_call_parity_holds_to_machine_precision():
    p = PARAM_SETS[0]
    K = np.array(STRIKES)
    for T in (0.1, 1.0, 2.5):
        lhs = heston_price(S, K, T, R, Q, p, True) - heston_price(S, K, T, R, Q, p, False)
        assert np.allclose(lhs, S * np.exp(-Q * T) - K * np.exp(-R * T), atol=1e-10)


def test_reduces_to_black_scholes_when_vol_of_vol_vanishes():
    p = HestonParams(v0=0.04, kappa=5.0, theta=0.04, sigma=0.01, rho=0.0)
    K = np.array([80.0, 100.0, 125.0])
    h = heston_price(S, K, 1.0, R, Q, p, True)
    b = bs_price(S, K, 1.0, R, Q, 0.2, True)
    assert np.max(np.abs(h - b)) < 5e-4


def test_cos_converges_exponentially_in_N():
    p = PARAM_SETS[0]
    ref = heston_price(S, 100.0, 1.0, R, Q, p, True, N=4096)
    errs = [abs(heston_price(S, 100.0, 1.0, R, Q, p, True, N=n) - ref) for n in (32, 64, 128, 256)]
    assert errs[0] > errs[1] > errs[2] > errs[3] or errs[3] < 1e-10
    assert errs[3] < 1e-8


def test_analytic_delta_and_variance_sensitivity_match_finite_differences():
    p = PARAM_SETS[0]
    for T in (0.05, 0.5, 2.0):
        for is_call in (True, False):
            _, delta, dv = heston_price(S, 105.0, T, R, Q, p, is_call, greeks=True)
            h = 1e-4 * S
            fd_delta = (heston_price(S + h, 105.0, T, R, Q, p, is_call)
                        - heston_price(S - h, 105.0, T, R, Q, p, is_call)) / (2 * h)
            hv = 1e-6
            fd_dv = (heston_price(S, 105.0, T, R, Q, p, is_call, v=p.v0 + hv)
                     - heston_price(S, 105.0, T, R, Q, p, is_call, v=p.v0 - hv)) / (2 * hv)
            assert abs(delta - fd_delta) < 1e-6, (T, is_call, delta, fd_delta)
            assert abs(dv - fd_dv) < 1e-5 * max(1.0, abs(fd_dv)), (T, is_call, dv, fd_dv)


def test_vectorised_over_per_path_variance():
    """The hedging engine prices every path at its own current variance in one call."""
    p = PARAM_SETS[0]
    v = np.array([0.01, 0.04, 0.12])
    s = np.array([95.0, 100.0, 108.0])
    vec = heston_price(s, 100.0, 0.5, R, Q, p, True, v=v)
    one = [heston_price(si, 100.0, 0.5, R, Q, p, True, v=vi) for si, vi in zip(s, v)]
    assert np.allclose(vec, one, atol=1e-10)


def test_negative_correlation_produces_equity_skew():
    p = PARAM_SETS[0]
    iv = heston_implied_vol(S, S * np.exp((R - Q) * 0.5) * np.array([0.85, 1.0, 1.15]), 0.5, R, Q, p)
    assert iv[0] > iv[1] > iv[2]


def test_positive_correlation_flips_the_skew():
    p = PARAM_SETS[1]
    iv = heston_implied_vol(S, S * np.exp((R - Q) * 0.5) * np.array([0.85, 1.0, 1.15]), 0.5, R, Q, p)
    assert iv[0] < iv[2]


def test_moment_formulas():
    p = HestonParams(0.09, 2.0, 0.04, 0.4, -0.5)
    assert abs(expected_variance(0.0, p) - 0.09) < 1e-15
    assert abs(expected_variance(50.0, p) - 0.04) < 1e-12
    # variance-swap strike is the time average of E[v_t]
    t = np.linspace(0, 1.5, 200001)
    assert abs(variance_swap_strike(1.5, p) - np.trapezoid(expected_variance(t, p), t) / 1.5) < 1e-9


def test_parameter_validation_and_feller():
    for bad in (dict(v0=-0.1), dict(kappa=0.0), dict(theta=-1.0), dict(sigma=0.0), dict(rho=1.0)):
        kw = dict(v0=0.04, kappa=1.0, theta=0.04, sigma=0.3, rho=-0.5)
        kw.update(bad)
        try:
            HestonParams(**kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid parameters {bad}")
    assert HestonParams(0.04, 3.0, 0.04, 0.3, -0.5).feller_satisfied
    assert not HestonParams(0.04, 1.0, 0.04, 0.6, -0.5).feller_satisfied
