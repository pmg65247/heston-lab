import numpy as np

from hestonlab import HestonParams, expected_variance, heston_price, mc_european, simulate_qe

S, R, Q = 100.0, 0.03, 0.01
P = HestonParams(0.04, 1.8, 0.05, 0.55, -0.72)     # Feller condition violated on purpose


def test_terminal_spot_is_a_martingale():
    ST, _ = simulate_qe(S, P, 1.0, R, Q, 32, 300_000, seed=11)
    se = ST.std(ddof=1) / np.sqrt(len(ST))
    assert abs(ST.mean() - S * np.exp((R - Q))) < 4 * se


def test_variance_mean_matches_closed_form():
    for T in (0.25, 1.0, 3.0):
        _, vT = simulate_qe(S, P, T, R, Q, 48, 300_000, seed=5)
        se = vT.std(ddof=1) / np.sqrt(len(vT))
        assert abs(vT.mean() - expected_variance(T, P)) < 4 * se + 1e-4, T


def test_variance_stays_nonnegative_and_finite_when_feller_violated():
    assert not P.feller_satisfied
    S_, V_ = simulate_qe(S, P, 2.0, R, Q, 24, 50_000, seed=3, record=True)
    assert np.all(V_ >= 0.0) and np.all(np.isfinite(V_)) and np.all(np.isfinite(S_)) and np.all(S_ > 0)


def test_mc_prices_agree_with_cos_within_sampling_error():
    K = np.array([80.0, 100.0, 120.0])
    res = mc_european(S, K, 1.0, R, Q, P, True, n_paths=300_000, n_steps=64, seed=1)
    exact = heston_price(S, K, 1.0, R, Q, P, True)
    assert np.all(np.abs(res.price - exact) < 4 * res.se + 0.01), (res.price, exact, res.se)


def test_put_prices_agree_too():
    K = np.array([85.0, 100.0, 115.0])
    res = mc_european(S, K, 0.5, R, Q, P, False, n_paths=300_000, n_steps=48, seed=2)
    exact = heston_price(S, K, 0.5, R, Q, P, False)
    assert np.all(np.abs(res.price - exact) < 4 * res.se + 0.01)


def test_control_variate_reduces_variance():
    res = mc_european(S, np.array([90.0, 100.0, 110.0]), 1.0, R, Q, P, True, n_paths=100_000, n_steps=32, seed=4)
    assert np.all(res.variance_reduction > 1.5)
    assert np.all(res.se < res.plain_se)


def test_qe_is_accurate_with_very_few_time_steps():
    """The point of QE: even 4 steps over a year stays close (Euler-type schemes do not)."""
    K = np.array([100.0])
    res = mc_european(S, K, 1.0, R, Q, P, True, n_paths=400_000, n_steps=4, seed=9)
    exact = float(heston_price(S, 100.0, 1.0, R, Q, P, True))
    assert abs(res.price[0] - exact) / exact < 0.01
