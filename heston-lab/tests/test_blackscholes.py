import numpy as np

from hestonlab import bs_delta, bs_gamma, bs_price, bs_vega, implied_vol


def test_put_call_parity():
    S, K, T, r, q, sig = 100.0, np.array([80.0, 100.0, 125.0]), 0.75, 0.04, 0.015, 0.27
    lhs = bs_price(S, K, T, r, q, sig, True) - bs_price(S, K, T, r, q, sig, False)
    assert np.allclose(lhs, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-12)


def test_reference_value():
    # Hull-style textbook check: S=K=100, T=1, r=5%, q=0, sigma=20% -> call = 10.4506
    assert abs(float(bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, True)) - 10.450584) < 1e-5


def test_greeks_match_finite_differences():
    S, K, T, r, q, sig = 100.0, 105.0, 0.5, 0.03, 0.01, 0.3
    h = 1e-4 * S
    fd_delta = (bs_price(S + h, K, T, r, q, sig) - bs_price(S - h, K, T, r, q, sig)) / (2 * h)
    fd_gamma = (bs_price(S + h, K, T, r, q, sig) - 2 * bs_price(S, K, T, r, q, sig)
                + bs_price(S - h, K, T, r, q, sig)) / h ** 2
    fd_vega = (bs_price(S, K, T, r, q, sig + 1e-5) - bs_price(S, K, T, r, q, sig - 1e-5)) / 2e-5
    assert abs(float(bs_delta(S, K, T, r, q, sig)) - float(fd_delta)) < 1e-7
    assert abs(float(bs_gamma(S, K, T, r, q, sig)) - float(fd_gamma)) < 1e-6
    assert abs(float(bs_vega(S, K, T, r, q, sig)) - float(fd_vega)) < 1e-6


def test_implied_vol_round_trip_vectorised():
    rng = np.random.default_rng(1)
    K = rng.uniform(60, 160, 200)
    T = rng.uniform(0.05, 3.0, 200)
    sig = rng.uniform(0.05, 1.2, 200)
    is_call = rng.random(200) < 0.5
    price = bs_price(100.0, K, T, 0.03, 0.01, sig, is_call)
    iv = implied_vol(price, 100.0, K, T, 0.03, 0.01, is_call)
    ok = bs_vega(100.0, K, T, 0.03, 0.01, sig) > 1e-6          # vega ~ 0 => IV is not identifiable
    assert np.all(np.abs(iv[ok] - sig[ok]) < 1e-6)


def test_implied_vol_rejects_arbitrage_prices():
    # below intrinsic and above the upper bound -> NaN, not a bogus number
    assert np.isnan(implied_vol(5.0, 100.0, 90.0, 1.0, 0.0, 0.0, True))     # intrinsic is 10
    assert np.isnan(implied_vol(101.0, 100.0, 90.0, 1.0, 0.0, 0.0, True))   # above spot
