import numpy as np

from hestonlab import HestonParams, bs_price, crr_price, heston_price, lsm_american


def test_crr_european_converges_to_black_scholes():
    tree = crr_price(100, 100, 1.0, 0.05, 0.0, 0.2, n=2000, is_call=False, american=False)
    assert abs(tree - float(bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, False))) < 5e-3


def test_american_put_dominates_european_put():
    am = crr_price(100, 100, 1.0, 0.05, 0.0, 0.2, n=1000, is_call=False, american=True)
    eu = crr_price(100, 100, 1.0, 0.05, 0.0, 0.2, n=1000, is_call=False, american=False)
    assert am > eu + 0.2


def test_american_call_without_dividends_is_never_exercised_early():
    am = crr_price(100, 100, 1.0, 0.05, 0.0, 0.2, n=1000, is_call=True, american=True)
    eu = crr_price(100, 100, 1.0, 0.05, 0.0, 0.2, n=1000, is_call=True, american=False)
    assert abs(am - eu) < 1e-9


def test_lsm_matches_bermudan_tree_in_the_black_scholes_limit():
    """With vanishing vol-of-vol Heston *is* Black-Scholes, so the Monte Carlo
    Bermudan must match an independent binomial-tree Bermudan on the same 50 dates."""
    p = HestonParams(v0=0.04, kappa=5.0, theta=0.04, sigma=0.02, rho=0.0)
    res = lsm_american(100.0, 100.0, 1.0, 0.05, 0.0, p, is_call=False, n_steps=50, n_train=50_000,
                       n_test=150_000, seed=21)
    tree = crr_price(100, 100, 1.0, 0.05, 0.0, 0.2, n=2000, is_call=False, american=True, exercise_every=40)
    assert abs(res.price - tree) < 4 * res.se + 0.02, (res.price, res.se, tree)
    assert res.early_exercise_premium > 0.2          # the premium is real, not noise


def test_lsm_call_without_dividends_matches_european():
    p = HestonParams(0.04, 1.8, 0.05, 0.55, -0.72)
    res = lsm_american(100.0, 100.0, 1.0, 0.03, 0.0, p, is_call=True, n_steps=25, n_train=30_000,
                       n_test=100_000, seed=8)
    assert abs(res.price - res.european) < 4 * res.se + 0.03


def test_heston_american_put_exceeds_european_and_control_variate_helps():
    p = HestonParams(0.04, 1.8, 0.05, 0.55, -0.72)
    res = lsm_american(100.0, 100.0, 1.0, 0.04, 0.0, p, is_call=False, n_steps=50, n_train=40_000,
                       n_test=100_000, seed=3)
    assert res.price > res.european + 0.1
    assert res.se < res.se_plain
    assert abs(res.european - float(heston_price(100.0, 100.0, 1.0, 0.04, 0.0, p, False))) < 1e-12
