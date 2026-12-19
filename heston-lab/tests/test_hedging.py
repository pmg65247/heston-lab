import numpy as np

from hestonlab import STRATEGIES, HestonParams, run_hedging_experiment

P = HestonParams(0.04, 1.8, 0.05, 0.55, -0.72)


def test_every_delta_rule_beats_not_hedging():
    out = run_hedging_experiment(100.0, 100.0, 0.25, 0.02, P, n_steps=21, n_paths=800, seed=2, N=128)
    base = out["unhedged"]["std"]
    for name in STRATEGIES:
        if name != "unhedged":
            assert out[name]["std"] < 0.5 * base, (name, out[name]["std"], base)


def test_hedged_portfolios_have_near_zero_mean_error():
    out = run_hedging_experiment(100.0, 100.0, 0.25, 0.02, P, n_steps=21, n_paths=800, seed=2, N=128)
    se = out["heston_delta"]["std"] / np.sqrt(800)
    assert abs(out["heston_delta"]["mean"]) < 5 * se


def test_hedging_error_shrinks_with_rebalancing_frequency_in_near_bs_world():
    """Classic Boyle-Emanuel result: discrete delta-hedge error ~ 1/sqrt(n) -> 0."""
    p = HestonParams(0.04, 5.0, 0.04, 0.02, 0.0)
    coarse = run_hedging_experiment(100.0, 100.0, 0.25, 0.02, p, n_steps=10, n_paths=1500, seed=4, N=96)
    fine = run_hedging_experiment(100.0, 100.0, 0.25, 0.02, p, n_steps=80, n_paths=1500, seed=4, N=96)
    ratio = fine["heston_delta"]["std"] / coarse["heston_delta"]["std"]
    assert 0.2 < ratio < 0.55, ratio          # ~ sqrt(10/80) = 0.35


def test_min_variance_delta_adds_a_correlation_correction():
    """With rho < 0 the minimum-variance delta must differ from the plain delta; with rho ~ 0 it must not."""
    from hestonlab import heston_price
    _, d, dv = heston_price(100.0, 100.0, 0.25, 0.02, 0.0, P, True, greeks=True)
    assert abs(P.rho * P.sigma / 100.0 * dv) > 0.01
    p0 = HestonParams(0.04, 1.8, 0.05, 0.55, 1e-9)
    _, _, dv0 = heston_price(100.0, 100.0, 0.25, 0.02, 0.0, p0, True, greeks=True)
    assert abs(p0.rho * p0.sigma / 100.0 * dv0) < 1e-9
