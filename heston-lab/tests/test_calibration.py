import numpy as np

from hestonlab import HestonParams, calibrate, model_ivs, synthetic_surface

S, R, Q = 100.0, 0.03, 0.01
TRUTH = HestonParams(0.04, 1.8, 0.05, 0.55, -0.72)
MATURITIES = (0.1, 0.25, 0.5, 1.0, 2.0)
MONEYNESS = (0.85, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1, 1.15)


def test_synthetic_quotes_use_otm_options_and_round_trip():
    quotes = synthetic_surface(S, R, Q, TRUTH, MATURITIES, MONEYNESS)
    assert len(quotes) == len(MATURITIES) * len(MONEYNESS)
    fwd = S * np.exp((R - Q) * quotes.T)
    assert np.all(quotes.is_call == (quotes.K >= fwd))
    assert np.nanmax(np.abs(model_ivs(quotes, TRUTH) - quotes.iv)) < 1e-6


def test_noiseless_surface_is_recovered():
    quotes = synthetic_surface(S, R, Q, TRUTH, MATURITIES, MONEYNESS)
    res = calibrate(quotes, n_starts=4, seed=0, N=256)
    assert res.rmse_vol_pts < 0.01, res.rmse_vol_pts                     # < 1 bp of vol
    err = np.abs(res.params.to_array() - TRUTH.to_array()) / np.abs(TRUTH.to_array())
    assert np.all(err < 0.05), (res.params, err)
    assert np.all(res.se > 0) and np.isfinite(res.cond)


def test_noisy_surface_fits_to_the_noise_level():
    noise = 0.002                                                           # 0.2 vol points
    quotes = synthetic_surface(S, R, Q, TRUTH, MATURITIES, MONEYNESS, noise_sd=noise, seed=5)
    res = calibrate(quotes, n_starts=4, seed=1, N=256)
    # can't fit below the noise, and shouldn't be far above it
    assert 0.05 < res.rmse_vol_pts < 0.35, res.rmse_vol_pts
