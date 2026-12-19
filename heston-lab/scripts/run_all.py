"""Reproduce every number and figure quoted in the README.

    python scripts/run_all.py            # full run (~3-4 minutes)
    python scripts/run_all.py --quick    # smaller samples, ~1 minute

Writes results/results.json and docs/figures/*.png. Everything is seeded.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hestonlab import (HestonParams, bs_price, calibrate, crr_price, heston_price, heston_price_quad,  # noqa: E402
                       lsm_american, mc_european, model_prices, run_hedging_experiment, synthetic_surface)
from hestonlab.calibration import PARAM_NAMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
Q_ = args.quick

FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)

# ---- style: validated reference palette (light mode), thin marks, recessive grid ---------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "font.size": 9.5,
    "legend.frameon": False, "lines.linewidth": 2.0,
})


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


S0, R, Q = 100.0, 0.03, 0.01
TRUTH = HestonParams(v0=0.04, kappa=1.8, theta=0.05, sigma=0.55, rho=-0.72)
MATS = (0.1, 0.25, 0.5, 1.0, 2.0)
MONEY = (0.85, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1, 1.15)
res = {"truth": dict(zip(PARAM_NAMES, TRUTH.to_array().tolist())), "feller_margin": TRUTH.feller_margin}

# =============================================================================================
# 1. COS accuracy and speed
# =============================================================================================
print("[1/6] COS accuracy and speed")
Ns = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for T, col in zip((0.1, 1.0, 3.0), (BLUE, ORANGE, AQUA)):
    ref = heston_price(S0, 100.0, T, R, Q, TRUTH, True, N=4096)
    err = [max(abs(heston_price(S0, 100.0, T, R, Q, TRUTH, True, N=n) - ref), 1e-16) for n in Ns]
    ax.semilogy(Ns, err, color=col, label=f"T = {T:g}y")
    ax.annotate(f"T = {T:g}y", (Ns[-1], err[-1]), xytext=(6, 0), textcoords="offset points",
                color=INK2, va="center", fontsize=9)
ax.axhline(1e-8, color=GRAY, lw=1, ls="--")
ax.text(Ns[0], 1.6e-8, "1e-8 absolute error", color=INK2, fontsize=8.5)
ax.set_xlabel("number of cosine terms N")
ax.set_ylabel("absolute pricing error ($)")
ax.set_title("COS pricer converges exponentially in N")
ax.legend(loc="upper right")
save(fig, "cos_convergence.png")

quotes = synthetic_surface(S0, R, Q, TRUTH, MATS, MONEY)
t0 = time.perf_counter()
for _ in range(20):
    model_prices(quotes, TRUTH, N=256)
t_cos = (time.perf_counter() - t0) / 20
t0 = time.perf_counter()
for T in MATS:
    mc_european(S0, quotes.K[quotes.T == T], T, R, Q, TRUTH, True, n_paths=100_000, n_steps=32, seed=0)
t_mc = time.perf_counter() - t0
t0 = time.perf_counter()
worst = 0.0
for T, K, c in zip(quotes.T, quotes.K, quotes.is_call):
    a = heston_price_quad(S0, K, T, R, Q, TRUTH, bool(c))
    worst = max(worst, abs(a - float(heston_price(S0, K, T, R, Q, TRUTH, bool(c), N=1024))))
t_quad = time.perf_counter() - t0
res["speed"] = dict(n_options=len(quotes), cos_ms=1e3 * t_cos, mc_100k_paths_ms=1e3 * t_mc,
                    quadrature_ms=1e3 * t_quad, cos_vs_quadrature_max_abs_err=worst,
                    speedup_cos_vs_mc=t_mc / t_cos, speedup_cos_vs_quad=t_quad / t_cos)

# =============================================================================================
# 2. Monte Carlo convergence + control variate
# =============================================================================================
print("[2/6] Monte Carlo convergence")
exact = float(heston_price(S0, 100.0, 1.0, R, Q, TRUTH, True))
paths = [10_000, 40_000, 160_000, 640_000] if not Q_ else [10_000, 40_000, 160_000]
rows = []
for n in paths:
    m = mc_european(S0, np.array([100.0]), 1.0, R, Q, TRUTH, True, n_paths=n, n_steps=64, seed=n)
    rows.append(dict(n=n, price=float(m.price[0]), se=float(m.se[0]), plain_se=float(m.plain_se[0]),
                     z=float((m.price[0] - exact) / m.se[0]), vr=float(m.variance_reduction[0])))
res["mc"] = dict(exact_cos=exact, rows=rows)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = np.array([r["n"] for r in rows])
ax.loglog(x, [r["plain_se"] for r in rows], color=GRAY, marker="o", ms=5, label="plain Monte Carlo")
ax.loglog(x, [r["se"] for r in rows], color=BLUE, marker="o", ms=5, label="with control variate")
ax.set_xlabel("number of paths")
ax.set_ylabel("standard error ($)")
ax.set_title("QE Monte Carlo: control variate cuts error ~%.1fx" % np.sqrt(np.mean([r["vr"] for r in rows])))
ax.legend()
save(fig, "mc_convergence.png")

# =============================================================================================
# 3. Calibration: one noisy surface, then a parameter-recovery study
# =============================================================================================
print("[3/6] Calibration")
NOISE = 0.002
noisy = synthetic_surface(S0, R, Q, TRUTH, MATS, MONEY, noise_sd=NOISE, seed=7)
t0 = time.perf_counter()
cal = calibrate(noisy, n_starts=6, seed=0, N=256)
t_cal = time.perf_counter() - t0
p_hat = cal.params
res["calibration_single"] = dict(
    seconds=t_cal, rmse_vol_pts=cal.rmse_vol_pts, max_err_vol_pts=cal.max_err_vol_pts, n_quotes=cal.n_quotes,
    estimate=dict(zip(PARAM_NAMES, p_hat.to_array().tolist())), se=dict(zip(PARAM_NAMES, cal.se.tolist())),
    cond=cal.cond, at_bound=list(cal.at_bound), noise_vol_pts=NOISE * 100)

from hestonlab import model_ivs  # noqa: E402
iv_fit = model_ivs(noisy, p_hat)
fig, axes = plt.subplots(1, len(MATS), figsize=(11.5, 2.9), sharey=True)
for ax, T in zip(axes, MATS):
    m = noisy.T == T
    mny = noisy.K[m] / (S0 * np.exp((R - Q) * T))
    order = np.argsort(mny)
    ax.plot(mny[order], 100 * noisy.iv[m][order], "o", color=BLUE, ms=5.5, label="market quotes (noisy)")
    ax.plot(mny[order], 100 * iv_fit[m][order], "-", color=ORANGE, label="calibrated Heston")
    ax.set_title(f"T = {T:g}y", fontsize=10)
    ax.set_xlabel("K / forward")
axes[0].set_ylabel("implied vol (%)")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 1.06))
fig.suptitle(f"Heston fit to a 45-quote surface: RMSE {cal.rmse_vol_pts:.2f} vol pts "
             f"(injected noise {NOISE * 100:.1f})", x=0.07, ha="left", fontsize=11, fontweight="bold", y=1.04)
save(fig, "calibration_fit.png")

reps = 12 if Q_ else 40
errs, covered, rm = [], np.zeros(5), []
t0 = time.perf_counter()
for i in range(reps):
    qn = synthetic_surface(S0, R, Q, TRUTH, MATS, MONEY, noise_sd=NOISE, seed=1000 + i)
    c = calibrate(qn, n_starts=4, seed=i, N=256)
    est = c.params.to_array()
    errs.append((est - TRUTH.to_array()) / np.abs(TRUTH.to_array()))
    covered += np.abs(est - TRUTH.to_array()) <= 1.96 * c.se
    rm.append(c.rmse_vol_pts)
errs = np.array(errs)
res["recovery"] = dict(
    reps=reps, seconds=time.perf_counter() - t0, noise_vol_pts=NOISE * 100,
    median_abs_rel_err_pct={n: float(100 * np.median(np.abs(errs[:, j]))) for j, n in enumerate(PARAM_NAMES)},
    p90_abs_rel_err_pct={n: float(100 * np.percentile(np.abs(errs[:, j]), 90)) for j, n in enumerate(PARAM_NAMES)},
    ci95_coverage={n: float(covered[j] / reps) for j, n in enumerate(PARAM_NAMES)},
    median_fit_rmse_vol_pts=float(np.median(rm)))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
bp = ax.boxplot(100 * errs, tick_labels=list(PARAM_NAMES), widths=0.5, patch_artist=True, showfliers=True,
                medianprops=dict(color=INK, lw=1.6), whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY),
                flierprops=dict(marker="o", ms=4, mfc="none", mec=GRAY), boxprops=dict(color=BLUE))
for b in bp["boxes"]:
    b.set_facecolor("#cfe0f5")
    b.set_edgecolor(BLUE)
ax.axhline(0, color=GRAY, lw=1)
ax.set_ylabel("estimate error (% of true value)")
ax.set_title(f"Parameter recovery over {reps} noisy surfaces")
save(fig, "parameter_recovery.png")

# =============================================================================================
# 4. American options
# =============================================================================================
print("[4/6] American options")
pbs = HestonParams(v0=0.04, kappa=5.0, theta=0.04, sigma=0.02, rho=0.0)
n_tr, n_te = (30_000, 100_000) if Q_ else (60_000, 300_000)
v = lsm_american(100.0, 100.0, 1.0, 0.05, 0.0, pbs, False, n_steps=50, n_train=n_tr, n_test=n_te, seed=21)
tree = crr_price(100, 100, 1.0, 0.05, 0.0, 0.2, n=4000, is_call=False, american=True, exercise_every=80)
res["lsm_validation_bs_limit"] = dict(lsm=v.price, se=v.se, bermudan_tree=tree, abs_diff=abs(v.price - tree),
                                      z=(v.price - tree) / v.se)
strikes = [80, 90, 100, 110, 120]
rows = []
for K in strikes:
    a = lsm_american(100.0, float(K), 1.0, 0.04, 0.0, TRUTH, False, n_steps=50, n_train=n_tr, n_test=n_te,
                     seed=K)
    rows.append(dict(K=K, american=a.price, se=a.se, european=a.european, premium=a.early_exercise_premium,
                     se_plain=a.se_plain))
res["american_heston_puts"] = rows
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.bar([str(k) for k in strikes], [r["premium"] for r in rows], color=BLUE, width=0.55)
for i, r in enumerate(rows):
    ax.text(i, r["premium"] + 0.03, f"{r['premium']:.2f}", ha="center", fontsize=9, color=INK2)
ax.set_xlabel("strike (spot = 100, T = 1y, r = 4%)")
ax.set_ylabel("early-exercise premium ($)")
ax.set_title("American put premium over European under Heston")
ax.grid(axis="x", visible=False)
save(fig, "american_premium.png")

# =============================================================================================
# 5. Hedging
# =============================================================================================
print("[5/6] Hedging")
n_paths = 1500 if Q_ else 6000
hed = {}
for label, steps in (("daily", 63), ("weekly", 13)):
    out = run_hedging_experiment(100.0, 100.0, 0.25, 0.02, TRUTH, n_steps=steps, n_paths=n_paths, seed=11, N=256)
    hed[label] = out
res["hedging"] = {
    label: dict(premium=o["_meta"]["premium"], n_paths=n_paths, n_steps=o["_meta"]["n_steps"],
                **{k: {m: v for m, v in o[k].items() if m != "_errors"} for k in o if k != "_meta"})
    for label, o in hed.items()}
names = {"unhedged": "Unhedged", "bs_flat_vol": "BS delta, flat vol", "bs_spot_vol": "BS delta, sqrt(v_t)",
         "heston_delta": "Heston delta", "heston_min_var": "Heston min-variance"}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
ax = axes[0]
order = ["heston_min_var", "heston_delta", "bs_spot_vol", "bs_flat_vol", "unhedged"]
y = np.arange(len(order))
stds = [hed["daily"][k]["std"] for k in order]
ax.barh(y, stds, color=[BLUE if k != "unhedged" else GRAY for k in order], height=0.55)
for yi, s in zip(y, stds):
    ax.text(s + 1.2, yi, f"{s:.1f}%", va="center", fontsize=9, color=INK2)
ax.set_yticks(y, [names[k] for k in order])
ax.set_xlabel("std dev of hedging error (% of option premium)")
ax.set_title("Short 3M ATM call, daily rebalancing")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(stds) * 1.15)
ax = axes[1]
e_bs, e_mv = hed["daily"]["bs_flat_vol"]["_errors"], hed["daily"]["heston_min_var"]["_errors"]
lo, hi = np.percentile(np.r_[e_bs, e_mv], [0.5, 99.5])
bins = np.linspace(lo, hi, 60)
ax.hist(e_bs, bins=bins, color=ORANGE, alpha=0.6, label="BS delta, flat vol")
ax.hist(e_mv, bins=bins, color=BLUE, alpha=0.6, label="Heston min-variance")
ax.set_xlabel("hedging error (% of premium); central 99% of paths shown")
ax.set_ylabel("paths")
ax.set_title("Distribution of terminal P&L")
ax.legend(loc="upper left")
save(fig, "hedging_comparison.png")

# =============================================================================================
# 6. Parameter sensitivity of the smile (descriptive figure)
# =============================================================================================
print("[6/6] Smile figure")
from hestonlab import heston_implied_vol  # noqa: E402
K = np.linspace(75, 130, 60)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for rho, col in zip((-0.9, -0.5, 0.0), (BLUE, ORANGE, AQUA)):
    p = HestonParams(0.04, 1.8, 0.05, 0.55, rho)
    axes[0].plot(K, 100 * heston_implied_vol(S0, K, 0.5, R, Q, p), color=col, label=f"rho = {rho}")
for sg, col in zip((0.2, 0.5, 0.9), (BLUE, ORANGE, AQUA)):
    p = HestonParams(0.04, 1.8, 0.05, sg, -0.7)
    axes[1].plot(K, 100 * heston_implied_vol(S0, K, 0.5, R, Q, p), color=col, label=f"vol-of-vol = {sg}")
axes[0].set_title("Correlation tilts the smile (skew)")
axes[1].set_title("Vol-of-vol sets its curvature")
for a in axes:
    a.set_xlabel("strike (spot = 100, T = 0.5y)")
    a.legend(loc="upper right")
axes[0].set_ylabel("implied vol (%)")
save(fig, "smile_sensitivity.png")

(ROOT / "results" / "results.json").write_text(json.dumps(res, indent=2, default=float))
print("done -> results/results.json,", len(list(FIG.glob("*.png"))), "figures")
