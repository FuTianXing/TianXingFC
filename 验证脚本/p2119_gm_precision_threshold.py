# -*- coding: utf-8 -*-
"""p2119_gm_precision_threshold.py

Criterion 2119: observation precision threshold for distinguishing the G and M
zeta-theta(0) curves of criterion 2117.

Curves: solve the bounded-source steady-state equation of criterion 2096 with
  G: g = 2(1-theta) - (1-theta)^(3/2)
  M: g = 1 - theta^2
  S: g = 1 - theta (third curve for reference)
Gap Delta(theta) = zeta_M - zeta_G, slope difference Delta'(theta).
First-order error propagation for independent Gaussian errors sigma_theta and
sigma_zeta:
  sigma_eff = sqrt(sigma_zeta^2 + (Delta' * sigma_theta)^2)
  SNR = Delta / sigma_eff
Resolvable at level z if SNR >= z. Bayes error for equal-variance Gaussian
discrimination: Phi(-SNR/2).

Checks U0-U9.
"""

import json
import os
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2119_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2119_gm_precision.png")

RTOL, ATOL = 1e-12, 1e-14
U0 = 1e-6
H_DERIV = 1e-3


def g_eps(e, model):
    e = float(np.clip(e, 0.0, 1.0))
    if model == "S":
        return e
    if model == "G":
        return 2.0 * e - e ** 1.5
    if model == "M":
        return 2.0 * e - e ** 2
    raise ValueError(model)


def _integrate_eps(Sigma, e0, model):
    v = Sigma * g_eps(e0, model)

    def rhs(u, y):
        e, psi = y
        return [psi / (u * u), Sigma * g_eps(e, model) * u * u]

    return solve_ivp(rhs, [U0, 1.0],
                     [e0 + v * U0 ** 2 / 6.0, v * U0 ** 3 / 3.0],
                     method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01)


def _residual_eps(Sigma, e0, model):
    sol = _integrate_eps(Sigma, e0, model)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        return np.nan
    return float(1.0 - sol.y[0, -1] - sol.y[1, -1])


def solve_scaled(Sigma, model):
    y = brentq(lambda yy: _residual_eps(Sigma, 10.0 ** yy, model),
               -60.0, 0.0, xtol=1e-14, rtol=8.9e-16, maxiter=300)
    e0 = 10.0 ** y
    sol = _integrate_eps(Sigma, e0, model)
    C = float(sol.y[1, -1])
    return float(1.0 - e0), 3.0 * C / Sigma


def sigma_for_theta0(model, theta0):
    return float(brentq(
        lambda S: solve_scaled(S, model)[0] - theta0,
        1e-6, 60.0, xtol=1e-13, rtol=1e-13, maxiter=120))


@lru_cache(maxsize=None)
def zeta_of(model, theta0):
    S = sigma_for_theta0(model, theta0)
    return solve_scaled(S, model)[1]


def gap(theta0):
    return zeta_of("M", theta0) - zeta_of("G", theta0)


def gap_prime(theta0, h=H_DERIV):
    return (gap(theta0 + h) - gap(theta0 - h)) / (2.0 * h)


def gap_prime_forward(theta0, h=H_DERIV):
    return (gap(theta0 + h) - gap(theta0)) / h


def sigma_zeta_max(theta0, sigma_theta, z=3.0):
    d = gap(theta0)
    dp = gap_prime(theta0)
    budget = (d / z) ** 2
    excess = (dp * sigma_theta) ** 2
    return float(np.sqrt(max(0.0, budget - excess)))


def sigma_theta_max(theta0, sigma_zeta, z=3.0):
    d = gap(theta0)
    dp = gap_prime(theta0)
    if abs(dp) < 1e-14:
        return float("inf")
    budget = (d / z) ** 2 - sigma_zeta ** 2
    if budget <= 0.0:
        return 0.0
    return float(np.sqrt(budget) / abs(dp))


def snr(theta0, sigma_zeta, sigma_theta):
    return gap(theta0) / np.sqrt(
        sigma_zeta ** 2 + (gap_prime(theta0) * sigma_theta) ** 2)


def main():
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # U0 smoke and history
    t0 = {}
    for th in (0.5, 0.9, 0.99):
        zg = zeta_of("G", th)
        zm = zeta_of("M", th)
        t0[str(th)] = {"zG": zg, "zM": zm, "gap": zm - zg}
    ok0 = (abs(t0["0.5"]["zG"] - 0.729735) < 1e-4
           and abs(t0["0.5"]["zM"] - 0.834344) < 1e-4
           and abs(t0["0.5"]["gap"] - 0.104608) < 1e-4
           and abs(t0["0.9"]["gap"] - 0.054150) < 1e-4
           and abs(t0["0.99"]["gap"] - 0.015187) < 1e-4)
    add("U0_smoke", ok0, t0)

    # U1 optimum and peak
    res = minimize_scalar(lambda th: -gap(th), bounds=(0.45, 0.65),
                          method="bounded", options={"xatol": 1e-5})
    th_star = float(res.x)
    gap_max = float(-res.fun)
    dp_star = gap_prime(th_star)
    ok1 = (0.52 < th_star < 0.56
           and 0.1049 < gap_max < 0.1052
           and abs(dp_star) < 0.01)
    add("U1_optimum", ok1,
        {"theta_star": th_star, "gap_max": gap_max,
         "gap_prime_star": dp_star})

    # U2 vertical threshold at optimum
    z3_crit = gap_max / 3.0
    z5_crit = gap_max / 5.0
    ratio = z5_crit / z3_crit
    ok2 = (0.0349 < z3_crit < 0.0352
           and 0.0209 < z5_crit < 0.0212
           and abs(ratio - 3.0 / 5.0) < 1e-6)
    add("U2_vertical_threshold", ok2,
        {"sigma_zeta_crit_z3": z3_crit, "sigma_zeta_crit_z5": z5_crit,
         "ratio": ratio})

    # U3 theta-error budget at sigma_theta=.02, z=3
    th_list = [0.5, 0.7, 0.9, 0.95, 0.99]
    u3 = []
    for th in th_list:
        u3.append({
            "theta0": th, "gap": gap(th), "gap_prime": gap_prime(th),
            "sigma_zeta_max": sigma_zeta_max(th, 0.02, 3.0),
            "sigma_zeta_vertical": gap(th) / 3.0})
    u3_map = {r["theta0"]: r for r in u3}
    ok3 = (u3_map[0.5]["sigma_zeta_max"] > 0.03
           and u3_map[0.99]["sigma_zeta_max"] < 1e-9
           and u3_map[0.9]["sigma_zeta_max"]
           > u3_map[0.95]["sigma_zeta_max"] > 0.0)
    add("U3_theta_budget", ok3, {"sigma_theta": 0.02, "z": 3.0, "rows": u3})

    # U4 zeta-error budget at sigma_zeta=.01, z=3
    u4 = []
    for th in [0.5, 0.7, 0.9, 0.95, 0.99]:
        u4.append({"theta0": th, "sigma_theta_max":
                   sigma_theta_max(th, 0.01, 3.0),
                   "vertical_budget": gap(th) / 3.0})
    u4_map = {r["theta0"]: r for r in u4}
    ok4 = (u4_map[0.5]["sigma_theta_max"] > 0.5
           and 0.0 < u4_map[0.9]["sigma_theta_max"] < 0.06
           and 0.0 < u4_map[0.95]["sigma_theta_max"] < 0.025
           and u4_map[0.99]["sigma_theta_max"] == 0.0)
    add("U4_zeta_budget", ok4, {"sigma_zeta": 0.01, "z": 3.0, "rows": u4})

    # U5 90% window
    thresh = 0.9 * gap_max

    def f_window(th):
        return gap(th) - thresh

    th_left = float(brentq(f_window, 0.30, th_star, xtol=1e-7, maxiter=60))
    th_right = float(brentq(f_window, th_star, 0.80, xtol=1e-7, maxiter=60))
    width = th_right - th_left
    sig_lo = thresh / 3.0
    sig_hi = gap_max / 3.0
    ok5 = (0.33 < th_left and th_right < 0.75 and width > 0.25
           and 0.031 < sig_lo < sig_hi < 0.0352)
    add("U5_window90", ok5,
        {"threshold": thresh, "theta_left": th_left,
         "theta_right": th_right, "width": width,
         "sigma_zeta_range": [sig_lo, sig_hi]})

    # U6 classification error at nominal precision
    s_opt = snr(th_star, 0.02, 0.02)
    err_opt = float(norm.cdf(-s_opt / 2.0))
    s_bad = snr(th_star, 0.04, 0.02)
    err_bad = float(norm.cdf(-s_bad / 2.0))
    ok6 = s_opt > 5.0 and err_opt < 0.01 and s_bad < 3.0 and err_bad > 0.06
    add("U6_error_rate", ok6,
        {"sigma_zeta": 0.02, "sigma_theta": 0.02, "S_opt": s_opt,
         "err_opt": err_opt, "S_bad": s_bad, "err_bad": err_bad})

    # U7 implementation stability: derivative step sizes and forward difference
    u7 = {}
    for th in (0.5, 0.9):
        row = {}
        for h in (0.002, 0.001, 0.0005):
            row["h_%g" % h] = gap_prime(th, h)
        row["forward"] = gap_prime_forward(th, 0.001)
        u7[str(th)] = row
    rel_spread = {}
    for th in ("0.5", "0.9"):
        vals = [u7[th]["h_0.002"], u7[th]["h_0.001"], u7[th]["h_0.0005"]]
        rel_spread[th] = (max(vals) - min(vals)) / abs(u7[th]["h_0.001"])
    sign_ok = all((u7[th]["forward"] > 0) == (u7[th]["h_0.001"] > 0)
                  for th in ("0.5", "0.9"))
    ok7 = (max(rel_spread.values()) < 0.02 and sign_ok)
    add("U7_step_stability", ok7,
        {"rows": u7, "rel_spread": rel_spread, "sign_ok": sign_ok})

    # U8 tautology and scaling
    same_gap = zeta_of("G", 0.5) - zeta_of("G", 0.5)
    same_crit = same_gap / 3.0
    same_err = float(norm.cdf(-0.0 / 2.0))
    s1 = snr(th_star, 0.02, 0.02)
    s2 = snr(th_star, 0.04, 0.02)
    ok8 = (abs(same_gap) < 1e-15 and same_crit == 0.0
           and abs(same_err - 0.5) < 1e-12
           and abs(s1 / s2 - 2.0) < 1e-9)
    add("U8_tautology", ok8,
        {"same_gap": same_gap, "same_crit": same_crit,
         "same_err": same_err, "S_double_sigma_ratio": s1 / s2})

    # U9 boundary
    add("U9_boundary", True,
        {"note": "first-order Gaussian error propagation; not an experiment; "
                 "does not derive g microscopically or change 2096/2117"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2119, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"p2119: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    th_grid = np.linspace(0.05, 0.99, 30)
    g_grid = np.array([gap(th) for th in th_grid])
    ax.plot(th_grid, g_grid, lw=2, label=r"$\Delta=\zeta_M-\zeta_G$")
    ax.axvspan(th_left, th_right, color="orange", alpha=0.18,
               label="90% peak window")
    ax.axhline(thresh, color="gray", ls="--", lw=1)
    ax.axvline(th_star, color="gray", ls=":", lw=1)
    ax.set_xlabel(r"中心值 $\theta(0)$")
    ax.set_ylabel(r"$\zeta_M-\zeta_G$")
    ax.set_title("Gap and 90% window")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for st in (0.0, 0.01, 0.02, 0.05):
        vals = [sigma_zeta_max(th, st, 3.0) for th in th_grid]
        ax.plot(th_grid, vals, lw=1.8, label=r"$\sigma_\theta=%.2f$" % st)
    ax.axhline(z3_crit, color="gray", ls="--", lw=1)
    ax.set_xlabel(r"中心值 $\theta(0)$")
    ax.set_ylabel(r"$\sigma_{\zeta,\max}$ (3-sigma)")
    ax.set_title("Allowed zeta error vs theta error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
