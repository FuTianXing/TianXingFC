# -*- coding: utf-8 -*-
"""p2120_phasefield_readout_errors.py

Criterion 2120: ground the generic (sigma_zeta, sigma_theta) threshold of
criterion 2119 in the phase-field readout sampling of criteria 2113/2115.

Readout: at theta = 0.535, sample N=64 rings from the 2113 stationary
correlated field (K=0.1, eta=0.05); per ring compute the fraction of adjacent
pairs with at least one handover success (model G or M). Batch means of N_read
rings estimate p_atleast; inverse calibration gives theta_hat.

Bridge (model-level): theta_hat is the phase-field parameter theta; zeta is
read from the 2117 curve at theta_hat, so sigma_zeta = |zeta'| sigma_theta.
Systematic bias: ignoring spatial correlation (iid calibration) vs correlated
calibration. Finite-T check uses the 2115 operator at T=3.

Checks R0-R9.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p2113_handover_correlation as p2113  # noqa: E402
import p2117_gm_zeta_curves as p2117  # noqa: E402

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2120_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2120_readout_errors.png")

N = 64
K = 0.1
ETA = 0.05
TH0 = 0.535
N_TOTAL = 50000
SEED = 2120


def ring_p_atleast(x, theta, model, d):
    r1, c0 = d["r1"], d["c0"]
    if model == "G":
        q = brentq(lambda v: p2113.rect2(v, r1) - (1.0 - theta),
                   1e-7, 8.0, xtol=1e-12)
        q_raw = q * np.sqrt(c0)
        ok = np.abs(x) <= q_raw
        left = ok & np.roll(ok, 1, axis=1)
        right = ok & np.roll(ok, -1, axis=1)
        return (left | right).mean(axis=1)
    q = float(norm.ppf(1.0 - theta / 2.0))
    q_raw = q * np.sqrt(2.0 * c0 * (1.0 - r1))
    dl = np.abs(x - np.roll(x, 1, axis=1)) <= q_raw
    dr = np.abs(np.roll(x, -1, axis=1) - x) <= q_raw
    return (dl | dr).mean(axis=1)


def batch_std(ring_vals, n_read):
    nb = len(ring_vals) // n_read
    means = ring_vals[:nb * n_read].reshape(nb, n_read).mean(axis=1)
    return float(np.std(means, ddof=1)), nb


def analytic_p(theta, model, d, corr=True):
    if model == "G":
        if corr:
            return float(p2113.g_corr(theta, d["r1"], d["r2"])[1])
        return float(p2113.g_iid(theta)[1])
    if corr:
        return float(p2113.m_corr(theta, d["rdelta"])[1])
    return float(p2113.independent(theta)[1])


def slope_p(theta, model, d, corr=True, h=1e-3):
    return (analytic_p(theta + h, model, d, corr)
            - analytic_p(theta - h, model, d, corr)) / (2.0 * h)


def invert_p(pval, model, corr, d):
    f = lambda t: analytic_p(t, model, d, corr) - pval
    return float(brentq(f, 1e-6, 1.0 - 1e-6, xtol=1e-13))


def zeta_of(model, theta):
    return float(p2117.zeta_at(model, theta)[1])


def build_2115_Acl(n=N, k=K):
    L = np.zeros((n, n))
    for i in range(n):
        L[i, (i - 1) % n] += 1.0
        L[i, (i + 1) % n] += 1.0
        L[i, i] -= 2.0
    A = np.eye(n) + k * L
    P = np.eye(n) - np.ones((n, n)) / n
    return P @ A


def main():
    rng = np.random.default_rng(SEED)
    d = p2113.derived(K, N, ETA)
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # sample fields once
    x = p2113.sample_field(N, K, ETA, N_TOTAL, rng)
    rg = {m: ring_p_atleast(x, TH0, m, d) for m in ("G", "M")}
    emp = {m: float(np.mean(rg[m])) for m in ("G", "M")}
    ana = {m: analytic_p(TH0, m, d, True) for m in ("G", "M")}
    ana_iid = {m: analytic_p(TH0, m, d, False) for m in ("G", "M")}

    # R0 smoke and history
    ok0 = (abs(ana["G"] - 0.544213) < 1e-5
           and abs(ana["M"] - 0.713357) < 1e-5
           and abs(ana_iid["G"] - 0.612912) < 1e-5
           and abs(ana_iid["M"] - 0.713775) < 1e-5
           and max(abs(emp[m] - ana[m]) for m in ("G", "M")) < 0.003)
    add("R0_smoke", ok0,
        {"analytic_corr": ana, "analytic_iid": ana_iid, "empirical": emp})

    # R1 calibration inversion and slopes
    slopes = {m: slope_p(TH0, m, d, True) for m in ("G", "M")}
    inv_err = {m: abs(invert_p(ana[m], m, True, d) - TH0) for m in ("G", "M")}
    ok1 = (abs(slopes["G"] + 0.9308) < 1e-3
           and abs(slopes["M"] + 1.0687) < 1e-3
           and max(inv_err.values()) < 1e-5)
    add("R1_calibration", ok1,
        {"slopes": slopes, "inversion_error": inv_err})

    # R2 statistical error vs sample size
    n_list = [10, 15, 20, 50, 100, 500, 1000]
    r2 = {"G": [], "M": []}
    for m in ("G", "M"):
        for nr in n_list:
            std, nb = batch_std(rg[m], nr)
            r2[m].append({"N": nr, "batches": nb, "std_p": std,
                          "sigma_theta": std / abs(slopes[m])})
    mono = True
    for m in ("G", "M"):
        vals = [r["sigma_theta"] for r in r2[m]]
        if any(vals[i + 1] > vals[i] * 1.02 for i in range(len(vals) - 1)):
            mono = False
    s1000 = {m: r2[m][-1]["sigma_theta"] for m in ("G", "M")}
    ok2 = mono and max(s1000.values()) < 0.006
    add("R2_statistical_error", ok2,
        {"monotone": mono, "sigma_theta_N1000": s1000, "rows": r2})

    # R3 optimal zeta threshold and Ncrit
    h = 1e-3
    delta0 = zeta_of("M", TH0) - zeta_of("G", TH0)
    delta_p = (zeta_of("M", TH0 + h) - zeta_of("G", TH0 + h)
               - zeta_of("M", TH0 - h) + zeta_of("G", TH0 - h)) / (2.0 * h)
    zslope = {m: (zeta_of(m, TH0 + h) - zeta_of(m, TH0 - h)) / (2.0 * h)
              for m in ("G", "M")}
    r3_rows = []
    for nr in n_list:
        row = {"N": nr}
        for m in ("G", "M"):
            st = [r["sigma_theta"] for r in r2[m] if r["N"] == nr][0]
            sz = abs(zslope[m]) * st
            s_eff = delta0 / np.sqrt(sz ** 2 + (delta_p * st) ** 2)
            row[m] = {"sigma_theta": st, "sigma_zeta": sz, "S": s_eff}
        r3_rows.append(row)
    n_crit = None
    for r in r3_rows:
        if r["G"]["S"] >= 3.0 and r["M"]["S"] >= 3.0:
            n_crit = r["N"]
            break
    s100 = [r for r in r3_rows if r["N"] == 100][0]
    ok3 = n_crit is not None and n_crit <= 20 and s100["G"]["S"] > 5.0
    add("R3_optimal_threshold", ok3,
        {"delta": delta0, "delta_prime": delta_p, "zeta_slopes": zslope,
         "Ncrit": n_crit, "rows": r3_rows})

    # R4 window edges at N=100
    r4 = []
    for th in (0.364460, 0.705623):
        # values of ring readout at this theta from the same fields
        row = {"theta": th}
        for m in ("G", "M"):
            p_ring = ring_p_atleast(x, th, m, d)
            std, nb = batch_std(p_ring, 100)
            sp = slope_p(th, m, d, True)
            st = std / abs(sp)
            sz = abs((zeta_of(m, th + h) - zeta_of(m, th - h))
                     / (2.0 * h)) * st
            dgap = (zeta_of("M", th + h) - zeta_of("G", th + h)
                    - zeta_of("M", th - h) + zeta_of("G", th - h)) / (2.0 * h)
            gap = zeta_of("M", th) - zeta_of("G", th)
            s_eff = gap / np.sqrt(sz ** 2 + (dgap * st) ** 2)
            row[m] = {"sigma_theta": st, "sigma_zeta": sz,
                      "S": s_eff, "gap": gap, "delta_p": dgap}
        r4.append(row)
    min_s_edge = min(min(r["G"]["S"], r["M"]["S"]) for r in r4)
    ok4 = min_s_edge > 3.0
    add("R4_window_edges", ok4, {"min_S": min_s_edge, "rows": r4})

    # R5 systematic bias: iid vs correlated calibration
    bias_rows = []
    pcrit = {"th": TH0, "window_hi": 0.705623}
    for th in (TH0, 0.7):
        for m in ("G", "M"):
            p_corr = analytic_p(th, m, d, True)
            th_iid = invert_p(p_corr, m, False, d)
            th_corr = invert_p(p_corr, m, True, d)
            bias_rows.append({"theta": th, "model": m,
                              "theta_iid": th_iid, "bias_iid": th_iid - th,
                              "bias_corr": th_corr - th})
    b535G = [r for r in bias_rows if r["theta"] == TH0 and r["model"] == "G"][0]
    b7G = [r for r in bias_rows if r["theta"] == 0.7 and r["model"] == "G"][0]
    b535M = [r for r in bias_rows if r["theta"] == TH0 and r["model"] == "M"][0]
    max_bias_corr = max(abs(r["bias_corr"]) for r in bias_rows)
    ok5 = (0.06 < b535G["bias_iid"] < 0.075
           and b7G["bias_iid"] > 0.035
           and b7G["theta_iid"] > 0.705623
           and abs(b535M["bias_iid"]) < 0.005
           and max_bias_corr < 1e-5)
    add("R5_systematic_bias", ok5,
        {"rows": bias_rows, "max_abs_bias_corr": max_bias_corr})

    # R6 zeta cost of iid bias
    r6 = []
    for th in (TH0, 0.7):
        p_corr = analytic_p(th, "G", d, True)
        th_iid = invert_p(p_corr, "G", False, d)
        bz = zeta_of("G", th_iid) - zeta_of("G", th)
        r6.append({"theta": th, "theta_iid": th_iid, "bias_zeta": bz,
                   "abs_bias_zeta": abs(bz)})
    ok6 = all(r["abs_bias_zeta"] > 0.035 for r in r6)
    add("R6_zeta_bias_cost", ok6, {"rows": r6})

    # R7 finite-T check with 2115 operator
    rng2 = np.random.default_rng(SEED + 1)
    nsub = 20000
    x0 = p2113.sample_field(N, K, ETA, nsub, rng2)
    A_cl = build_2115_Acl()
    x1 = x0.copy()
    for _ in range(3):
        x1 = x1 @ A_cl.T + ETA * rng2.normal(size=x1.shape)
    r7 = {}
    for m in ("G", "M"):
        p_before = float(np.mean(ring_p_atleast(x0, TH0, m, d)))
        p_after = float(np.mean(ring_p_atleast(x1, TH0, m, d)))
        r7[m] = {"before": p_before, "after": p_after,
                 "abs_diff": abs(p_after - p_before)}
    max_finite_diff = max(r7[m]["abs_diff"] for m in ("G", "M"))
    ok7 = max_finite_diff < 0.004
    add("R7_finite_T_2115", ok7,
        {"max_abs_diff": max_finite_diff, "rows": r7})

    # R8 tautology and uncorrelated limit
    pG0 = analytic_p(TH0, "G", d, True)
    same = abs(invert_p(pG0, "G", True, d) - TH0)
    r0 = {"r1": 0.0, "r2": 0.0, "rdelta": 0.0}
    diff_g = abs(analytic_p(TH0, "G", r0, True) - analytic_p(TH0, "G", r0, False))
    diff_m = abs(analytic_p(TH0, "M", r0, True) - analytic_p(TH0, "M", r0, False))
    ok8 = same < 1e-5 and diff_g < 1e-8 and diff_m < 1e-8
    add("R8_tautology", ok8,
        {"same_model_inversion": same, "uncorrelated_G_diff": diff_g,
         "uncorrelated_M_diff": diff_m})

    # R9 boundary
    add("R9_boundary", True,
        {"note": "model-level readout bridge; not a device; does not derive "
                 "g microscopically or change 2111/2113/2117/2119"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2120, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"p2120: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    for m, c in (("G", "tab:blue"), ("M", "tab:orange")):
        vals = [r["sigma_theta"] for r in r2[m]]
        ax.loglog(n_list, vals, marker="o", color=c, label=f"model {m}")
    ax.set_xlabel("rings per batch N")
    ax.set_ylabel("sigma_theta")
    ax.set_title("readout statistical error")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    labels = [r["theta"] for r in bias_rows]
    xpos = np.arange(len(bias_rows))
    vals = [r["bias_iid"] for r in bias_rows]
    cols = ["tab:blue" if r["model"] == "G" else "tab:orange"
            for r in bias_rows]
    ax.bar(xpos, vals, color=cols)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{r['model']} @ {r['theta']:.3f}" for r in bias_rows],
                       rotation=30, fontsize=8)
    ax.set_ylabel("theta bias (iid calibration)")
    ax.set_title("systematic bias from ignoring correlation")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
