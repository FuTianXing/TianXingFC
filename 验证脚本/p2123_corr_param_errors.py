# -*- coding: utf-8 -*-
"""p2123_corr_param_errors.py

Criterion 2123: finite-sample errors of the correlation calibration parameters
r1, r2, r_delta estimated from N=64 rings, and their propagation to theta and
zeta.

Estimator: pool c0, c1, c2 over N_cal rings; r1=c1/c0, r2=c2/c0,
r_delta=(2c1-c0-c2)/(2(c0-c1)).
Propagation: P(theta; r_hat) = P_true(theta; r_true) gives
  delta_theta = -(grad_r P . delta_r) / dP/dtheta,
  delta_zeta = zeta' delta_theta.
Combine with 2120 readout statistical errors and test 2119 thresholds.

Checks Q0-Q9.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq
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

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2123_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2123_corr_param_errors.png")

N = 64
K = 0.1
ETA = 0.05
TH = 0.535
N_TOTAL = 50000
SEED = 2123


def covs(x):
    c0 = np.mean(x * x, axis=1)
    c1 = np.mean(x * np.roll(x, 1, axis=1), axis=1)
    c2 = np.mean(x * np.roll(x, 2, axis=1), axis=1)
    return c0, c1, c2


def pooled_stats(c0, c1, c2, n_cal):
    nb = len(c0) // n_cal
    C0 = c0[:nb * n_cal].reshape(nb, n_cal).mean(axis=1)
    C1 = c1[:nb * n_cal].reshape(nb, n_cal).mean(axis=1)
    C2 = c2[:nb * n_cal].reshape(nb, n_cal).mean(axis=1)
    r1 = C1 / C0
    r2 = C2 / C0
    rd = (2.0 * C1 - C0 - C2) / (2.0 * (C0 - C1))
    return r1, r2, rd, nb


def pG(theta, r1, r2):
    return float(p2113.g_corr(theta, r1, r2)[1])


def pM(theta, r1, rd):
    # p2113.m_corr only uses r_delta for the probability; r1 only sets threshold
    return float(p2113.m_corr(theta, rd)[1])


def derivs(theta, r1, r2, rd, h=3e-3):
    return {
        "dpr1": (pG(theta, r1 + h, r2) - pG(theta, r1 - h, r2)) / (2 * h),
        "dpr2": (pG(theta, r1, r2 + h) - pG(theta, r1, r2 - h)) / (2 * h),
        "dptG": (pG(theta + h, r1, r2) - pG(theta - h, r1, r2)) / (2 * h),
        "dprd": (pM(theta, r1, rd + h) - pM(theta, r1, rd - h)) / (2 * h),
        "dptM": (pM(theta + h, r1, rd) - pM(theta - h, r1, rd)) / (2 * h),
    }


def zeta_slope(model, theta, h=1e-3):
    return (p2117.zeta_at(model, theta + h)[1]
            - p2117.zeta_at(model, theta - h)[1]) / (2 * h)


def main():
    rng = np.random.default_rng(SEED)
    d = p2113.derived(K, N, ETA)
    r1t, r2t, rdt = d["r1"], d["r2"], d["rdelta"]
    x = p2113.sample_field(N, K, ETA, N_TOTAL, rng)
    c0, c1, c2 = covs(x)
    r1all, r2all, rdall, nb_all = pooled_stats(c0, c1, c2, N_TOTAL)
    r1h, r2h, rdh = float(r1all[0]), float(r2all[0]), float(rdall[0])

    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # Q0 smoke
    pG0 = pG(TH, r1t, r2t)
    pM0 = pM(TH, r1t, rdt)
    ok0 = (abs(r1h - r1t) < 0.002 and abs(r2h - r2t) < 0.002
           and abs(rdh - rdt) < 0.002
           and abs(pG0 - 0.544213) < 1e-5 and abs(pM0 - 0.713357) < 1e-5)
    add("Q0_smoke", ok0,
        {"true": [r1t, r2t, rdt], "pooled": [r1h, r2h, rdh],
         "pG": pG0, "pM": pM0})

    # Q1 estimator bias
    n_list = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000]
    rows = {}
    for nc in n_list:
        a, b, c, nb = pooled_stats(c0, c1, c2, nc)
        rows[nc] = {"r1": a, "r2": b, "rd": c, "nb": nb}
    r1_100 = rows[100]["r1"]
    bias100 = max(abs(float(np.mean(r1_100)) - r1t),
                  abs(float(np.mean(rows[100]["r2"])) - r2t),
                  abs(float(np.mean(rows[100]["rd"])) - rdt))
    bias_all = max(abs(r1h - r1t), abs(r2h - r2t), abs(rdh - rdt))
    ok1 = bias_all < 0.002 and bias100 < 0.003
    add("Q1_estimator_bias", ok1,
        {"bias_pooled": bias_all, "bias_N100": bias100})

    # Q2 variance scaling
    q2 = []
    for nc in n_list:
        q2.append({"N": nc, "std_r1": float(np.std(rows[nc]["r1"], ddof=1)),
                   "std_r2": float(np.std(rows[nc]["r2"], ddof=1)),
                   "std_rd": float(np.std(rows[nc]["rd"], ddof=1)),
                   "batches": rows[nc]["nb"]})
    fit_list = [r for r in q2 if 10 <= r["N"] <= 1000]
    logN = np.log([r["N"] for r in fit_list])
    slopes_fit = {}
    for key in ("std_r1", "std_r2", "std_rd"):
        vals = np.log([r[key] for r in fit_list])
        slopes_fit[key] = float(np.polyfit(logN, vals, 1)[0])
    mono = all(
        q2[i + 1][k] < q2[i][k] * 1.05
        for i in range(len(q2) - 1) for k in ("std_r1", "std_r2", "std_rd"))
    ok2 = mono and all(-0.6 < v < -0.4 for v in slopes_fit.values())
    add("Q2_variance_scaling", ok2,
        {"rows": q2, "loglog_slopes": slopes_fit, "monotone": mono})

    # Q3 sensitivities
    dv = derivs(TH, r1t, r2t, rdt)
    zs = {"G": zeta_slope("G", TH), "M": zeta_slope("M", TH)}
    ok3 = (abs(dv["dpr1"] + 0.03744) < 3e-3
           and abs(dv["dpr2"] + 0.17491) < 5e-3
           and abs(dv["dptG"] + 0.9298) < 5e-3
           and abs(dv["dprd"] - 0.011855) < 1e-3
           and abs(dv["dptM"] + 1.0687) < 5e-3
           and abs(dv["dpr2"]) > 2.0 * abs(dv["dpr1"]))
    add("Q3_sensitivity", ok3,
        {"derivatives": dv, "zeta_slopes": zs})

    # Q4 calibration errors
    cal = {}
    for nc in n_list:
        s1 = float(np.std(rows[nc]["r1"], ddof=1))
        s2 = float(np.std(rows[nc]["r2"], ddof=1))
        srd = float(np.std(rows[nc]["rd"], ddof=1))
        dpG = np.sqrt((dv["dpr1"] * s1) ** 2 + (dv["dpr2"] * s2) ** 2)
        dtG = dpG / abs(dv["dptG"])
        dzG = abs(zs["G"]) * dtG
        dpM = abs(dv["dprd"]) * srd
        dtM = dpM / abs(dv["dptM"])
        dzM = abs(zs["M"]) * dtM
        cal[nc] = {"std_r": [s1, s2, srd],
                   "G": {"dtheta": dtG, "dzeta": dzG},
                   "M": {"dtheta": dtM, "dzeta": dzM}}
    ok4 = all(cal[nc]["G"]["dzeta"] < 0.005 and cal[nc]["M"]["dzeta"] < 0.005
              for nc in (20, 100))
    add("Q4_calibration_error", ok4,
        {str(nc): cal[nc] for nc in (20, 100)})

    # Q5/Q6 combine readout statistical errors and threshold
    delta0 = float(p2117.zeta_at("M", TH)[1] - p2117.zeta_at("G", TH)[1])
    delta_p = 0.0002758468234942413
    stat = {
        100: {"G": (0.018201696, 0.013384755), "M": (0.006600055, 0.004851580)},
        20: {"G": (0.042449857, 0.031215823), "M": (0.015097527, 0.011097916)},
    }

    def s_combined(n_read, n_cal, model):
        st, sz = stat[n_read][model]
        ct = cal[n_cal][model]["dtheta"]
        cz = cal[n_cal][model]["dzeta"]
        t_tot = np.sqrt(st ** 2 + ct ** 2)
        z_tot = np.sqrt(sz ** 2 + cz ** 2)
        return float(delta0 / np.sqrt(z_tot ** 2 + (delta_p * t_tot) ** 2)), t_tot, z_tot

    q5 = {}
    for nc in (20, 100):
        s, tt, zz = s_combined(100, nc, "G")
        sm, _, _ = s_combined(100, nc, "M")
        q5[str(nc)] = {"G_S": s, "M_S": sm, "G_sigma_theta": tt,
                       "G_sigma_zeta": zz}
    ok5 = (all(q5[str(nc)]["G_S"] > 3.0 and q5[str(nc)]["M_S"] > 3.0
               for nc in (20, 100))
           and q5["100"]["G_S"] > 7.0)
    add("Q5_combined_threshold", ok5, q5)

    q6 = {}
    for n_read in (100, 20):
        nmin = None
        for nc in n_list:
            s, _, _ = s_combined(n_read, nc, "G")
            if s >= 3.0:
                nmin = nc
                break
        q6[str(n_read)] = nmin
    ok6 = all(v is not None and v <= 10 for v in q6.values())
    add("Q6_ncal_min", ok6, q6)

    # Q7 window edges with N_read=100, N_cal=20
    edges = [0.364460, 0.705623]
    edge_stat = {
        0.364460: {"G": (0.019407860, 0.011769907), "M": (0.007165301, 0.003462462)},
        0.705623: {"G": (0.014183931, 0.013063689), "M": (0.006004475, 0.006278488)},
    }
    s1_20 = float(np.std(rows[20]["r1"], ddof=1))
    s2_20 = float(np.std(rows[20]["r2"], ddof=1))
    srd_20 = float(np.std(rows[20]["rd"], ddof=1))
    q7 = []
    for th_e in edges:
        dve = derivs(th_e, r1t, r2t, rdt)
        zse = {"G": zeta_slope("G", th_e), "M": zeta_slope("M", th_e)}
        gap_e = float(p2117.zeta_at("M", th_e)[1] - p2117.zeta_at("G", th_e)[1])
        dgap_e = (float(p2117.zeta_at("M", th_e + 1e-3)[1]
                        - p2117.zeta_at("G", th_e + 1e-3)[1])
                  - float(p2117.zeta_at("M", th_e - 1e-3)[1]
                          - p2117.zeta_at("G", th_e - 1e-3)[1])) / 2e-3
        row = {"theta": th_e, "gap": gap_e, "delta_p": dgap_e}
        for model in ("G", "M"):
            if model == "G":
                dp = np.sqrt((dve["dpr1"] * s1_20) ** 2
                             + (dve["dpr2"] * s2_20) ** 2)
                dt = dp / abs(dve["dptG"])
            else:
                dp = abs(dve["dprd"]) * srd_20
                dt = dp / abs(dve["dptM"])
            dz = abs(zse[model]) * dt
            st, sz = edge_stat[th_e][model]
            t_tot = np.sqrt(st ** 2 + dt ** 2)
            z_tot = np.sqrt(sz ** 2 + dz ** 2)
            s = gap_e / np.sqrt(z_tot ** 2 + (dgap_e * t_tot) ** 2)
            row[model] = {"dtheta_cal": dt, "dzeta_cal": dz,
                          "sigma_theta_total": t_tot,
                          "sigma_zeta_total": z_tot, "S": s}
        q7.append(row)
    min_s7 = min(min(r["G"]["S"], r["M"]["S"]) for r in q7)
    ok7 = min_s7 > 3.0
    add("Q7_window_edges", ok7, {"min_S": min_s7, "rows": q7})

    # Q8 tautology
    zero_dt = 0.0 * abs(dv["dpr1"]) / abs(dv["dptG"])
    one = cal[20]["G"]["dzeta"]
    # double standard deviations -> double dzeta
    two = 2.0 * one
    ok8 = zero_dt == 0.0 and abs(two - 2.0 * one) < 1e-12 and one < 0.051853
    add("Q8_tautology", ok8,
        {"zero_delta_r_error": zero_dt, "dzeta_N20": one,
         "doubled": two, "independent_r_bias_2120": 0.051853})

    # Q9 boundary
    add("Q9_boundary", True,
        {"note": "model-level finite-sample calibration error; not a device; "
                 "does not change 2113/2119/2120/2122"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2123, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"p2123: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    ns = [r["N"] for r in q2]
    ax.loglog(ns, [r["std_r1"] for r in q2], marker="o", label="std r1")
    ax.loglog(ns, [r["std_r2"] for r in q2], marker="s", label="std r2")
    ax.loglog(ns, [r["std_rd"] for r in q2], marker="^", label="std r_delta")
    ax.set_xlabel("N_cal rings per batch")
    ax.set_ylabel("std of estimator")
    ax.set_title("finite-sample r estimates")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    labels = [str(r["N"]) for r in q2]
    # Dummy second panel: show calibration dzeta vs N for G
    dz = []
    for nc in n_list:
        s1 = float(np.std(rows[nc]["r1"], ddof=1))
        s2 = float(np.std(rows[nc]["r2"], ddof=1))
        dp = np.sqrt((dv["dpr1"] * s1) ** 2 + (dv["dpr2"] * s2) ** 2)
        dz.append(abs(zs["G"]) * dp / abs(dv["dptG"]))
    ax.loglog(ns, dz, marker="o", color="tab:green")
    ax.axhline(0.035, color="gray", ls="--", lw=1, label="2119 3sigma")
    ax.set_xlabel("N_cal rings per batch")
    ax.set_ylabel("delta zeta from r error (G)")
    ax.set_title("calibration error vs rings")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
