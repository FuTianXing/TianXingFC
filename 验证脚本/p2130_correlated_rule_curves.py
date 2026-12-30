# -*- coding: utf-8 -*-
"""p2130_correlated_rule_curves.py

Criterion 2130: plug the correlated phase-field handover combination laws of
criterion 2113 (g_G(theta;K), g_M(theta;K)) back into the bounded-source
steady-state equation of criterion 2096; compare with the iid proxy curves of
criterion 2117, construct G/M/S rule-selection bands, re-evaluate the G/M
discrimination threshold and N=100 margin, and close the 2119-2127 error
account.

Checks V0-V9.
"""

import json
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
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
import p2125_k_unknown_identifiability as p2125  # noqa: E402

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2130_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2130_correlated_rule_curves.png")

N = 64
ETA = 0.05
RTOL, ATOL = 1e-11, 1e-13
U0 = 1e-6
NGRID = 121
KGRID = [0.02, 0.05, 0.1, 0.2, 0.4]
THGRID = [0.3, 0.4, 0.5, 0.6, 0.7]

# 2127 protocol E inputs for G (registered readings)
SIG100, BIAS100 = 0.010327656203287044, 0.0009045818322543919
SIG20, BIAS20 = 0.021751811218269997, 0.003384479480921798
DELTA_IID = 0.105058
THRESH_IID = 0.035019


def make_g(K, ngrid=NGRID):
    d = p2113.derived(K, N, ETA)
    r1, r2, rd = d["r1"], d["r2"], d["rdelta"]
    e = np.linspace(0.001, 0.999, ngrid)
    th = 1.0 - e
    gG = np.array([p2113.g_corr(t_, r1, r2)[1] for t_ in th])
    gM = np.array([p2113.m_corr(t_, rd)[1] for t_ in th])
    return d, CubicSpline(e, gG), CubicSpline(e, gM)


def fixed_g(model):
    return lambda e: p2117.g_eps(e, model)


def integrate(gf, e0, Sig):
    v = Sig * float(gf(e0))

    def rhs(u, y):
        e, psi = y
        return [psi / (u * u),
                Sig * float(gf(float(np.clip(e, 0.001, 0.999)))) * u * u]

    sol = solve_ivp(rhs, [U0, 1.0],
                    [e0 + v * U0 ** 2 / 6.0, v * U0 ** 3 / 3.0],
                    method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        return None
    e1 = float(sol.y[0, -1])
    C = float(sol.y[1, -1])
    return 1.0 - e1 - C, C


def zeta_at_g(gf, theta0, Slo=1e-4, Shi=80.0):
    e0 = 1.0 - theta0
    Sg = np.geomspace(Slo, Shi, 40)
    vals = []
    for S in Sg:
        out = integrate(gf, e0, S)
        vals.append(np.nan if out is None else out[0])
    br = None
    for i in range(len(Sg) - 1):
        if (np.isfinite(vals[i]) and np.isfinite(vals[i + 1])
                and vals[i] * vals[i + 1] < 0):
            br = (Sg[i], Sg[i + 1])
            break
    if br is None:
        return None
    S = brentq(lambda S: integrate(gf, e0, S)[0], br[0], br[1],
               xtol=1e-12, rtol=1e-12, maxiter=80)
    res, C = integrate(gf, e0, S)
    return {"Sigma": float(S), "e0": e0, "theta0": theta0, "C": C,
            "zeta": float(3.0 * C / S), "residual": float(res)}


def main():
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # iid baselines
    iid = {}
    for m in ("S", "G", "M"):
        iid[m] = zeta_at_g(fixed_g(m), 0.5)["zeta"]

    # correlated g tables
    gtab = {}
    for K in KGRID:
        gtab[K] = make_g(K)
    # deterministic K=.1 g values
    d1 = p2113.derived(0.1, N, ETA)
    gGdet = float(p2125.pG(0.5, d1["r1"], d1["r2"]))
    gMdet = float(p2125.pM(0.5, d1["rdelta"]))
    gG_05 = float(gtab[0.1][1](0.5))
    gM_05 = float(gtab[0.1][2](0.5))
    ok0 = (abs(iid["S"] - 0.592266424) < 1e-5
           and abs(iid["G"] - 0.729735115) < 1e-5
           and abs(iid["M"] - 0.834343594) < 1e-5
           and abs(gGdet - gG_05) < 1e-3
           and abs(gMdet - gM_05) < 1e-3)
    add("V0_smoke", ok0,
        {"iid": iid, "gG_det": gGdet, "gG_grid": gG_05,
         "gM_det": gMdet, "gM_grid": gM_05})

    # K,theta grid of correlated zeta
    zc = {}
    for K in KGRID:
        gG, gM = gtab[K][1], gtab[K][2]
        for th0 in THGRID:
            zG = zeta_at_g(gG, th0)
            zM = zeta_at_g(gM, th0)
            zc[(K, th0)] = {"G": zG["zeta"], "M": zM["zeta"],
                            "resG": zG["residual"], "resM": zM["residual"]}
    # extra K=.1 points for slopes / max
    gG1, gM1 = gtab[0.1][1], gtab[0.1][2]
    extra = {}
    for th0 in (0.495, 0.505, 0.53, 0.535, 0.54, 0.55, 0.575, 0.65):
        extra[th0] = {"G": zeta_at_g(gG1, th0)["zeta"],
                      "M": zeta_at_g(gM1, th0)["zeta"]}
    zS = {"0.5": iid["S"]}
    zS["0.495"] = zeta_at_g(fixed_g("S"), 0.495)["zeta"]
    zS["0.505"] = zeta_at_g(fixed_g("S"), 0.505)["zeta"]

    # V1 iid proxy error
    zG_c = extra[0.5]["G"] if 0.5 in extra else zc[(0.1, 0.5)]["G"]
    zM_c = zc[(0.1, 0.5)]["M"]
    gapSG = zG_c - iid["S"]
    gapMG = zM_c - zG_c
    gapSG_iid = iid["G"] - iid["S"]
    gapMG_iid = iid["M"] - iid["G"]
    shifts = {"G": zG_c - iid["G"], "M": zM_c - iid["M"]}
    ok1 = (abs(zG_c - 0.661240) < 2e-3 and abs(zM_c - 0.833798) < 1e-3
           and abs(shifts["G"] + 0.06850) < 2e-3
           and abs(shifts["M"] + 0.00055) < 1e-3
           and abs(gapSG - 0.068974) < 2e-3
           and abs(gapMG - 0.172558) < 2e-3)
    add("V1_iid_proxy_error", ok1,
        {"zS": iid["S"], "zG_corr": zG_c, "zM_corr": zM_c,
         "zG_iid": iid["G"], "zM_iid": iid["M"],
         "shift_G": shifts["G"], "shift_M": shifts["M"],
         "gap_SG_corr": gapSG, "gap_MG_corr": gapMG,
         "gap_SG_iid": gapSG_iid, "gap_MG_iid": gapMG_iid})

    # V2 ordering and bands (S depends on theta0)
    zS_grid = {th0: zeta_at_g(fixed_g("S"), th0)["zeta"] for th0 in THGRID}
    order_ok = True
    for K in KGRID:
        for th0 in THGRID:
            z = zc[(K, th0)]
            if not (zS_grid[th0] < z["G"] < z["M"]):
                order_ok = False
    Gband = [zc[(K, 0.5)]["G"] for K in KGRID]
    Mband = [zc[(K, 0.5)]["M"] for K in KGRID]
    Gmin, Gmax = min(Gband), max(Gband)
    Mmin, Mmax = min(Mband), max(Mband)
    gap_S_G = Gmin - iid["S"]
    gap_G_M = Mmin - Gmax
    ok2 = (order_ok and gap_S_G > 0.05 and gap_G_M > 0.05)
    add("V2_ordering_bands", ok2,
        {"order_ok": order_ok, "S": iid["S"], "zS_grid": zS_grid,
         "Gband": Gband, "Mband": Mband, "Gmin": Gmin, "Gmax": Gmax,
         "Mmin": Mmin, "Mmax": Mmax, "gap_S_Gmin": gap_S_G,
         "gap_Gmax_Mmin": gap_G_M})

    # V3 proxy error magnitudes
    ratio_SG = gapSG_iid / gapSG
    ratio_MG = gapMG / gapMG_iid
    dist_iidG_to_G = min(abs(iid["G"] - Gmin), abs(iid["G"] - Gmax))
    # iid G above Gmax below Mmin
    iidG_in_gap = (Gmax < iid["G"] < Mmin)
    d_to_G = iid["G"] - Gmax
    d_to_M = Mmin - iid["G"]
    ok3 = (abs(shifts["G"]) > 0.010 and ratio_SG > 1.5 and ratio_MG > 1.4
           and iidG_in_gap and d_to_G > 0.05 and d_to_M > 0.05)
    add("V3_proxy_error_size", ok3,
        {"shift_G": shifts["G"], "ratio_gapSG_iid_over_corr": ratio_SG,
         "ratio_gapMG_corr_over_iid": ratio_MG,
         "iidG_in_forbidden_gap": bool(iidG_in_gap),
         "iidG_above_Gmax": float(d_to_G), "iidG_below_Mmin": float(d_to_M)})

    # V4 admissibility and selection criterion
    e = np.linspace(0.001, 0.999, 81)
    gvals = {}
    for name, idx in (("G", 1), ("M", 2)):
        g_e = np.array([float(gtab[0.1][idx](x)) for x in e])
        gvals[name] = {"g_e0.001": float(gtab[0.1][idx](0.001)),
                       "g_e0.999": float(gtab[0.1][idx](0.999)),
                       "min": float(np.min(g_e)),
                       "monotone_up_with_e": bool(np.all(np.diff(g_e) > -1e-6))}
    admissible = all(v["g_e0.001"] < 0.02 and abs(v["g_e0.999"] - 1.0) < 0.02
                     and v["min"] > 0 and v["monotone_up_with_e"]
                     for v in gvals.values())

    def classify(val):
        if val < 0.63:
            return "S"
        if Gmin <= val <= Gmax:
            return "G"
        if Mmin <= val <= Mmax:
            return "M"
        return "none"

    sel = {"S": classify(iid["S"]),
           "G_K01": classify(zG_c),
           "M_K01": classify(zM_c),
           "iid_G": classify(iid["G"]),
           "gap_point": classify(0.75)}
    ok4 = (admissible and sel["S"] == "S" and sel["G_K01"] == "G"
           and sel["M_K01"] == "M" and sel["iid_G"] == "none"
           and sel["gap_point"] == "none")
    add("V4_rule_selection", ok4,
        {"g_admissible": gvals, "selection": sel,
         "bands_at_theta05": {"S_point": iid["S"], "G_band": [Gmin, Gmax],
                              "M_band": [Mmin, Mmax]}})

    # V5 corrected G-M discrimination and threshold
    d_vals = {}
    for th0 in (0.5, 0.55, 0.575, 0.6, 0.65):
        if th0 in (0.5, 0.6):
            g0 = zc[(0.1, th0)]["G"]
            m0 = zc[(0.1, th0)]["M"]
        else:
            g0 = extra[th0]["G"]
            m0 = extra[th0]["M"]
        d_vals[th0] = m0 - g0
    peak_th = max(d_vals, key=lambda t: d_vals[t])
    delta_max = d_vals[peak_th]
    thr3 = delta_max / 3.0
    ok5 = (0.170 < delta_max < 0.180 and 0.54 <= peak_th <= 0.60
           and delta_max / DELTA_IID > 1.5
           and thr3 / THRESH_IID > 1.5
           and all(v > 0 for v in d_vals.values()))
    add("V5_corrected_G_M_threshold", ok5,
        {"delta_by_theta": {str(k): v for k, v in d_vals.items()},
         "peak_theta": peak_th, "delta_max": float(delta_max),
         "iid_delta_max": DELTA_IID,
         "ratio_delta": float(delta_max / DELTA_IID),
         "threshold_3sigma": float(thr3),
         "ratio_threshold": float(thr3 / THRESH_IID)})

    # V6 N=100/N=20 margin with corrected curves at theta0=.535
    h = 0.005
    zG535 = extra[0.535]["G"]
    zM535 = extra[0.535]["M"]
    dG = (extra[0.54]["G"] - extra[0.53]["G"]) / (2 * h)
    dM = (extra[0.54]["M"] - extra[0.53]["M"]) / (2 * h)
    d0 = zM535 - zG535
    dp = ((extra[0.54]["M"] - extra[0.54]["G"])
          - (extra[0.53]["M"] - extra[0.53]["G"])) / (2 * h)
    S100 = d0 / np.sqrt((dG * SIG100) ** 2 + (dG * BIAS100) ** 2
                        + (dp * SIG100) ** 2)
    S20 = d0 / np.sqrt((dG * SIG20) ** 2 + (dG * BIAS20) ** 2
                       + (dp * SIG20) ** 2)
    ok6 = (S100 > 15.0 and S20 > 7.0 and S100 > S20
           and abs(d0 - 0.174110) < 2e-3
           and abs(dG + 0.756774) < 5e-3 and abs(dM + 0.734325) < 5e-3)
    add("V6_N100_margin_recomputed", ok6,
        {"theta0": 0.535, "delta0": float(d0), "dzeta_G": float(dG),
         "dzeta_M": float(dM), "delta_prime": float(dp),
         "S_eff_G_100": float(S100), "S_eff_G_20": float(S20),
         "old_S_100": 13.78, "old_S_20": 6.49})

    # V7 S-G separability at theta0=.5
    zS5 = zS["0.5"]
    gap_SG = zc[(0.1, 0.5)]["G"] - zS5
    dSG = ((extra[0.505]["G"] - zS["0.505"])
           - (extra[0.495]["G"] - zS["0.495"])) / (2 * h)
    Ssg100 = gap_SG / np.sqrt((dG * SIG100) ** 2
                              + (dG * BIAS100) ** 2
                              + (dSG * SIG100) ** 2)
    Ssg20 = gap_SG / np.sqrt((dG * SIG20) ** 2
                             + (dG * BIAS20) ** 2
                             + (dSG * SIG20) ** 2)
    thr_SG = gap_SG / 3.0
    margin100 = thr_SG / (SIG100 * abs(dG))
    margin20 = thr_SG / (SIG20 * abs(dG))
    ok7 = (Ssg100 > 6.0 and Ssg20 > 3.0 and margin100 > 2.5 and margin20 > 1.2)
    add("V7_S_G_separability", ok7,
        {"gap_SG_theta05": float(gap_SG), "delta_prime_SG": float(dSG),
         "vertical_3sigma_threshold": float(thr_SG),
         "S_eff_100": float(Ssg100), "S_eff_20": float(Ssg20),
         "threshold_over_sigma_zeta_100": float(margin100),
         "threshold_over_sigma_zeta_20": float(margin20)})

    # V8 tautology: iid G substitution fails selection and changes threshold
    fail_iid = (classify(iid["G"]) == "none"
                and abs(DELTA_IID - delta_max) > 0.05
                and not (0.5 * THRESH_IID < thr3 < 1.5 * THRESH_IID))
    ok8 = fail_iid and ok4
    add("V8_tautology_iid_substitution", ok8,
        {"iid_G_class": classify(iid["G"]),
         "iid_delta_vs_corr": [DELTA_IID, float(delta_max)],
         "iid_threshold_vs_corr": [THRESH_IID, float(thr3)],
         "fail_when_iid_substituted": bool(fail_iid)})

    # V9 interpolation stability and closure boundary
    g161 = make_g(0.1, ngrid=161)
    zG161 = zeta_at_g(g161[1], 0.5)["zeta"]
    zM161 = zeta_at_g(g161[2], 0.5)["zeta"]
    knot_diff = max(abs(zG161 - zG_c), abs(zM161 - zM_c))
    ok9 = knot_diff < 2e-3
    add("V9_boundary_closure", ok9,
        {"knot_121_vs_161_diff": float(knot_diff),
         "closure": "2119-2127 error account closed: N=100 model-level "
                    "feasible; no new statistical round; correlated curves "
                    "are current discrimination口径",
         "boundary": "model-level Gaussian stationary correlated field; "
                     "fixed K across source; collision geometry for G/M event "
                     "definition not derived; no device; s0 stays particle line"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2130, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"p2130: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure: left zeta curves vs theta0 for S, iid G/M, correlated G/M K=.1;
    # right rule bands at theta0=.5 over K
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    ths = np.array(THGRID)
    ax.plot(ths, [p2117.zeta_at("S", t)[1] for t in ths], "k-", label="S")
    ax.plot(ths, [p2117.zeta_at("G", t)[1] for t in ths], "b--", label="G iid")
    ax.plot(ths, [p2117.zeta_at("M", t)[1] for t in ths], "r--", label="M iid")
    ax.plot(ths, [zc[(0.1, t)]["G"] for t in ths], "bo-", label="G corr K=.1")
    ax.plot(ths, [zc[(0.1, t)]["M"] for t in ths], "ro-", label="M corr K=.1")
    ax.set_xlabel("theta(0)")
    ax.set_ylabel("zeta")
    ax.set_title("bounded-source curves with correlated g")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.axhspan(Gmin, Gmax, color="tab:blue", alpha=0.25, label="G band")
    ax.axhspan(Mmin, Mmax, color="tab:red", alpha=0.25, label="M band")
    ax.axhline(iid["S"], color="k", ls=":", label="S point")
    ax.plot(KGRID, Gband, "bo-", label="G(K)")
    ax.plot(KGRID, Mband, "ro-", label="M(K)")
    ax.axhline(iid["G"], color="gray", ls="--", label="iid G (forbidden)")
    ax.set_xscale("log")
    ax.set_xlabel("K")
    ax.set_ylabel("zeta at theta(0)=0.5")
    ax.set_title("rule-selection bands")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
