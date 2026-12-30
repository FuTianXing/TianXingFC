# -*- coding: utf-8 -*-
"""p2125_k_unknown_identifiability.py

Criterion 2125: joint identifiability of K, theta and zeta when the coupling
scale K is unknown, from ring covariance ratios (r1, r2) and the handover
readout P. Fisher information, single-readout degeneracy direction, K drift
bias, and the N=100 margin under the full 2x2 covariance of (r1, r2).

Checks R0-R9.
"""

import json
import os
import sys
from itertools import product

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, multivariate_normal as mvn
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

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2125_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2125_k_identifiability.png")

N = 64
K0 = 0.1
ETA = 0.05
TH = 0.535
N_TOTAL = 50000
SEED = 2125
SEED_ALT = 2126
QMC_SEED = 20261221
HFAC = 5e-3
HK = 2e-3

# ---------------------------------------------------------------- deterministic
# readout integrals: pinned QMC seed and tight tolerance (p2123 used unseeded
# mvn.cdf, whose QMC jitter is ~1e-5 and wanders derivatives by ~1%).
def _mk_int(seed):
    def cdf(x, cov):
        return float(mvn.cdf(x, mean=[0.0] * len(x), cov=cov,
                             abseps=1e-9, releps=0.0, maxpts=400000,
                             rng=np.random.default_rng(seed)))

    def rect2(q, rho):
        cov = [[1.0, rho], [rho, 1.0]]
        return (cdf([q, q], cov) - cdf([-q, q], cov)
                - cdf([q, -q], cov) + cdf([-q, -q], cov))

    def rect3(q, r1, r2):
        cov = [[1.0, r1, r1], [r1, 1.0, r2], [r1, r2, 1.0]]
        tot = 0.0
        for s in product([1, -1], repeat=3):
            tot += s[0] * s[1] * s[2] * cdf([s[0] * q, s[1] * q, s[2] * q], cov)
        return float(tot)

    return rect2, rect3


R2_MAIN, R3_MAIN = _mk_int(QMC_SEED)
R2_S111, R3_S111 = _mk_int(111)
R2_S222, R3_S222 = _mk_int(222)


def pG(theta, r1, r2, rect2=None, rect3=None):
    rect2 = R2_MAIN if rect2 is None else rect2
    rect3 = R3_MAIN if rect3 is None else rect3
    q = brentq(lambda x: rect2(x, r1) - (1.0 - theta), 1e-7, 8.0)
    pb = rect3(q, r1, r2)
    return float(2.0 * (1.0 - theta) - pb)


def pM(theta, rd, rect2=None):
    rect2 = R2_MAIN if rect2 is None else rect2
    q = float(norm.ppf(1.0 - theta / 2.0))
    pb = rect2(q, rd)
    return float(2.0 * (1.0 - theta) - pb)


def der(theta, K, r1=None, r2=None, rd=None, h=HFAC):
    """dP/dtheta and dP/dr via central differences on deterministic integral."""
    if r1 is None:
        d = p2113.derived(K, N, ETA)
        r1, r2, rd = d["r1"], d["r2"], d["rdelta"]
    return {
        "dpr1": (pG(theta, r1 + h, r2) - pG(theta, r1 - h, r2)) / (2 * h),
        "dpr2": (pG(theta, r1, r2 + h) - pG(theta, r1, r2 - h)) / (2 * h),
        "dptG": (pG(theta + h, r1, r2) - pG(theta - h, r1, r2)) / (2 * h),
        "dprd": (pM(theta, rd + h) - pM(theta, rd - h)) / (2 * h),
        "dptM": (pM(theta + h, rd) - pM(theta - h, rd)) / (2 * h),
    }


def covs(x):
    c0 = np.mean(x * x, axis=1)
    c1 = np.mean(x * np.roll(x, 1, axis=1), axis=1)
    c2 = np.mean(x * np.roll(x, 2, axis=1), axis=1)
    return c0, c1, c2


def pooled(r1a, r2a, rda, nc):
    nb = len(r1a) // nc
    A = r1a[:nb * nc].reshape(nb, nc).mean(1)
    B = r2a[:nb * nc].reshape(nb, nc).mean(1)
    D = rda[:nb * nc].reshape(nb, nc).mean(1)
    return A, B, D


def batch_ratios(c0, c1, c2, nc):
    nb = len(c0) // nc
    C0 = c0[:nb * nc].reshape(nb, nc).mean(1)
    C1 = c1[:nb * nc].reshape(nb, nc).mean(1)
    C2 = c2[:nb * nc].reshape(nb, nc).mean(1)
    return C1 / C0, C2 / C0, (2 * C1 - C0 - C2) / (2 * (C0 - C1))


def main():
    rng = np.random.default_rng(SEED)
    d0 = p2113.derived(K0, N, ETA)
    r1t, r2t, rdt = d0["r1"], d0["r2"], d0["rdelta"]
    x = p2113.sample_field(N, K0, ETA, N_TOTAL, rng)
    c0, c1, c2 = covs(x)
    r1all, r2all, rdall = batch_ratios(c0, c1, c2, N_TOTAL)
    r1h, r2h, rdh = float(r1all[0]), float(r2all[0]), float(rdall[0])

    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # derivatives wrt K at K0 (smooth analytic covariances)
    dp = p2113.derived(K0 + 1e-4, N, ETA)
    dm = p2113.derived(K0 - 1e-4, N, ETA)
    dK = 2e-4
    dr1 = (dp["r1"] - dm["r1"]) / dK
    dr2 = (dp["r2"] - dm["r2"]) / dK
    drd = (dp["rdelta"] - dm["rdelta"]) / dK

    # R0 smoke
    pG0_seed = [pG(TH, r1t, r2t, R2_S111, R3_S111),
                pG(TH, r1t, r2t, R2_S222, R3_S222)]
    pG0 = pG(TH, r1t, r2t)
    pM0 = pM(TH, rdt)
    pG0_rep = pG(TH, r1t, r2t)
    ok0 = (abs(r1t - 0.8976816460482278) < 1e-12
           and abs(r2t - 0.8098293593425641) < 1e-12
           and abs(rdt + 0.07069145801997138) < 1e-12
           and abs(r1h - r1t) < 0.002 and abs(r2h - r2t) < 0.002
           and abs(rdh - rdt) < 0.002
           and abs(pG0 - 0.5442118) < 2e-5
           and abs(pM0 - 0.7133572) < 2e-5
           and abs(pG0_rep - pG0) < 1e-12
           and max(abs(v - pG0) for v in pG0_seed) < 1e-6)
    add("R0_smoke", ok0,
        {"true_r": [r1t, r2t, rdt], "pooled_r": [r1h, r2h, rdh],
         "pG": pG0, "pM": pM0, "pG_seeds": pG0_seed,
         "pG_repeat_diff": abs(pG0_rep - pG0)})

    # R1 K dependence and monotonicity
    klist = [0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.4]
    krows = []
    for kk in klist:
        dd = p2113.derived(kk, N, ETA)
        krows.append({"K": kk, "r1": dd["r1"], "r2": dd["r2"],
                      "rd": dd["rdelta"]})
    mono1 = all(krows[i + 1]["r1"] < krows[i]["r1"] for i in range(len(krows) - 1))
    mono2 = all(krows[i + 1]["r2"] < krows[i]["r2"] for i in range(len(krows) - 1))
    monod = all(krows[i + 1]["rd"] < krows[i]["rd"] for i in range(len(krows) - 1))
    slope_r2r1 = dr2 / dr1
    ok1 = (mono1 and mono2 and monod
           and abs(dr1 + 0.117915) < 0.05 * 0.117915
           and abs(dr2 + 0.093732) < 0.05 * 0.093732
           and abs(drd + 0.612922) < 0.05 * 0.612922
           and abs(slope_r2r1 - 0.7949) < 0.02)
    add("R1_K_monotone", ok1,
        {"rows": krows, "dr1_dK": dr1, "dr2_dK": dr2, "drd_dK": drd,
         "dr2_over_dr1": slope_r2r1,
         "monotone": [mono1, mono2, monod]})

    # R2 readout K sensitivity (chain rule) versus direct difference
    dv = der(TH, K0)
    dPKG = dv["dpr1"] * dr1 + dv["dpr2"] * dr2
    dPKM = dv["dprd"] * drd
    # direct three-point in K (small hK)
    dpG_dir = (pG(TH, p2113.derived(K0 + HK, N, ETA)["r1"],
                  p2113.derived(K0 + HK, N, ETA)["r2"])
               - pG(TH, p2113.derived(K0 - HK, N, ETA)["r1"],
                    p2113.derived(K0 - HK, N, ETA)["r2"])) / (2 * HK)
    dpM_dir = (pM(TH, p2113.derived(K0 + HK, N, ETA)["rdelta"])
               - pM(TH, p2113.derived(K0 - HK, N, ETA)["rdelta"])) / (2 * HK)
    alphaG = -dPKG / dv["dptG"]
    alphaM = -dPKM / dv["dptM"]
    ok2 = (abs(dPKG - dpG_dir) < 0.02 * abs(dPKG)
           and abs(dPKM - dpM_dir) < 0.02 * abs(dPKM)
           and abs(alphaG - 0.022363) < 0.05 * 0.022363
           and abs(alphaM + 0.006799) < 0.05 * 0.006799
           and abs(alphaG) > abs(alphaM))
    add("R2_readout_K_sensitivity", ok2,
        {"dPK_G_chain": dPKG, "dPK_G_direct": dpG_dir, "dPK_M_chain": dPKM,
         "dPK_M_direct": dpM_dir, "alpha_G": alphaG, "alpha_M": alphaM,
         "derivatives": dv})

    # R3 single-readout degeneracy: move along theta = theta0 + alpha*dK
    sigmaP = abs(dv["dptG"]) * 0.018201696
    deg = []
    for dKv in [0.02, 0.05, 0.1]:
        Ktrue = K0 + dKv
        dk = p2113.derived(Ktrue, N, ETA)
        p_along = pG(TH + alphaG * dKv, dk["r1"], dk["r2"])
        res = p_along - pG0
        lin = abs(dPKG * dKv)
        deg.append({"dK": dKv, "P_along": p_along, "residual": res,
                    "residual_over_sigmaP": res / sigmaP,
                    "linear_term": dPKG * dKv,
                    "residual_over_linear": abs(res) / lin})
    ok3 = (abs(deg[0]["residual"]) < 0.005 * sigmaP
           and abs(deg[1]["residual"]) < 0.005 * sigmaP
           and abs(deg[2]["residual"]) < 0.02 * sigmaP
           and abs(deg[2]["residual"]) < 0.2 * abs(deg[2]["linear_term"]))
    add("R3_single_readout_degeneracy", ok3,
        {"sigmaP": sigmaP, "alpha_G": alphaG, "rows": deg})

    # R4 covariance channel identifies K
    n_list = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    mcout = {}
    for nc in n_list:
        A, B, D = batch_ratios(c0, c1, c2, nc)
        C = np.cov(np.vstack([A, B]))
        sK_opt = float((np.array([dr1, dr2]) @ np.linalg.inv(C)
                        @ np.array([dr1, dr2])) ** -0.5)
        mcout[nc] = {
            "std_r1": float(np.std(A, ddof=1)),
            "std_r2": float(np.std(B, ddof=1)),
            "std_rd": float(np.std(D, ddof=1)),
            "corr_r1r2": float(np.corrcoef(A, B)[0, 1]),
            "cov_r": C.tolist(),
            "var_rd": float(np.var(D, ddof=1)),
            "sigmaK_G_opt": sK_opt,
            "sigmaK_r1only": float(np.std(A, ddof=1) / abs(dr1)),
            "sigmaK_r2only": float(np.std(B, ddof=1) / abs(dr2)),
            "sigmaK_M": float(np.std(D, ddof=1) / abs(drd)),
        }
    # protocol stability: second MC seed
    rng2 = np.random.default_rng(SEED_ALT)
    x2 = p2113.sample_field(N, K0, ETA, N_TOTAL, rng2)
    c0b, c1b, c2b = covs(x2)
    stab = {}
    for nc in (20, 100):
        A, B, D = batch_ratios(c0b, c1b, c2b, nc)
        Cb = np.cov(np.vstack([A, B]))
        sKb = float((np.array([dr1, dr2]) @ np.linalg.inv(Cb)
                     @ np.array([dr1, dr2])) ** -0.5)
        stab[nc] = {"sigmaK_G_opt": sKb,
                    "sigmaK_M": float(np.std(D, ddof=1) / abs(drd))}
    sK20, sK100 = mcout[20]["sigmaK_G_opt"], mcout[100]["sigmaK_G_opt"]
    ok4 = (sK20 < 0.7 * mcout[20]["sigmaK_r1only"]
           and sK100 < 0.7 * mcout[100]["sigmaK_r1only"]
           and 1.8 < sK20 / sK100 < 2.8
           and mcout[20]["corr_r1r2"] > 0.95
           and mcout[100]["corr_r1r2"] > 0.95
           and abs(mcout[20]["sigmaK_M"] - sK20) < 0.1 * sK20
           and abs(mcout[100]["sigmaK_M"] - sK100) < 0.1 * sK100
           and abs(stab[20]["sigmaK_G_opt"] / sK20 - 1.0) < 0.10
           and abs(stab[100]["sigmaK_G_opt"] / sK100 - 1.0) < 0.10)
    add("R4_covariance_identifies_K", ok4,
        {"rows": {str(k): mcout[k] for k in mcout},
         "stability_seed_alt": stab,
         "sigmaK_scale_ratio_20_100": sK20 / sK100})

    # R5 joint Fisher information (K, theta)
    stat = {
        100: {"G": (0.018201696, 0.013384755), "M": (0.006600055, 0.004851580)},
        20: {"G": (0.042449857, 0.031215823), "M": (0.015097527, 0.011097916)},
    }
    fisher = {}
    for nc in (20, 100):
        C = np.array(mcout[nc]["cov_r"])
        vrd = mcout[nc]["var_rd"]
        for model in ("G", "M"):
            pt = dv["dptG"] if model == "G" else dv["dptM"]
            st = stat[100][model][0]
            sigP = abs(pt) * st
            if model == "G":
                J = np.array([[dr1, 0.0], [dr2, 0.0], [dPKG, pt]])
                Cobs = np.zeros((3, 3))
                Cobs[:2, :2] = C
                Cobs[2, 2] = sigP ** 2
            else:
                J = np.array([[drd, 0.0], [dPKM, pt]])
                Cobs = np.diag([vrd, sigP ** 2])
            F = J.T @ np.linalg.inv(Cobs) @ J
            Fi = np.linalg.inv(F)
            ev = np.linalg.eigvalsh(F)
            fisher[f"{nc}_{model}"] = {
                "F": F.tolist(), "eig": ev.tolist(),
                "cond": float(ev[1] / ev[0]),
                "det": float(np.linalg.det(F)),
                "corr_K_theta": float(Fi[0, 1] / np.sqrt(Fi[0, 0] * Fi[1, 1])),
                "sigma_theta_fixed": float(st),
                "sigma_theta_joint": float(np.sqrt(Fi[1, 1])),
                "sigma_K_joint": float(np.sqrt(Fi[0, 0])),
                "sigmaP": sigP,
            }
    ok5 = True
    for nc in (20, 100):
        for model in ("G", "M"):
            r = fisher[f"{nc}_{model}"]
            ok5 = ok5 and r["eig"][0] > 0 and r["eig"][1] > 0 and r["det"] > 0
            ok5 = ok5 and abs(r["corr_K_theta"]) < 0.1
            ok5 = ok5 and (r["sigma_theta_joint"] / r["sigma_theta_fixed"] - 1) < 0.01
    ok5 = ok5 and fisher["100_G"]["cond"] < 2.0 and fisher["100_M"]["cond"] < 15.0
    ok5 = ok5 and fisher["20_G"]["cond"] < 10.0 and fisher["20_M"]["cond"] < 60.0
    add("R5_joint_fisher", ok5, fisher)

    # R6 full-covariance calibration error and N=100 margin
    delta0 = float(p2117.zeta_at("M", TH)[1] - p2117.zeta_at("G", TH)[1])
    delta_p = 0.0002758468234942413
    zsG = (p2117.zeta_at("G", TH + 1e-3)[1]
           - p2117.zeta_at("G", TH - 1e-3)[1]) / 2e-3
    zsM = (p2117.zeta_at("M", TH + 1e-3)[1]
           - p2117.zeta_at("M", TH - 1e-3)[1]) / 2e-3
    cal = {}
    for nc in (20, 100):
        C = np.array(mcout[nc]["cov_r"])
        vrd = mcout[nc]["var_rd"]
        for model in ("G", "M"):
            if model == "G":
                g = np.array([dv["dpr1"], dv["dpr2"]])
                varP = float(g @ C @ g)
                varDiag = float(np.sum((g ** 2) * np.diag(C)))
                pt, zs = dv["dptG"], zsG
            else:
                varP = float(dv["dprd"] ** 2 * vrd)
                varDiag = varP
                pt, zs = dv["dptM"], zsM
            dt = np.sqrt(varP) / abs(pt)
            dz = abs(zs) * dt
            dtd = np.sqrt(varDiag) / abs(pt)
            dzd = abs(zs) * dtd
            S = {}
            for nread in (100, 20):
                st, sz = stat[nread][model]
                tt = np.sqrt(st ** 2 + dt ** 2)
                zz = np.sqrt(sz ** 2 + dz ** 2)
                S[nread] = {"S": float(delta0 / np.sqrt(
                    zz ** 2 + (delta_p * tt) ** 2)),
                    "sigma_theta_total": float(tt),
                    "sigma_zeta_total": float(zz)}
            cal[f"{nc}_{model}"] = {
                "dtheta": float(dt), "dzeta": float(dz),
                "dzeta_diag_2123style": float(dzd),
                "increase_over_diag": float(dz / dzd),
                "dtheta_diag": float(dtd),
                "S": S,
            }
    ok6 = all(cal[k]["S"][100]["S"] > 3.0 and cal[k]["S"][20]["S"] > 3.0
              for k in cal)
    ok6 = ok6 and cal["100_G"]["S"][100]["S"] > 7.0
    ok6 = ok6 and all(cal[k]["dzeta"] < 0.005 for k in cal)
    ok6 = ok6 and all(1.05 < cal[k]["increase_over_diag"] < 1.20
                      for k in ("20_G", "100_G"))
    add("R6_full_cov_margin", ok6, cal)

    # R7 K drift bias (ignoring K), nonlinear check at |dK|=0.05
    drift = []
    for dKv in [0.02, 0.05, 0.1]:
        for sgn in (1, -1):
            dd = sgn * dKv
            if K0 + dd <= 0:
                continue
            dKt = p2113.derived(K0 + dd, N, ETA)
            # using nominal K=0.1 curve on a field with true K: delta_theta = -alpha dK
            dtG = -alphaG * dd
            dzG = zsG * dtG
            dtM = -alphaM * dd
            dzM = zsM * dtM
            drift.append({"dK": dd, "G_dtheta_lin": dtG, "G_dz_lin": dzG,
                          "M_dtheta_lin": dtM, "M_dzeta_lin": dzM})
    # nonlinear inversion at +0.02 (linearity check) and +0.05 (actual bias)
    nl = {}
    for model in ("G", "M"):
        for dKv in (0.02, 0.05):
            dKt = p2113.derived(K0 + dKv, N, ETA)
            if model == "G":
                target = pG(TH, dKt["r1"], dKt["r2"])
                th_hat = brentq(lambda t: pG(t, r1t, r2t) - target,
                                TH - 0.05, TH + 0.05)
                pred = -alphaG * dKv
                zsv = zsG
            else:
                target = pM(TH, dKt["rdelta"])
                th_hat = brentq(lambda t: pM(t, rdt) - target,
                                TH - 0.05, TH + 0.05)
                pred = -alphaM * dKv
                zsv = zsM
            nl[f"{model}_{dKv}"] = {
                "dtheta_nonlinear": float(th_hat - TH),
                "dtheta_linear": float(pred),
                "dzeta_nonlinear": float(abs(zsv) * abs(th_hat - TH)),
                "rel_diff": float(abs((th_hat - TH) - pred) / abs(pred))}
    drift_to_thr = 0.035 / (abs(zsG) * abs(alphaG))
    sK100 = fisher["100_G"]["sigma_K_joint"]
    ok7 = (abs(drift[2]["G_dz_lin"]) < 0.05 * 0.035
           and abs(drift[2]["M_dzeta_lin"]) < 0.05 * 0.035
           and nl["G_0.05"]["dzeta_nonlinear"] < 0.05 * 0.035
           and nl["M_0.05"]["dzeta_nonlinear"] < 0.05 * 0.035
           and drift_to_thr > 1.0
           and 2.0 < 0.05 / sK100 < 3.0
           and nl["G_0.02"]["rel_diff"] < 0.10 and nl["M_0.02"]["rel_diff"] < 0.20
           and nl["G_0.05"]["dtheta_nonlinear"] < 0 and nl["M_0.05"]["dtheta_nonlinear"] > 0)
    add("R7_K_drift_bias", ok7,
        {"rows": drift, "nonlinear": nl,
         "drift_for_0.035_threshold": float(drift_to_thr),
         "drift_0.05_over_sigmaK_N100": float(0.05 / sK100),
         "three_sigma_K_N100": float(3 * sK100)})

    # R8 window edges with N_read=100, N_cal=20, full covariance
    edges = [0.364460, 0.705623]
    edge_stat = {
        0.364460: {"G": (0.019407860, 0.011769907), "M": (0.007165301, 0.003462462)},
        0.705623: {"G": (0.014183931, 0.013063689), "M": (0.006004475, 0.006278488)},
    }
    C20 = np.array(mcout[20]["cov_r"])
    vrd20 = mcout[20]["var_rd"]
    erows = []
    for th_e in edges:
        dve = der(th_e, K0)
        pktG = dve["dpr1"] * dr1 + dve["dpr2"] * dr2
        pktM = dve["dprd"] * drd
        gap = float(p2117.zeta_at("M", th_e)[1] - p2117.zeta_at("G", th_e)[1])
        dgap = ((float(p2117.zeta_at("M", th_e + 1e-3)[1])
                 - float(p2117.zeta_at("G", th_e + 1e-3)[1]))
                - (float(p2117.zeta_at("M", th_e - 1e-3)[1])
                   - float(p2117.zeta_at("G", th_e - 1e-3)[1]))) / 2e-3
        zsGe = (p2117.zeta_at("G", th_e + 1e-3)[1]
                - p2117.zeta_at("G", th_e - 1e-3)[1]) / 2e-3
        zsMe = (p2117.zeta_at("M", th_e + 1e-3)[1]
                - p2117.zeta_at("M", th_e - 1e-3)[1]) / 2e-3
        row = {"theta": th_e, "gap": gap, "delta_p": dgap,
               "alpha_G_edge": float(-pktG / dve["dptG"]),
               "alpha_M_edge": float(-pktM / dve["dptM"])}
        for model in ("G", "M"):
            if model == "G":
                g = np.array([dve["dpr1"], dve["dpr2"]])
                varP = float(g @ C20 @ g)
                pt, zs = dve["dptG"], zsGe
            else:
                varP = float(dve["dprd"] ** 2 * vrd20)
                pt, zs = dve["dptM"], zsMe
            dt = np.sqrt(varP) / abs(pt)
            dz = abs(zs) * dt
            st, sz = edge_stat[th_e][model]
            tt = np.sqrt(st ** 2 + dt ** 2)
            zz = np.sqrt(sz ** 2 + dz ** 2)
            row[model] = {"dtheta_cal": float(dt), "dzeta_cal": float(dz),
                          "S": float(gap / np.sqrt(zz ** 2 + (delta_p * tt) ** 2))}
        erows.append(row)
    minS8 = min(min(r["G"]["S"], r["M"]["S"]) for r in erows)
    ok8 = minS8 > 6.0 and all(r["G"]["S"] > 3 and r["M"]["S"] > 3 for r in erows)
    add("R8_window_edges", ok8, {"min_S": float(minS8), "rows": erows})

    # R9 tautology controls and boundary
    sigP100 = fisher["100_G"]["sigmaP"]
    # (a) zero K-sensitivity of r: rows of J for r are zero
    J0 = np.array([[0.0, 0.0], [0.0, 0.0], [dPKG, dv["dptG"]]])
    Cobs0 = np.zeros((3, 3))
    Cobs0[:2, :2] = np.array(mcout[100]["cov_r"])
    Cobs0[2, 2] = sigP100 ** 2
    F0 = J0.T @ np.linalg.inv(Cobs0) @ J0
    det0 = float(np.linalg.det(F0))
    # (b) no covariance channel: P only -> rank 1
    J1 = np.array([[dPKG, dv["dptG"]]])
    F1 = J1.T @ J1 / sigP100 ** 2
    det1 = float(np.linalg.det(F1))
    tr1 = float(np.trace(F1))
    # (c) eta nuisance decouples from ratios
    d_a = p2113.derived(K0, N, 0.01)
    d_b = p2113.derived(K0, N, 0.1)
    eta_decouple = max(abs(d_a["r1"] - d_b["r1"]),
                       abs(d_a["r2"] - d_b["r2"]),
                       abs(d_a["rdelta"] - d_b["rdelta"]))
    ok9 = (abs(det0) < 1e-9 and abs(det1) < 1e-9 * tr1 ** 2
           and eta_decouple < 1e-12)
    add("R9_tautology_boundary", ok9,
        {"det_zero_K_sensitivity": det0,
         "det_P_only_over_trace2": det1 / tr1 ** 2,
         "eta_ratio_change": eta_decouple,
         "note": "model-level joint identifiability; K constant per batch; "
                 "does not change 2113/2119/2120/2122/2123 readings"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2125, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"p2125: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure: left sigma_K vs N_cal; right drift bias vs |dK|
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    ns = n_list
    ax.loglog(ns, [mcout[n]["sigmaK_G_opt"] for n in ns], marker="o",
              label="G joint (r1,r2)")
    ax.loglog(ns, [mcout[n]["sigmaK_r1only"] for n in ns], marker="s",
              label="G r1 only")
    ax.loglog(ns, [mcout[n]["sigmaK_M"] for n in ns], marker="^",
              label="M (r_delta)")
    ax.set_xlabel("N_cal rings per batch")
    ax.set_ylabel("sigma_K")
    ax.set_title("sigma_K vs rings")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax = axes[1]
    dk_grid = np.linspace(0.0, 0.4, 41)
    ax.plot(dk_grid, [abs(zsG * alphaG) * d for d in dk_grid], label="G |dzeta|")
    ax.plot(dk_grid, [abs(zsM * alphaM) * d for d in dk_grid], label="M |dzeta|")
    ax.axhline(0.035, color="gray", ls="--", lw=1, label="2119 3sigma threshold")
    ax.axvline(0.05, color="tab:red", ls=":", lw=1, label="drift 0.05")
    ax.set_xlabel("|K drift| (nominal calibration)")
    ax.set_ylabel("|delta zeta|")
    ax.set_title("K drift bias")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
