# -*- coding: utf-8 -*-
"""p2127_same_batch_end_to_end.py

Criterion 2127: same-batch end-to-end joint estimation on one set of rings.
Measures the cross-covariance between r_hat and P_hat, compares full
Fisher with the block-diagonal assumption of criterion 2125, evaluates the
self-normalized adaptive threshold protocol E and the oracle fixed-threshold
control protocol O, and adds an intra-batch linear K ramp.

Checks T0-T9.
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
import p2120_phasefield_readout_errors as p2120  # noqa: E402
import p2125_k_unknown_identifiability as p2125  # noqa: E402

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2127_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2127_same_batch_end_to_end.png")

N = 64
K0 = 0.1
ETA = 0.05
TH = 0.535
NTOT = 100000
SEED = 2127
HFAC = 5e-3
HQ = 2e-3


def qG(theta, r1v):
    return float(brentq(lambda x: p2125.R2_MAIN(x, r1v) - (1.0 - theta),
                        1e-7, 8.0, xtol=1e-12))


def q_taylor(theta, rc):
    q0 = qG(theta, rc)
    qp = qG(theta, rc + HQ)
    qm = qG(theta, rc - HQ)
    return q0, (qp - qm) / (2 * HQ), (qp - 2 * q0 + qm) / HQ ** 2


def model_derivs(theta, r1t, r2t, rdt, hess=False):
    d = {}
    p0 = p2125.pG(theta, r1t, r2t)
    pm0 = p2125.pM(theta, rdt)
    h = HFAC
    g1 = (p2125.pG(theta, r1t + h, r2t) - p2125.pG(theta, r1t - h, r2t)) / (2 * h)
    g2 = (p2125.pG(theta, r1t, r2t + h) - p2125.pG(theta, r1t, r2t - h)) / (2 * h)
    dptG = (p2125.pG(theta + h, r1t, r2t) - p2125.pG(theta - h, r1t, r2t)) / (2 * h)
    gm = (p2125.pM(theta, rdt + h) - p2125.pM(theta, rdt - h)) / (2 * h)
    dptM = (p2125.pM(theta + h, rdt) - p2125.pM(theta - h, rdt)) / (2 * h)
    H11 = H22 = H12 = Hm = 0.0
    if hess:
        H11 = (p2125.pG(theta, r1t + h, r2t) - 2 * p0
               + p2125.pG(theta, r1t - h, r2t)) / h ** 2
        H22 = (p2125.pG(theta, r1t, r2t + h) - 2 * p0
               + p2125.pG(theta, r1t, r2t - h)) / h ** 2
        H12 = (p2125.pG(theta, r1t + h, r2t + h)
               - p2125.pG(theta, r1t + h, r2t - h)
               - p2125.pG(theta, r1t - h, r2t + h)
               + p2125.pG(theta, r1t - h, r2t - h)) / (4 * h ** 2)
        Hm = (p2125.pM(theta, rdt + h) - 2 * pm0
              + p2125.pM(theta, rdt - h)) / h ** 2
    d.update({"theta": theta, "PG0": p0, "PM0": pm0, "g1": g1, "g2": g2,
              "dptG": dptG, "gm": gm, "dptM": dptM,
              "H11": H11, "H22": H22, "H12": H12, "Hm": Hm,
              "r1t": r1t, "r2t": r2t, "rdt": rdt,
              "qM": float(norm.ppf(1.0 - theta / 2.0))})
    return d


def pG_tay(par, r1v, r2v):
    a = r1v - par["r1t"]
    b = r2v - par["r2t"]
    return (par["PG0"] + par["g1"] * a + par["g2"] * b
            + 0.5 * (par["H11"] * a * a + 2 * par["H12"] * a * b
                     + par["H22"] * b * b))


def pM_tay(par, rdv):
    a = rdv - par["rdt"]
    return par["PM0"] + par["gm"] * a + 0.5 * par["Hm"] * a * a


def make_par(der, qc, rc):
    par = dict(der)
    par["q0"], par["q1"], par["q2"] = q_taylor(der["theta"], rc)
    return par


def adaptive_batches(x, c0, c1, c2, nb, par, want_m=True):
    nb_tot = len(x) // nb
    rows = []
    q0, q1, q2 = par["q0"], par["q1"], par["q2"]
    r1t = par["r1t"]
    qM = par["qM"]
    for b in range(nb_tot):
        sl = slice(b * nb, (b + 1) * nb)
        C0 = c0[sl].mean()
        C1 = c1[sl].mean()
        C2 = c2[sl].mean()
        r1 = C1 / C0
        r2 = C2 / C0
        rd = (2 * C1 - C0 - C2) / (2 * (C0 - C1))
        xb = x[sl]
        q_use = q0 + q1 * (r1 - r1t) + 0.5 * q2 * (r1 - r1t) ** 2
        ok = np.abs(xb) <= q_use * np.sqrt(C0)
        left = ok & np.roll(ok, 1, axis=1)
        right = ok & np.roll(ok, -1, axis=1)
        pG = float((left | right).mean())
        thG = par["theta"] + (pG_tay(par, r1, r2) - pG) / abs(par["dptG"])
        if not want_m:
            rows.append((r1, r2, rd, pG, np.nan, thG, np.nan))
            continue
        qrawM = qM * np.sqrt(2 * C0 * (1 - r1))
        dl = np.abs(xb - np.roll(xb, 1, axis=1)) <= qrawM
        dr = np.abs(np.roll(xb, -1, axis=1) - xb) <= qrawM
        pM = float((dl | dr).mean())
        thM = par["theta"] + (pM_tay(par, rd) - pM) / abs(par["dptM"])
        rows.append((r1, r2, rd, pG, pM, thG, thM))
    return np.array(rows)


def fixed_batches(rgG, rgM, c0, c1, c2, nb, par):
    nb_tot = len(c0) // nb
    rows = []
    for b in range(nb_tot):
        sl = slice(b * nb, (b + 1) * nb)
        C0 = c0[sl].mean()
        C1 = c1[sl].mean()
        C2 = c2[sl].mean()
        r1 = C1 / C0
        r2 = C2 / C0
        rd = (2 * C1 - C0 - C2) / (2 * (C0 - C1))
        pG = float(rgG[sl].mean())
        pM = float(rgM[sl].mean())
        thG = par["theta"] + (pG_tay(par, r1, r2) - pG) / abs(par["dptG"])
        thM = par["theta"] + (pM_tay(par, rd) - pM) / abs(par["dptM"])
        rows.append((r1, r2, rd, pG, pM, thG, thM))
    return np.array(rows)


def ramp_batches(nb, dK, nbatch, nq=4, seed=2127):
    rng = np.random.default_rng(seed)
    counts = [nb // nq + (1 if k < nb % nq else 0) for k in range(nq)]
    levels = K0 + dK * (2 * (np.arange(nq) + 0.5) / nq - 1)
    blocks = [p2113.sample_field(N, levels[k], ETA, nbatch * counts[k], rng)
              for k in range(nq)]
    rows = []
    for b in range(nbatch):
        xs = [blocks[k][b * counts[k]:(b + 1) * counts[k]] for k in range(nq)]
        xx = np.vstack(xs)
        c0 = np.mean(xx * xx, axis=1)
        c1 = np.mean(xx * np.roll(xx, 1, axis=1), axis=1)
        c2 = np.mean(xx * np.roll(xx, 2, axis=1), axis=1)
        rows.append(adaptive_batches(xx, c0, c1, c2, len(xx), PAR)[0])
    return np.array(rows)


def fisher_stats(A, ix, J, cols=None):
    C = np.cov(A[:, ix].T)
    if C.ndim == 0:
        C = C.reshape(1, 1)
    Ci = np.linalg.inv(C)
    F = J.T @ Ci @ J
    Fi = np.linalg.inv(F)
    ev = np.linalg.eigvalsh(F)
    out = {"C": C.tolist(), "F": F.tolist(), "eig": ev.tolist(),
           "cond": float(ev[1] / ev[0]), "det": float(np.linalg.det(F)),
           "sigma_K": float(np.sqrt(Fi[0, 0])),
           "sigma_theta": float(np.sqrt(Fi[1, 1])),
           "corr_K_theta": float(Fi[0, 1] / np.sqrt(Fi[0, 0] * Fi[1, 1]))}
    Cb = np.zeros_like(C)
    nr = C.shape[0] - 1
    Cb[:nr, :nr] = C[:nr, :nr]
    Cb[nr, nr] = C[nr, nr]
    Fb = J.T @ np.linalg.inv(Cb) @ J
    Fbi = np.linalg.inv(Fb)
    evb = np.linalg.eigvalsh(Fb)
    out["block"] = {"F": Fb.tolist(), "cond": float(evb[1] / evb[0]),
                    "sigma_K": float(np.sqrt(Fbi[0, 0])),
                    "sigma_theta": float(np.sqrt(Fbi[1, 1])),
                    "corr_K_theta": float(Fbi[0, 1]
                                          / np.sqrt(Fbi[0, 0] * Fbi[1, 1]))}
    return out


def seff(std_th, bias_th, zs, delta0, delta_p):
    return float(delta0 / np.sqrt((zs * std_th) ** 2 + (zs * bias_th) ** 2
                                  + (delta_p * std_th) ** 2))


def main():
    # ---------------- deterministic model derivatives
    d0 = p2113.derived(K0, N, ETA)
    r1t, r2t, rdt = d0["r1"], d0["r2"], d0["rdelta"]
    der0 = model_derivs(TH, r1t, r2t, rdt, hess=True)
    global PAR
    PAR = make_par(der0, None, r1t)
    # K derivatives
    hk = 1e-4
    dp = p2113.derived(K0 + hk, N, ETA)
    dm = p2113.derived(K0 - hk, N, ETA)
    dr1K = (dp["r1"] - dm["r1"]) / (2 * hk)
    dr2K = (dp["r2"] - dm["r2"]) / (2 * hk)
    drdK = (dp["rdelta"] - dm["rdelta"]) / (2 * hk)
    dPKG = der0["g1"] * dr1K + der0["g2"] * dr2K
    dPKM = der0["gm"] * drdK
    JG = np.array([[dr1K, 0.0], [dr2K, 0.0], [dPKG, der0["dptG"]]])
    JM = np.array([[drdK, 0.0], [dPKM, der0["dptM"]]])

    # zeta
    th = TH
    hz = 1e-3
    zsG = (p2117.zeta_at("G", th + hz)[1] - p2117.zeta_at("G", th - hz)[1]) / (2 * hz)
    zsM = (p2117.zeta_at("M", th + hz)[1] - p2117.zeta_at("M", th - hz)[1]) / (2 * hz)
    delta0 = float(p2117.zeta_at("M", th)[1] - p2117.zeta_at("G", th)[1])
    delta_p = 0.0002758468234942413

    # ---------------- sample fields
    rng = np.random.default_rng(SEED)
    x = p2113.sample_field(N, K0, ETA, NTOT, rng)
    c0 = np.mean(x * x, axis=1)
    c1 = np.mean(x * np.roll(x, 1, axis=1), axis=1)
    c2 = np.mean(x * np.roll(x, 2, axis=1), axis=1)
    rgG = p2120.ring_p_atleast(x, TH, "G", d0)
    rgM = p2120.ring_p_atleast(x, TH, "M", d0)
    pooled = {"r1": float(c1.mean() / c0.mean()),
              "r2": float(c2.mean() / c0.mean()),
              "rd": float((2 * c1.mean() - c0.mean() - c2.mean())
                          / (2 * (c0.mean() - c1.mean())))}

    # protocol E constant K rows
    A100 = adaptive_batches(x, c0, c1, c2, 100, PAR)
    A20 = adaptive_batches(x, c0, c1, c2, 20, PAR)
    # protocol O oracle threshold rows
    O100 = fixed_batches(rgG, rgM, c0, c1, c2, 100, PAR)
    O20 = fixed_batches(rgG, rgM, c0, c1, c2, 20, PAR)

    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # T0 smoke
    p_g_emp = float(np.mean(rgG))
    p_m_emp = float(np.mean(rgM))
    ok0 = (abs(pooled["r1"] - r1t) < 0.002 and abs(pooled["r2"] - r2t) < 0.002
           and abs(pooled["rd"] - rdt) < 0.002
           and abs(der0["PG0"] - 0.5442105) < 2e-5
           and abs(der0["PM0"] - 0.7133572) < 2e-5
           and abs(p_g_emp - der0["PG0"]) < 0.003
           and abs(p_m_emp - der0["PM0"]) < 0.003
           and abs(A100[:, 3].mean() - der0["PG0"]) < 0.002
           and abs(A100[:, 4].mean() - der0["PM0"]) < 0.002
           and abs(der0["g1"] + 0.0371877) < 0.05 * 0.0371877
           and abs(der0["g2"] + 0.175063) < 0.05 * 0.175063
           and abs(der0["dptG"] + 0.929820) < 0.05 * 0.929820)
    add("T0_smoke", ok0,
        {"pooled": pooled, "PG0": der0["PG0"], "PM0": der0["PM0"],
         "emp_fixed_G": p_g_emp, "emp_fixed_M": p_m_emp,
         "adapt_G": float(A100[:, 3].mean()),
         "adapt_M": float(A100[:, 4].mean()),
         "derivs": {k: der0[k] for k in ("g1", "g2", "dptG", "gm", "dptM")}})

    # T1 cross covariance
    cE100 = {"corr_r1_pG": float(np.corrcoef(A100[:, 0], A100[:, 3])[0, 1]),
             "corr_r2_pG": float(np.corrcoef(A100[:, 1], A100[:, 3])[0, 1]),
             "corr_rd_pM": float(np.corrcoef(A100[:, 2], A100[:, 4])[0, 1]),
             "corr_r1_pM": float(np.corrcoef(A100[:, 0], A100[:, 4])[0, 1]),
             "batch_N": 100, "batches": len(A100)}
    cE20 = {"corr_r1_pG": float(np.corrcoef(A20[:, 0], A20[:, 3])[0, 1]),
            "corr_r2_pG": float(np.corrcoef(A20[:, 1], A20[:, 3])[0, 1]),
            "corr_rd_pM": float(np.corrcoef(A20[:, 2], A20[:, 4])[0, 1]),
            "corr_r1_pM": float(np.corrcoef(A20[:, 0], A20[:, 4])[0, 1]),
            "batch_N": 20, "batches": len(A20)}
    cO100 = {"corr_r1_pG": float(np.corrcoef(O100[:, 0], O100[:, 3])[0, 1]),
             "corr_r2_pG": float(np.corrcoef(O100[:, 1], O100[:, 3])[0, 1]),
             "corr_rd_pM": float(np.corrcoef(O100[:, 2], O100[:, 4])[0, 1]),
             "corr_r1_pM": float(np.corrcoef(O100[:, 0], O100[:, 4])[0, 1]),
             "batch_N": 100, "batches": len(O100)}
    ok1 = (abs(cE100["corr_r1_pG"]) > 0.15 and abs(cE20["corr_r1_pG"]) > 0.15
           and abs(cE100["corr_rd_pM"]) < 0.10 and abs(cE20["corr_rd_pM"]) < 0.10
           and cO100["corr_r1_pG"] < -0.5)
    add("T1_cross_covariance", ok1,
        {"E100": cE100, "E20": cE20, "O100": cO100})

    # T2 same-batch Fisher vs block
    fE100G = fisher_stats(A100, [0, 1, 3], JG)
    fE20G = fisher_stats(A20, [0, 1, 3], JG)
    fE100M = fisher_stats(A100, [2, 4], JM)
    fE20M = fisher_stats(A20, [2, 4], JM)
    fO100G = fisher_stats(O100, [0, 1, 3], JG)
    ok2 = True
    for f in (fE100G, fE20G, fE100M, fE20M):
        ok2 = ok2 and f["eig"][0] > 0 and f["det"] > 0
    ok2 = (ok2 and fE100G["cond"] < 10.0 and fE100M["cond"] < 20.0
           and fE100G["sigma_theta"] < 0.98 * fE100G["block"]["sigma_theta"]
           and fE20G["sigma_theta"] < 0.98 * fE20G["block"]["sigma_theta"]
           and abs(fE100M["sigma_theta"] / fE100M["block"]["sigma_theta"] - 1) < 0.02
           and abs(fE100G["sigma_K"] / 0.020729 - 1) < 0.10
           and abs(fE20G["sigma_K"] / 0.047791 - 1) < 0.10
           and abs(fE100G["corr_K_theta"]) < 0.2
           and abs(fE20G["corr_K_theta"]) < 0.2
           and fO100G["sigma_theta"] < 0.8 * fO100G["block"]["sigma_theta"])
    add("T2_same_batch_fisher", ok2,
        {"E100G": fE100G, "E20G": fE20G, "E100M": fE100M, "E20M": fE20M,
         "O100G": fO100G})

    # T3 protocol E bias and margin at constant K
    t3 = {}
    for nc, A in (("20", A20), ("100", A100)):
        for model, col, zs in (("G", 5, zsG), ("M", 6, zsM)):
            tv = A[:, col]
            st = float(tv.std(ddof=1))
            bs = float(tv.mean() - TH)
            t3[f"{nc}_{model}"] = {"bias": bs, "std": st,
                                   "S_eff": seff(st, bs, zs, delta0, delta_p)}
    ok3 = (abs(t3["20_G"]["bias"]) < 0.004 and abs(t3["20_M"]["bias"]) < 0.004
           and abs(t3["100_G"]["bias"]) < 0.0015 and abs(t3["100_M"]["bias"]) < 0.0015
           and t3["100_G"]["S_eff"] > 12.0 and t3["20_G"]["S_eff"] > 5.5
           and t3["100_M"]["S_eff"] > 20.0 and t3["20_M"]["S_eff"] > 9.0)
    add("T3_end_to_end_margin", ok3, t3)

    # T4 oracle fixed threshold control
    t4 = {}
    for nc, A in (("20", O20), ("100", O100)):
        for model, col, zs in (("G", 5, zsG), ("M", 6, zsM)):
            tv = A[:, col]
            st = float(tv.std(ddof=1))
            bs = float(tv.mean() - TH)
            t4[f"{nc}_{model}"] = {"bias": bs, "std": st,
                                   "S_eff": seff(st, bs, zs, delta0, delta_p)}
    ok4 = (t4["100_G"]["S_eff"] > 7.5 and t4["100_M"]["S_eff"] > 19.0
           and t4["20_G"]["S_eff"] > 3.5 and t4["20_M"]["S_eff"] > 8.5)
    add("T4_oracle_control", ok4, t4)

    # T5 intra-batch K ramp
    t5 = {}
    for dK, nbz in ((0.02, 1200), (0.05, 1200)):
        R = ramp_batches(100, dK, nbz, nq=4, seed=SEED)
        row = {}
        for model, col, zs in (("G", 5, zsG), ("M", 6, zsM)):
            tv = R[:, col]
            st = float(tv.std(ddof=1))
            bs = float(tv.mean() - TH)
            row[model] = {"bias": bs, "std": st,
                          "bias_zeta": float(zs * bs),
                          "S_eff": seff(st, bs, zs, delta0, delta_p)}
        row["r1_mean"] = float(R[:, 0].mean())
        row["pG_mean"] = float(R[:, 3].mean())
        row["pM_mean"] = float(R[:, 4].mean())
        t5[f"{dK}"] = row
    # quantization check 4 vs 8 at dK=0.05, N_b=96
    R4 = ramp_batches(96, 0.05, 800, nq=4, seed=SEED + 5)
    R8 = ramp_batches(96, 0.05, 800, nq=8, seed=SEED + 5)
    q4 = float(R4[:, 5].mean() - TH)
    q8 = float(R8[:, 5].mean() - TH)
    qdiff = abs(q4 - q8) / max(abs(q8), 1e-9)
    t5["quantization"] = {"bias_nq4": q4, "bias_nq8": q8,
                          "rel_diff": float(qdiff)}
    ok5 = (abs(t5["0.02"]["G"]["bias"]) < 0.002
           and abs(t5["0.02"]["M"]["bias"]) < 0.002
           and t5["0.02"]["G"]["S_eff"] > 12.0
           and abs(t5["0.05"]["G"]["bias"] - (-0.012)) < 0.004
           and abs(t5["0.05"]["G"]["bias_zeta"]) < 0.02
           and t5["0.05"]["G"]["S_eff"] > 6.0
           and t5["0.05"]["M"]["S_eff"] > 10.0
           and t5["0.02"]["G"]["S_eff"] > 3 and t5["0.05"]["G"]["S_eff"] > 3
           and qdiff < 0.15)
    add("T5_intrabatch_K_ramp", ok5, t5)

    # T6 mismatch mechanism and critical drift
    levels = [K0 + 0.05 * (2 * (k + 0.5) / 4 - 1) for k in range(4)]
    c0lev = [p2113.derived(k, N, ETA)["c0"] for k in levels]
    c0_ratio = max(c0lev) / min(c0lev)
    rlev = [(p2113.derived(k, N, ETA)["r1"], p2113.derived(k, N, ETA)["r2"],
             p2113.derived(k, N, ETA)["rdelta"], p2113.derived(k, N, ETA)["c0"],
             p2113.derived(k, N, ETA)["c1"], p2113.derived(k, N, ETA)["c2"])
            for k in levels]
    Pj = [p2125.pG(TH, x[0], x[1]) for x in rlev]
    P_loc_mix = float(np.mean(Pj))
    c0m = float(np.mean([x[3] for x in rlev]))
    c1m = float(np.mean([x[4] for x in rlev]))
    c2m = float(np.mean([x[5] for x in rlev]))
    r1m, r2m = c1m / c0m, c2m / c0m
    Pmix_model = p2125.pG(TH, r1m, r2m)
    bias_oracle = float((Pmix_model - P_loc_mix) / abs(der0["dptG"]))
    bias_pooled = float(t5["0.05"]["G"]["bias"])
    # dK scan monotonicity using values from T5 and 0.02/0.05
    scan_dK = [0.02, 0.05]
    scan_bias = [t5["0.02"]["G"]["bias"], t5["0.05"]["G"]["bias"]]
    mono_bias = abs(scan_bias[0]) < abs(scan_bias[1])
    ok6 = (c0_ratio > 1.9 and abs(bias_oracle) < 0.001
           and abs(bias_pooled) > 0.005
           and abs(t5["0.05"]["G"]["bias_zeta"]) < 0.035
           and mono_bias)
    add("T6_mismatch_mechanism", ok6,
        {"levels": levels, "c0_levels": c0lev, "c0_ratio": c0_ratio,
         "P_loc_mix": P_loc_mix, "P_pooled_model": Pmix_model,
         "bias_oracle_local": bias_oracle, "bias_pooled": bias_pooled,
         "scan_dK": scan_dK, "scan_bias_theta": scan_bias})

    # T7 window edges protocol E
    edges = [0.364460, 0.705623]
    t7 = []
    for th_e in edges:
        der_e = model_derivs(th_e, r1t, r2t, rdt, hess=False)
        par_e = make_par(der_e, None, r1t)
        A_e = adaptive_batches(x, c0, c1, c2, 100, par_e)
        gap = float(p2117.zeta_at("M", th_e)[1] - p2117.zeta_at("G", th_e)[1])
        dgap = ((float(p2117.zeta_at("M", th_e + 1e-3)[1])
                 - float(p2117.zeta_at("G", th_e + 1e-3)[1]))
                - (float(p2117.zeta_at("M", th_e - 1e-3)[1])
                   - float(p2117.zeta_at("G", th_e - 1e-3)[1]))) / 2e-3
        row = {"theta": th_e, "gap": gap, "delta_p": dgap}
        for model, col in (("G", 5), ("M", 6)):
            zse = (p2117.zeta_at(model, th_e + 1e-3)[1]
                   - p2117.zeta_at(model, th_e - 1e-3)[1]) / 2e-3
            tv = A_e[:, col]
            st = float(tv.std(ddof=1))
            bs = float(tv.mean() - th_e)
            row[model] = {"bias": bs, "std": st,
                          "S_eff": float(gap / np.sqrt(
                              (zse * st) ** 2 + (zse * bs) ** 2
                              + (dgap * st) ** 2))}
        t7.append(row)
    minS7 = min(min(r["G"]["S_eff"], r["M"]["S_eff"]) for r in t7)
    ok7 = (minS7 > 6.0
           and all(r["G"]["S_eff"] > 3 and r["M"]["S_eff"] > 3 for r in t7)
           and all(abs(r[m]["bias"]) < 0.01 for r in t7 for m in ("G", "M")))
    add("T7_window_edges", ok7, {"min_S_eff": float(minS7), "rows": t7})

    # T8 scaling and stability
    nb_list = [10, 20, 50, 100, 200, 500]
    t8 = []
    for nb in nb_list:
        if nb == 20:
            A = A20
        elif nb == 100:
            A = A100
        else:
            A = adaptive_batches(x, c0, c1, c2, nb, PAR)
        row = {"N_b": nb, "batches": len(A)}
        for model, col, zs in (("G", 5, zsG), ("M", 6, zsM)):
            tv = A[:, col]
            st = float(tv.std(ddof=1))
            bs = float(tv.mean() - TH)
            row[model] = {"bias": bs, "std": st,
                          "S_eff": seff(st, bs, zs, delta0, delta_p)}
        t8.append(row)
    logN = np.log([r["N_b"] for r in t8])
    slopeG = float(np.polyfit(logN, np.log([r["G"]["std"] for r in t8]), 1)[0])
    slopeM = float(np.polyfit(logN, np.log([r["M"]["std"] for r in t8]), 1)[0])
    monoG = all(t8[i + 1]["G"]["S_eff"] > t8[i]["G"]["S_eff"] * 0.95
                for i in range(len(t8) - 1))
    # split-half stability
    A_h1 = adaptive_batches(x[:NTOT // 2], c0[:NTOT // 2], c1[:NTOT // 2],
                            c2[:NTOT // 2], 100, PAR)
    A_h2 = adaptive_batches(x[NTOT // 2:], c0[NTOT // 2:], c1[NTOT // 2:],
                            c2[NTOT // 2:], 100, PAR)
    corr1 = float(np.corrcoef(A_h1[:, 0], A_h1[:, 3])[0, 1])
    corr2 = float(np.corrcoef(A_h2[:, 0], A_h2[:, 3])[0, 1])
    std1 = float(A_h1[:, 5].std(ddof=1))
    std2 = float(A_h2[:, 5].std(ddof=1))
    ok8 = (-0.6 < slopeG < -0.4 and -0.6 < slopeM < -0.4 and monoG
           and t8[-1]["G"]["S_eff"] > 10.0 and t8[3]["G"]["S_eff"] > 10.0
           and abs(corr1 - corr2) < 0.10
           and abs(std1 / std2 - 1) < 0.12)
    add("T8_scaling_stability", ok8,
        {"rows": t8, "slope_G": slopeG, "slope_M": slopeM,
         "monotone_S_G": monoG,
         "split_half": {"corr1": corr1, "corr2": corr2,
                        "std1": std1, "std2": std2}})

    # T9 tautology and boundary
    # independent pairing: r from half2 with P from half1 and vice versa
    r1ind = np.concatenate([A_h1[:, 0], A_h2[:, 0]])
    r2ind = np.concatenate([A_h1[:, 1], A_h2[:, 1]])
    pGind = np.concatenate([A_h2[:, 3], A_h1[:, 3]])
    rdind = np.concatenate([A_h1[:, 2], A_h2[:, 2]])
    pMind = np.concatenate([A_h2[:, 4], A_h1[:, 4]])
    corr_ind = float(np.corrcoef(r1ind, pGind)[0, 1])
    thGind = TH + (pG_tay(PAR, r1ind, r2ind) - pGind) / abs(der0["dptG"])
    thMind = TH + (pM_tay(PAR, rdind) - pMind) / abs(der0["dptM"])
    # same-half comparison on the same 1000 batches (concatenated halves)
    thGsame_pairs = np.concatenate([A_h1[:, 5], A_h2[:, 5]])
    st_same = float(thGsame_pairs.std(ddof=1))
    st_ind = float(thGind.std(ddof=1))
    # zero off-diagonal in Fisher: block sigma_theta equals zero-cov value
    zero_gain = float(fE100G["block"]["sigma_theta"]
                      / fE100G["sigma_theta"])
    # eta decoupling
    da = p2113.derived(K0, N, 0.01)
    db = p2113.derived(K0, N, 0.1)
    eta_d = max(abs(da["r1"] - db["r1"]), abs(da["r2"] - db["r2"]),
                abs(da["rdelta"] - db["rdelta"]))
    ok9 = (abs(corr_ind) < 0.1 and st_ind > 1.03 * st_same
           and zero_gain > 1.02 and eta_d < 1e-12)
    add("T9_tautology_boundary", ok9,
        {"corr_independent_pairs": corr_ind,
         "std_theta_same": st_same, "std_theta_indep": st_ind,
         "ratio_indep_over_same": float(st_ind / st_same),
         "fisher_full_over_block_sigma_ratio": zero_gain,
         "eta_ratio_change": eta_d,
         "note": "model-level same-batch protocol; intra-batch K ramp "
                 "deterministic; does not change 2113/2119/2120/2122/2123/2125"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2127, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"p2127: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure: left cross-cov scatter at N_b=100; right ramp bias vs dK
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    ax.scatter(A100[:, 0] - A100[:, 0].mean(), A100[:, 3] - A100[:, 3].mean(),
               s=5, alpha=0.35, label="protocol E (adaptive)")
    ax.scatter(O100[:, 0] - O100[:, 0].mean(), O100[:, 3] - O100[:, 3].mean(),
               s=5, alpha=0.25, label="protocol O (fixed)")
    ax.set_xlabel("r1_hat - mean")
    ax.set_ylabel("P_G_hat - mean")
    ax.set_title("same-batch cross-covariance (N_b=100)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    dks = [0.0, 0.02, 0.05]
    bg = [0.0, t5["0.02"]["G"]["bias"], t5["0.05"]["G"]["bias"]]
    bm = [0.0, t5["0.02"]["M"]["bias"], t5["0.05"]["M"]["bias"]]
    ax.plot(dks, [abs(zsG * v) for v in bg], marker="o", label="G |bias zeta|")
    ax.plot(dks, [abs(zsM * v) for v in bm], marker="s", label="M |bias zeta|")
    ax.axhline(0.035, color="gray", ls="--", lw=1, label="2119 3sigma threshold")
    ax.set_xlabel("intra-batch K ramp half-amplitude")
    ax.set_ylabel("|bias zeta|")
    ax.set_title("intra-batch K drift bias")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
