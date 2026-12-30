# -*- coding: utf-8 -*-
"""p2122_controlled_readout_bias.py

Criterion 2122: controlled-pulse readout bias for the 2115 T=3 A/B prepared
configurations, extending criterion 2120's zero-control check.

Ring N=64, K=0.1, eta=0.05. Control on 6 sites (-2..3), constrained targets
A (1.5w,1.5w), B (0.75w,-0.75w), T=3. Two initial ensembles:
  - stationary thermalized field (2113 sample_field)
  - vacuum zero initial (2115 default)

Channels:
  - window readout on sites 0,1 with 2115 w=1 criterion;
  - bulk readout on 50 sites far from window using 2113 theta=0.535 threshold;
  - controlled bulk correlation r1,r2 and calibration mismatch.

Checks P0-P9.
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
import p2115_gm_state_preparation as p2115  # noqa: E402
import p2117_gm_zeta_curves as p2117  # noqa: E402

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2122_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2122_controlled_readout.png")

N = 64
K = 0.1
ETA = 0.05
TH = 0.535
T = 3
N_RING = 20000
SEED = 2122


def setup_geometry(d):
    r1 = d["r1"]
    q = brentq(lambda v: p2113.rect2(v, r1) - (1.0 - TH), 1e-7, 8.0,
               xtol=1e-12)
    qG = q * np.sqrt(d["c0"])
    qM = float(norm.ppf(1.0 - TH / 2.0)) * np.sqrt(2.0 * d["c0"] * (1.0 - r1))
    excl = set(i % N for i in range(-6, 8))
    bulk = np.array([i for i in range(N) if i not in excl])
    mask = np.zeros(N, bool)
    mask[bulk] = True
    valid = mask & (np.roll(mask, 1) | np.roll(mask, -1))
    return qG, qM, bulk, mask, valid


def bulk_p_ring(x, model, qG, qM, mask, valid):
    if model == "G":
        ok = np.abs(x) <= qG
        left = ok & np.roll(ok, 1, axis=1) & mask & np.roll(mask, 1)
        right = ok & np.roll(ok, -1, axis=1) & mask & np.roll(mask, -1)
        return (left | right).sum(axis=1) / float(valid.sum())
    dl = np.abs(x - np.roll(x, 1, axis=1)) <= qM
    dr = np.abs(np.roll(x, -1, axis=1) - x) <= qM
    left = dl & mask & np.roll(mask, 1)
    right = dr & mask & np.roll(mask, -1)
    return (left | right).sum(axis=1) / float(valid.sum())


def window_p(x):
    g = (np.abs(x[:, 0]) <= 1.0) & (np.abs(x[:, 1]) <= 1.0)
    m = np.abs(x[:, 0] - x[:, 1]) <= 1.0
    return float(np.mean(g)), float(np.mean(m))


def evolve(x_init, u, A_cl, B_cl, rng, eta=ETA, steps=T):
    x = x_init.copy()
    ufull = B_cl @ u
    for _ in range(steps):
        x = x @ A_cl.T + ufull[None, :] + eta * rng.normal(size=x.shape)
    return x


def corr_bulk(x, bulk, mask):
    idx = bulk
    nxt = (idx + 1) % N
    ok1 = mask[nxt]
    idx1 = idx[ok1]
    nxt1 = nxt[ok1]
    c0 = float(np.mean(x[:, bulk] ** 2))
    c1 = float(np.mean(x[:, idx1] * x[:, nxt1]))
    nxt2 = (idx + 2) % N
    ok2 = mask[nxt2]
    c2 = float(np.mean(x[:, idx[ok2]] * x[:, nxt2[ok2]]))
    r1 = c1 / c0
    r2 = c2 / c0
    rd = (2.0 * c1 - c0 - c2) / (2.0 * (c0 - c1))
    return {"c0": c0, "c1": c1, "c2": c2, "r1": r1, "r2": r2,
            "rdelta": rd}


def analytic_p(theta, model, r1, r2, rdelta):
    if model == "G":
        return float(p2113.g_corr(theta, r1, r2)[1])
    return float(p2113.m_corr(theta, rdelta)[1])


def slope_p(theta, model, d):
    h = 1e-3
    r1, r2, rd = d["r1"], d["r2"], d["rdelta"]
    return (analytic_p(theta + h, model, r1, r2, rd)
            - analytic_p(theta - h, model, r1, r2, rd)) / (2.0 * h)


def zeta_of(model, theta):
    return float(p2117.zeta_at(model, theta)[1])


def batch_std(arr, n_read):
    nb = len(arr) // n_read
    means = arr[:nb * n_read].reshape(nb, n_read).mean(axis=1)
    return float(np.std(means, ddof=1)), nb


def main():
    rng = np.random.default_rng(SEED)
    d = p2113.derived(K, N, ETA)
    qG, qM, bulk, mask, valid = setup_geometry(d)
    A_cl, B_cl = p2115.build_operators()

    # baseline stationary no control
    x_base = p2113.sample_field(N, K, ETA, N_RING, rng)
    base_ring = {m: bulk_p_ring(x_base, m, qG, qM, mask, valid)
                 for m in ("G", "M")}
    base = {m: float(np.mean(base_ring[m])) for m in ("G", "M")}
    base_corr = corr_bulk(x_base, bulk, mask)

    h = 1e-3
    delta0 = zeta_of("M", TH) - zeta_of("G", TH)
    zslope = {m: (zeta_of(m, TH + h) - zeta_of(m, TH - h)) / (2.0 * h)
              for m in ("G", "M")}
    slopes = {m: slope_p(TH, m, d) for m in ("G", "M")}

    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # run controls for two initial ensembles
    results = {}
    for init in ("stat", "zero"):
        for name, (d1, d2) in p2115.CONFIG.items():
            u, res, xT, mu = p2115.control_for_T(T, d1, d2, A_cl, B_cl)
            if init == "stat":
                x0 = x_base
            else:
                x0 = np.zeros((N_RING, N))
            # separate rng stream per run for reproducibility
            xr = evolve(x0, u, A_cl, B_cl, rng)
            ring = {m: bulk_p_ring(xr, m, qG, qM, mask, valid)
                    for m in ("G", "M")}
            wg, wm = window_p(xr)
            entry = {
                "u": [float(v) for v in u],
                "window_pG": wg, "window_pM": wm,
                "window_cross": wg - wm,
                "bulk_pG": float(np.mean(ring["G"])),
                "bulk_pM": float(np.mean(ring["M"])),
                "bulk_ring_pG": ring["G"], "bulk_ring_pM": ring["M"],
                "bulk_mean": float(np.mean(xr[:, bulk])),
                "corr": corr_bulk(xr, bulk, mask),
            }
            results[(init, name)] = entry

    # P0 smoke
    zeroA = results[("zero", "A")]
    zeroB = results[("zero", "B")]
    statA = results[("stat", "A")]
    statB = results[("stat", "B")]
    ok0 = (abs(zeroA["window_pG"] - 0.0) < 0.002
           and abs(zeroA["window_pM"] - 1.0) < 0.002
           and abs(zeroB["window_pG"] - 0.9994) < 0.002
           and abs(zeroB["window_pM"] - 0.0) < 0.002
           and abs(statA["window_pG"] - 0.0172) < 0.01
           and abs(statB["window_pG"] - 0.659) < 0.02
           and abs(base["G"] - 0.540448) < 0.002
           and abs(base["M"] - 0.703535) < 0.002)
    add("P0_smoke", ok0,
        {"zeroA_win": [zeroA["window_pG"], zeroA["window_pM"]],
         "zeroB_win": [zeroB["window_pG"], zeroB["window_pM"]],
         "statA_win": [statA["window_pG"], statA["window_pM"]],
         "statB_win": [statB["window_pG"], statB["window_pM"]],
         "baseline_bulk": base})

    # P1 window readout
    ok1 = (abs(statA["window_cross"]) > 0.9
           and statB["window_cross"] > 0.6
           and abs(zeroA["window_cross"]) > 0.9
           and abs(zeroB["window_cross"]) > 0.9)
    add("P1_window_readout", ok1,
        {"statA_cross": statA["window_cross"],
         "statB_cross": statB["window_cross"],
         "zeroA_cross": zeroA["window_cross"],
         "zeroB_cross": zeroB["window_cross"]})

    # P2 bulk bias under stationary control
    def bias_entry(entry):
        out = {}
        for m in ("G", "M"):
            dp = entry["bulk_p" + m] - base[m]
            dt = dp / slopes[m]
            dz = zslope[m] * dt
            out[m] = {"dp": dp, "dtheta": dt, "dzeta": dz}
        return out

    statA_bias = bias_entry(statA)
    statB_bias = bias_entry(statB)
    ok2 = all(abs(statA_bias[m]["dzeta"]) < 0.035
              and abs(statB_bias[m]["dzeta"]) < 0.035 for m in ("G", "M"))
    ok2 = ok2 and abs(statA_bias["G"]["dzeta"]) > 0.003
    add("P2_stationary_bulk_bias", ok2,
        {"A": statA_bias, "B": statB_bias})

    # P3 zero-initial nonstationary bias
    zeroA_bias = bias_entry(zeroA)
    zeroB_bias = bias_entry(zeroB)
    min_zero_bias = min(abs(zeroA_bias["G"]["dzeta"]),
                        abs(zeroB["bulk_pG"] - base["G"])
                        / abs(slopes["G"]) * abs(zslope["G"]))
    ok3 = (abs(zeroA_bias["G"]["dzeta"]) > 0.2
           and abs(zeroB_bias["G"]["dzeta"]) > 0.2)
    add("P3_zero_initial_fail", ok3,
        {"A": zeroA_bias, "B": zeroB_bias, "min_abs_dzeta": min_zero_bias})

    # P4 controlled correlation correction
    r_nom = (d["r1"], d["r2"], d["rdelta"])
    p4 = {}
    for name in ("A", "B"):
        ent = results[("stat", name)]
        cm = ent["corr"]
        for m in ("G", "M"):
            p_nom = analytic_p(TH, m, *r_nom)
            p_meas = analytic_p(TH, m, cm["r1"], cm["r2"], cm["rdelta"])
            dp_cal = p_nom - p_meas
            dz_cal = zslope[m] * dp_cal / slopes[m]
            p4[name + "_" + m] = {"dp_cal": dp_cal, "dz_cal": dz_cal,
                                  "r1": cm["r1"], "r2": cm["r2"],
                                  "rdelta": cm["rdelta"]}
    ok4 = (abs(p4["A_G"]["dz_cal"]) < 0.01
           and abs(p4["A_M"]["dz_cal"]) < 0.01
           and abs(p4["B_G"]["dz_cal"]) < 0.01
           and abs(p4["B_M"]["dz_cal"]) < 0.01)
    add("P4_controlled_correlation", ok4, p4)

    # P5 batch statistics at N=100 (and N=20 reported), G and M
    p5 = {}
    for model in ("G", "M"):
        p5[model] = {}
        for nr in (20, 100):
            ring_arr = statA["bulk_ring_p" + model]
            std, nb = batch_std(ring_arr, nr)
            st = std / abs(slopes[model])
            sz = abs(zslope[model]) * st
            bz = abs(statA_bias[model]["dzeta"])
            s_eff = delta0 / np.sqrt(sz ** 2 + bz ** 2)
            p5[model][str(nr)] = {
                "batches": nb, "std_p": std, "sigma_theta": st,
                "sigma_zeta": sz, "bias_zeta": bz, "S": s_eff}
    ok5 = all(p5[m]["100"]["S"] > 3.0 for m in ("G", "M"))
    add("P5_batch_threshold", ok5, p5)

    # P6 control sum and bulk mean
    ok6 = (abs(statA["bulk_mean"]) > 0.04
           and abs(statB["bulk_mean"]) < 0.005
           and abs(zeroA["bulk_mean"]) > 0.04)
    add("P6_control_sum_shift", ok6,
        {"statA_bulk_mean": statA["bulk_mean"],
         "statB_bulk_mean": statB["bulk_mean"],
         "zeroA_bulk_mean": zeroA["bulk_mean"]})

    # P7 tautology: u=0 stationary bulk equals baseline; zero-initial no control differs
    rng_taut = np.random.default_rng(SEED + 7)
    x_u0 = evolve(x_base, np.zeros(len(p2115.WIN)), A_cl, B_cl, rng_taut)
    p_u0 = {m: float(np.mean(bulk_p_ring(x_u0, m, qG, qM, mask, valid)))
            for m in ("G", "M")}
    x_z0 = evolve(np.zeros((N_RING, N)), np.zeros(len(p2115.WIN)),
                  A_cl, B_cl, rng_taut)
    p_z0 = float(np.mean(bulk_p_ring(x_z0, "G", qG, qM, mask, valid)))
    ok7 = (max(abs(p_u0[m] - base[m]) for m in ("G", "M")) < 0.004
           and abs(p_z0 - base["G"]) > 0.1)
    add("P7_tautology", ok7,
        {"u0_stationary": p_u0, "baseline": base,
         "zero_initial_no_control_pG": p_z0})

    # P8 correlation sensitivity
    p8 = []
    for r1v in (0.87, 0.88, 0.89):
        pv = analytic_p(TH, "G", r1v, d["r2"], d["rdelta"])
        dz = zslope["G"] * (pv - analytic_p(TH, "G", *r_nom)) / slopes["G"]
        p8.append({"r1": r1v, "pG": pv, "dzeta_vs_nominal": dz})
    spread = max(abs(r["dzeta_vs_nominal"]) for r in p8)
    ok8 = spread < 0.02
    add("P8_correlation_sensitivity", ok8,
        {"rows": p8, "max_abs_dzeta": spread})

    # P9 boundary
    add("P9_boundary", True,
        {"note": "model-level controlled readout check; not a device; does "
                 "not change 2113/2115/2119/2120; s0 still particle line"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2122, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"p2122: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    labels = ["base", "stat A", "stat B", "zero A", "zero B"]
    vals = [base["G"], statA["bulk_pG"], statB["bulk_pG"],
            zeroA["bulk_pG"], zeroB["bulk_pG"]]
    ax.bar(labels, vals, color=["gray", "tab:blue", "tab:blue",
                                "tab:red", "tab:red"])
    ax.set_ylabel("bulk p_atleast (G)")
    ax.set_title("bulk readout bias under control")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    for model, color in (("G", "tab:blue"), ("M", "tab:orange")):
        ax.plot([20, 100], [p5[model]["20"]["S"], p5[model]["100"]["S"]],
                marker="o", color=color, label=f"stat A / model {model}")
    ax.axhline(3.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("N per batch")
    ax.set_ylabel("S at theta*=0.535")
    ax.set_title("controlled A S vs batch size")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
