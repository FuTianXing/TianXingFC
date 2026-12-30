# -*- coding: utf-8 -*-
"""p2112_ptheta_micro_model.py

P(theta) micro model: two handovers per beat.
Model A (correlated / shared budget): both handovers share one phase draw,
single-handover success probability 1-theta, transition success 1-theta.
Model B (independent handovers): each handover draws its own phase,
transition succeeds if at least one handover succeeds, P = 1 - theta^2.

Criterion 2112, checks M0-M8.
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2112_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2112_ptheta_micro_model.png")

THETAS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
N_DEFAULT = 200000
SEED = 2112


def draw(theta, n, rng):
    """Return independent / correlated / both / exactly-one probabilities."""
    w = 2.0 * np.pi * (1.0 - theta)
    phi1 = rng.uniform(0.0, 2.0 * np.pi, n)
    phi2 = rng.uniform(0.0, 2.0 * np.pi, n)
    ok1 = phi1 < w
    ok2 = phi2 < w
    return {
        "p_ind": float(np.mean(ok1 | ok2)),
        "p_cor": float(np.mean(ok1)),
        "p_both": float(np.mean(ok1 & ok2)),
        "p_exact1": float(np.mean(ok1 ^ ok2)),
        "p_neither": float(np.mean(~ok1 & ~ok2)),
    }


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for th in THETAS:
        r = draw(float(th), N_DEFAULT, rng)
        r["theta"] = float(th)
        r["g1"] = float(1.0 - th)
        r["g2"] = float(1.0 - th * th)
        r["diff"] = float(r["p_ind"] - r["p_cor"])
        r["diff_analytic"] = float(th * (1.0 - th))
        rows.append(r)

    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # M0 smoke
    r05 = [r for r in rows if abs(r["theta"] - 0.5) < 1e-12][0]
    add("M0_smoke",
        abs(r05["p_ind"] - 0.75) < 0.01 and abs(r05["p_cor"] - 0.5) < 0.01,
        {"p_ind": r05["p_ind"], "p_cor": r05["p_cor"]})

    # M1 independent fit
    err_ind = max(abs(r["p_ind"] - r["g2"]) for r in rows)
    add("M1_independent_fit", err_ind < 0.006, {"max_err": err_ind})

    # M2 correlated fit
    err_cor = max(abs(r["p_cor"] - r["g1"]) for r in rows)
    add("M2_correlated_fit", err_cor < 0.006, {"max_err": err_cor})

    # M3 difference
    err_diff = max(abs(r["diff"] - r["diff_analytic"]) for r in rows)
    add("M3_difference",
        err_diff < 0.008 and abs(r05["diff"] - 0.25) < 0.008,
        {"max_err": err_diff, "diff_at_half": r05["diff"]})

    # M4 probability identity
    id_err = max(abs((r["p_both"] + r["p_exact1"] + r["p_neither"]) - 1.0)
                 for r in rows)
    id2_err = max(abs((r["p_both"] + r["p_exact1"]) - r["p_ind"]) for r in rows)
    add("M4_identity", id_err < 1e-12 and id2_err < 1e-12,
        {"sum_err": id_err, "union_err": id2_err})

    # M5 endpoints and slope
    r0 = draw(0.0, N_DEFAULT, rng)
    r1 = draw(1.0, N_DEFAULT, rng)
    eps = 1e-3
    re = draw(1.0 - eps, 2000000, rng)
    slope_ind = re["p_ind"] / eps
    slope_cor = re["p_cor"] / eps
    add("M5_endpoints_slope",
        abs(r0["p_ind"] - 1.0) < 1e-12 and abs(r0["p_cor"] - 1.0) < 1e-12
        and abs(r1["p_ind"]) < 1e-12 and abs(r1["p_cor"]) < 1e-12
        and 1.8 < slope_ind < 2.2 and 0.8 < slope_cor < 1.2,
        {"p0_ind": r0["p_ind"], "p0_cor": r0["p_cor"],
         "p1_ind": r1["p_ind"], "p1_cor": r1["p_cor"],
         "slope_ind": slope_ind, "slope_cor": slope_cor})

    # M6 truth test: correlated data against independent prediction
    m6 = abs(r05["p_cor"] - r05["g2"])
    add("M6_truth_test", m6 > 0.05, {"bias": m6})

    # M7 convergence
    conv = []
    for n in (10000, 100000, 1000000):
        rr = draw(0.5, n, rng)
        conv.append({"n": n,
                     "err_ind": abs(rr["p_ind"] - 0.75),
                     "err_cor": abs(rr["p_cor"] - 0.5)})
    add("M7_convergence",
        conv[-1]["err_ind"] < conv[0]["err_ind"]
        and conv[-1]["err_cor"] < conv[0]["err_cor"],
        conv)

    # M8 mapping to criterion 2111
    m8 = abs(r05["g2"] - 0.75) < 1e-12 and abs(r05["g1"] - 0.5) < 1e-12 \
        and abs((r05["g2"] - r05["g1"]) - 0.25) < 1e-12
    add("M8_2111_mapping", m8,
        {"g2": r05["g2"], "g1": r05["g1"],
         "g_diff": r05["g2"] - r05["g1"],
         "ref_2111_S8_g_diff": 0.25})

    n_pass = sum(1 for c in checks if c["passed"])
    out = {"criterion": 2112, "n_total": len(checks), "n_pass": n_pass,
           "all_pass": n_pass == len(checks), "rows": rows, "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Plot
    th_fine = np.linspace(0.0, 1.0, 201)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(th_fine, 1 - th_fine ** 2, "-", label=r"$1-\theta^2$ (ind.)")
    axes[0].plot(th_fine, 1 - th_fine, "--", label=r"$1-\theta$ (cor.)")
    axes[0].plot([r["theta"] for r in rows], [r["p_ind"] for r in rows],
                 "o", label="MC independent")
    axes[0].plot([r["theta"] for r in rows], [r["p_cor"] for r in rows],
                 "s", label="MC correlated")
    axes[0].set_xlabel(r"$\theta$")
    axes[0].set_ylabel(r"$P(\theta)$")
    axes[0].set_title("Two-handover micro model")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(th_fine, th_fine * (1 - th_fine), "-",
                 label=r"$\theta(1-\theta)$")
    axes[1].plot([r["theta"] for r in rows], [r["diff"] for r in rows],
                 "o", label="MC difference")
    axes[1].set_xlabel(r"$\theta$")
    axes[1].set_ylabel(r"$P_{\rm ind}-P_{\rm cor}$")
    axes[1].set_title("Independence signal")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    print("criterion 2112: %d/%d" % (n_pass, len(checks)))
    for c in checks:
        print("%s %s %s" % ("PASS" if c["passed"] else "FAIL",
                            c["name"], c["detail"]))
    for r in rows:
        print("theta=%.1f p_ind=%.6f p_cor=%.6f diff=%.6f"
              % (r["theta"], r["p_ind"], r["p_cor"], r["diff"]))


if __name__ == "__main__":
    main()
