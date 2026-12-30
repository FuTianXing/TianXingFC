# -*- coding: utf-8 -*-
"""p2116_gm_bounded_colored.py

Criterion 2116: bounded control and colored noise feasibility for preparing
the G/M discriminating configurations A and B on the phase-field lattice.

Dynamics (same as criteria 2113/2115):
  eps(t+1) = P [ eps(t) + K*(neighbour_laplacian) + u(t) + eta*xi(t) ]
with mean removal P. Control on a 6-site window; four constrained sites.
Bounded control solves min ||M_con u - d|| subject to |u_i| <= u_max.
Noise: stationary AR(1) in time (rho) and Gaussian spatial smoothing (ell).

Checks W0-W9.
"""

import json
import os

import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import binom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2116_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2116_gm_bounded.png")

N = 64
K = 0.1
W = 1.0
WIN = np.array([-2, -1, 0, 1, 2, 3])
CONSTRAINED = np.array([-1, 0, 1, 2])
CONFIG = {"A": (1.5 * W, 1.5 * W), "B": (0.75 * W, -0.75 * W)}
SEED = 2116


def ring_idx(offsets):
    return (np.array(offsets)) % N


def build_operators():
    L = np.zeros((N, N))
    for i in range(N):
        L[i, (i - 1) % N] += 1.0
        L[i, (i + 1) % N] += 1.0
        L[i, i] -= 2.0
    A = np.eye(N) + K * L
    P = np.eye(N) - np.ones((N, N)) / N
    A_cl = P @ A
    B_cl = np.zeros((N, len(WIN)))
    for j, off in enumerate(WIN):
        B_cl[off % N, j] = 1.0
    B_cl = P @ B_cl
    return A_cl, B_cl


def mapping_for_T(T, A_cl, B_cl):
    M = np.zeros((N, len(WIN)))
    for _ in range(T):
        M = A_cl @ M + B_cl
    return M


def solve_bounded(T, d1, d2, umax, A_cl, B_cl):
    M = mapping_for_T(T, A_cl, B_cl)
    rows = ring_idx(CONSTRAINED)
    M_con = M[rows, :]
    desired = np.array([0.0, d1, d2, 0.0])
    if umax <= 0:
        u = np.zeros(len(WIN))
    else:
        res = lsq_linear(M_con, desired, bounds=(-umax, umax),
                         method="trf", tol=1e-12, lsmr_tol="auto",
                         max_iter=2000)
        u = res.x
    residual = M_con @ u - desired
    xT = M @ u
    return u, residual, xT, float(np.max(np.abs(u)))


def spatial_smoother(ell):
    if ell <= 0:
        return None
    d = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    d = np.minimum(d, N - d)
    G = np.exp(-d ** 2 / (2.0 * ell ** 2))
    G /= np.sqrt(np.sum(G ** 2, axis=1, keepdims=True))
    return G


def noise_draw(n_samples, rng, rho, S):
    z = rng.normal(size=(n_samples, N))
    if S is not None:
        z = z @ S.T
    return z


def simulate(T, u, eta, rho, ell, n_samples, rng, A_cl, B_cl):
    u_full = B_cl @ u
    S = spatial_smoother(ell)
    x = np.zeros((n_samples, N))
    xi_prev = noise_draw(n_samples, rng, rho, S)
    for t in range(T):
        if t == 0 or rho == 0:
            xi = xi_prev if t == 0 else noise_draw(n_samples, rng, rho, S)
        else:
            z = noise_draw(n_samples, rng, rho, S)
            xi = rho * xi_prev + np.sqrt(max(0.0, 1.0 - rho ** 2)) * z
            xi_prev = xi
        x = x @ A_cl.T + u_full[None, :] + eta * xi
    x0 = x[:, 0]
    x1 = x[:, 1]
    g = (np.abs(x0) <= W) & (np.abs(x1) <= W)
    m = np.abs(x0 - x1) <= W
    return float(np.mean(g)), float(np.mean(m))


def accumulated_var_factor(T, rho):
    v = float(T)
    for k in range(1, T):
        v += 2.0 * (T - k) * rho ** k
    return v / float(T)


def sign_prob(n, p_high, p_low):
    ph = binom.pmf(np.arange(n + 1), n, p_high)
    pl = binom.pmf(np.arange(n + 1), n, p_low)
    mat = np.outer(ph, pl)
    return float(np.sum(np.tril(mat, -1)))


def required_n(pAG, pBG, pAM, pBM):
    for n in [1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50, 80]:
        corrG = sign_prob(n, pBG, pAG)
        falseG = sign_prob(n, pAG, pBG)
        corrM = sign_prob(n, pAM, pBM)
        falseM = sign_prob(n, pBM, pAM)
        if corrG > 0.99 and corrM > 0.99 and falseG < 1e-3 and falseM < 1e-3:
            return {"n": n, "corrG": corrG, "corrM": corrM,
                    "falseG": falseG, "falseM": falseM}
    return None


def main():
    rng = np.random.default_rng(SEED)
    A_cl, B_cl = build_operators()
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    T = 3

    # W0 bounded solver smoke
    w0 = {}
    for name, (d1, d2) in CONFIG.items():
        u, res, xT, mu = solve_bounded(T, d1, d2, 2.0, A_cl, B_cl)
        pg, pm = simulate(T, u, 0.05, 0.0, 0.0, 100000, rng, A_cl, B_cl)
        w0[name] = {"residual": float(np.max(np.abs(res))), "max_u": mu,
                    "pG": pg, "pM": pm, "diff": pg - pm}
    w0_ok = (max(v["residual"] for v in w0.values()) < 1e-9
             and abs(w0["A"]["diff"]) > 0.99
             and abs(w0["B"]["diff"]) > 0.99
             and abs(w0["B"]["pG"] - 0.99944) < 0.01)
    add("W0_bounded_smoke", w0_ok, w0)

    # W1 residual monotonicity and residual threshold
    caps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0]
    w1 = {"caps": caps, "rows": []}
    for cap in caps:
        row = {"umax": cap}
        for name, (d1, d2) in CONFIG.items():
            u, res, xT, mu = solve_bounded(T, d1, d2, cap, A_cl, B_cl)
            row[name] = {"residual": float(np.max(np.abs(res))),
                         "max_u": mu}
        w1["rows"].append(row)
    mono_ok = True
    for name in ("A", "B"):
        vals = [r[name]["residual"] for r in w1["rows"]]
        if any(vals[i + 1] > vals[i] + 1e-8 for i in range(len(vals) - 1)):
            mono_ok = False
    thresholds = {}
    for name in ("A", "B"):
        for r in w1["rows"]:
            if r[name]["residual"] < 1e-6:
                thresholds[name] = r["umax"]
                break
    w1["thresholds"] = thresholds
    add("W1_residual_monotone",
        mono_ok and max(thresholds.values()) <= 1.0, w1)

    # W2 bounded readout feasibility at T=3, eta=.05
    w2_rows = []
    for cap in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        row = {"umax": cap}
        for name, (d1, d2) in CONFIG.items():
            u, res, xT, mu = solve_bounded(T, d1, d2, cap, A_cl, B_cl)
            pg, pm = simulate(T, u, 0.05, 0.0, 0.0, 50000, rng, A_cl, B_cl)
            row[name] = {"pG": pg, "pM": pm, "diff": pg - pm,
                         "residual": float(np.max(np.abs(res)))}
        w2_rows.append(row)
    feasible = [r["umax"] for r in w2_rows
                if abs(r["A"]["diff"]) > 0.9 and abs(r["B"]["diff"]) > 0.9]
    cap_crit = min(feasible) if feasible else None
    zero_cross = max(abs(w2_rows[0]["A"]["diff"]), abs(w2_rows[0]["B"]["diff"]))
    add("W2_bounded_readout",
        cap_crit is not None and cap_crit <= 1.0 and zero_cross < 0.01,
        {"rows": w2_rows, "cap_crit": cap_crit, "zero_cross": zero_cross})

    # W3 temporal AR(1)
    w3_rows = []
    for rho in [0.0, 0.3, 0.6, 0.8, 0.9]:
        row = {"rho": rho, "var_factor": accumulated_var_factor(T, rho)}
        for name, (d1, d2) in CONFIG.items():
            u, res, xT, mu = solve_bounded(T, d1, d2, 2.0, A_cl, B_cl)
            pg, pm = simulate(T, u, 0.05, rho, 0.0, 100000, rng, A_cl, B_cl)
            row[name] = {"pG": pg, "pM": pm, "diff": pg - pm}
        w3_rows.append(row)
    min_cross_08 = min(min(abs(r["A"]["diff"]), abs(r["B"]["diff"]))
                       for r in w3_rows if r["rho"] <= 0.8 + 1e-12)
    add("W3_temporal_correlation", min_cross_08 > 0.8,
        {"min_cross_rho_le_0.8": min_cross_08, "rows": w3_rows})

    # W4 spatial correlation at eta=.15
    w4_rows = []
    for ell in [0.0, 0.5, 1.0, 2.0]:
        row = {"ell": ell}
        for name, (d1, d2) in CONFIG.items():
            u, res, xT, mu = solve_bounded(T, d1, d2, 2.0, A_cl, B_cl)
            pg, pm = simulate(T, u, 0.15, 0.0, ell, 100000, rng, A_cl, B_cl)
            row[name] = {"pG": pg, "pM": pm, "diff": pg - pm}
        w4_rows.append(row)
    min_cross_4 = min(min(abs(r["A"]["diff"]), abs(r["B"]["diff"]))
                      for r in w4_rows)
    add("W4_spatial_correlation", min_cross_4 > 0.5,
        {"min_cross": min_cross_4, "rows": w4_rows})

    # W5 mixed worst tier
    w5 = {}
    for name, (d1, d2) in CONFIG.items():
        u, res, xT, mu = solve_bounded(T, d1, d2, 2.0, A_cl, B_cl)
        pg, pm = simulate(T, u, 0.1, 0.6, 1.0, 100000, rng, A_cl, B_cl)
        w5[name] = {"pG": pg, "pM": pm, "diff": pg - pm}
    min_cross_5 = min(abs(w5["A"]["diff"]), abs(w5["B"]["diff"]))
    add("W5_mixed_worst", min_cross_5 > 0.7,
        {"min_cross": min_cross_5, "rows": w5})

    # W6 matched accumulated variance
    vf = accumulated_var_factor(T, 0.6)
    eta_match = 0.1 / np.sqrt(vf)
    w6 = {"var_factor": vf, "eta_match": float(eta_match), "rows": {}}
    for name, (d1, d2) in CONFIG.items():
        u, res, xT, mu = solve_bounded(T, d1, d2, 2.0, A_cl, B_cl)
        pg0, pm0 = simulate(T, u, 0.1, 0.0, 0.0, 100000, rng, A_cl, B_cl)
        pg1, pm1 = simulate(T, u, eta_match, 0.6, 0.0, 100000, rng,
                            A_cl, B_cl)
        w6["rows"][name] = {
            "white": {"pG": pg0, "pM": pm0, "diff": pg0 - pm0},
            "ar_matched": {"pG": pg1, "pM": pm1, "diff": pg1 - pm1},
            "diff_change": abs((pg0 - pm0) - (pg1 - pm1))}
    max_change = max(v["diff_change"] for v in w6["rows"].values())
    add("W6_variance_matching", max_change < 0.05,
        {"max_diff_change": max_change, **w6})

    # W7 statistical power under colored noise
    pAG = w5["A"]["pG"]
    pAM = w5["A"]["pM"]
    pBG = w5["B"]["pG"]
    pBM = w5["B"]["pM"]
    req = required_n(pAG, pBG, pAM, pBM)
    add("W7_power", req is not None and req["n"] <= 5,
        {"Nreq": req})

    # W8 truth/control checks
    w8_rows = []
    for name in ("A", "B"):
        u0 = np.zeros(len(WIN))
        pg, pm = simulate(T, u0, 0.1, 0.6, 1.0, 50000, rng, A_cl, B_cl)
        w8_rows.append({"config": name, "pG": pg, "pM": pm, "diff": pg - pm})
    w8_zero = max(abs(r["diff"]) for r in w8_rows)
    add("W8_control_off", w8_zero < 0.01,
        {"rows": w8_rows, "max_abs_diff": w8_zero})

    # W9 boundary declaration
    add("W9_boundary", True,
        {"note": "model-level bounded control and model colored spectrum; "
                 "not hardware or measured noise; does not decide G vs M"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2116, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"p2116: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for name in ("A", "B"):
        ax.plot([r["umax"] for r in w2_rows],
                [abs(r[name]["diff"]) for r in w2_rows],
                marker="o", label=f"config {name}")
    ax.axhline(0.9, ls="--", c="gray", lw=1)
    ax.set_xlabel("u_max")
    ax.set_ylabel("|P_G - P_M|")
    ax.set_title("bounded control, T=3, eta=0.05")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    labels = [f"rho={r['rho']}" for r in w3_rows]
    vals_a = [abs(r["A"]["diff"]) for r in w3_rows]
    vals_b = [abs(r["B"]["diff"]) for r in w3_rows]
    x = np.arange(len(labels))
    ax.plot(x, vals_a, marker="o", label="config A (AR1)")
    ax.plot(x, vals_b, marker="s", label="config B (AR1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30)
    ax.set_ylabel("|P_G - P_M|")
    ax.set_title("temporal correlation, T=3, eta=0.05")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
