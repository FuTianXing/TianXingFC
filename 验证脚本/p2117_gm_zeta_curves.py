# -*- coding: utf-8 -*-
"""p2117_gm_zeta_curves.py

Criterion 2117: insert the three P(theta) curves from the handover combination
rules into the bounded-source steady-state equation of criterion 2096, and
compute zeta(theta(0)) discrimination between shared (S), model G and model M.

Equation (units l_P = m_P = G = c = 1):
  theta_uu + 2 theta_u / u = -Sigma * g(theta),  u <= 1
  theta = C / u,  u > 1
  zeta = 3 C / Sigma
Curves:
  S: g = 1 - theta
  G: g = 2(1-theta) - (1-theta)^(3/2)
  M: g = 1 - theta^2
Checks T0-T9.
"""

import json
import os

import numpy as np
from scipy.integrate import solve_ivp, simpson
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2117_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2117_gm_zeta_curves.png")

RTOL, ATOL = 1e-12, 1e-14
U0 = 1e-6
N_PROFILE = 4001
MODELS = ("S", "G", "M")


def g_eps(e, model):
    e = float(np.clip(e, 0.0, 1.0))
    if model == "S":
        return e
    if model == "G":
        return 2.0 * e - e ** 1.5
    if model == "M":
        return 2.0 * e - e ** 2
    raise ValueError(model)


def _integrate_eps(Sigma, e0, model, t_eval=None):
    v = Sigma * g_eps(e0, model)

    def rhs(u, y):
        e, psi = y
        return [psi / (u * u), Sigma * g_eps(e, model) * u * u]

    return solve_ivp(rhs, [U0, 1.0],
                     [e0 + v * U0 ** 2 / 6.0, v * U0 ** 3 / 3.0],
                     method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01,
                     t_eval=t_eval)


def _residual_eps(Sigma, e0, model):
    sol = _integrate_eps(Sigma, e0, model)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        return np.nan
    return float(1.0 - sol.y[0, -1] - sol.y[1, -1])


def solve_scaled(Sigma, model):
    y = brentq(lambda yy: _residual_eps(Sigma, 10.0 ** yy, model),
               -60.0, 0.0, xtol=1e-14, rtol=8.9e-16, maxiter=300)
    e0 = 10.0 ** y
    u = np.linspace(U0, 1.0, N_PROFILE)
    sol = _integrate_eps(Sigma, e0, model, t_eval=u)
    eps, psi = sol.y[0], sol.y[1]
    C_flux = float(psi[-1])
    gu = np.array([g_eps(e, model) for e in eps])
    C_quad = Sigma * float(simpson(gu * u * u, x=u))
    return dict(e0=e0, theta0=1.0 - e0, C=C_flux, C_quad=C_quad,
                zeta=3.0 * C_flux / Sigma, u=u, theta=1.0 - eps)


def solve_physical(s0, R, model):
    r0 = U0 * R

    def integrate(e0):
        v = s0 * g_eps(e0, model)

        def rhs(r, y):
            e, w = y
            return [w, s0 * g_eps(e, model) - 2.0 * w / r]

        return solve_ivp(rhs, [r0, R],
                         [e0 + v * r0 ** 2 / 6.0, v * r0 / 3.0],
                         method="DOP853", rtol=RTOL, atol=ATOL,
                         max_step=0.01 * R)

    def res(y):
        s = integrate(10.0 ** y)
        return float(1.0 - s.y[0, -1] - R * s.y[1, -1])

    y = brentq(res, -60.0, 0.0, xtol=1e-14, rtol=8.9e-16, maxiter=300)
    s = integrate(10.0 ** y)
    C = R * float(1.0 - s.y[0, -1])
    return 3.0 * C / (s0 * R ** 3)


def sigma_for_theta0(model, theta0):
    return float(brentq(
        lambda S: solve_scaled(S, model)["theta0"] - theta0,
        1e-6, 60.0, xtol=1e-13, rtol=1e-13, maxiter=120))


def zeta_at(model, theta0):
    S = sigma_for_theta0(model, theta0)
    d = solve_scaled(S, model)
    return S, d["zeta"]


def p1_closed(Sigma):
    k = np.sqrt(Sigma)
    e0 = 1.0 / np.cosh(k)
    C = 1.0 - np.tanh(k) / k
    return dict(e0=float(e0), theta0=float(1.0 - e0),
                C=float(C), zeta=float(3.0 * C / Sigma))


def main():
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    SIG0 = 1.21846

    # T0 smoke and corrected p=1 closed form
    sS = solve_scaled(SIG0, "S")
    sG = solve_scaled(SIG0, "G")
    sM = solve_scaled(SIG0, "M")
    p1 = p1_closed(SIG0)
    t0 = {
        "S": {"theta0": sS["theta0"], "zeta": sS["zeta"],
              "C_err": abs(sS["C"] - sS["C_quad"])},
        "G": {"theta0": sG["theta0"], "zeta": sG["zeta"],
              "C_err": abs(sG["C"] - sG["C_quad"])},
        "M": {"theta0": sM["theta0"], "zeta": sM["zeta"],
              "C_err": abs(sM["C"] - sM["C_quad"])},
        "closed_S": p1,
    }
    ok0 = (abs(sS["theta0"] - 0.402506) < 1e-5
           and abs(sS["zeta"] - 0.673536) < 1e-5
           and abs(p1["theta0"] - 0.402506) < 1e-5
           and abs(sM["theta0"] - 0.5) < 1e-5
           and abs(sM["zeta"] - 0.834344) < 1e-5
           and abs(sG["theta0"] - 0.455755) < 1e-5
           and abs(sG["zeta"] - 0.760191) < 1e-5
           and max(abs(sS["C"] - sS["C_quad"]),
                   abs(sG["C"] - sG["C_quad"]),
                   abs(sM["C"] - sM["C_quad"])) < 1e-9)
    add("T0_smoke", ok0, t0)

    # T1 same-Sigma ordering
    sig_list = [0.1, 0.5, 1.0, 1.21846, 2.0, 3.0]
    t1 = []
    for S in sig_list:
        zS = solve_scaled(S, "S")["zeta"]
        zG = solve_scaled(S, "G")["zeta"]
        zM = solve_scaled(S, "M")["zeta"]
        t1.append({"Sigma": S, "zS": zS, "zG": zG, "zM": zM,
                   "gap_GS": zG - zS, "gap_MG": zM - zG})
    min_gap1 = min(min(r["gap_GS"], r["gap_MG"]) for r in t1)
    add("T1_same_Sigma_order", min_gap1 > 0.015,
        {"min_gap": min_gap1, "rows": t1})

    # T2 same theta0=0.5
    S_S, zS05 = zeta_at("S", 0.5)
    S_G, zG05 = zeta_at("G", 0.5)
    S_M, zM05 = zeta_at("M", 0.5)
    t2 = {"S": {"Sigma": S_S, "zeta": zS05},
          "G": {"Sigma": S_G, "zeta": zG05},
          "M": {"Sigma": S_M, "zeta": zM05},
          "gap_GS": zG05 - zS05, "gap_MG": zM05 - zG05}
    ok2 = (t2["gap_GS"] > 0.08 and t2["gap_MG"] > 0.08)
    add("T2_same_theta0", ok2, t2)

    # T3 multi theta0 scan
    t0_list = [0.3, 0.5, 0.7, 0.9]
    t3 = []
    for th in t0_list:
        Ss, zs = zeta_at("S", th)
        Sg, zg = zeta_at("G", th)
        Sm, zm = zeta_at("M", th)
        t3.append({"theta0": th, "S": {"Sigma": Ss, "zeta": zs},
                   "G": {"Sigma": Sg, "zeta": zg},
                   "M": {"Sigma": Sm, "zeta": zm},
                   "gap_GS": zg - zs, "gap_MG": zm - zg})
    min_gap3 = min(min(r["gap_GS"], r["gap_MG"]) for r in t3)
    add("T3_theta0_scan", min_gap3 > 0.04,
        {"min_gap": min_gap3, "rows": t3})

    # T4 no crossing; retract old 2111 crossing
    grid = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    t4 = []
    for th in grid:
        _, zs = zeta_at("S", th)
        _, zg = zeta_at("G", th)
        _, zm = zeta_at("M", th)
        t4.append({"theta0": th, "zS": zs, "zG": zg, "zM": zm,
                   "gap_MG": zm - zg, "gap_MS": zm - zs})
    min_MG = min(r["gap_MG"] for r in t4)
    min_MS = min(r["gap_MS"] for r in t4)
    add("T4_no_crossing", min_MG > 0.01 and min_MS > 0.03,
        {"min_gap_MG": min_MG, "min_gap_MS": min_MS, "rows": t4,
         "note": "retracts 2111 S4 crossing 0.648 caused by p=1 closed-form "
                 "theta0/eps0 mislabel"})

    # T5 weak-field coefficients
    wf = []
    for S in [1e-2, 1e-3, 1e-4]:
        zs = solve_scaled(S, "S")["zeta"]
        zg = solve_scaled(S, "G")["zeta"]
        zm = solve_scaled(S, "M")["zeta"]
        wf.append({"Sigma": S,
                   "D_S_over_S": (1.0 - zs) / S,
                   "D_G_over_S": (1.0 - zg) / S,
                   "D_M_over_S2": (1.0 - zm) / S ** 2})
    last = wf[-1]
    ok5 = (abs(last["D_S_over_S"] - 0.4) < 5e-3
           and abs(last["D_G_over_S"] - 0.2) < 5e-3
           and abs(last["D_M_over_S2"] - 17.0 / 105.0) < 2e-3)
    add("T5_weak_field", ok5, {"rows": wf})

    # T6 protocol stability
    stab = []
    for S in [0.5, 1.21846, 3.0]:
        for model in ("G", "M"):
            za = solve_scaled(S, model)["zeta"]
            zb = solve_physical(S, 1.0, model)
            stab.append({"Sigma": S, "model": model,
                         "abs_diff": abs(za - zb)})
    max_stab = max(r["abs_diff"] for r in stab)
    add("T6_protocol_stability", max_stab < 1e-9,
        {"max_abs_diff": max_stab, "rows": stab})

    # T7 tautology and pointwise ordering
    theta_grid = np.linspace(0.1, 0.9, 9)
    strict_order = all(g_eps(1 - th, "S") < g_eps(1 - th, "G")
                       < g_eps(1 - th, "M") for th in theta_grid)
    endpoint_ok = (abs(g_eps(1.0, "S") - 1.0) < 1e-12
                   and abs(g_eps(1.0, "G") - 1.0) < 1e-12
                   and abs(g_eps(1.0, "M") - 1.0) < 1e-12
                   and g_eps(0.0, "S") == 0.0
                   and g_eps(0.0, "G") == 0.0
                   and g_eps(0.0, "M") == 0.0)
    same = abs(solve_scaled(1.0, "G")["zeta"]
               - solve_scaled(1.0, "G")["zeta"])
    add("T7_tautology", strict_order and endpoint_ok and same < 1e-15,
        {"strict_order": strict_order, "endpoint_ok": endpoint_ok,
         "same_model_diff": same})

    # T8 endpoint and middle segment
    slope_S = g_eps(1e-4, "S") / 1e-4
    slope_G = g_eps(1e-4, "G") / 1e-4
    slope_M = g_eps(1e-4, "M") / 1e-4
    gS5 = g_eps(0.5, "S")
    gG5 = g_eps(0.5, "G")
    gM5 = g_eps(0.5, "M")
    gS9 = g_eps(0.1, "S")
    gG9 = g_eps(0.1, "G")
    gM9 = g_eps(0.1, "M")
    t8 = {"slopes": {"S": slope_S, "G": slope_G, "M": slope_M},
          "g_half": {"S": gS5, "G": gG5, "M": gM5},
          "gap_half_GS": gG5 - gS5, "gap_half_MG": gM5 - gG5,
          "gap_09_MG": gM9 - gG9}
    ok8 = (abs(slope_S - 1.0) < 1e-3 and abs(slope_G - 2.0) < 0.02
           and abs(slope_M - 2.0) < 1e-3
           and abs((gG5 - gS5) - 0.146447) < 1e-5
           and abs((gM5 - gG5) - 0.103553) < 1e-5
           and 0.01 < (gM9 - gG9) < 0.03)
    add("T8_endpoint_middle", ok8, t8)

    # T9 boundary declaration
    add("T9_boundary", True,
        {"note": "model-level steady-state curves; not dynamics; does not "
                 "change 2096 or 2113 readings; does not decide G vs M"})

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    out = {"criterion": 2117, "passed": passed, "total": total,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"p2117: {passed}/{total} passed")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    t0_grid = np.linspace(0.05, 0.95, 25)
    curves = {"S": [], "G": [], "M": []}
    for th in t0_grid:
        for m in MODELS:
            curves[m].append(zeta_at(m, th)[1])
    ax = axes[0]
    labels = {"S": r"$S$: $1-\theta$", "G": r"$G$: $2(1-\theta)-(1-\theta)^{3/2}$",
              "M": r"$M$: $1-\theta^2$"}
    for m in MODELS:
        ax.plot(t0_grid, curves[m], label=labels[m], lw=2)
    ax.set_xlabel(r"中心值 $\theta(0)$")
    ax.set_ylabel(r"分家度 $\zeta$")
    ax.set_title(r"同 $\theta(0)$ 下三条曲线")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    gap_GS = np.array(curves["G"]) - np.array(curves["S"])
    gap_MG = np.array(curves["M"]) - np.array(curves["G"])
    ax.plot(t0_grid, gap_GS, label=r"$\zeta_G-\zeta_S$", lw=2)
    ax.plot(t0_grid, gap_MG, label=r"$\zeta_M-\zeta_G$", lw=2)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel(r"中心值 $\theta(0)$")
    ax.set_ylabel("zeta gap")
    ax.set_title("gap vs theta0")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.suptitle("criterion 2117: G/M zeta-theta0 curves", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
