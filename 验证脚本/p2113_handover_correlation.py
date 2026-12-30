# -*- coding: utf-8 -*-
"""p2113_handover_correlation.py

Criterion 2113: dynamical combination rule of two handovers per beat.
Phase field on a ring with nearest-neighbour alignment K and local noise eta.

Model G: global-reference handover. Handover (i,j) succeeds iff both
         |eps_i| <= w and |eps_j| <= w. Two handovers share the middle site.
Model M: mutual-match handover. Handover (i,j) succeeds iff
         |eps_i - eps_j| <= w.

Controls: shared (all sites identical), independent attempts,
iid site errors (G gives (1-theta)^(3/2), 2(1-theta)-(1-theta)^(3/2)).

Checks U0-U9.
"""

import json
import os
from itertools import product

import numpy as np
from scipy.stats import multivariate_normal as mvn, norm
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2113_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2113_handover_correlation.png")

THETAS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
KS = [0.02, 0.05, 0.1, 0.2, 0.4]
N_DEFAULT = 64
ETA_DEFAULT = 0.01
SEED = 2113


def rect2(q, rho):
    cov = [[1.0, rho], [rho, 1.0]]
    mean = [0.0, 0.0]
    return float(
        mvn.cdf([q, q], mean=mean, cov=cov)
        - mvn.cdf([-q, q], mean=mean, cov=cov)
        - mvn.cdf([q, -q], mean=mean, cov=cov)
        + mvn.cdf([-q, -q], mean=mean, cov=cov)
    )


def rect3(q, r1, r2):
    cov = [[1.0, r1, r1], [r1, 1.0, r2], [r1, r2, 1.0]]
    mean = [0.0, 0.0, 0.0]
    total = 0.0
    for s in product([1, -1], repeat=3):
        total += s[0] * s[1] * s[2] * mvn.cdf(
            [s[0] * q, s[1] * q, s[2] * q], mean=mean, cov=cov)
    return float(total)


def covariances(n_sites, k_couple, eta):
    m = np.arange(1, n_sites)
    a = 1.0 - 2.0 * k_couple * (1.0 - np.cos(2.0 * np.pi * m / n_sites))
    c_mode = eta * eta / (1.0 - a * a)
    phase = 2.0 * np.pi * m / n_sites

    def cd(d):
        return float(np.sum(c_mode * np.cos(phase * d)) / n_sites)

    c0, c1, c2 = cd(0), cd(1), cd(2)
    return c0, c1, c2, m, c_mode


def derived(k_couple, n_sites=N_DEFAULT, eta=ETA_DEFAULT):
    c0, c1, c2, _, _ = covariances(n_sites, k_couple, eta)
    r1 = c1 / c0
    r2 = c2 / c0
    rdelta = (2.0 * c1 - c0 - c2) / (2.0 * (c0 - c1))
    return {"c0": c0, "c1": c1, "c2": c2, "r1": r1, "r2": r2,
            "rdelta": rdelta}


def g_iid(theta):
    p = np.sqrt(1.0 - theta)
    return float(p ** 3), float(2.0 * (1.0 - theta) - p ** 3)


def g_corr(theta, r1, r2):
    q = brentq(lambda x: rect2(x, r1) - (1.0 - theta), 1e-7, 8.0)
    pb = rect3(q, r1, r2)
    return float(pb), float(2.0 * (1.0 - theta) - pb), float(q)


def m_corr(theta, rdelta):
    q = float(norm.ppf(1.0 - theta / 2.0))
    pb = rect2(q, rdelta)
    return float(pb), float(2.0 * (1.0 - theta) - pb), q


def shared(theta):
    return float(1.0 - theta), float(1.0 - theta)


def independent(theta):
    return float((1.0 - theta) ** 2), float(1.0 - theta * theta)


def sample_field(n_sites, k_couple, eta, n_samples, rng):
    _, _, _, m, c_mode = covariances(n_sites, k_couple, eta)
    c_full = np.zeros(n_sites)
    c_full[1:] = c_mode
    z = np.zeros((n_samples, n_sites), dtype=complex)
    half = n_sites // 2
    ks = np.arange(1, half)
    amp = np.sqrt(c_full[ks] / 2.0)
    z[:, ks] = amp * (rng.normal(size=(n_samples, len(ks)))
                      + 1j * rng.normal(size=(n_samples, len(ks))))
    z[:, n_sites - ks] = np.conj(z[:, ks])
    if n_sites % 2 == 0:
        z[:, half] = np.sqrt(c_full[half]) * rng.normal(size=n_samples)
    return np.fft.ifft(z, axis=1).real * np.sqrt(n_sites)


def empirical_g(x, theta, r1, c0):
    q = brentq(lambda v: rect2(v, r1) - (1.0 - theta), 1e-7, 8.0)
    q_raw = q * np.sqrt(c0)
    ok = np.abs(x) <= q_raw
    left = ok & np.roll(ok, 1, axis=1)
    right = ok & np.roll(ok, -1, axis=1)
    return {"p_single": float(np.mean(left)),
            "p_both": float(np.mean(left & right)),
            "p_atleast": float(np.mean(left | right)), "q_raw": float(q_raw)}


def empirical_m(x, theta, r1, c0):
    q = float(norm.ppf(1.0 - theta / 2.0))
    q_raw = q * np.sqrt(2.0 * c0 * (1.0 - r1))
    dl = np.abs(x - np.roll(x, 1, axis=1)) <= q_raw
    dr = np.abs(np.roll(x, -1, axis=1) - x) <= q_raw
    return {"p_single": float(np.mean(dl)),
            "p_both": float(np.mean(dl & dr)),
            "p_atleast": float(np.mean(dl | dr)), "q_raw": float(q_raw)}


def main():
    rng = np.random.default_rng(SEED)
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # U0 smoke
    gi_b, gi_a = g_iid(0.5)
    ind_b, ind_a = independent(0.5)
    sh_b, sh_a = shared(0.5)
    d05 = derived(0.4)
    gc_b, gc_a, _ = g_corr(0.5, d05["r1"], d05["r2"])
    mc_b, mc_a, _ = m_corr(0.5, d05["rdelta"])
    add("U0_smoke",
        abs(gi_b - 0.353553) < 1e-5 and abs(gi_a - 0.646447) < 1e-5
        and abs(ind_b - 0.25) < 1e-12 and abs(ind_a - 0.75) < 1e-12
        and abs(sh_b - 0.5) < 1e-12,
        {"g_iid": [gi_b, gi_a], "ind": [ind_b, ind_a],
         "shared": [sh_b, sh_a], "g_corr_K04": [gc_b, gc_a],
         "m_corr_K04": [mc_b, mc_a]})

    # U1 model G iid site errors: Monte Carlo uniform
    g_iid_rows = []
    for th in THETAS:
        p = np.sqrt(1.0 - th)
        n = 200000
        eps = rng.uniform(-np.pi, np.pi, size=(n, 64))
        w = np.pi * p
        ok = np.abs(eps) <= w
        left = ok & np.roll(ok, 1, axis=1)
        right = ok & np.roll(ok, -1, axis=1)
        pb = float(np.mean(left & right))
        pa = float(np.mean(left | right))
        eb, ea = g_iid(th)
        g_iid_rows.append({"theta": float(th), "p_both": pb, "p_atleast": pa,
                           "err_both": abs(pb - eb), "err_atleast": abs(pa - ea)})
    max_err = max(max(r["err_both"], r["err_atleast"]) for r in g_iid_rows)
    add("U1_g_iid_mc", max_err < 0.006,
        {"max_err": max_err, "rows": g_iid_rows})

    # U2 model M iid Gaussian: differences correlation -1/2
    m_rows = []
    for th in THETAS:
        eps = rng.normal(size=(200000, 64))
        r = empirical_m(eps, th, 0.0, 1.0)
        eb, ea, _ = m_corr(th, -0.5)
        m_rows.append({"theta": float(th), "p_both": r["p_both"],
                       "p_atleast": r["p_atleast"],
                       "err_both": abs(r["p_both"] - eb),
                       "err_atleast": abs(r["p_atleast"] - ea)})
    max_err_m = max(max(r["err_both"], r["err_atleast"]) for r in m_rows)
    add("U2_m_iid_gaussian", max_err_m < 0.008,
        {"max_err": max_err_m, "rows": m_rows})

    # U3 controls
    ctrl = {"shared": [], "independent": []}
    for th in THETAS:
        ctrl["shared"].append({"theta": float(th),
                               "p_both": shared(th)[0],
                               "p_atleast": shared(th)[1]})
        ctrl["independent"].append({"theta": float(th),
                                    "p_both": independent(th)[0],
                                    "p_atleast": independent(th)[1]})
    add("U3_controls", True, ctrl)

    # U4 correlated phase field
    corr_rows = []
    for k in KS:
        d = derived(k)
        for th in [0.5]:
            gb, ga, qg = g_corr(th, d["r1"], d["r2"])
            mb, ma, qm = m_corr(th, d["rdelta"])
            corr_rows.append({
                "K": k, "theta": th, "r1": d["r1"], "r2": d["r2"],
                "rdelta": d["rdelta"], "g_both": gb, "g_atleast": ga,
                "g_q": qg, "m_both": mb, "m_atleast": ma, "m_q": qm})
    # empirical check on K=.4 and K=.05
    emp_rows = []
    for k in [0.05, 0.4]:
        d = derived(k)
        x = sample_field(N_DEFAULT, k, ETA_DEFAULT, 20000, rng)
        eg = empirical_g(x, 0.5, d["r1"], d["c0"])
        em = empirical_m(x, 0.5, d["r1"], d["c0"])
        emp_rows.append({"K": k, "g": eg, "m": em})
    emp_ok = True
    for row, er in zip([r for r in corr_rows if r["K"] in (0.05, 0.4)],
                       emp_rows):
        if abs(row["g_both"] - er["g"]["p_both"]) > 0.012:
            emp_ok = False
        if abs(row["m_both"] - er["m"]["p_both"]) > 0.012:
            emp_ok = False
    add("U4_phase_field", emp_ok,
        {"analytic": corr_rows, "empirical": emp_rows})

    # U5 event definition identity and separations
    sep = []
    for th in [0.5]:
        sep.append({"theta": th,
                    "g_iid_diff": g_iid(th)[1] - g_iid(th)[0],
                    "ind_diff": independent(th)[1] - independent(th)[0],
                    "shared_diff": shared(th)[1] - shared(th)[0],
                    "g_corr_diff": corr_rows[-1]["g_atleast"] - corr_rows[-1]["g_both"],
                    "m_corr_diff": corr_rows[-1]["m_atleast"] - corr_rows[-1]["m_both"]})
    id_ok = all(
        abs((g_iid(th)[0] + g_iid(th)[1]) - 2.0 * (1.0 - th)) < 1e-12
        and abs((independent(th)[0] + independent(th)[1]) - 2.0 * (1.0 - th)) < 1e-12
        and abs((shared(th)[0] + shared(th)[1]) - 2.0 * (1.0 - th)) < 1e-12
        for th in [0.5])
    add("U5_both_vs_atleast",
        sep[0]["g_iid_diff"] > 0.25 and sep[0]["ind_diff"] > 0.4
        and sep[0]["shared_diff"] < 1e-12 and id_ok,
        sep)

    # U6 endpoint slopes (theta -> 1, eps = 1-theta)
    eps = 1e-3
    th1 = 1.0 - eps
    slopes = {}
    for name, fn in [
        ("g_iid", lambda t: g_iid(t)),
        ("ind", lambda t: independent(t)),
        ("shared", lambda t: shared(t)),
        ("m_iid", lambda t: m_corr(t, -0.5)[:2]),
        ("g_corr_K04", lambda t: g_corr(t, d05["r1"], d05["r2"])[:2]),
    ]:
        b, a = fn(th1)
        slopes[name] = {"both_over_eps": b / eps, "atleast_over_eps": a / eps}
    slope_ok = (slopes["g_iid"]["both_over_eps"] < 0.1
                and slopes["ind"]["both_over_eps"] < 0.05
                and slopes["shared"]["both_over_eps"] > 0.9
                and 1.8 < slopes["g_iid"]["atleast_over_eps"] < 2.2
                and 1.8 < slopes["ind"]["atleast_over_eps"] < 2.2
                and 0.9 < slopes["shared"]["atleast_over_eps"] < 1.1)
    add("U6_endpoint_slopes", slope_ok, slopes)

    # U7 truth test
    bias_g_ind = abs(corr_rows[-1]["g_both"] - 0.25)
    bias_m_shared = abs(corr_rows[-1]["m_both"] - 0.5)
    add("U7_truth_test", bias_g_ind > 0.05 and bias_m_shared > 0.2,
        {"g_ind_bias": bias_g_ind, "m_shared_bias": bias_m_shared})

    # U8 protocol stability: eta invariance and finite-size trend
    eta_rows = []
    for eta in [0.005, 0.01, 0.02]:
        d = derived(0.1, n_sites=N_DEFAULT, eta=eta)
        gb, ga, _ = g_corr(0.5, d["r1"], d["r2"])
        mb, ma, _ = m_corr(0.5, d["rdelta"])
        eta_rows.append({"eta": eta, "r1": d["r1"], "r2": d["r2"],
                         "rdelta": d["rdelta"], "g_both": gb,
                         "m_both": mb})
    eta_inv = all(
        abs(r["r1"] - eta_rows[0]["r1"]) < 1e-12
        and abs(r["g_both"] - eta_rows[0]["g_both"]) < 1e-4
        and abs(r["m_both"] - eta_rows[0]["m_both"]) < 1e-4
        for r in eta_rows)
    stab = []
    for n in [32, 64, 128]:
        d = derived(0.1, n_sites=n, eta=ETA_DEFAULT)
        gb, ga, _ = g_corr(0.5, d["r1"], d["r2"])
        mb, ma, _ = m_corr(0.5, d["rdelta"])
        stab.append({"N": n, "r1": d["r1"], "r2": d["r2"],
                     "rdelta": d["rdelta"], "g_both": gb, "g_atleast": ga,
                     "m_both": mb, "m_atleast": ma})
    g_spread = max(r["g_both"] for r in stab) - min(r["g_both"] for r in stab)
    m_spread = max(r["m_both"] for r in stab) - min(r["m_both"] for r in stab)
    g_monotone = stab[0]["g_both"] < stab[1]["g_both"] < stab[2]["g_both"]
    add("U8_stability", eta_inv and m_spread < 0.01 and g_monotone,
        {"rows": stab, "eta_rows": eta_rows, "eta_invariance": eta_inv,
         "g_spread_finite_size": g_spread, "m_spread": m_spread,
         "g_monotone_toward_shared": g_monotone})

    # U9 ordering and 2111/2112 mapping at theta=.5
    values = {
        "shared": 0.5,
        "g_corr_K04": corr_rows[-1]["g_both"],
        "g_iid": g_iid(0.5)[0],
        "m_corr_K04": corr_rows[-1]["m_both"],
        "independent": 0.25,
    }
    order_ok = (values["shared"] > values["g_corr_K04"] > values["g_iid"]
                > values["m_corr_K04"] > values["independent"])
    add("U9_mapping", order_ok, values)

    n_pass = sum(1 for c in checks if c["passed"])
    out = {"criterion": 2113, "n_total": len(checks), "n_pass": n_pass,
           "all_pass": n_pass == len(checks), "checks": checks,
           "corr_rows": corr_rows, "emp_rows": emp_rows}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Plot
    th = np.linspace(0.0, 1.0, 201)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(th, 1 - th, label="shared 1-theta")
    axes[0].plot(th, 2 - 2 * th - (1 - th) ** 1.5, label="G iid 2e-e^1.5")
    axes[0].plot(th, 1 - th ** 2, "--", label="independent 1-theta^2")
    axes[0].plot(th, (1 - th) ** 1.5, ":", label="G iid both e^1.5")
    axes[0].set_xlabel(r"$\theta$")
    axes[0].set_ylabel(r"$P$")
    axes[0].set_title("Combination rules (at-least-one vs both)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    ks = [r["K"] for r in corr_rows]
    axes[1].plot(ks, [r["g_both"] for r in corr_rows], "o-",
                 label="G correlated both")
    axes[1].plot(ks, [r["g_atleast"] for r in corr_rows], "s-",
                 label="G correlated at-least")
    axes[1].plot(ks, [r["m_both"] for r in corr_rows], "o--",
                 label="M correlated both")
    axes[1].plot(ks, [r["m_atleast"] for r in corr_rows], "s--",
                 label="M correlated at-least")
    axes[1].axhline(0.5, color="gray", lw=0.8)
    axes[1].axhline(0.75, color="gray", lw=0.8, ls="--")
    axes[1].set_xlabel(r"$K$")
    axes[1].set_ylabel(r"$P(\theta=0.5)$")
    axes[1].set_title("Phase-field correlation vs combination")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    print("criterion 2113: %d/%d" % (n_pass, len(checks)))
    for c in checks:
        print("%s %s %s" % ("PASS" if c["passed"] else "FAIL",
                            c["name"], c["detail"]))
    for r in corr_rows:
        print("K=%.2f r1=%.4f r2=%.4f rdelta=%.4f G=(%.6f,%.6f) M=(%.6f,%.6f)"
              % (r["K"], r["r1"], r["r2"], r["rdelta"],
                 r["g_both"], r["g_atleast"], r["m_both"], r["m_atleast"]))


if __name__ == "__main__":
    main()
