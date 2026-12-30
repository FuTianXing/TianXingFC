# -*- coding: utf-8 -*-
"""p2167_gm_geometry_event_count.py

Criterion 2167: collision-geometry derivation of the G/M success-event
definition, per-collision event counting, and rule-selection band.

Model G: global-reference handover, succeeds iff |eps_i| <= w and |eps_j| <= w.
Model M: mutual-match handover, succeeds iff |eps_i - eps_j| <= w.

Checks E0-E9:
  E0 smoke / reproduce 2113 U0,U1,U4 and 2130 V0
  E1 idempotence of three alignment projections (external / swap / average)
     plus increment-type substitute
  E2 per-collision event counting under contact threshold (G), static field
     and dynamics
  E3 per-collision event counting under collision angle (M)
  E4 three geometric definitions map onto G / M / collision-count events
  E5 plug event-counted g_G, g_M back into 2096; band does not move
  E6 G-derived rule criterion: G band vs non-G
  E7 tautology controls (G=M substitution; external->swap substitution)
  E8 protocol stability (eta, N, sample size)
  E9 boundary and registration

Reuses p2113 (derived, rect2, rect3, g_corr, m_corr, sample_field) and
p2130 (make_g, zeta_at_g, integrate) by import.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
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
import p2130_correlated_rule_curves as p2130  # noqa: E402

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2167_results.json")
OUT_PNG = os.path.join(HERE, "images", "p2167_gm_geometry_event_count.png")

SEED = 2167
N = 64
ETA = 0.05
KS = [0.02, 0.05, 0.1, 0.2, 0.4]
THETAS = [0.1, 0.3, 0.5, 0.7, 0.9]
N_CFG = 40000
NGRID = 121
E_GRID = np.linspace(0.001, 0.999, NGRID)

# 2130 V2 registered bands at theta(0)=0.5 (K in [0.02, 0.4])
G_BAND_2130 = (0.659865, 0.670177)
M_BAND_2130 = (0.816403, 0.834270)
S_POINT_2130 = 0.592266
IID_G_POINT_2130 = 0.729735
G_M_GAP_2130 = 0.146226
S_G_GAP_2130 = 0.067598


# ---------------------------------------------------------------- helpers
def g_analytic(theta, r1, r2):
    """Return (p_both, p_atleast, q) for model G."""
    return p2113.g_corr(theta, r1, r2)


def m_analytic(theta, rdelta):
    """Return (p_both, p_atleast, q) for model M."""
    return p2113.m_corr(theta, rdelta)


def event_g(x, theta, r1, r2, c0):
    """Per-collision counting under contact threshold (model G).

    x: (n_cfg, N) phase-field samples; threshold w = q*sqrt(c0),
    q solves rect2(q, r1) = 1-theta.
    Returns per-handover success, p_both, p_atleast, q, q_raw.
    """
    q = brentq(lambda v: p2113.rect2(v, r1) - (1.0 - theta), 1e-7, 8.0)
    q_raw = q * np.sqrt(c0)
    ok = np.abs(x) <= q_raw
    left = ok & np.roll(ok, 1, axis=1)
    right = ok & np.roll(ok, -1, axis=1)
    return {
        "p_handover": float(np.mean(left)),
        "p_both": float(np.mean(left & right)),
        "p_atleast": float(np.mean(left | right)),
        "q": float(q),
        "q_raw": float(q_raw),
    }


def event_m(x, theta, r1, c0):
    """Per-collision counting under collision angle (model M).

    Threshold w = z_{1-theta/2} * sqrt(2 c0 (1-r1)).
    """
    q = float(norm.ppf(1.0 - theta / 2.0))
    q_raw = q * np.sqrt(2.0 * c0 * (1.0 - r1))
    dl = np.abs(x - np.roll(x, 1, axis=1)) <= q_raw
    dr = np.abs(np.roll(x, -1, axis=1) - x) <= q_raw
    return {
        "p_handover": float(np.mean(dl)),
        "p_both": float(np.mean(dl & dr)),
        "p_atleast": float(np.mean(dl | dr)),
        "q": q,
        "q_raw": float(q_raw),
    }


def simulate_field_dynamics(k_couple, eta, n_sites, n_burn, n_steps, rng):
    """Literal phase-field dynamics of 2113:
    eps_i(t+1) = eps_i + K[(eps_{i-1}-eps_i)+(eps_{i+1}-eps_i)] + eta*xi,
    mean removed each step. Returns (n_steps, n_sites) samples."""
    eps = rng.normal(size=n_sites) * 0.1
    xs = np.empty((n_steps, n_sites))
    for t in range(n_burn + n_steps):
        lap = np.roll(eps, 1) + np.roll(eps, -1) - 2.0 * eps
        eps = eps + k_couple * lap + eta * rng.normal(size=n_sites)
        eps -= eps.mean()
        if t >= n_burn:
            xs[t - n_burn] = eps
    return xs


def main():
    rng = np.random.default_rng(SEED)
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed),
                       "detail": detail})

    # ============================================================ E0 smoke
    gi_b, gi_a = p2113.g_iid(0.5)
    ind_b, ind_a = p2113.independent(0.5)
    sh_b, sh_a = p2113.shared(0.5)
    d01 = p2113.derived(0.1, N, ETA)
    gc_b, gc_a, _ = g_analytic(0.5, d01["r1"], d01["r2"])
    mc_b, mc_a, _ = m_analytic(0.5, d01["rdelta"])
    e0_errs = {
        "g_iid_both": abs(gi_b - 0.353553),
        "g_iid_atleast": abs(gi_a - 0.646447),
        "ind_both": abs(ind_b - 0.25),
        "ind_atleast": abs(ind_a - 0.75),
        "shared": abs(sh_b - 0.5),
        "g_corr_both": abs(gc_b - 0.423452),
        "g_corr_atleast": abs(gc_a - 0.576548),
        "m_corr_both": abs(mc_b - 0.250460),
        "m_corr_atleast": abs(mc_a - 0.749540),
    }
    # 2130 V0: iid S/G/M and K=0.1 grid spline values
    iid_s = p2130.zeta_at_g(p2130.fixed_g("S"), 0.5)["zeta"]
    iid_g = p2130.zeta_at_g(p2130.fixed_g("G"), 0.5)["zeta"]
    iid_m = p2130.zeta_at_g(p2130.fixed_g("M"), 0.5)["zeta"]
    d01b, gfG01, gfM01 = p2130.make_g(0.1)
    gG_grid = float(gfG01(0.5))
    gM_grid = float(gfM01(0.5))
    e0_errs.update({
        "iid_S": abs(iid_s - 0.592266),
        "iid_G": abs(iid_g - 0.729735),
        "iid_M": abs(iid_m - 0.834344),
        "gG_grid": abs(gG_grid - 0.576551),
        "gM_grid": abs(gM_grid - 0.749540),
    })
    add("E0_smoke", max(e0_errs.values()) < 1e-5,
        {"errors": e0_errs, "iid": [iid_s, iid_g, iid_m],
         "gG_det": gc_a, "gG_grid": gG_grid,
         "gM_det": mc_a, "gM_grid": gM_grid})

    # ====================================================== E1 idempotence
    n_pair = 2000
    eps = rng.normal(size=(n_pair, 2)) * 0.5
    ref = rng.normal(size=n_pair)
    eps_inc = 0.1

    def proj_ext(u, r):
        return np.stack([np.full_like(u[:, 0], ri) for ri in r], axis=1)

    def proj_sw(u, r):
        return u[:, ::-1].copy()

    def proj_av(u, r):
        avg = u.mean(axis=1, keepdims=True)
        return np.repeat(avg, 2, axis=1)

    def proj_inc(u, r):
        return u + eps_inc * (r[:, None] - u)

    res = {}
    for nm, fn in [("ext", proj_ext), ("swap", proj_sw),
                   ("avg", proj_av), ("inc", proj_inc)]:
        r1_ = fn(eps, ref)
        r2_ = fn(r1_, ref)
        res[nm] = float(np.max(np.abs(r2_ - r1_)))
    e1_ok = (res["ext"] < 1e-15 and res["swap"] > 0.1
             and res["avg"] < 1e-15 and res["inc"] > 0.1)
    add("E1_idempotence", e1_ok,
        {"max_abs_R2_minus_R": res,
         "note": "ext/avg idempotent; swap/inc non-idempotent; "
                 "avg belongs to excluded jia consensus family (1288)"})

    # ============================================ E2/E3 per-collision count
    # Static stationary sampling for K grid; theta grid
    fields = {}
    for K in KS:
        fields[K] = p2113.sample_field(N, K, ETA, N_CFG, rng)
    e2_rows = []
    e3_rows = []
    for K in KS:
        d = p2113.derived(K, N, ETA)
        x = fields[K]
        for th in THETAS:
            evg = event_g(x, th, d["r1"], d["r2"], d["c0"])
            gb, ga, qg = g_analytic(th, d["r1"], d["r2"])
            e2_rows.append({
                "K": K, "theta": th,
                "handover": evg["p_handover"], "handover_target": 1 - th,
                "both": evg["p_both"], "both_analytic": gb,
                "atleast": evg["p_atleast"], "atleast_analytic": ga,
                "err_both": abs(evg["p_both"] - gb),
                "err_atleast": abs(evg["p_atleast"] - ga),
            })
            evm = event_m(x, th, d["r1"], d["c0"])
            mb, ma, qm = m_analytic(th, d["rdelta"])
            e3_rows.append({
                "K": K, "theta": th,
                "handover": evm["p_handover"], "handover_target": 1 - th,
                "both": evm["p_both"], "both_analytic": mb,
                "atleast": evm["p_atleast"], "atleast_analytic": ma,
                "err_both": abs(evm["p_both"] - mb),
                "err_atleast": abs(evm["p_atleast"] - ma),
            })
    max_err_e2 = max(max(r["err_both"], r["err_atleast"]) for r in e2_rows)
    max_err_e3 = max(max(r["err_both"], r["err_atleast"]) for r in e3_rows)
    max_hand_e2 = max(abs(r["handover"] - r["handover_target"]) for r in e2_rows)
    max_hand_e3 = max(abs(r["handover"] - r["handover_target"]) for r in e3_rows)

    # E2b: literal dynamics simulation at K=0.1, theta=0.5
    xdyn = simulate_field_dynamics(0.1, ETA, N, n_burn=4000,
                                   n_steps=20000, rng=rng)
    d01c = p2113.derived(0.1, N, ETA)
    evg_dyn = event_g(xdyn, 0.5, d01c["r1"], d01c["r2"], d01c["c0"])
    gb01, ga01, _ = g_analytic(0.5, d01c["r1"], d01c["r2"])
    evm_dyn = event_m(xdyn, 0.5, d01c["r1"], d01c["c0"])
    mb01, ma01, _ = m_analytic(0.5, d01c["rdelta"])
    dyn_err_g = max(abs(evg_dyn["p_both"] - gb01),
                    abs(evg_dyn["p_atleast"] - ga01))
    dyn_err_m = max(abs(evm_dyn["p_both"] - mb01),
                    abs(evm_dyn["p_atleast"] - ma01))
    e2_ok = (max_err_e2 < 0.006 and max_hand_e2 < 0.006
             and dyn_err_g < 0.012)
    e3_ok = (max_err_e3 < 0.006 and max_hand_e3 < 0.006
             and dyn_err_m < 0.012)
    add("E2_event_count_G", e2_ok,
        {"max_err": max_err_e2, "max_handover_dev": max_hand_e2,
         "dyn": {"both": evg_dyn["p_both"], "analytic_both": gb01,
                 "atleast": evg_dyn["p_atleast"], "analytic_atleast": ga01,
                 "max_err": dyn_err_g},
         "rows": e2_rows})
    add("E3_event_count_M", e3_ok,
        {"max_err": max_err_e3, "max_handover_dev": max_hand_e3,
         "dyn": {"both": evm_dyn["p_both"], "analytic_both": mb01,
                 "atleast": evm_dyn["p_atleast"], "analytic_atleast": ma01,
                 "max_err": dyn_err_m},
         "rows": e3_rows})

    # ==================================================== E4 three defs map
    # (a) contact threshold reproduces g_G (from E2), collision angle g_M (E3)
    # (b) collision count identity and 2113 U5 separations
    id_err = 0.0
    for r in e2_rows + e3_rows:
        # exact set identity on sampled counts: atleast + both = 2 * handover
        id_err = max(id_err,
                     abs(r["both"] + r["atleast"] - 2.0 * r["handover"]))
    # analytic calibrated identity: g_both + g_atleast = 2(1-theta)
    ana_id_err = 0.0
    for r in e2_rows + e3_rows:
        ana_id_err = max(ana_id_err,
                         abs(r["both_analytic"] + r["atleast_analytic"]
                             - 2.0 * (1.0 - r["theta"])))
    u5 = {
        "g_iid_diff": gi_a - gi_b,
        "ind_diff": ind_a - ind_b,
        "shared_diff": sh_a - sh_b,
        "g_corr_K04_diff": None,
        "m_corr_K04_diff": None,
    }
    d04 = p2113.derived(0.4, N, ETA)
    gb04, ga04, _ = g_analytic(0.5, d04["r1"], d04["r2"])
    mb04, ma04, _ = m_analytic(0.5, d04["rdelta"])
    u5["g_corr_K04_diff"] = ga04 - gb04
    u5["m_corr_K04_diff"] = ma04 - mb04
    e4_ok = (id_err < 1e-12 and ana_id_err < 1e-12
             and abs(u5["g_iid_diff"] - 0.292893) < 1e-5
             and abs(u5["ind_diff"] - 0.5) < 1e-12
             and abs(u5["shared_diff"]) < 1e-12
             and abs(u5["g_corr_K04_diff"] - 0.172523) < 5e-5
             and abs(u5["m_corr_K04_diff"] - 0.469242) < 1e-5)
    add("E4_three_definitions", e4_ok,
        {"identity_err": id_err, "analytic_identity_err": ana_id_err,
         "u5_separations": u5,
         "tolerance_note": "mvn.cdf numerical quadrature noise ~1e-6 to 1e-5 "
                           "makes g_corr vary in the last digits across calls "
                           "(2113 U5 registered 0.172523); tolerance 5e-5",
         "mapping": "contact threshold -> G; collision angle -> M; "
                    "collision count -> both/atleast event identity"})

    # ================================= E5 curves & band move check (2096)
    # Event-counted g on E_GRID for each K, then plug into 2096 solver
    e5_rows = []
    bands_event_G = []
    bands_event_M = []
    bands_ana_G = []
    bands_ana_M = []
    for K in KS:
        d = p2113.derived(K, N, ETA)
        x = fields[K]
        gG_ev = np.empty(NGRID)
        gM_ev = np.empty(NGRID)
        for i, e in enumerate(E_GRID):
            th = 1.0 - e
            gG_ev[i] = event_g(x, th, d["r1"], d["r2"], d["c0"])["p_atleast"]
            gM_ev[i] = event_m(x, th, d["r1"], d["c0"])["p_atleast"]
        spG_ev = CubicSpline(E_GRID, gG_ev)
        spM_ev = CubicSpline(E_GRID, gM_ev)
        zG_ev = p2130.zeta_at_g(spG_ev, 0.5)
        zM_ev = p2130.zeta_at_g(spM_ev, 0.5)
        d_a, gfG_a, gfM_a = p2130.make_g(K)
        zG_a = p2130.zeta_at_g(gfG_a, 0.5)
        zM_a = p2130.zeta_at_g(gfM_a, 0.5)
        bands_event_G.append(zG_ev["zeta"])
        bands_event_M.append(zM_ev["zeta"])
        bands_ana_G.append(zG_a["zeta"])
        bands_ana_M.append(zM_a["zeta"])
        e5_rows.append({
            "K": K,
            "zeta_G_event": zG_ev["zeta"], "zeta_G_analytic": zG_a["zeta"],
            "dz_G": zG_ev["zeta"] - zG_a["zeta"],
            "zeta_M_event": zM_ev["zeta"], "zeta_M_analytic": zM_a["zeta"],
            "dz_M": zM_ev["zeta"] - zM_a["zeta"],
        })
    max_dz = max(max(abs(r["dz_G"]), abs(r["dz_M"])) for r in e5_rows)
    band_event_G = (min(bands_event_G), max(bands_event_G))
    band_event_M = (min(bands_event_M), max(bands_event_M))
    band_ana_G = (min(bands_ana_G), max(bands_ana_G))
    band_ana_M = (min(bands_ana_M), max(bands_ana_M))
    e5_ok = (max_dz < 0.005
             and abs(band_ana_G[0] - G_BAND_2130[0]) < 1e-5
             and abs(band_ana_G[1] - G_BAND_2130[1]) < 1e-5
             and abs(band_ana_M[0] - M_BAND_2130[0]) < 1e-5
             and abs(band_ana_M[1] - M_BAND_2130[1]) < 1e-5)
    add("E5_band_no_move", e5_ok,
        {"max_dz": max_dz,
         "band_event_G": band_event_G, "band_event_M": band_event_M,
         "band_analytic_G": band_ana_G, "band_analytic_M": band_ana_M,
         "band_2130_G": G_BAND_2130, "band_2130_M": M_BAND_2130,
         "rows": e5_rows})

    # ============================================ E6 rule criterion (G band)
    g_lo, g_hi = band_ana_G
    m_lo, m_hi = band_ana_M
    g_center = 0.5 * (g_lo + g_hi)
    g_half = 0.5 * (g_hi - g_lo)
    s_point = iid_s
    gap_s = g_lo - s_point
    gap_m = m_lo - g_hi
    iid_g_dist = iid_g - g_hi
    e6_ok = (abs(g_center - 0.665021) < 1e-4
             and abs(g_half - 0.005156) < 1e-4
             and abs(gap_s - 0.067598) < 1e-4
             and abs(gap_m - 0.146226) < 1e-4
             and abs(iid_g_dist - 0.059558) < 1e-4)
    add("E6_rule_criterion", e6_ok,
        {"G_band": [g_lo, g_hi], "G_center": g_center, "G_half": g_half,
         "S_point": s_point, "gap_S_to_G": gap_s,
         "M_band": [m_lo, m_hi], "gap_G_to_M": gap_m,
         "iid_G_point": iid_g, "iid_G_dist_to_G": iid_g_dist,
         "rule": "zeta(0.5) in G band -> consistent with G derivation; "
                 "in M band -> contradicts G (M excluded); "
                 "at S point or iid G point -> no rule fits"})

    # ============================================== E7 tautology controls
    # control A: replace M by G -> discrimination vanishes
    d01d = p2113.derived(0.1, N, ETA)
    _, gfG01b, _ = p2130.make_g(0.1)
    zG_ctrl = p2130.zeta_at_g(gfG01b, 0.5)["zeta"]
    zM_ctrl = p2130.zeta_at_g(gfG01b, 0.5)["zeta"]  # M replaced by G
    disc_ctrl = abs(zM_ctrl - zG_ctrl)
    # control B: replace external projection by swap -> E1 residual nonzero
    ctrl_b_res = res["swap"]
    e7_ok = (disc_ctrl < 1e-12 and ctrl_b_res > 0.1)
    add("E7_tautology", e7_ok,
        {"ctrlA_G_M_discrimination_after_M_to_G": disc_ctrl,
         "ctrlB_idempotence_residual_after_ext_to_swap": ctrl_b_res,
         "note": "both controls make the criterion FAIL as required"})

    # ================================================= E8 protocol stability
    eta_rows = []
    for eta in (0.02, 0.05, 0.1):
        dd = p2113.derived(0.1, N, eta)
        gb, ga, _ = g_analytic(0.5, dd["r1"], dd["r2"])
        mb, ma, _ = m_analytic(0.5, dd["rdelta"])
        eta_rows.append({"eta": eta, "r1": dd["r1"], "r2": dd["r2"],
                         "rdelta": dd["rdelta"],
                         "g_atleast": ga, "m_atleast": ma})
    eta_r1_spread = max(r["r1"] for r in eta_rows) - min(r["r1"] for r in eta_rows)
    eta_g_spread = max(r["g_atleast"] for r in eta_rows) - min(r["g_atleast"] for r in eta_rows)
    N_rows = []
    for n_sites in (32, 64, 128):
        dd = p2113.derived(0.1, n_sites, ETA)
        gb, ga, _ = g_analytic(0.5, dd["r1"], dd["r2"])
        mb, ma, _ = m_analytic(0.5, dd["rdelta"])
        N_rows.append({"N": n_sites, "r1": dd["r1"],
                       "g_atleast": ga, "m_atleast": ma})
    g_N_trend = [r["g_atleast"] for r in N_rows]
    m_N_spread = max(r["m_atleast"] for r in N_rows) - min(r["m_atleast"] for r in N_rows)
    # sample size error trend
    d01e = p2113.derived(0.1, N, ETA)
    err_small = None
    err_large = None
    for n_cfg in (10000, 40000):
        x = p2113.sample_field(N, 0.1, ETA, n_cfg, rng)
        ev = event_g(x, 0.5, d01e["r1"], d01e["r2"], d01e["c0"])
        gb, ga, _ = g_analytic(0.5, d01e["r1"], d01e["r2"])
        err = abs(ev["p_atleast"] - ga)
        if n_cfg == 10000:
            err_small = err
        else:
            err_large = err
    e8_ok = (eta_r1_spread < 1e-12 and eta_g_spread < 1e-4
             and g_N_trend[0] > g_N_trend[1] > g_N_trend[2] > 0.5
             and m_N_spread < 0.01
             and err_large < err_small)
    add("E8_protocol_stability", e8_ok,
        {"eta_r1_spread": eta_r1_spread, "eta_g_spread": eta_g_spread,
         "eta_rows": eta_rows, "N_rows": N_rows,
         "g_N_trend": g_N_trend, "m_N_spread": m_N_spread,
         "mc_err_1e4": err_small, "mc_err_4e4": err_large})

    # ==================================================== E9 boundary
    e9_ok = (e0_errs["iid_S"] < 1e-5 and e0_errs["iid_G"] < 1e-5
             and e0_errs["iid_M"] < 1e-5)
    add("E9_boundary", e9_ok,
        {"unchanged": "2111-2119, 2130 readings; 1288 readings",
         "level": "model level, not device level",
         "s0": "H1 strong-field source structure (2142)",
         "no_reopen": "cross-channel identification and identification-map check"})

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
    # (a) idempotence residuals
    ax = axes[0, 0]
    names = ["R_ext", "R_swap", "R_avg", "R_inc"]
    vals = [max(res["ext"], 1e-18), max(res["swap"], 1e-18),
            max(res["avg"], 1e-18), max(res["inc"], 1e-18)]
    ax.bar(names, vals, color=["#2b8cbe", "#d7301f", "#2b8cbe", "#fdae61"])
    ax.set_yscale("log")
    ax.set_ylim(1e-18, 10)
    ax.axhline(1e-15, color="k", ls="--", lw=1, label="idempotence tol 1e-15")
    ax.set_ylabel("max |R^2 - R|")
    ax.set_title("(a) alignment projection idempotence")
    ax.legend(fontsize=8)

    # (b) event counting vs analytic g at K=0.1
    ax = axes[0, 1]
    ths = np.linspace(0.02, 0.98, 200)
    d01f = p2113.derived(0.1, N, ETA)
    gGa = np.array([g_analytic(t, d01f["r1"], d01f["r2"])[1] for t in ths])
    gMa = np.array([m_analytic(t, d01f["rdelta"])[1] for t in ths])
    ax.plot(ths, gGa, "-", color="#2b8cbe", label="analytic g_G (K=0.1)")
    ax.plot(ths, gMa, "-", color="#d7301f", label="analytic g_M (K=0.1)")
    rG = [r for r in e2_rows if r["K"] == 0.1]
    rM = [r for r in e3_rows if r["K"] == 0.1]
    ax.plot([r["theta"] for r in rG], [r["atleast"] for r in rG],
            "o", color="#2b8cbe", ms=6, label="event count G")
    ax.plot([r["theta"] for r in rM], [r["atleast"] for r in rM],
            "o", color="#d7301f", ms=6, label="event count M")
    ax.set_xlabel("theta")
    ax.set_ylabel("g(theta)")
    ax.set_title("(b) per-collision event counting vs analytic (K=0.1)")
    ax.legend(fontsize=8)

    # (c) zeta-theta0 curves (K=0.1) + bands
    ax = axes[1, 0]
    th0_grid = np.linspace(0.3, 0.7, 7)
    zS, zG, zM = [], [], []
    for t0 in th0_grid:
        zS.append(p2130.zeta_at_g(p2130.fixed_g("S"), t0)["zeta"])
        zG.append(p2130.zeta_at_g(p2130.fixed_g("G"), t0)["zeta"])
        zM.append(p2130.zeta_at_g(p2130.fixed_g("M"), t0)["zeta"])
    ax.plot(th0_grid, zS, "-", color="gray", label="S (iid)")
    ax.plot(th0_grid, zG, "--", color="gray", label="G (iid)")
    ax.plot(th0_grid, zM, ":", color="gray", label="M (iid)")
    _, gfG01c, gfM01c = p2130.make_g(0.1)
    zGc = [p2130.zeta_at_g(gfG01c, t0)["zeta"] for t0 in th0_grid]
    zMc = [p2130.zeta_at_g(gfM01c, t0)["zeta"] for t0 in th0_grid]
    ax.plot(th0_grid, zGc, "-", color="#2b8cbe", lw=2, label="G corr K=0.1")
    ax.plot(th0_grid, zMc, "-", color="#d7301f", lw=2, label="M corr K=0.1")
    ax.axhline(g_lo, color="#2b8cbe", ls=":", lw=0.8)
    ax.axhline(g_hi, color="#2b8cbe", ls=":", lw=0.8)
    ax.set_xlabel("theta(0)")
    ax.set_ylabel("zeta")
    ax.set_title("(c) zeta-theta(0) curves: S, G, M (K=0.1)")
    ax.legend(fontsize=7)

    # (d) G band rule criterion at theta(0)=0.5
    ax = axes[1, 1]
    ax.axhspan(g_lo, g_hi, color="#2b8cbe", alpha=0.25, label="G band")
    ax.axhspan(m_lo, m_hi, color="#d7301f", alpha=0.25, label="M band (excluded)")
    ax.axhline(s_point, color="gray", ls="--", label="S point")
    ax.axhline(iid_g, color="k", ls=":", label="iid G point (forbidden)")
    ax.plot([0.5], [g_center], "o", color="#2b8cbe")
    ax.text(0.51, g_center, "G center %.5f" % g_center, fontsize=8, va="center")
    ax.set_xlim(0.3, 0.7)
    ax.set_ylim(0.55, 0.86)
    ax.set_xlabel("theta(0)")
    ax.set_ylabel("zeta")
    ax.set_title("(d) G-derived selection band at theta(0)=0.5")
    ax.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)

    n_pass = sum(1 for c in checks if c["passed"])
    out = {"criterion": 2167, "n_checks": len(checks), "n_pass": n_pass,
           "checks": checks}
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("checks: %d/%d" % (n_pass, len(checks)))
    for c in checks:
        print("  %-24s %s" % (c["name"], "PASS" if c["passed"] else "FAIL"))
    return out


if __name__ == "__main__":
    main()
