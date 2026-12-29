# -*- coding: utf-8 -*-
r"""
p2218_joint_identifiability_calibration.py

[第2218号 P3-12联合可辨识性矩阵与最小标定集] 三锚反解、死时间多窗自标定与规范退化

承接第 2217 号（串扰与暗计数漂移，8/8）与第 2212 号（三维真实探测器端到端，8/8）。
把效率、串扰、分窗暗计数、逐站瘫痪死时间合成五层装置响应链，检验四个外部标定锚
FF（平场）、DF（暗场）、PC（近邻符合）、DT（死时间率标定）的必要性与最小集。
判据 S1 至 S8，先立后算。

五层链：rho -> eta -> crosstalk(A,eps) -> dark_w(delta_w) -> paralyzable(tau_d)
观测：四窗归一化分布 p_obs_w 与各窗总观测率 S_w。核心结论：在跨窗信号率恒定、
几何核 A 已知、绝对源强未知的模型类内，FF、DF、PC 为充分且必要的三个外部锚；
DT 可由四窗多窗一致性自标定，若单窗或信号率跨窗不恒定则须补 DT。
"""
import time

import numpy as np
from scipy.special import lambertw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 12
JC = L // 2
KAPPA = 1.0
KXYZ = [0.15, 0.19, 0.23]
M = 8
SEED_MODEL = 20261205
DELTA0 = 0.10
BETA = 1.0
NWIN = 4
A_ETA = 0.6
XMAX = 0.35
EPS = 0.20
TAU_TRUE = 1.0

DW = DELTA0 * (1.0 + BETA * (2.0 * (np.arange(NWIN) + 0.5) / NWIN - 1.0))


def build_H1(K):
    j = np.arange(L)
    d = j - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    return H


def tv(p, q):
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def obs_tvd(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return tv(a / a.sum(), b / b.sum())


def build_model():
    rng_model = np.random.default_rng(SEED_MODEL)
    Hx = build_H1(KXYZ[0])
    Hy = build_H1(KXYZ[1])
    Hz = build_H1(KXYZ[2])
    Ex, Px = np.linalg.eigh(Hx)
    Ey, Py = np.linalg.eigh(Hy)
    Ez, Pz = np.linalg.eigh(Hz)
    nvecs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    idx = np.arange(L ** 3)
    ii, jj, kk = np.unravel_index(idx, (L, L, L))
    Psi = np.zeros((L ** 3, M), dtype=complex)
    for m, (a, b, c) in enumerate(nvecs):
        Psi[:, m] = Px[ii, a] * Py[jj, b] * Pz[kk, c]
    Ev = np.array([Ex[a] + Ey[b] + Ez[c] for a, b, c in nvecs])
    w = rng_model.dirichlet(np.ones(M))
    c = np.sqrt(w) * np.exp(1j * rng_model.uniform(0, 2 * np.pi, M))
    rho_full = (np.abs(Psi) ** 2) @ (np.abs(c) ** 2)
    rho_full /= rho_full.sum()
    rho_const_full = np.abs(Psi[:, 0]) ** 2
    rho_const_full /= rho_const_full.sum()
    mask = rho_full > 1e-10
    Ns = int(mask.sum())
    rho = rho_full[mask] / rho_full[mask].sum()
    rho_const = rho_const_full[mask] / rho_const_full[mask].sum()
    u = np.ones(Ns) / Ns
    tau = 2.0 * np.pi / (Ev[1] - Ev[0])
    coords = np.stack([ii[mask], jj[mask], kk[mask]], axis=1)
    coord_to_idx = {tuple(cc): n for n, cc in enumerate(coords)}
    offs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    A = np.zeros((Ns, Ns))
    for n, (x, y, z) in enumerate(coords):
        nbs = []
        for dx, dy, dz in offs:
            m = coord_to_idx.get(((x + dx) % L, (y + dy) % L, (z + dz) % L))
            if m is not None:
                nbs.append(m)
        A[n, nbs] = 1.0 / len(nbs)
    xc = coords[:, 0].astype(float)
    eta_raw = 0.5 * (1.0 - A_ETA / 2.0 + (A_ETA / 2.0) * np.tanh((xc - JC) / 4.0))
    eta = eta_raw / eta_raw.mean()
    return dict(rho=rho, rho_const=rho_const, u=u, tau=tau, A=A, eta=eta, Ns=Ns)


def invert_full(o_rate, dw, tau, eta_h, eps_h, A, u, P_xt=None):
    if tau > 0:
        y = o_rate * tau
        if np.any(y >= 1.0 / np.e):
            return None
        lam = -lambertw(-y, 0).real / tau
    else:
        lam = o_rate
    p = lam / lam.sum()
    r = (p - dw * u) / (1.0 - dw)
    r = np.clip(r, 0.0, None)
    r /= r.sum()
    if P_xt is not None:
        q = P_xt @ r
    else:
        q = np.linalg.solve(np.eye(len(r)) + eps_h * A, (1.0 + eps_h) * r)
    q = np.clip(q, 0.0, None)
    q /= q.sum()
    rh = q / eta_h
    rh = np.clip(rh, 0.0, None)
    rh /= rh.sum()
    return rh, p, r, q


def main():
    t0 = time.time()
    md = build_model()
    rho = md["rho"]
    u = md["u"]
    A = md["A"]
    eta = md["eta"]
    Ns = md["Ns"]
    tvd_u_rho = tv(u, rho)
    tvd_A_rho = tv(A @ rho, rho)
    print("=" * 78)
    print("第2218号 P3-12联合可辨识性矩阵与最小标定集：三锚反解、死时间多窗自标定与规范退化")
    print("=" * 78)
    print(f"支撑={Ns}, rho_max={rho.max():.6f}, TVD(u,rho)={tvd_u_rho:.6f}, "
          f"TVD(A rho,rho)={tvd_A_rho:.6f}, eta范围=[{eta.min():.3f},{eta.max():.3f}]")

    # ---- 正向五层链 ----
    q_true = rho * eta
    q_true /= q_true.sum()
    r_true = (q_true + EPS * (A @ q_true)) / (1.0 + EPS)
    p_true = [(1.0 - d) * r_true + d * u for d in DW]
    R0 = XMAX / max(p.max() for p in p_true)
    lam_true = [R0 * p for p in p_true]
    o_true = [l * np.exp(-l * TAU_TRUE) for l in lam_true]
    S_true = [float(o.sum()) for o in o_true]
    pobs_true = [o / o.sum() for o in o_true]
    ymax = max(float((l * TAU_TRUE).max()) for l in lam_true)
    print(f"R0={R0:.4f}, S_w={np.round(S_true,4).tolist()}, y_max={ymax:.4f} (<1/e={1/np.e:.4f})")
    P_xt = np.linalg.solve(np.eye(Ns) + EPS * A, (1.0 + EPS) * np.eye(Ns))

    res = {}

    # ---------------- S1 五层链基准与全锚正反演 ----------------
    full_res = []
    for w in range(NWIN):
        rh, _, _, _ = invert_full(o_true[w], DW[w], TAU_TRUE, eta, EPS, A, u)
        full_res.append(tv(rh, rho))
    base_ok = (Ns == 1662 and abs(rho.max() - 0.011368) < 1e-6 and
               abs(tvd_u_rho - 0.756399) < 1e-6 and abs(tvd_A_rho - 0.092081) < 1e-6 and
               max(full_res) < 1e-6 and ymax < 1.0 / np.e)
    print("-" * 78)
    print(f"S1 基准: Ns={Ns}, rho_max={rho.max():.6f}, TVD(u,rho)={tvd_u_rho:.6f}, "
          f"TVD(A rho,rho)={tvd_A_rho:.6f}; 全锚四窗反演残差={max(full_res):.2e} (<1e-6) "
          f"-> {'通过' if base_ok else '失败'}")
    res["S1"] = base_ok

    # ---------------- S2 效率乘法规范（缺 FF） ----------------
    rng = np.random.default_rng(20270201)
    g = np.exp(0.45 * rng.standard_normal(Ns))
    rho_noff = rho / g
    rho_noff /= rho_noff.sum()
    eta_noff = eta * g
    q_noff = rho_noff * eta_noff
    q_noff /= q_noff.sum()
    noff_obs_diff = float(np.max(np.abs(q_noff - q_true)))
    noff_share_tvd = tv(rho_noff, rho)
    s2_ok = (noff_obs_diff < 1e-12 and noff_share_tvd > 0.10)
    print("-" * 78)
    print(f"S2 缺FF: q最大差={noff_obs_diff:.2e} (<1e-12), 份额TVD={noff_share_tvd:.5f} (>0.10) "
          f"-> {'通过' if s2_ok else '失败'}")
    res["S2"] = s2_ok

    # ---------------- S3 暗计数加性规范（缺 DF） ----------------
    a_alt = 0.02
    r_noDF = (1.0 - a_alt) * r_true + a_alt * u
    dw_alt = (DW - a_alt) / (1.0 - a_alt)
    p_diff = max(float(np.max(np.abs((1.0 - dw_alt[w]) * r_noDF + dw_alt[w] * u - p_true[w])))
                 for w in range(NWIN))
    q_noDF = np.linalg.solve(np.eye(Ns) + EPS * A, (1.0 + EPS) * r_noDF)
    q_min_noDF = float(q_noDF.min())
    q_noDF = np.clip(q_noDF, 0.0, None)
    q_noDF /= q_noDF.sum()
    rho_noDF = q_noDF / eta
    rho_noDF /= rho_noDF.sum()
    noDF_share_tvd = tv(rho_noDF, rho)
    beta_alt = DELTA0 * BETA / (DELTA0 - a_alt)
    s3_ok = (p_diff < 1e-12 and noDF_share_tvd > 0.01 and q_min_noDF > 0 and
             abs(beta_alt - 1.25) < 1e-12 and a_alt < DW.min())
    print(f"S3 缺DF: p_w最大差={p_diff:.2e} (<1e-12), 份额TVD={noDF_share_tvd:.5f} (>0.01), "
          f"q_min={q_min_noDF:.2e}>0, beta_alt={beta_alt:.3f}, a=0.02<delta_1={DW.min():.3f} "
          f"-> {'通过' if s3_ok else '失败'}")
    res["S3"] = s3_ok

    # ---------------- S4 串扰单站规范（缺 PC） ----------------
    eps_grid = [0.0, 0.05, 0.10, 0.15]
    s4_diffs, s4_tvds = [], []
    for ep in eps_grid:
        qt = np.linalg.solve(np.eye(Ns) + ep * A, (1.0 + ep) * r_true)
        qt = np.clip(qt, 0.0, None)
        qt /= qt.sum()
        rt = (qt + ep * (A @ qt)) / (1.0 + ep)
        s4_diffs.append(tv(rt, r_true))
        rh = qt / eta
        rh /= rh.sum()
        s4_tvds.append(tv(rh, rho))
    pc_rate = EPS / (1.0 + EPS)
    eps_from_pc = pc_rate / (1.0 - pc_rate)
    s4_ok = (max(s4_diffs) < 1e-6 and s4_tvds[0] > 0.01 and
             abs(eps_from_pc - EPS) < 1e-6)
    print(f"S4 缺PC: eps'网格{eps_grid}, 复现TVD={max(s4_diffs):.2e} (<1e-6), "
          f"eps'=0份额TVD={s4_tvds[0]:.5f} (>0.01), PC率={pc_rate:.6f}, 反推eps={eps_from_pc:.6f} "
          f"-> {'通过' if s4_ok else '失败'}")
    res["S4"] = s4_ok

    # ---------------- S5 死时间单窗规范与多窗自标定 ----------------
    # 单窗：任一 tau' 可改 rho' 精确复现同一窗口观测
    tau_single = [0.5, 0.8, 1.2, 1.4]
    s5_single_diffs, s5_single_tvds = [], []
    for ta in tau_single:
        rh, p, r, q = invert_full(o_true[0], DW[0], ta, eta, EPS, A, u)
        # 正向复现窗口0：由 rh 重建上游，再用 tau' 过死时间
        qf = rh * eta
        qf /= qf.sum()
        rf = (qf + EPS * (A @ qf)) / (1.0 + EPS)
        pf = (1.0 - DW[0]) * rf + DW[0] * u
        # 用反演得到的总前死时间率 R0' = sum(lam) 重建绝对率
        lam_p = -lambertw(-o_true[0] * ta, 0).real / ta if ta > 0 else o_true[0]
        R0p = float(lam_p.sum())
        of = (R0p * pf) * np.exp(-(R0p * pf) * ta)
        s5_single_diffs.append(obs_tvd(of, o_true[0]))
        s5_single_tvds.append(tv(rh, rho))
    # 多窗自标定
    taus = np.unique(np.concatenate([np.arange(0.50, 1.5001, 0.005), np.array([1.0])]))
    costs = []
    for ta in taus:
        rhos = []
        ok = True
        for w in range(NWIN):
            y = o_true[w] * ta
            if np.any(y >= 1.0 / np.e):
                ok = False
                break
            rh, _, _, _ = invert_full(o_true[w], DW[w], ta, eta, EPS, A, u, P_xt=P_xt)
            rhos.append(rh)
        if not ok:
            costs.append(np.inf)
            continue
        mean_rh = np.mean(rhos, axis=0)
        mean_rh /= mean_rh.sum()
        costs.append(sum(tv(rh, mean_rh) for rh in rhos))
    costs = np.array(costs)
    iopt = int(np.argmin(costs))
    tau_opt = float(taus[iopt])
    c_opt = float(costs[iopt])
    cost_09 = float(costs[np.argmin(np.abs(taus - 0.9))])
    cost_11 = float(costs[np.argmin(np.abs(taus - 1.1))])
    s5_ok = (max(s5_single_diffs) < 1e-3 and min(s5_single_tvds) > 0.008 and
             c_opt < 1e-6 and abs(tau_opt - 1.0) < 0.01 and cost_09 > 0.001 and cost_11 > 0.001)
    print(f"S5 单窗: 观测TVD={max(s5_single_diffs):.2e} (<1e-3), 份额TVD={np.round(s5_single_tvds,4).tolist()} (>0.008)")
    print(f"S5 多窗: tau_opt={tau_opt:.4f}, min_cost={c_opt:.2e} (<1e-6), "
          f"cost(0.9)={cost_09:.5f} (>0.001), cost(1.1)={cost_11:.5f} (>0.001) "
          f"-> {'通过' if s5_ok else '失败'}")
    res["S5"] = s5_ok

    # ---------------- S6 三锚联合反解（FF+DF+PC，tau 自标定） ----------------
    full_with_tau = []
    for w in range(NWIN):
        rh, _, _, _ = invert_full(o_true[w], DW[w], tau_opt, eta, EPS, A, u)
        full_with_tau.append(tv(rh, rho))
    s6_ok = (max(full_with_tau) < 1e-6 and abs(tau_opt - 1.0) < 0.01)
    print("-" * 78)
    print(f"S6 三锚联合反解: 四窗残差={['%.2e' % x for x in full_with_tau]} "
          f"(max={max(full_with_tau):.2e}<1e-6), tau_opt={tau_opt:.4f} "
          f"-> {'通过' if s6_ok else '失败'}")
    res["S6"] = s6_ok

    # ---------------- S7 缺锚替代解与错参数敏感性 ----------------
    # 单窗缺 DT 的最大替代份额差
    max_nodt_tvd = max(s5_single_tvds)
    alt_obs = [noff_obs_diff, p_diff, max(s4_diffs), max(s5_single_diffs)]
    alt_tvd = [noff_share_tvd, noDF_share_tvd, s4_tvds[0], max_nodt_tvd]
    # 错参数残差
    wrong = {}
    wrong["tau0.8"] = []
    wrong["delta+0.02"] = []
    wrong["eps+0.1"] = []
    rng7 = np.random.default_rng(20270202)
    eta_wrong = eta * np.exp(0.10 * rng7.standard_normal(Ns))
    wrong["eta_noise10"] = []
    for w in range(NWIN):
        rh, _, _, _ = invert_full(o_true[w], DW[w], 0.8, eta, EPS, A, u, P_xt=P_xt)
        wrong["tau0.8"].append(tv(rh, rho))
        rh, _, _, _ = invert_full(o_true[w], DW[w] + 0.02, TAU_TRUE, eta, EPS, A, u, P_xt=P_xt)
        wrong["delta+0.02"].append(tv(rh, rho))
        rh, _, _, _ = invert_full(o_true[w], DW[w], TAU_TRUE, eta, EPS + 0.1, A, u,
                                  P_xt=np.linalg.solve(np.eye(Ns) + (EPS + 0.1) * A,
                                                       (1.0 + EPS + 0.1) * np.eye(Ns)))
        wrong["eps+0.1"].append(tv(rh, rho))
        rh, _, _, _ = invert_full(o_true[w], DW[w], TAU_TRUE, eta_wrong, EPS, A, u, P_xt=P_xt)
        wrong["eta_noise10"].append(tv(rh, rho))
    wrong_mean = {k: float(np.mean(v)) for k, v in wrong.items()}
    s7_ok = (max(alt_obs) < 1e-3 and min(alt_tvd) > 0.01 and
             wrong_mean["tau0.8"] > 0.005 and wrong_mean["delta+0.02"] > 0.005 and
             wrong_mean["eps+0.1"] > 0.004 and wrong_mean["eta_noise10"] > 0.02)
    print("-" * 78)
    print(f"S7 缺锚替代: 观测TVD={max(alt_obs):.2e} (<1e-3), 份额TVD={np.round(alt_tvd,5).tolist()} (min>0.01)")
    print(f"S7 错参数: tau0.8={wrong_mean['tau0.8']:.5f}, delta+0.02={wrong_mean['delta+0.02']:.5f}, "
          f"eps+0.1={wrong_mean['eps+0.1']:.5f}, eta错10%={wrong_mean['eta_noise10']:.5f} "
          f"-> {'通过' if s7_ok else '失败'}")
    res["S7"] = s7_ok

    # ---------------- S8 最小标定集判定与边界 ----------------
    s8_ok = all(res[k] for k in ["S1", "S2", "S3", "S4", "S5", "S6", "S7"])
    print("=" * 78)
    print("S8 最小标定集判定：")
    print("  必要锚: FF（平场 η）、DF（分窗暗场 δ_w）、PC（近邻符合 ε）")
    print("  条件锚: DT（死时间 τ）在信号率跨窗恒定且存在四窗漂移时由多窗自标定替代；")
    print("          单窗或信号率跨窗不恒定则须补 DT（率扫描/源强标定）")
    print(f"  条件：几何核 A 已知，绝对源强未知；S2 至 S7 全过={s8_ok} -> {'通过' if s8_ok else '失败'}")
    res["S8"] = s8_ok

    npass = sum(1 for k in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"] if res.get(k))
    print("-" * 78)
    print(f"总判定: {npass}/8 通过; 耗时={time.time()-t0:.2f}s")
    for k in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]:
        print(f"  {k}: {'通过' if res[k] else '失败'}")

    make_figure(alt_tvd, taus, costs, tau_opt, wrong_mean)
    return npass


def make_figure(alt_tvd, taus, costs, tau_opt, wrong_mean):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    labels = ["缺FF", "缺DF", "缺PC", "缺DT\n(单窗)"]
    vals = alt_tvd
    ax = axes[0]
    ax.bar(range(4), vals, color=["#c0392b", "#8e44ad", "#16a085", "#d68910"], width=0.55)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_ylabel("替代份额与真份额的 TVD")
    ax.set_title("缺锚时同观测、不同份额")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    good = np.isfinite(costs)
    ax.plot(taus[good], costs[good], color="#1f6fb2", lw=1.8)
    ax.axvline(1.0, color="#c0392b", ls="--", lw=1.4, label="真值 τ=1")
    ax.plot([tau_opt], [0.0], "o", color="black", ms=6, label=f"极小 τ={tau_opt:.3f}")
    ax.set_xlabel("候选死时间 τ'")
    ax.set_ylabel("四窗一致性残差代价")
    ax.set_title("多窗自标定死时间")
    ax.set_xlim(0.5, 1.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    names = ["τ=0.8", "δ+0.02", "ε+0.1", "η错10%"]
    vals2 = [wrong_mean["tau0.8"], wrong_mean["delta+0.02"], wrong_mean["eps+0.1"],
             wrong_mean["eta_noise10"]]
    ax.bar(range(4), vals2, color=["#7f8c8d", "#9b59b6", "#2ecc71", "#e67e22"], width=0.55)
    ax.set_xticks(range(4))
    ax.set_xticklabels(names)
    ax.set_ylabel("反演残差 TVD")
    ax.set_title("错参数留下的残差")
    for i, v in enumerate(vals2):
        ax.text(i, v + 0.0008, f"{v:.4f}", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(vals2) * 1.25)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig("images/p2218_joint_identifiability_calibration.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
