# -*- coding: utf-8 -*-
r"""
p2219_calibration_card_budget.py

[第2219号 P3-12真实装置三锚前置核对卡] 标定误差灵敏度、验收阈值与联合预算

承接第 2218 号（联合可辨识性矩阵与最小标定集，8/8）。把 FF 平场、DF 分窗暗场、
PC 近邻符合、DT 死时间四类标定误差的灵敏度写成可执行阈值，并将缺项判据与联合
反解验收线落成核对卡。判据 P1 至 P8，先立后算。

验收目标：份额残差 TVD 上限 T_acc = 0.008。
单类阈值：FF 0.015（逐站相对 RMS）、DF 0.008（绝对份额）、PC 0.08（绝对）、DT 0.12。
联合预算：sum_i (error_i / threshold_i) <= 1。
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
T_ACC = 0.008
TH_FF = 0.015
TH_DF = 0.008
TH_PC = 0.08
TH_DT = 0.12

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


def build_model():
    rng_model = np.random.default_rng(SEED_MODEL)
    Ex, Px = np.linalg.eigh(build_H1(KXYZ[0]))
    Ey, Py = np.linalg.eigh(build_H1(KXYZ[1]))
    Ez, Pz = np.linalg.eigh(build_H1(KXYZ[2]))
    nvecs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    idx = np.arange(L ** 3)
    ii, jj, kk = np.unravel_index(idx, (L, L, L))
    Psi = np.zeros((L ** 3, M), dtype=complex)
    for m, (a, b, c) in enumerate(nvecs):
        Psi[:, m] = Px[ii, a] * Py[jj, b] * Pz[kk, c]
    w = rng_model.dirichlet(np.ones(M))
    c = np.sqrt(w) * np.exp(1j * rng_model.uniform(0, 2 * np.pi, M))
    rho_full = (np.abs(Psi) ** 2) @ (np.abs(c) ** 2)
    rho_full /= rho_full.sum()
    mask = rho_full > 1e-10
    Ns = int(mask.sum())
    rho = rho_full[mask] / rho_full[mask].sum()
    u = np.ones(Ns) / Ns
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
    return dict(rho=rho, u=u, A=A, eta=eta, Ns=Ns)


def inv_rho(o_rate, dw, tau, eta_h, A, u, P_h):
    if tau > 0:
        y = o_rate * tau
        if np.any(y >= 1.0 / np.e):
            return None
        lam = -np.real(lambertw(-y, 0)) / tau
    else:
        lam = o_rate
    p = lam / lam.sum()
    r = (p - dw * u) / (1.0 - dw)
    r = np.clip(r, 0.0, None)
    r /= r.sum()
    q = P_h @ r
    q = np.clip(q, 0.0, None)
    q /= q.sum()
    rh = q / eta_h
    rh = np.clip(rh, 0.0, None)
    rh /= rh.sum()
    return rh


def op_matrix(eps, A, Ns):
    return np.linalg.solve(np.eye(Ns) + eps * A, (1.0 + eps) * np.eye(Ns))


def main():
    t0 = time.time()
    md = build_model()
    rho, u, A, eta, Ns = md["rho"], md["u"], md["A"], md["eta"], md["Ns"]
    q_true = rho * eta
    q_true /= q_true.sum()
    r_true = (q_true + EPS * (A @ q_true)) / (1.0 + EPS)
    p_true = [(1.0 - d) * r_true + d * u for d in DW]
    R0 = XMAX / max(p.max() for p in p_true)
    lam_true = [R0 * p for p in p_true]
    o_true = [l * np.exp(-l * TAU_TRUE) for l in lam_true]
    P_base = op_matrix(EPS, A, Ns)

    def resid_list(tau=TAU_TRUE, eta_h=eta, eps_h=EPS, dw_h=None, P_h=None):
        if dw_h is None:
            dw_h = DW
        if P_h is None:
            P_h = P_base
        vals = []
        for w in range(NWIN):
            rh = inv_rho(o_true[w], dw_h[w], tau, eta_h, A, u, P_h)
            vals.append(tv(rh, rho))
        return np.array(vals)

    def mean_res(**kw):
        return float(np.mean(resid_list(**kw)))

    print("=" * 78)
    print("第2219号 P3-12真实装置三锚前置核对卡：标定误差灵敏度、验收阈值与联合预算")
    print("=" * 78)
    print(f"支撑={Ns}, T_acc={T_ACC}, 阈值: FF={TH_FF}, DF={TH_DF}, PC={TH_PC}, DT={TH_DT}")

    res = {}

    # ---------------- P1 模型与基准反演 ----------------
    base = resid_list()
    base_ok = (Ns == 1662 and abs(rho.max() - 0.011368) < 1e-6 and
               np.max(base) < 1e-6)
    print("-" * 78)
    print(f"P1 基准: 支撑={Ns}, rho_max={rho.max():.6f}, 四窗残差={np.max(base):.2e} "
          f"-> {'通过' if base_ok else '失败'}")
    res["P1"] = base_ok

    # ---------------- P2 灵敏度线性响应 ----------------
    rng_eta = np.random.default_rng(20270401)
    z_lin = rng_eta.standard_normal(Ns)
    z_lin -= z_lin.mean()

    def res_eta(frac, seed=7, sign=1):
        z = np.random.default_rng(seed).standard_normal(Ns)
        z -= z.mean()
        return mean_res(eta_h=eta * np.exp(sign * frac * z))

    half_ff = res_eta(TH_FF / 2.0, seed=7)
    full_ff = res_eta(TH_FF, seed=7)
    half_df = mean_res(dw_h=[d - TH_DF / 2.0 for d in DW])
    full_df = mean_res(dw_h=[d - TH_DF for d in DW])
    P_pc_half = op_matrix(EPS + TH_PC / 2.0, A, Ns)
    P_pc_full = op_matrix(EPS + TH_PC, A, Ns)
    half_pc = mean_res(eps_h=EPS + TH_PC / 2.0, P_h=P_pc_half)
    full_pc = mean_res(eps_h=EPS + TH_PC, P_h=P_pc_full)
    half_dt = mean_res(tau=TAU_TRUE + TH_DT / 2.0, P_h=P_base)
    full_dt = mean_res(tau=TAU_TRUE + TH_DT, P_h=P_base)
    ratios = [full_ff / half_ff, full_df / half_df, full_pc / half_pc, full_dt / half_dt]
    p2_ok = all(1.6 <= r <= 2.4 for r in ratios)
    print(f"P2 线性倍增比: FF={ratios[0]:.2f}, DF={ratios[1]:.2f}, PC={ratios[2]:.2f}, "
          f"DT={ratios[3]:.2f} (均需 1.6 至 2.4) -> {'通过' if p2_ok else '失败'}")
    res["P2"] = p2_ok

    # ---------------- P3 FF 阈值 ----------------
    ff_thr = [res_eta(TH_FF, seed=s) for s in (1, 2, 3)]
    ff_2x = [res_eta(2 * TH_FF, seed=s) for s in (1, 2, 3)]
    p3_ok = (max(ff_thr) <= T_ACC and min(ff_2x) > T_ACC)
    print(f"P3 FF: 阈值{TH_FF} 三图残差={np.round(ff_thr,5).tolist()} (max≤0.008), "
          f"加倍{2*TH_FF} 最小={min(ff_2x):.5f} (>0.008) -> {'通过' if p3_ok else '失败'}")
    res["P3"] = p3_ok

    # ---------------- P4 DF 阈值 ----------------
    df_thr_p = mean_res(dw_h=[d + TH_DF for d in DW])
    df_thr_m = mean_res(dw_h=[d - TH_DF for d in DW])
    df_2x_p = mean_res(dw_h=[d + 2 * TH_DF for d in DW])
    df_2x_m = mean_res(dw_h=[d - 2 * TH_DF for d in DW])
    p4_ok = (max(df_thr_p, df_thr_m) <= T_ACC and max(df_2x_p, df_2x_m) > T_ACC)
    print(f"P4 DF: 阈值{TH_DF} +={df_thr_p:.5f} -={df_thr_m:.5f} (均≤0.008), "
          f"加倍 +={df_2x_p:.5f} -={df_2x_m:.5f} (最坏侧>0.008) -> {'通过' if p4_ok else '失败'}")
    res["P4"] = p4_ok

    # ---------------- P5 PC 阈值 ----------------
    P_plus_t = op_matrix(EPS + TH_PC, A, Ns)
    P_minus_t = op_matrix(EPS - TH_PC, A, Ns)
    P_plus_2 = op_matrix(EPS + 2 * TH_PC, A, Ns)
    P_minus_2 = op_matrix(EPS - 2 * TH_PC, A, Ns)
    pc_thr_p = mean_res(eps_h=EPS + TH_PC, P_h=P_plus_t)
    pc_thr_m = mean_res(eps_h=EPS - TH_PC, P_h=P_minus_t)
    pc_2x_p = mean_res(eps_h=EPS + 2 * TH_PC, P_h=P_plus_2)
    pc_2x_m = mean_res(eps_h=EPS - 2 * TH_PC, P_h=P_minus_2)
    p5_ok = (max(pc_thr_p, pc_thr_m) <= T_ACC and min(pc_2x_p, pc_2x_m) > T_ACC)
    print(f"P5 PC: 阈值{TH_PC} +={pc_thr_p:.5f} -={pc_thr_m:.5f} (均≤0.008), "
          f"加倍 +={pc_2x_p:.5f} -={pc_2x_m:.5f} (均>0.008) -> {'通过' if p5_ok else '失败'}")
    res["P5"] = p5_ok

    # ---------------- P6 DT 阈值 ----------------
    dt_thr_p = mean_res(tau=TAU_TRUE + TH_DT, P_h=P_base)
    dt_thr_m = mean_res(tau=TAU_TRUE - TH_DT, P_h=P_base)
    dt_2x_p = mean_res(tau=TAU_TRUE + 2 * TH_DT, P_h=P_base)
    dt_2x_m = mean_res(tau=TAU_TRUE - 2 * TH_DT, P_h=P_base)
    p6_ok = (max(dt_thr_p, dt_thr_m) <= T_ACC and min(dt_2x_p, dt_2x_m) > T_ACC)
    print(f"P6 DT: 阈值{TH_DT} +={dt_thr_p:.5f} -={dt_thr_m:.5f} (均≤0.008), "
          f"加倍 +={dt_2x_p:.5f} -={dt_2x_m:.5f} (均>0.008) -> {'通过' if p6_ok else '失败'}")
    res["P6"] = p6_ok

    # ---------------- P7 联合预算 ----------------
    z_joint = np.random.default_rng(7).standard_normal(Ns)
    z_joint -= z_joint.mean()
    joint_vals = []
    for s_eta in (1, -1):
        eta_j = eta * np.exp(s_eta * 0.25 * TH_FF * z_joint)
        for s_df in (1, -1):
            dw_j = [d + s_df * 0.25 * TH_DF for d in DW]
            for s_pc in (1, -1):
                eps_j = EPS + s_pc * 0.25 * TH_PC
                P_j = op_matrix(eps_j, A, Ns)
                for s_dt in (1, -1):
                    tau_j = TAU_TRUE + s_dt * 0.25 * TH_DT
                    joint_vals.append(mean_res(tau=tau_j, eta_h=eta_j, eps_h=eps_j,
                                               dw_h=dw_j, P_h=P_j))
    joint_max = max(joint_vals)
    p7_ok = joint_max <= T_ACC
    print(f"P7 联合预算: 各1/4阈值、16组符号最大残差={joint_max:.5f} (≤0.008) "
          f"-> {'通过' if p7_ok else '失败'}")
    res["P7"] = p7_ok

    # ---------------- P8 缺项判据与核对卡 ----------------
    rng_g = np.random.default_rng(20270201)
    g = np.exp(0.45 * rng_g.standard_normal(Ns))
    rho_noff = rho / g
    rho_noff /= rho_noff.sum()
    noff_tvd = tv(rho_noff, rho)
    a_alt = 0.02
    r_noDF = (1.0 - a_alt) * r_true + a_alt * u
    q_noDF = np.linalg.solve(np.eye(Ns) + EPS * A, (1.0 + EPS) * r_noDF)
    q_noDF = np.clip(q_noDF, 0, None)
    q_noDF /= q_noDF.sum()
    rho_noDF = q_noDF / eta
    rho_noDF /= rho_noDF.sum()
    nodf_tvd = tv(rho_noDF, rho)
    rho_noPC = r_true / eta
    rho_noPC /= rho_noPC.sum()
    nopc_tvd = tv(rho_noPC, rho)
    nodt_tvds = []
    for ta in (0.5, 0.8, 1.2, 1.4):
        rh = inv_rho(o_true[0], DW[0], ta, eta, A, u, P_base)
        nodt_tvds.append(tv(rh, rho))
    nodt_min, nodt_max = min(nodt_tvds), max(nodt_tvds)
    missing_vals = [noff_tvd, nodf_tvd, nopc_tvd, nodt_min]
    CARD = {
        "适用": "P3-12 五层链、三维模型、头号验收目标 TVD<=0.008（系统预算，不含统计噪声）",
        "FF": ("均匀漫射平场源（弱光，扣除死时间）逐站测效率图；逐站相对误差 RMS<=1.5%；"
               "缺测或超阈退回补测"),
        "DF": ("遮光/关源同四窗测逐站暗计数，取各窗暗计数份额；绝对误差<=0.008；"
               "同向系统偏置按最坏侧，缺测或超阈退回补测"),
        "PC": ("邻接核 A 已知；用已知点源或局部照射测相邻同刻符合率 C=eps/(1+eps) 反推 eps；"
               "绝对误差<=0.08；缺测或超阈退回补测"),
        "DT": ("信号率跨窗恒定且有四窗漂移时由四窗一致性自标定，可不单测；"
               "否则率扫描/脉冲对测瘫痪死时间，绝对误差<=0.12；缺测则退回补测"),
        "联合验收": ("按死时间→暗计数→串扰→效率反解；比例和 sum(error_i/th_i)<=1；"
                 "四窗等分各<=1/4；联合后份额残差 TVD<=0.008"),
        "缺项判据": "FF/DF/PC 任一缺失或超阈即退回；DT 条件不满足且未测即退回；任一缺项替代份额差见数值",
    }
    card_ok = all(isinstance(v, str) and len(v) > 0 for v in CARD.values())
    p8_ok = (min(missing_vals) > T_ACC and nodt_max > T_ACC and card_ok)
    print("-" * 78)
    print(f"P8 缺项: FF={noff_tvd:.5f}, DF={nodf_tvd:.5f}, PC={nopc_tvd:.5f}, "
          f"DT单窗={nodt_min:.5f}至{nodt_max:.5f} (最小>0.008); 核对卡字段={len(CARD)}项非空 "
          f"-> {'通过' if p8_ok else '失败'}")
    print("核对卡摘要:")
    for k, v in CARD.items():
        print(f"  [{k}] {v}")
    res["P8"] = p8_ok

    npass = sum(1 for k in ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"] if res.get(k))
    print("=" * 78)
    print(f"总判定: {npass}/8 通过; 耗时={time.time()-t0:.2f}s")
    for k in ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]:
        print(f"  {k}: {'通过' if res[k] else '失败'}")

    make_figure([max(ff_thr), max(df_thr_p, df_thr_m), max(pc_thr_p, pc_thr_m),
                 max(dt_thr_p, dt_thr_m)],
                [min(ff_2x), max(df_2x_p, df_2x_m), min(pc_2x_p, pc_2x_m),
                 min(dt_2x_p, dt_2x_m)],
                [noff_tvd, nodf_tvd, nopc_tvd, nodt_min], joint_vals)
    return npass


def make_figure(thr_res, two_res, missing_vals, joint_vals):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    labels = ["FF", "DF", "PC", "DT"]

    ax = axes[0]
    x = np.arange(4)
    ax.bar(x - 0.18, thr_res, width=0.36, color="#2e8b57", label="阈值处残差")
    ax.bar(x + 0.18, two_res, width=0.36, color="#c0392b", label="加倍误差残差")
    ax.axhline(T_ACC, color="black", ls="--", lw=1.3, label="验收线 0.008")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("反演残差 TVD")
    ax.set_title("单锚标定阈值与加倍检验")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    ax.bar(range(4), missing_vals, width=0.55, color=["#c0392b", "#8e44ad", "#16a085", "#d68910"])
    ax.axhline(T_ACC, color="black", ls="--", lw=1.3, label="0.008")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["缺FF", "缺DF", "缺PC", "缺DT\n(单窗最小)"])
    ax.set_ylabel("替代份额与真份额 TVD")
    ax.set_title("缺项判据：任一缺项均越线")
    for i, v in enumerate(missing_vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(missing_vals) * 1.25)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[2]
    x = np.arange(len(joint_vals))
    ax.bar(x, joint_vals, color="#1f6fb2", width=0.7)
    ax.axhline(T_ACC, color="black", ls="--", lw=1.3, label="验收线 0.008")
    ax.set_xlabel("符号组合编号")
    ax.set_ylabel("联合反演残差 TVD")
    ax.set_title("联合预算：各取 1/4 阈值")
    ax.legend(fontsize=8)
    ax.set_ylim(0, T_ACC * 1.5)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig("images/p2219_calibration_card_budget.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
