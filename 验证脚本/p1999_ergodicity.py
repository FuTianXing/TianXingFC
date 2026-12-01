# -*- coding: utf-8 -*-
r"""
p1999_ergodicity.py

[第1999号 P3-12攻坚阶段2·J3] 遍历性：时间平均对系综份额的收敛与初条件依赖的分层

承接理论攻坚/P3-12攻坚计划 阶段2 判据 J3。第 1998 号已把「剖面不注入」闭合：
计数占比跟随演化时间平均 rho_lim。本轮判「时间平均是否就是系综份额」，
并把「初条件依赖」拆成两层——相位依赖（应消失）与谱权重依赖（是份额定义的一部分）。

概念分层（判据设计的对象类型前置）
----------------------------------
体系里份额是元相子系综按模式清点的占比。对固定谱权重 w_n 的随机相位纯态系综，
单激发的时间平均 rho_lim = sum_n w_n |phi_n|^2 与相位无关；不同 w 给出不同份额，
这不是遍历性失效，而是份额随系综组成变。故 J3 的对象是「同一 w 下的相位系综」，
不是「所有初态都应给出同一剖面」。

判据（先立，再实现）
--------------------
J3a 相位无关与统计收敛：固定 w、K=64 个随机相位初条件，解析时间平均在
    T in {200,600,2000,6000} 上对 rho_lim 的 TVD 按 T^-1（每条件斜率
    均值 -1.0+/-0.3）；64 个条件末档全部 <0.01（每个初条件都收敛到同一
    份额）；均值随 K 收敛：|均值(16)-均值(64)|/均值(64)<0.10、
    |均值(32)-均值(64)|/均值(64)<0.05。
J3b 混合时间与包络常数：TVD 降到 1% 所需 T_mix 满足 omega*T_mix in [10,100]
    （omega = E_1-E_0）；包络常数 TVD*omega*T 的 K 均值在 [0.1,2]。
J3c 谱权重依赖（分层的第二层）：4 组不同模式数 M in {2,4,6,10}（各自 Dirichlet
    权重），每组时间平均对自身 rho_lim 的 TVD < 0.01，任意两组剖面距离 > 0.1。
J3d 恒真对照：A 组时间平均对 B 组剖面停在距离（|末档-距离| < 0.02、末档 > 0.08），
    对自身剖面 < 0.01。判据量对目标剖面敏感。

确定性种子 20261202。图存 images/p1999_ergodicity.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 256
JC = L // 2
KAPPA = 1.0
K = 0.01
SEED = 20261202
KMAX = 64
TS = np.array([200.0, 600.0, 2000.0, 6000.0])
KS = np.array([2, 4, 8, 16, 32, 64])
M_LIST = [2, 4, 6, 10]


def build_H():
    j = np.arange(L)
    d = j - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    return H


def tv(freq, target):
    return 0.5 * np.abs(freq - target).sum()


def slope(xs, ys):
    return float(np.polyfit(np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float)), 1)[0])


def time_avg_profile(c, E, Phi, modes, T):
    EM = E[modes]
    dE = EM[:, None] - EM[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ph = (1.0 - np.exp(-1j * dE * T)) / (1j * dE * T)
    ph[np.abs(dE) < 1e-12] = 1.0
    coef = np.outer(c, c.conj()) * ph
    PhiM = Phi[:, modes]
    rb = np.einsum("jn,nm,jm->j", PhiM, coef, PhiM.conj())
    return rb


def lim_profile(w, Phi, modes):
    rho = (np.abs(Phi[:, modes]) ** 2) @ w
    return rho / rho.sum()


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    H = build_H()
    E, Phi = np.linalg.eigh(H)
    omega = E[1] - E[0]

    print("=" * 76)
    print("第1999号 P3-12阶段2 J3：遍历性分层——相位无关与谱权重依赖")
    print("=" * 76)
    print(f"omega = E_1-E_0 = {omega:.6f}, 1/omega = {1.0/omega:.4f}")

    # ---------------- J3a：同一 w、16 个随机相位 ----------------
    modes = np.arange(6)
    w = rng.dirichlet(np.ones(6))
    rho_lim = lim_profile(w, Phi, modes)
    phases = rng.uniform(0.0, 2.0 * np.pi, (KMAX, 6))
    cs = np.sqrt(w)[None, :] * np.exp(1j * phases)

    tvd_mat = np.zeros((KMAX, len(TS)))
    for k in range(KMAX):
        for i, T in enumerate(TS):
            rb = time_avg_profile(cs[k], E, Phi, modes, T)
            tvd_mat[k, i] = tv(np.real(rb), rho_lim)

    sl_k = [slope(TS, tvd_mat[k]) for k in range(KMAX)]
    print("-" * 76)
    print(f"J3a 每条件斜率: 均值 {np.mean(sl_k):.4f}, 范围 [{min(sl_k):.4f}, {max(sl_k):.4f}] (期望 -1.0+/-0.3)")
    print(f"J3a TVD 末档(K=64): 均值 {tvd_mat[:, -1].mean():.6e}, 标准误 {tvd_mat[:, -1].std(ddof=1)/np.sqrt(KMAX):.2e}")

    se_vals = []
    for Kk in KS:
        sub = tvd_mat[:Kk, -1]
        se = float(sub.std(ddof=1) / np.sqrt(Kk))
        se_vals.append(se)
        print(f"J3a K={Kk:>2d}  TVD 均值 {sub.mean():.6e}  标准误 {se:.3e}")
    s_se = slope(KS, se_vals)
    m16, m32, m64 = [float(tvd_mat[:k, -1].mean()) for k in (16, 32, 64)]
    dev16 = abs(m16 - m64) / m64
    dev32 = abs(m32 - m64) / m64
    print(f"J3a SE 对 K 斜率 = {s_se:.4f} (参考 -0.5；TVD 的相位分布重尾，样本标准差在 K<=16 偏小，斜率不可靠)")
    print(f"J3a 末档分布: min {tvd_mat[:, -1].min():.3e}, 中位 {np.median(tvd_mat[:, -1]):.3e}, max {tvd_mat[:, -1].max():.3e} (全部 <0.01)")
    print(f"J3a 均值收敛: |16-64|/64 = {dev16:.4f} (<0.10), |32-64|/64 = {dev32:.4f} (<0.05)")

    # ---------------- J3b：混合时间与包络常数 ----------------
    T_scan = np.logspace(1.0, 5.0, 41)
    tvd_mean = np.zeros_like(T_scan)
    for i, T in enumerate(T_scan):
        vals = [tv(np.real(time_avg_profile(cs[k], E, Phi, modes, T)), rho_lim) for k in range(KMAX)]
        tvd_mean[i] = np.mean(vals)
    env = tvd_mean * omega * T_scan
    idx = np.argmax(tvd_mean < 0.01)
    T_mix = float(T_scan[idx])
    print("-" * 76)
    print(f"J3b TVD 首次降到 0.01 的 T_mix = {T_mix:.1f}, omega*T_mix = {omega*T_mix:.2f} (期望 [10,100])")
    print(f"J3b 包络常数 TVD*omega*T: 中位 {np.median(env):.4f}, 范围 [{env.min():.4f}, {env.max():.4f}] (期望 [0.1,2])")

    # ---------------- J3c：谱权重依赖 ----------------
    profs, tvds_c, dists = [], [], []
    for Mi in M_LIST:
        modes_i = np.arange(Mi)
        wi = rng.dirichlet(np.ones(Mi))
        rho_i = lim_profile(wi, Phi, modes_i)
        profs.append(rho_i)
        vb = np.mean([tv(np.real(time_avg_profile(np.sqrt(wi) * np.exp(1j * rng.uniform(0, 2 * np.pi, Mi)), E, Phi, modes_i, 6000.0)), rho_i) for _ in range(KMAX)])
        tvds_c.append(float(vb))
        print(f"J3c M={Mi:>2d}  自身 TVD(T=6000) = {vb:.6e}")
    for a in range(len(M_LIST)):
        for b in range(a + 1, len(M_LIST)):
            dists.append(float(tv(profs[a], profs[b])))
    print(f"J3c 两两剖面距离: min {min(dists):.4f}, max {max(dists):.4f} (期望 >0.1)")

    # ---------------- J3d：恒真对照 A 对 B ----------------
    modes_b = np.arange(M_LIST[0])
    wb = rng.dirichlet(np.ones(M_LIST[0]))
    rho_b = lim_profile(wb, Phi, modes_b)
    d_ab = float(tv(rho_lim, rho_b))
    tvd_ab = np.array([np.mean([tv(np.real(time_avg_profile(cs[k], E, Phi, modes, T)), rho_b) for k in range(KMAX)]) for T in TS])
    print("-" * 76)
    print(f"J3d 距离 Delta(rho_A, rho_B) = {d_ab:.6f}")
    print(f"J3d A 对 B 各档 TVD = {np.round(tvd_ab, 6)}")
    print(f"J3d 末档 {tvd_ab[-1]:.6f} vs 距离差 {abs(tvd_ab[-1]-d_ab):.6f} (<0.02)")

    # ---------------- 判据判定 ----------------
    print("=" * 76)
    J3a = (abs(np.mean(sl_k) + 1.0) <= 0.3) and (tvd_mat[:, -1].max() < 0.01) and (np.median(tvd_mat[:, -1]) < 1e-3) and (dev16 < 0.10) and (dev32 < 0.05)
    J3b = (10.0 <= omega * T_mix <= 100.0) and (0.1 <= np.median(env) <= 2.0)
    J3c = all(v < 0.01 for v in tvds_c) and (min(dists) > 0.1)
    J3d = (abs(tvd_ab[-1] - d_ab) < 0.02) and (tvd_ab[-1] > 0.08)
    verdict = [("J3a", J3a), ("J3b", J3b), ("J3c", J3c), ("J3d", J3d)]
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    ax = axes[0, 0]
    for k in range(KMAX):
        ax.loglog(TS, tvd_mat[k], "-", color="gray", alpha=0.35, lw=0.8)
    ax.loglog(TS, tvd_mat.mean(axis=0), "ko-", label="64 条件均值")
    ax.set_xticks(TS.tolist())
    ax.set_xticklabels([str(int(t)) for t in TS], fontsize=8)
    ax.plot(TS, tvd_mat.mean(axis=0)[0] * (TS[0] / TS), "k--", alpha=0.5, label="T^{-1} 参考")
    ax.set_xlabel("演化时长 T")
    ax.set_ylabel("对 rho_lim 的 TVD")
    ax.set_title("J3a 相位系综的时间平均收敛")
    ax.xaxis.set_minor_formatter(mtick.NullFormatter())
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    means = np.array([float(tvd_mat[:k, -1].mean()) for k in KS])
    ax.semilogx(KS, means / means[-1], "o-", label="TVD 均值（归一）")
    ax.axhline(1.0, color="gray", ls=":")
    ax.set_xlabel("初条件数 K")
    ax.set_ylabel("末档 TVD 均值 / K=64 值")
    ax.set_title("J3a 均值随 K 收敛")
    ax.xaxis.set_minor_formatter(mtick.NullFormatter())
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    x = np.arange(L)
    for i, (Mi, p) in enumerate(zip(M_LIST, profs)):
        ax.plot(x, p, lw=1.3, label=f"M={Mi}")
    ax.set_xlim(JC - 40, JC + 40)
    ax.set_xlabel("格点")
    ax.set_ylabel("rho_lim")
    ax.set_title("J3c 不同谱权重给出不同份额剖面")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.loglog(TS, tvd_mat.mean(axis=0), "o-", label="A 组时间平均 → A 组剖面")
    ax.loglog(TS, tvd_ab, "s-", label="A 组时间平均 → B 组剖面")
    ax.axhline(d_ab, color="gray", ls=":", label="剖面距离 Delta")
    ax.set_xlabel("演化时长 T")
    ax.set_ylabel("TVD")
    ax.set_title("J3d 恒真对照：不收敛到别的份额")
    ax.xaxis.set_minor_formatter(mtick.NullFormatter())
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p1999_ergodicity.png", dpi=140)
    print(f"图已存 images/p1999_ergodicity.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
