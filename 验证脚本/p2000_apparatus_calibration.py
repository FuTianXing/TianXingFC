# -*- coding: utf-8 -*-
r"""
p2000_apparatus_calibration.py

[第2000号 P3-12攻坚阶段3·J4] 装置标定：效率、全局死时间与逐站死时间的分层

承接理论攻坚/P3-12攻坚计划 阶段3 判据 J4。第 1998/1999 号把份额本体层
（演化时间平均）与计数层（按份额抽样）闭合。本轮判现象层的装置响应，
并把「死时间」拆成两类：全局死时间（一个探测器，任何事件触发）与逐站死时间
（每站各自的死时间）。首轮读数表明两者对站频率的作用完全不同。

判据（先立，再实现）
--------------------
J4a 效率基线：全局死时间取 0、eta in {0.01,0.1,0.5,1}，归一化站频率对份额的
    TVD 各档 <0.02，TVD 对 eta 的斜率 |s|<0.10（效率只减总计数、不改分布）。
J4b 全局死时间无偏：eta=0.5、tau_d in {0,1,2,4}，归一化站频率对份额的 TVD
    各档 <0.02 且对 tau_d 斜率 |s|<0.10；同时总观测率符合
    lambda^obs = eta*lambda/(1+eta*lambda*tau_d)（死时间作用在探测事件上，
    相对偏差 <2%）。时间统计与空间分布解耦。
J4c 逐站死时间偏置：每站各自死时间、eta=1、tau_d in {0,2,4,8}，TVD 随 tau_d
    单调上升、末档 >0.05（压缩因子 1/(1+lambda*rho_j*tau_d)，高份额站被压）。
J4d 逐站修正可逆：lambda_j = lambda_j^obs/(1-lambda_j^obs*tau_d) 反解后
    TVD 各档 <0.02、档间绝对差 <0.005、末档对未修正的比 <0.1（消掉 90% 以上
    偏置；不用 max/min 比作判据，因反解 Jacobian 放大统计噪声）。
J4e 稀释统计对表：准时源每窗 M 事件、逐事件以 eta 探测，Mandel Q 对 eta 的
    斜率为 -1（-1.0+/-0.15）、截距 |c|<0.05，即第 124 号 Q=-eta。
J4f 修正类型匹配：对全局死时间数据套用逐站反解会过度修正（TVD 至少恶化 2 倍），
    判据量对「装置类型」敏感，修正不是通用公式。

模型：每站独立泊松事件（总率 lambda=1，站按份额 rho 抽）。修正所需参数
lambda 与 tau_d 属装置标定量，不是事后拟合。

确定性种子 20261203。图存 images/p2000_apparatus_calibration.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 256
JC = L // 2
KAPPA = 1.0
K = 0.01
SEED = 20261203
NEV = 1000000
ETA_A = [0.01, 0.1, 0.5, 1.0]
TAU_D = [0.0, 1.0, 2.0, 4.0]
TAU_P = [0.0, 2.0, 4.0, 8.0]
LAM = 1.0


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
    return float(np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[0])


def global_deadtime(times, det_mask, tau_d):
    """全局非瘫痪死时间：任一检测事件后 tau_d 内全部屏蔽。"""
    keep = np.zeros(len(times), dtype=bool)
    t_last = -np.inf
    for i in range(len(times)):
        if det_mask[i] and times[i] - t_last > tau_d:
            keep[i] = True
            t_last = times[i]
    return keep


def per_site_deadtime(times, sites, det_mask, tau_d):
    """逐站非瘫痪死时间：每站自己的 t_last。"""
    keep = np.zeros(len(times), dtype=bool)
    t_last = np.full(L, -np.inf)
    for i in range(len(times)):
        j = sites[i]
        if det_mask[i] and times[i] - t_last[j] > tau_d:
            keep[i] = True
            t_last[j] = times[i]
    return keep


def invert_deadtime(n, t_obs, tau_d):
    """逐站反解 lambda_j = lambda_j^obs/(1 - lambda_j^obs tau_d)，再归一化。"""
    lam_obs = n / t_obs
    denom = np.clip(1.0 - lam_obs * tau_d, 1e-3, None)
    lam_true = lam_obs / denom
    return lam_true / lam_true.sum()


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    H = build_H()
    E, Phi = np.linalg.eigh(H)
    rho = Phi[:, 0] ** 2
    rho = rho / rho.sum()
    t_obs = None
    print("=" * 76)
    print("第2000号 P3-12阶段3 J4：装置标定——效率、全局与逐站死时间")
    print("=" * 76)
    print(f"lambda = {LAM}, N_ev = {NEV}, rho 支撑宽度 = {int((rho > 1e-4).sum())}")

    gaps = rng.exponential(1.0 / LAM, size=NEV)
    times = np.cumsum(gaps)
    t_obs = float(times[-1])
    sites = rng.choice(L, size=NEV, p=rho)
    u = rng.random(NEV)

    # ---------------- J4a：效率基线（无死时间） ----------------
    print("-" * 76)
    tv_a = []
    for eta in ETA_A:
        det = u < eta
        keep = global_deadtime(times, det, 0.0)
        n = np.bincount(sites[keep], minlength=L).astype(float)
        freq = n / n.sum()
        tv_a.append(tv(freq, rho))
        print(f"J4a eta={eta:>5.2f}  TVD(归一频率, 份额) = {tv_a[-1]:.6f}, 登记数 = {int(keep.sum())}")
    s_a = slope(ETA_A, tv_a)
    print(f"J4a TVD 对 eta 斜率 = {s_a:.4f} (|s|<0.10), 各档 max = {max(tv_a):.6f} (<0.02)")

    # ---------------- J4b：全局死时间（分布无偏 + 总率标定） ----------------
    print("-" * 76)
    eta_fix = 0.5
    det_fix = u < eta_fix
    tv_g, rate_g = [], []
    for tau_d in TAU_D:
        keep = global_deadtime(times, det_fix, tau_d)
        n = np.bincount(sites[keep], minlength=L).astype(float)
        freq = n / n.sum()
        tv_g.append(tv(freq, rho))
        rate_g.append(float(keep.sum()) / t_obs)
        pred = eta_fix * LAM / (1.0 + eta_fix * LAM * tau_d)
        print(f"J4b tau_d={tau_d:>4.1f}  TVD={tv_g[-1]:.6f}  观测率={rate_g[-1]:.4f}  预测={pred:.4f}")
    s_g = slope(TAU_D, tv_g)
    rate_dev = max(abs(rate_g[i] - eta_fix * LAM / (1.0 + eta_fix * LAM * TAU_D[i])) / (eta_fix * LAM / (1.0 + eta_fix * LAM * TAU_D[i])) for i in range(len(TAU_D)))
    print(f"J4b TVD 对 tau_d 斜率 = {s_g:.4f} (|s|<0.10), 各档 max = {max(tv_g):.6f} (<0.02), 总率最大相对偏差 = {rate_dev:.4f} (<0.02)")

    # ---------------- J4c/J4d：逐站死时间与反解修正 ----------------
    print("-" * 76)
    tv_p, tv_pc = [], []
    freq_p, pcor_p = [], []
    det_full = np.ones(NEV, dtype=bool)
    for tau_d in TAU_P:
        keep = per_site_deadtime(times, sites, det_full, tau_d)
        n = np.bincount(sites[keep], minlength=L).astype(float)
        freq = n / n.sum()
        p_cor = invert_deadtime(n, t_obs, tau_d) if tau_d > 0 else freq
        tv_p.append(tv(freq, rho))
        tv_pc.append(tv(p_cor, rho))
        freq_p.append(freq)
        pcor_p.append(p_cor)
        print(f"J4c/d tau_d={tau_d:>4.1f}  未修正 TVD={tv_p[-1]:.6f}  修正后 TVD={tv_pc[-1]:.6f}  登记数={int(keep.sum())}")
    mono_p = all(tv_p[i] < tv_p[i + 1] for i in range(len(tv_p) - 1))
    print(f"J4c 单调性 = {mono_p}, 末档 = {tv_p[-1]:.6f} (>0.05)")
    print(f"J4d 修正后 max = {max(tv_pc):.6f} (<0.02), 档间绝对差 = {max(tv_pc)-min(tv_pc):.6f} (<0.005), 末档/未修正 = {tv_pc[-1]/max(tv_p[-1],1e-12):.4f} (<0.1)")

    # ---------------- J4f：修正类型匹配 ----------------
    p_wrong = invert_deadtime(np.bincount(sites[global_deadtime(times, det_fix, TAU_D[-1])], minlength=L).astype(float), t_obs, TAU_D[-1])
    tv_wrong = tv(p_wrong, rho)
    ratio = tv_wrong / max(tv_g[-1], 1e-12)
    print("-" * 76)
    print(f"J4f 对全局数据套逐站反解: TVD = {tv_wrong:.6f}, 相对不修正 {ratio:.2f} 倍 (>=2)")

    # ---------------- J4e：稀释统计 Q = -eta ----------------
    print("-" * 76)
    M = 1000
    R = 2000
    eta_q = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    q_vals = []
    for eta in eta_q:
        hits = rng.random((R, M)) < eta
        n = hits.sum(axis=1)
        q = float(n.var(ddof=1) / n.mean() - 1.0)
        q_vals.append(q)
        print(f"J4e eta={eta:.2f}  Q = {q:.4f} (期望 {-eta:.4f})")
    s_q = slope(eta_q, q_vals)
    c_q = float(np.polyfit(eta_q, q_vals, 1)[1])
    print(f"J4e Q 对 eta 斜率 = {s_q:.4f} (期望 -1.0+/-0.15), 截距 = {c_q:.4f} (|c|<0.05)")

    # ---------------- 判定 ----------------
    print("=" * 76)
    J4a = (max(tv_a) < 0.02) and (abs(s_a) < 0.10)
    J4b = (max(tv_g) < 0.02) and (abs(s_g) < 0.10) and (rate_dev < 0.02)
    J4c = mono_p and (tv_p[-1] > 0.05)
    J4d = (max(tv_pc) < 0.02) and (max(tv_pc) - min(tv_pc) < 0.005) and (tv_pc[-1] / max(tv_p[-1], 1e-12) < 0.1)
    J4e = (abs(s_q + 1.0) <= 0.15) and (abs(c_q) < 0.05)
    J4f = ratio >= 2.0
    verdict = [("J4a", J4a), ("J4b", J4b), ("J4c", J4c), ("J4d", J4d), ("J4e", J4e), ("J4f", J4f)]
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    ax = axes[0, 0]
    ax.plot(ETA_A, tv_a, "o-")
    ax.set_xscale("log")
    ax.set_xlabel("探测效率 eta")
    ax.set_ylabel("TVD（归一频率 vs 份额）")
    ax.set_title("J4a 效率不改变份额分布")
    ax.axhline(0.02, color="gray", ls=":")

    ax = axes[0, 1]
    ax.plot(TAU_D, tv_g, "s-", label="全局死时间")
    ax.plot(TAU_P, tv_p, "^-", label="逐站死时间（未修正）")
    ax.plot(TAU_P, tv_pc, "o-", label="逐站死时间（反解修正）")
    ax.axhline(0.02, color="gray", ls=":")
    ax.set_xlabel("死时间 tau_d")
    ax.set_ylabel("TVD（vs 份额）")
    ax.set_title("J4b/c/d 两类死时间的作用分层")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    x = np.arange(L)
    ax.plot(x, rho, "k-", lw=1.4, label="份额")
    ax.plot(x, freq_p[-1], "s-", ms=2, alpha=0.7, label="逐站未修正（tau_d=8）")
    ax.plot(x, pcor_p[-1], "o-", ms=2, alpha=0.7, label="反解修正后")
    ax.set_xlim(JC - 30, JC + 30)
    ax.set_xlabel("格点")
    ax.set_ylabel("占比")
    ax.set_title("J4d 逐站修正前后对照")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(eta_q, q_vals, "o-", label="实测 Q")
    ax.plot(eta_q, -eta_q, "k--", alpha=0.6, label="Q = -eta")
    ax.set_xlabel("探测效率 eta")
    ax.set_ylabel("Mandel Q")
    ax.set_title("J4e 稀释统计对表第124号")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p2000_apparatus_calibration.png", dpi=140)
    print(f"图已存 images/p2000_apparatus_calibration.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
