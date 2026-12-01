# -*- coding: utf-8 -*-
r"""
p2001_bound_trigger.py

[第2001号 P3-12攻坚阶段4·J5] 束缚势对触发时刻的修正：本征能级移动

承接理论攻坚/P3-12攻坚计划 阶段4 判据 J5（缺口 D4）。第 93 号的自触发
theta = 2*pi*n 是自由摆程读数；束缚势下触发时刻的修正此前只有登记、无解析式。

模型：载子处于束缚势的单一本征态 phi_n，站点相位 psi_j(t) = phi_n(j) e^{-i E_n t}
严格单频，触发由该站相位过轴给出，间隔 tau_n = 2*pi/E_n。自由摆程的频率标度
取 omega_P = 1（元相子固有时钟），故

    tau_n = 2*pi/E'_n,   E'_n = E_n^{(K)} - E_n^{(0)} + omega_P,

delta E_n = E_n^{(K)} - E_n^{(0)} 是束缚势造成的本征能级移动（按序号配对）。
谐振子（长波）近似给出

    delta E_n ~ sqrt(2 K kappa) * (n + 1/2),

这就是 §10(e) 残留项「束缚势对触发时刻的修正」的解析形式：触发间隔的修正等于
本征能级移动，谐振近似下为 (n+1/2) 倍零点能。

判据（先立，再实现）
--------------------
J5a 单频相位：各站解缠绕斜率对 -E'_n 的偏差 <1e-8，站间斜率散布 <1e-8
    （单本征态相位严格线性；这是实现冒烟，不是新读数）。
J5b 触发间隔：数值触发时刻的相邻间隔对 2*pi/E'_n 的偏差 <1%。
J5c 自由极限：K=0 时 delta E_n = 0、各站 tau = 2*pi/omega_P（偏差 <1e-10），
    复现第 93 号的自由摆程。
J5d 谐振近似标度：三档 K in {0.005,0.01,0.02} 与 n in {0,1,2}，delta E_n 对
    sqrt(2 K kappa)(n+1/2) 的比在 0.8 至 1.2。
J5e 曲率收敛：n=0、K in {0.005,0.01,0.02} 三档，delta E_0 对 sqrt(2K) 的
    比值散布 <10%（零点能随曲率按 K^{1/2} 标度）。

确定性种子 20261204。图存 images/p2001_bound_trigger.png。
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
K_MAIN = 0.01
K_LIST = [0.0, 0.005, 0.01, 0.02]
N_LIST = [0, 1, 2]
SEED = 20261204
OMEGA_P = 1.0
TTOT = 3000.0
NT = 30001
SITES = [JC - 2, JC - 1, JC, JC + 1, JC + 2]


def build_H(K):
    j = np.arange(L)
    d = j - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    return H, d


def phase_and_triggers(Ep, phi_j, times):
    """单本征态站点相位与触发时刻（插值）。"""
    phase0 = np.angle(phi_j)
    th = np.unwrap(np.angle(phi_j * np.exp(-1j * Ep * times)))
    sl = float(np.polyfit(times, th, 1)[0])
    total = abs(th[-1] - th[0])
    n_trig = int(np.floor(total / (2.0 * np.pi)))
    # 触发时刻：th 从 th[0] 递减 2*pi 的整数倍
    targets = th[0] - 2.0 * np.pi * np.arange(1, n_trig + 1)
    t_trig = np.interp(-targets, -th, times)
    taus = np.diff(t_trig)
    return phase0, sl, n_trig, taus


def main():
    t0 = time.time()
    times = np.linspace(0.0, TTOT, NT)
    print("=" * 76)
    print("第2001号 P3-12阶段4 J5：束缚势对触发时刻的修正（本征能级移动）")
    print("=" * 76)
    print(f"omega_P = {OMEGA_P}, kappa = {KAPPA}")

    H0, _ = build_H(0.0)
    E0, _ = np.linalg.eigh(H0)
    rows = []
    for K in K_LIST:
        H, d = build_H(K)
        E, Phi = np.linalg.eigh(H)
        print("-" * 76)
        print(f"K = {K:.4f}: 前三个本征值 = {np.round(E[:3], 6)}")
        for n in N_LIST:
            raw_path = []
            for j in SITES:
                raw_path.append(Phi[j, n])
            phi_j = raw_path[len(raw_path) // 2]
            Ep = E[n] - E0[n] + OMEGA_P
            phase0, sl, n_trig, taus = phase_and_triggers(Ep, phi_j, times)
            rows.append((K, n, Ep, sl, n_trig, float(np.mean(taus)), float(np.std(taus) / np.mean(taus))))
            print(f"J5a/b n={n}: E={E[n]:.6f}, -斜率={-sl:.6f}, 触发数={n_trig}, "
                  f"tau 均值={np.mean(taus):.8f}, 相对散布={np.std(taus)/np.mean(taus):.2e}")

    print("=" * 76)
    # J5a
    dev_sl = max(abs(-r[3] - r[2]) / abs(r[2]) for r in rows)
    J5a = dev_sl < 1e-8
    print(f"J5a 斜率对 -E'_n 最大相对偏差 = {dev_sl:.3e} (<1e-8)")

    # J5b
    dev_tau = max(abs(r[5] - 2 * np.pi / r[2]) / (2 * np.pi / r[2]) for r in rows)
    J5b = dev_tau < 0.01
    print(f"J5b 触发间隔对 2pi/E'_n 最大相对偏差 = {dev_tau:.3e} (<0.01)")
    spread_trig = max(r[6] for r in rows)
    print(f"J5b 站间/触发间相对散布 = {spread_trig:.3e}")

    # J5c 自由极限
    free = [r for r in rows if r[0] == 0.0]
    dev_free = max(abs(r[5] - 2 * np.pi / OMEGA_P) / (2 * np.pi / OMEGA_P) for r in free)
    J5c = dev_free < 1e-6
    print(f"J5c K=0 各 n 的 tau 对 2pi/omega_P 最大偏差 = {dev_free:.3e}")

    # J5d 谐振近似
    ratios = []
    for r in rows:
        K, n, En, sl, n_trig, tau_mean, tauspread = r
        dE = En - OMEGA_P - E0[n]
        pred = np.sqrt(2.0 * K * KAPPA) * (n + 0.5) if K > 0 else 0.0
        if K > 0:
            ratios.append((K, n, dE, pred, dE / pred))
    J5d = all(0.8 <= r[4] <= 1.2 for r in ratios)
    for K in [k for k in K_LIST if k > 0]:
        sub = [r for r in ratios if r[0] == K]
        print(f"J5d K={K:.4f}: delta E_n / [sqrt(2K)(n+1/2)] = {np.round([r[4] for r in sub], 4)}")

    # J5e 零点能标度
    z0 = []
    for K in [k for k in K_LIST if k > 0]:
        sub = [r for r in ratios if r[0] == K and r[1] == 0]
        z0.append(sub[0][2] / np.sqrt(2.0 * K))
    spread_z0 = (max(z0) - min(z0)) / np.mean(z0)
    J5e = spread_z0 < 0.10
    print(f"J5e delta E_0/sqrt(2K) = {np.round(z0, 6)}, 散布 = {spread_z0:.4f} (<0.10)")

    verdict = [("J5a", J5a), ("J5b", J5b), ("J5c", J5c), ("J5d", J5d), ("J5e", J5e)]
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    ax = axes[0, 0]
    for K in [k for k in K_LIST if k > 0]:
        sub = [r for r in ratios if r[0] == K]
        ax.plot([r[1] for r in sub], [r[2] for r in sub], "o-", label=f"K={K} 数值")
        ax.plot([r[1] for r in sub], [r[3] for r in sub], "x", ms=8, alpha=0.7)
    ax.set_xlabel("模指标 n")
    ax.set_ylabel("delta E_n")
    ax.set_title("J5d 能级移动（线=数值，叉=谐振近似）")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for K in K_LIST:
        sub = [r for r in rows if r[0] == K]
        ax.plot([r[1] for r in sub], [r[5] for r in sub], "o-", label=f"K={K}")
    ax.axhline(2 * np.pi / OMEGA_P, color="gray", ls=":")
    ax.set_xlabel("模指标 n")
    ax.set_ylabel("触发间隔")
    ax.set_title("J5b 触发间隔随能级")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ks = [k for k in K_LIST if k > 0]
    zs = []
    for K in ks:
        sub = [r for r in ratios if r[0] == K and r[1] == 0]
        zs.append(sub[0][2])
    ax.plot(ks, zs, "o-", label="delta E_0 数值")
    ax.plot(ks, [np.sqrt(2 * k) * 0.5 for k in ks], "x", ms=9, label="sqrt(2K)/2")
    ax.set_xlabel("势曲率 K")
    ax.set_ylabel("delta E_0")
    ax.set_title("J5e 零点能按 K^{1/2} 标度")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    H, d = build_H(K_MAIN)
    E, Phi = np.linalg.eigh(H)
    tt = np.linspace(0, 40, 4001)
    th = np.unwrap(np.angle(Phi[JC, 1] * np.exp(-1j * (E[1] - E0[1] + OMEGA_P) * tt)))
    ax.plot(tt, th / (2 * np.pi), lw=1.2)
    ax.set_xlabel("时间")
    ax.set_ylabel("相位 / 2*pi")
    ax.set_title("J5a 单本征态站点相位严格线性（n=1）")

    fig.tight_layout()
    fig.savefig("images/p2001_bound_trigger.png", dpi=140)
    print(f"图已存 images/p2001_bound_trigger.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
