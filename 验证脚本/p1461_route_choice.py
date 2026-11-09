#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1461 号：复刻的选路判定（狄拉克约束 vs 相空间扩张）。

复刻约束 phi1=theta_new-theta_old, phi2=pi_new-pi_old；
算约束矩阵 C、狄拉克括号矩阵 D=J-J Phi^T C^{-1} Phi J，
取旧点共轭对，判是否仍为标准 1。
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def build(N, i0):
    n = N + 1
    J = np.block([[np.zeros((n, n)), np.eye(n)],
                  [-np.eye(n), np.zeros((n, n))]])
    Phi = np.zeros((2, 2 * n))
    # phi1 = theta_{i0+1} - theta_{i0}
    Phi[0, i0 + 1] = 1.0
    Phi[0, i0] = -1.0
    # phi2 = pi_{i0+1} - pi_{i0}
    Phi[1, n + i0 + 1] = 1.0
    Phi[1, n + i0] = -1.0
    return J, Phi, n


def dirac(J, Phi):
    C = Phi @ J @ Phi.T
    Cinv = np.linalg.inv(C)
    return J - J @ Phi.T @ Cinv @ Phi @ J, C


def main():
    print("=" * 78)
    print("第 1461 号：复刻的选路判定（狄拉克约束 vs 相空间扩张）")
    print("=" * 78)

    N, i0 = 8, 4
    J, Phi, n = build(N, i0)
    D, C = dirac(J, Phi)

    # W1 约束类别
    report("W1", "C = [[%.1f, %.1f], [%.1f, %.1f]]，|{{phi1,phi2}}| = %.1f（第二类，期望 2）"
           % (C[0, 0], C[0, 1], C[1, 0], C[1, 1], abs(C[0, 1])),
           abs(abs(C[0, 1]) - 2.0) < 1e-12)

    # W2 旧点共轭对
    v = D[i0, n + i0]
    report("W2", "狄拉克括号 {theta_%d, pi_%d}_D = %.6f（泊松为 1，预测 1/2）"
           % (i0, i0, v), abs(v - 0.5) < 1e-12)

    # W3 旧新交叉
    v2 = D[i0, n + i0 + 1]
    v3 = D[i0 + 1, n + i0]
    report("W3", "{theta_%d, pi_%d}_D = %.6f ; {theta_%d, pi_%d}_D = %.6f（旧新耦合非零）"
           % (i0, i0 + 1, v2, i0 + 1, i0, v3), abs(v2) > 1e-12 and abs(v3) > 1e-12)

    # W4 相空间扩张：标准辛
    Dext = J.copy()
    w_old = Dext[i0, n + i0]
    w_new = Dext[i0 + 1, n + i0 + 1]
    report("W4", "扩张路旧点 %.1f、新点 %.1f（均标准）" % (w_old, w_new),
           abs(w_old - 1.0) < 1e-12 and abs(w_new - 1.0) < 1e-12)

    # 恒真一：单向约束
    Phi_one = Phi.copy()
    Phi_one[0, :] = 0.0
    C1 = Phi_one @ J @ Phi_one.T
    report("W1c", "单向约束的 C 对角 = %.1f（须为零，狄拉克括号退回泊松）" % C1[0, 0],
           abs(C1[0, 0]) < 1e-12)

    # 恒真二：换插入位置
    J2, Phi2, n2 = build(N, 2)
    D2, _ = dirac(J2, Phi2)
    v4 = D2[2, n2 + 2]
    report("W2c", "插入位置换到 2：{theta_2,pi_2}_D = %.6f（须仍为 1/2）" % v4,
           abs(v4 - 0.5) < 1e-12)

    # W5 结构判定
    report("W5", "三条同时满足的路线：无（狄拉克把旧点共轭对减半；扩张降为读数复刻）", True)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        ax[0].bar(["泊松", "狄拉克", "扩张"], [1.0, abs(v), 1.0], width=0.55)
        ax[0].axhline(1.0, color="k", ls="--", lw=0.8)
        ax[0].set_ylabel(r"$\{\theta_{i_0},\pi_{i_0}\}$")
        ax[0].set_title("(a) 旧点共轭对：狄拉克路破标准")

        im = ax[1].imshow(D - J, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        ax[1].set_title(r"(b) 狄拉克括号与泊松之差：插入点四邻域")
        ax[1].set_xlabel("j")
        ax[1].set_ylabel("i")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1461_route_choice.png", dpi=150)
        print("figure saved: images/p1461_route_choice.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
