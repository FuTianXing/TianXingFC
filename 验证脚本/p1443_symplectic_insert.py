#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1443 号：膨胀背景下冲量步的辛性——复刻插入是否正则变换。

插入变换 theta'=M theta, pi'=N pi；标准辛要求 N M^T = I。
判复刻插入与三种修正的括号矩阵偏差。
设计与期望见 内部草稿/判据设计-膨胀背景下冲量步的辛性（第1443号）.md
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def insertion_matrices(N, i0):
    """复刻插入：返回 M（theta）与 N（pi），均为 (N+1)xN。"""
    M = np.zeros((N + 1, N))
    for i in range(N + 1):
        if i <= i0:
            M[i, i] = 1.0
        elif i == i0 + 1:
            M[i, i0] = 1.0
        else:
            M[i, i - 1] = 1.0
    Nm = M.copy()
    return M, Nm


def bracket(M, N):
    return N @ M.T


def main():
    print("=" * 78)
    print("第 1443 号：膨胀背景下冲量步的辛性（复刻插入是否正则变换）")
    print("=" * 78)

    # Z1 平直冲量步：shear 变换，解析
    Ns = 6
    rng = np.random.RandomState(0)
    A = rng.randn(Ns, Ns)
    F = A + A.T          # 力雅可比对称（=Hessian）时冲量步辛
    dt = 0.1
    J = np.block([[np.eye(Ns), np.zeros((Ns, Ns))],
                  [dt * F, np.eye(Ns)]])
    Om = np.block([[np.zeros((Ns, Ns)), np.eye(Ns)],
                   [-np.eye(Ns), np.zeros((Ns, Ns))]])
    resid = np.max(np.abs(J.T @ Om @ J - Om))
    report("Z1", "平直冲量步（F 对称）J^T Om J - Om 的最大元素 = %.2e（限 1e-14）"
           % resid, resid < 1e-14)
    J2 = np.block([[np.eye(Ns), np.zeros((Ns, Ns))],
                   [dt * A, np.eye(Ns)]])
    resid2 = np.max(np.abs(J2.T @ Om @ J2 - Om))
    report("Z1c", "对照：F 非对称时残差 %.3f（须显著非零）" % resid2, resid2 > 1e-3)

    # Z2 复刻插入
    Nn, i0 = 8, 4
    M, Nm = insertion_matrices(Nn, i0)
    C = bracket(M, Nm)
    dev = C - np.eye(Nn + 1)
    report("Z2", "复刻插入 max|N M^T - I| = %.2f（插入点两处为 1）" % np.max(np.abs(dev)),
           abs(np.max(np.abs(dev)) - 1.0) < 1e-12)

    # Z3a 新点 pi=0
    Na = Nm.copy()
    Na[i0 + 1, :] = 0.0
    Ca = bracket(M, Na) - np.eye(Nn + 1)
    report("Z3a", "修正甲 max|偏| = %.2f（残留一处 1）" % np.max(np.abs(Ca)),
           abs(np.max(np.abs(Ca)) - 1.0) < 1e-12)

    # Z3b 新点 theta 取邻点平均
    Mb = M.copy()
    Mb[i0 + 1, :] = 0.0
    Mb[i0 + 1, i0] = 0.5
    if i0 + 1 < Nn:
        Mb[i0 + 1, i0 + 1] = 0.5
    Cb = bracket(Mb, Nm) - np.eye(Nn + 1)
    diag_new = Cb[i0 + 1, i0 + 1]
    off_new = abs(Cb[i0 + 1, i0])
    report("Z3b", "修正乙 新点对角偏 %.2f（期望 -0.5）、插入邻位 %.2f（期望 1）"
           % (diag_new, off_new),
           abs(diag_new + 0.5) < 1e-12 and abs(off_new - 1.0) < 1e-12)

    # Z3c 独立新点
    Mc = M.copy()
    Mc[i0 + 1, :] = 0.0
    Nc = Nm.copy()
    Nc[i0 + 1, :] = 0.0
    Cc = bracket(Mc, Nc) - np.eye(Nn + 1)
    report("Z3c", "修正丙 新点对角偏 %.2f（期望 -1）" % Cc[i0 + 1, i0 + 1],
           abs(Cc[i0 + 1, i0 + 1] + 1.0) < 1e-12)

    # Z4 偏差随 N 的标度
    vals = []
    for Nn2 in (16, 32):
        M2, N2 = insertion_matrices(Nn2, Nn2 // 2)
        C2 = bracket(M2, N2) - np.eye(Nn2 + 1)
        vals.append(np.max(np.abs(C2)))
    report("Z4", "两档 N 的最大偏差 = %s（须相同，不稀释）" % vals,
           abs(vals[0] - vals[1]) < 1e-12)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0))

        ax[0].imshow(M, cmap="Greys", aspect="auto")
        ax[0].set_title("(a) 复刻插入矩阵 M")
        ax[0].set_xlabel("旧格点")
        ax[0].set_ylabel("新格点")

        im = ax[1].imshow(dev, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        ax[1].set_title(r"(b) $NM^T-I$：插入点两处为 1")
        ax[1].set_xlabel("j")
        ax[1].set_ylabel("i")

        ax[2].bar(["复刻", "甲", "乙", "丙"],
                  [np.max(np.abs(dev)), np.max(np.abs(Ca)),
                   np.max(np.abs(Cb)), np.max(np.abs(Cc))], width=0.55)
        ax[2].set_ylabel(r"$\max\vert NM^T-I\vert$")
        ax[2].set_title("(c) 三种修正均残留偏差")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1443_symplectic_insert.png", dpi=150)
        print("figure saved: images/p1443_symplectic_insert.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
