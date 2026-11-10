#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1502 号：确定性误差的两项系数——C2 的解析零与 C1 的闭式。

稳态方程与 dt 无关（C2=0）；空间离散误差按 a^2，系数由离散本征值
k_d^2 = (4/a^2) sin^2(ka/2) 给出闭式。
"""
import os

import numpy as np

FAIL = []

D = 1e-3
KAP = 1.0
NMOD = 4
MS = (16, 32, 64)
DT_IT = (0.1, 0.05)


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def build(M):
    a = 1.0 / M
    x = np.arange(M) * a
    A = np.zeros((M, M))
    c = D / a ** 2
    for i in range(M):
        A[i, i] = -2.0 * c - KAP
        A[i, (i + 1) % M] = c
        A[i, (i - 1) % M] = c
    return A, x


def solve_steady(M, n):
    A, x = build(M)
    s = np.ones(M)
    if n > 0:
        s = s + np.cos(2.0 * np.pi * n * x)
    return np.linalg.solve(A, -s), x


def analytic0(M, n):
    a = 1.0 / M
    k = 2.0 * np.pi * n
    kd2 = (4.0 / a ** 2) * np.sin(k * a / 2.0) ** 2
    return 1.0 / KAP + 1.0 / (KAP + D * kd2), 1.0 / KAP + 1.0 / (KAP + D * k ** 2), k


def time_steady(M, n, dt, T=30.0):
    a = 1.0 / M
    x = np.arange(M) * a
    s = 1.0 + np.cos(2.0 * np.pi * n * x)
    rho = np.zeros(M)
    for _ in range(int(round(T / dt))):
        lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
        rho += dt * (D * lap / a ** 2 - KAP * rho + s)
    return rho


def main():
    print("=" * 78)
    print("第 1502 号：确定性误差的两项系数（C2 解析零、C1 闭式）")
    print("=" * 78)

    vals = {}
    for M in MS:
        rho, _ = solve_steady(M, NMOD)
        a0, c0, k = analytic0(M, NMOD)
        vals[M] = (rho[0], a0, c0)
        print("  M=%3d : 数值 rho(0)=%.10f  离散解析=%.10f  连续=%.10f  偏差=%.3e"
              % (M, rho[0], a0, c0, a0 - c0))

    # V1 数值与模态解析一致（实现自检）
    dev1 = max(abs(vals[M][0] / vals[M][1] - 1.0) for M in MS)
    report("V1", "数值稳态与模态解析最大相对偏差 %.2e" % dev1, dev1 < 1e-10)

    # V2 偏差比 = 4（a 减半）
    devs = {M: vals[M][1] - vals[M][2] for M in MS}
    r2 = [devs[MS[i]] / devs[MS[i + 1]] for i in range(len(MS) - 1)]
    dev2 = max(abs(r / 4.0 - 1.0) for r in r2)
    report("V2", "偏差比（a 减半）= %s（期望 4），最大偏差 %.2f%%"
           % (["%.3f" % r for r in r2], 100 * dev2), dev2 < 0.05)

    # V3 闭式 C1*a^2 对 M=64 档偏差
    M = MS[-1]
    a = 1.0 / M
    _, _, k = analytic0(M, NMOD)
    c1_close = D * k ** 2 * (k * a) ** 2 / (12.0 * (KAP + D * k ** 2) ** 2)
    dev3 = abs(devs[M] / c1_close - 1.0)
    report("V3", "M=64 偏差 %.6e 对闭式 C1a^2 %.6e，相对偏差 %.2f%%"
           % (devs[M], c1_close, 100 * dev3), dev3 < 0.05)

    # V4 恒真：均匀源
    dev4 = 0.0
    for M in MS:
        rho, _ = solve_steady(M, 0)
        ref = 1.0 / KAP
        dev4 = max(dev4, abs(rho[0] - ref))
    report("V4", "均匀源偏差最大 %.2e（须 ~0）" % dev4, dev4 < 1e-12)

    # V5 C2 的解析零：两档 dt 的时间迭代与线性解一致
    dev5 = 0.0
    for dt in DT_IT:
        rho_t = time_steady(64, NMOD, dt)
        rho_s, _ = solve_steady(64, NMOD)
        dev5 = max(dev5, np.max(np.abs(rho_t - rho_s)) / np.max(np.abs(rho_s)))
    report("V5", "两档 dt 时间迭代稳态与线性解最大相对差 %.2e（C2=0）" % dev5,
           dev5 < 1e-8)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        for M in MS:
            rho, _ = solve_steady(M, NMOD)
            _, c0, _ = analytic0(M, NMOD)
            ax[0].plot(np.linspace(0, 1, M, endpoint=False), rho, "o-", ms=3, label="M=%d" % M)
        ax[0].plot(np.linspace(0, 1, 400, endpoint=False),
                   1.0 / KAP + np.cos(2 * np.pi * NMOD * np.linspace(0, 1, 400, endpoint=False))
                   / (KAP + D * (2 * np.pi * NMOD) ** 2), "k--", lw=1, label="连续")
        ax[0].set_xlabel("x")
        ax[0].set_ylabel(r"$\rho(x)$")
        ax[0].set_title("(a) 稳态剖面：三档格距与连续解")
        ax[0].legend(fontsize=7)

        mm = np.array(MS, dtype=float)
        ax[1].loglog(1.0 / mm, [abs(devs[M]) for M in MS], "o-", label="偏差")
        ax[1].loglog(1.0 / mm, [abs(devs[MS[-1]]) * (1.0 / mm) ** 2 / (1.0 / MS[-1]) ** 2 for M in MS],
                     "k--", lw=1, label=r"$a^2$")
        ax[1].set_xlabel("格距 a")
        ax[1].set_ylabel("偏差")
        ax[1].set_title("(b) 偏差按 a^2 收敛")
        ax[1].legend(fontsize=8)
        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1502_c1_coefficient.png", dpi=150)
        print("figure saved: images/p1502_c1_coefficient.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
