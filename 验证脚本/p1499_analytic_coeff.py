#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1499 号：场均值涨落的精确解析式——C 与 c 的闭式与对表。

全环均值是 AR(1)：W = sqrt(kappa*T/(N*(2-kappa*dt)))，无 O(dt) 修正项。
换 kappa 复判，证明公式是推导出来的而不是拟合出来的。
"""
import os

import numpy as np

FAIL = []
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))

M = 64
T = 8.0
D = 5e-5
DTS = (0.4, 0.2, 0.1)
NS = (25000, 100000, 400000)
KAPS = (1.0, 0.5)
R = 2000
P_UNIFORM = np.full(M, 1.0 / M)


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def run_field(N, dt, kap, rng):
    K = int(round(T / dt))
    lam = N / T
    rho = np.zeros(M)
    for _ in range(K):
        k = int(rng.poisson(lam * dt))
        if k > 0:
            src = rng.multinomial(k, P_UNIFORM).astype(float) / dt
        else:
            src = np.zeros(M)
        lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
        rho += dt * (D * lap - kap * rho + src)
    return rho.mean()


def measure(N, dt, kap, seed):
    rng = np.random.RandomState(seed)
    ms = [run_field(N, dt, kap, rng) for _ in range(R)]
    return float(np.std(ms, ddof=1) / np.mean(ms))


def run_det(N, dt, kap):
    K = int(round(T / dt))
    lam = N / T
    rho = np.zeros(M)
    for _ in range(K):
        k = int(round(lam * dt))
        base, rem = divmod(k, M)
        c = np.full(M, float(base))
        c[:rem] += 1.0
        src = c / dt
        lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
        rho += dt * (D * lap - kap * rho + src)
    return rho.mean()


def w_pred(N, dt, kap):
    return np.sqrt(kap * T / (N * (2.0 - kap * dt)))


def main():
    print("=" * 78)
    print("第 1499 号：场均值涨落的精确解析式（C 与 c 的闭式）")
    print("=" * 78)

    wf = {}
    for kap in KAPS:
        for dt in DTS:
            for N in NS:
                wf[(kap, dt, N)] = measure(N, dt, kap,
                                           seed=int(1e6 * dt) + N // 100 + SEED_OFF)
                print("  kap=%.1f dt=%.2f N=%7d : W=%.6e  解析=%.6e"
                      % (kap, dt, N, wf[(kap, dt, N)], w_pred(N, dt, kap)))

    # V1 kap=1 九格对精确式
    dev1 = max(abs(wf[(1.0, dt, N)] / w_pred(N, dt, 1.0) - 1.0)
               for dt in DTS for N in NS)
    report("V1", "kap=1 九格对解析式最大偏差 %.2f%%" % (100 * dev1), dev1 < 0.06)

    # V2 归一化不变量 = 1
    dev2 = max(abs(wf[(1.0, dt, N)] * np.sqrt(N * (2.0 - 1.0 * dt) / (1.0 * T)) - 1.0)
               for dt in DTS for N in NS)
    report("V2", "归一化不变量 W*sqrt(N*(2-kdt)/(kT)) 九格偏差 %.2f%%（近似式会差 11.8%%）"
           % (100 * dev2), dev2 < 0.06)

    # V3 kap=0.5 同式
    dev4 = max(abs(wf[(0.5, dt, N)] / w_pred(N, dt, 0.5) - 1.0)
               for dt in DTS for N in NS)
    report("V3", "kap=0.5 九格对同一解析式最大偏差 %.2f%%（换参数仍中）"
           % (100 * dev4), dev4 < 0.06)

    # V4 确定性稳态
    ok5 = True
    detail5 = []
    for kap in KAPS:
        for N in NS:
            rho_bar = (N / T) / (kap * M)
            devs = [abs(run_det(N, dt, kap) - rho_bar) / rho_bar for dt in DTS]
            ok5 = ok5 and max(devs) < 0.05
            detail5.append("k%.1fN%d %.2f%%" % (kap, N // 1000, 100 * max(devs)))
    report("V4", "确定性注入对 lambda/(kappa M)：%s（均须 <5%%）" % ", ".join(detail5), ok5)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        mk = {1.0: "o", 0.5: "s"}
        for kap in KAPS:
            for dt in DTS:
                ax[0].loglog(NS, [wf[(kap, dt, N)] for N in NS], mk[kap] + "-",
                             ms=4, label="k=%.1f dt=%.2f" % (kap, dt))
        nn = np.array(NS, dtype=float)
        ax[0].loglog(nn, [w_pred(N, 0.1, 1.0) for N in NS], "k--", lw=1,
                     label="解析 k=1 dt=0.1")
        ax[0].set_xlabel("事件数 N")
        ax[0].set_ylabel(r"$W$")
        ax[0].set_title("(a) 场均值涨落对解析式")
        ax[0].legend(fontsize=6, ncol=2)

        inv = [wf[(1.0, dt, N)] * np.sqrt(N * (2.0 - dt) / T) for dt in DTS for N in NS]
        ax[1].hist(inv, bins=12, range=(0.96, 1.04), color="tab:blue", alpha=0.8)
        ax[1].axvline(1.0, color="k", ls="--", lw=1)
        ax[1].set_xlabel(r"$W\sqrt{N(2-\kappa dt)/(\kappa T)}$")
        ax[1].set_title("(b) 归一化不变量（九格）")
        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1499_analytic_coeff.png", dpi=150)
        print("figure saved: images/p1499_analytic_coeff.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
