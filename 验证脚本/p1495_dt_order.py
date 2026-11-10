#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1495 号：dt 与 N 两轴的次序判定。

注入计数层只依赖 lambda*dt（dt^-1/2 发散，次序不可换）；
场层经扩散-衰减时间平滑，窗口均值只依赖 N（两序同终值）。
"""
import os

import numpy as np

FAIL = []
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))

M = 64
T = 8.0
D = 5e-5
KAP = 1.0
DTS = (0.4, 0.2, 0.1)
NS = (25000, 100000, 400000)
R = 2000
P_UNIFORM = np.full(M, 1.0 / M)


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def run_field(N, dt, rng):
    """跑一次实现，返回全环均值、注入计数的和与平方和。"""
    K = int(round(T / dt))
    lam = N / T
    rho = np.zeros(M)
    s1 = 0.0
    s2 = 0.0
    for _ in range(K):
        k = int(rng.poisson(lam * dt))
        s1 += k
        s2 += k * k
        if k > 0:
            counts = rng.multinomial(k, P_UNIFORM).astype(float)
            src = counts / dt
        else:
            src = np.zeros(M)
        lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
        rho += dt * (D * lap - KAP * rho + src)
    return rho.mean(), s1, s2, K


def run_det(N, dt):
    """确定性注入：每步恰 lambda*dt 个事件，均匀分布。"""
    K = int(round(T / dt))
    lam = N / T
    rho = np.zeros(M)
    for _ in range(K):
        k = int(round(lam * dt))
        base, rem = divmod(k, M)
        counts = np.full(M, float(base))
        counts[:rem] += 1.0
        src = counts / dt
        lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
        rho += dt * (D * lap - KAP * rho + src)
    return rho.mean()


def measure(N, dt, seed):
    rng = np.random.RandomState(seed)
    means = []
    s1 = s2 = 0.0
    n = 0
    for _ in range(R):
        m, a1, a2, K = run_field(N, dt, rng)
        means.append(m)
        s1 += a1
        s2 += a2
        n += K
    mu = s1 / n
    var = (s2 - s1 * s1 / n) / (n - 1)
    k_fluct = np.sqrt(var) / mu
    w_fluct = np.std(means, ddof=1) / np.mean(means)
    return k_fluct, w_fluct


def main():
    print("=" * 78)
    print("第 1495 号：dt 与 N 两轴的次序判定")
    print("=" * 78)

    kf = {}
    wf = {}
    for dt in DTS:
        for N in NS:
            a, b = measure(N, dt, seed=int(1e6 * dt) + N // 100 + SEED_OFF)
            kf[(dt, N)] = a
            wf[(dt, N)] = b
            print("  dt=%.2f N=%7d : 注入涨落=%.6f  场窗口涨落=%.6e"
                  % (dt, N, a, b))

    # V1 注入计数涨落 = 1/sqrt(lambda*dt)
    dev1 = max(abs(kf[(dt, N)] * np.sqrt((N / T) * dt) - 1.0)
               for dt in DTS for N in NS)
    report("V1", "注入涨落*sqrt(lambda*dt) 九格最大偏差 %.2f%%（期望 1）"
           % (100 * dev1), dev1 < 0.04)

    # V2 固定 lambda（即固定 N），dt 减半的涨落比 = sqrt2
    r2 = [kf[(DTS[i + 1], N)] / kf[(DTS[i], N)] for N in NS for i in range(2)]
    dev2 = max(abs(r / np.sqrt(2.0) - 1.0) for r in r2)
    report("V2", "dt 减半比值 = %s（期望 1.4142），最大偏差 %.2f%%"
           % (["%.4f" % r for r in r2], 100 * dev2), dev2 < 0.04)

    # V3 固定 dt，N 四倍的涨落比 = 0.5
    r3 = [kf[(dt, NS[i + 1])] / kf[(dt, NS[i])] for dt in DTS for i in range(2)]
    dev3 = max(abs(r / 0.5 - 1.0) for r in r3)
    report("V3", "N 四倍比值 = %s（期望 0.5），最大偏差 %.2f%%"
           % (["%.4f" % r for r in r3], 100 * dev3), dev3 < 0.04)

    # V4a 场窗口涨落对 N 的斜率
    slopes = []
    for dt in DTS:
        la = np.log([float(N) for N in NS])
        lw = np.log([wf[(dt, N)] for N in NS])
        slopes.append(np.polyfit(la, lw, 1)[0])
    dev4 = max(abs(s + 0.5) for s in slopes)
    report("V4a", "场涨落对 N 的斜率 = %s（期望 -0.5）"
           % (["%.4f" % s for s in slopes],), dev4 < 0.06)

    # V4b dt 依赖是线性的、可外推压零（不是 dt 无关）
    res = []
    cvals = []
    for N in NS:
        y = np.array([wf[(dt, N)] for dt in DTS])
        p = np.polyfit(DTS, y, 1)
        cvals.append(p[0] / p[1])
        res.append(max(abs(np.polyval(p, dt) - y[i]) / y[i]
                       for i, dt in enumerate(DTS)))
    report("V4b", "W 对 dt 线性拟合最大相对残差 %.2f%%；dt 斜率/W0 = %s（须 <1，可外推压零）"
           % (100 * max(res), ["%.3f" % c for c in cvals]),
           max(res) < 0.04 and max(abs(c) for c in cvals) < 1.0)

    # 诊断（不判）：两序二重外推在 3x3 网格上恒等，交互项与主效应共线不可估
    g = {(dt, N): np.sqrt(N) * wf[(dt, N)] for dt in DTS for N in NS}
    a_dt = [np.polyfit([1.0 / np.sqrt(N) for N in NS],
                       [g[(dt, N)] for N in NS], 1)[1] for dt in DTS]
    A = np.polyfit(DTS, a_dt, 1)[1]
    c_N = [np.polyfit(DTS, [g[(dt, N)] for dt in DTS], 1)[1] for N in NS]
    B = np.polyfit([1.0 / np.sqrt(N) for N in NS], c_N, 1)[1]
    rows = [[1.0, dt, 1.0 / np.sqrt(N), dt / np.sqrt(N)] for dt in DTS for N in NS]
    coef = np.linalg.lstsq(np.array(rows), np.array([g[(dt, N)] for dt in DTS for N in NS]),
                           rcond=None)[0]
    print("[diag] 二重外推 甲序 %.6f 对乙序 %.6f（差 %.1e，恒等）；交互项 d=%.2f（共线，不可估）"
          % (A, B, A - B, coef[3]))

    # V5 实现自检：确定性注入的场均值与解析稳态 rho_bar = lambda/(kappa*M) 一致
    ok5 = True
    detail5 = []
    for N in NS:
        rho_bar = (N / T) / (KAP * M)
        devs = [abs(run_det(N, dt) - rho_bar) / rho_bar for dt in DTS]
        ok5 = ok5 and max(devs) < 0.05
        detail5.append("N=%d 偏差 %s" % (N, ["%.2f%%" % (100 * d) for d in devs]))
    report("V5", "确定性注入对解析稳态：%s（三档均须 <5%%）"
           % "; ".join(detail5), ok5)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        for dt in DTS:
            ax[0].loglog(NS, [kf[(dt, N)] for N in NS], "o-", label="dt=%.2f" % dt)
        ax[0].loglog(NS, [kf[(DTS[0], NS[0])] * np.sqrt(NS[0] / N) for N in NS],
                     "k--", lw=1, label=r"$N^{-1/2}$")
        ax[0].set_xlabel("事件数 N")
        ax[0].set_ylabel(r"$\sigma_k/\mu_k$")
        ax[0].set_title("(a) 注入计数：固定 dt 按 N^-1/2 归零")
        ax[0].legend(fontsize=8)

        for N in NS:
            ax[1].loglog(DTS, [wf[(dt, N)] for dt in DTS], "o-", label="N=%d" % N)
        ax[1].set_xlabel("时间步 dt")
        ax[1].set_ylabel(r"$\sigma_W/\mu_W$")
        ax[1].set_title("(b) 场窗口量：与 dt 无关")
        ax[1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1495_dt_order.png", dpi=150)
        print("figure saved: images/p1495_dt_order.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
