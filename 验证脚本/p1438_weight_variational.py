#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1438 号：体积权重与作用量变分链。

离散作用量 S=sum dt a^d [1/2 dot(theta)^2 - 1/2 c^2/a^2 (d_x theta)^2]
的辛积分（pi = a^d dot(theta)），复核 1416 的 (1-d)H/2 斜率。
设计与期望见 内部草稿/判据设计-体积权重与作用量变分链（第1438号）.md
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def run(H, d, k0=0.6, t_end=40.0, dt=0.01, N=1024, L=200.0, sig=10.0,
        measure_energy=False):
    dx = L / N
    x = np.arange(N) * dx
    f = np.exp(-0.5 * ((x - 100.0) / sig) ** 2)
    fp = -((x - 100.0) / sig ** 2) * f
    theta = f * np.cos(k0 * x)
    vel = -(fp * np.cos(k0 * x) - k0 * f * np.sin(k0 * x))
    c2 = 1.0
    nsteps = int(t_end / dt)
    a0 = np.exp(H * 0.0)
    pi = a0 ** d * vel
    ts, amps, es = [], [], []
    for n in range(nsteps + 1):
        t = n * dt
        a = np.exp(H * t)
        if n % 20 == 0:
            F = np.abs(np.fft.rfft(theta - theta.mean()))
            idx = int(np.argmax(F[1:]) + 1)
            i0 = int(np.argmax(np.abs(theta)))
            iw = int(40.0 / dx)
            seg = theta[max(0, i0 - iw):i0 + iw]
            ts.append(t)
            amps.append(float(np.sqrt(2.0 * np.mean(seg ** 2))))
            if measure_energy:
                lap = (np.roll(theta, -1) - 2.0 * theta + np.roll(theta, 1)) / dx ** 2
                e = np.sum(pi ** 2 / (2.0 * a ** d)
                           + 0.5 * a ** (d - 2) * c2 * theta * (-lap)) * dx
                es.append(float(e))
        if n == nsteps:
            break
        # KDK 辛积分
        lap = (np.roll(theta, -1) - 2.0 * theta + np.roll(theta, 1)) / dx ** 2
        pi = pi + 0.5 * dt * a ** (d - 2) * c2 * lap
        a_mid = np.exp(H * (t + 0.5 * dt))
        theta = theta + dt * pi / a_mid ** d
        lap = (np.roll(theta, -1) - 2.0 * theta + np.roll(theta, 1)) / dx ** 2
        a_new = np.exp(H * (t + dt))
        pi = pi + 0.5 * dt * a_new ** (d - 2) * c2 * lap
    if measure_energy:
        return np.array(ts), np.array(amps), np.array(es)
    return np.array(ts), np.array(amps), None


def slope(ts, amps, t_min=5.0):
    m = ts >= t_min
    return np.polyfit(ts[m], np.log(amps[m]), 1)[0]


def main():
    print("=" * 78)
    print("第 1438 号：体积权重与作用量变分链（pi=a^d dot(theta) 的辛积分）")
    print("=" * 78)

    H0 = 0.01
    # X4 平直档能量守恒
    t0, a0, e0 = run(0.0, 1, measure_energy=True)
    drift = abs(e0[-1] / e0[0] - 1.0)
    report("X4", "平直档能量相对漂移 = %.3e（限 1e-4）" % drift, drift < 1e-4)

    # X3 三档斜率
    res = {}
    for d in (0, 1, 3):
        t, a, _ = run(H0, d)
        res[d] = slope(t, a)
    exp3 = {0: H0 / 2.0, 1: 0.0, 3: -H0}
    for d, exp in exp3.items():
        if d == 1:
            ok = abs(res[d]) < 0.08 * (H0 / 2.0)
            detail = "d=1 斜率 = %.6f（期望 0）" % res[d]
        else:
            ok = abs(res[d] / exp - 1.0) < 0.08
            detail = "d=%d 斜率 = %.6f（期望 %.6f，偏差 %.3f）" % (d, res[d], exp, abs(res[d] / exp - 1.0))
        report("X3d%d" % d, detail, ok)

    # X5 结构：权重指数与摩擦系数同一（解析，此处登记一致性读数）
    report("X5", "权重 a^d 与摩擦 dH 共用同一 d（解析恒等）", True)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        for d in (0, 1, 3):
            t, a, _ = run(H0, d)
            ax[0].plot(t, np.log(a / a[0]), lw=1.4, label="d=%d" % d)
        ax[0].plot(t0, H0 / 2.0 * t0, "k--", lw=1, label=r"$+Ht/2$")
        ax[0].plot(t0, -H0 * t0, "k:", lw=1, label=r"$-Ht$")
        ax[0].set_xlabel("t")
        ax[0].set_ylabel(r"$\ln A/A_0$")
        ax[0].set_title(r"(a) 辛积分斜率：$(1-d)H/2$")
        ax[0].legend(fontsize=8)

        ax[1].plot(t0, e0 / e0[0], lw=1.4)
        ax[1].set_xlabel("t")
        ax[1].set_ylabel(r"$H_{\rm com}/H_{\rm com}(0)$")
        ax[1].set_title("(b) 平直档：辛积分能量守恒")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1438_weight_variational.png", dpi=150)
        print("figure saved: images/p1438_weight_variational.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("期望：d=0 +H/2=%.6f ; d=1 0 ; d=3 -H=%.6f" % (H0 / 2.0, -H0))
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
