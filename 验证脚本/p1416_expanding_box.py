#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1416 号：膨胀背景上的波包衰减装置。

共动网格一维波包，a(t)=exp(Ht)，方程 ddot(theta)+d H dot(theta)-c^2/a^2 theta''=0。
判振幅按 a^{-d/2} 衰减、共动波数不变、物理波数红移。
设计与理论期望见 内部草稿/判据设计-膨胀背景上的波包衰减装置（第1416号）.md
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def run(H, d, t_end=40.0, dt=0.01, N=1024, L=200.0, k0=0.6, sig=10.0):
    dx = L / N
    x = np.arange(N) * dx
    f = np.exp(-0.5 * ((x - 100.0) / sig) ** 2)
    fp = -((x - 100.0) / sig ** 2) * f
    theta = f * np.cos(k0 * x)
    # 单向（右行）行波：dot(theta) = -c d_x(theta)，避免驻波分裂污染幅度读数
    vel = -(fp * np.cos(k0 * x) - k0 * f * np.sin(k0 * x))
    c2 = 1.0
    nsteps = int(t_end / dt)
    ts, amps, ks = [], [], []
    for n in range(nsteps + 1):
        t = n * dt
        a = np.exp(H * t)
        if n % 20 == 0:
            F = np.abs(np.fft.rfft(theta - theta.mean()))
            idx = int(np.argmax(F[1:]) + 1)
            # 抛物线插值峰位，突破单 bin 分辨率
            y0, y1, y2 = F[idx - 1], F[idx], F[idx + 1]
            den = y0 - 2.0 * y1 + y2
            dp = 0.5 * (y0 - y2) / den if abs(den) > 0 else 0.0
            i0 = int(np.argmax(np.abs(theta)))
            iw = int(40.0 / dx)
            seg = theta[max(0, i0 - iw):i0 + iw]
            ts.append(t)
            amps.append(float(np.sqrt(2.0 * np.mean(seg ** 2))))
            ks.append(2.0 * np.pi * (idx + dp) / L)
        if n == nsteps:
            break
        lap = (np.roll(theta, -1) - 2.0 * theta + np.roll(theta, 1)) / dx ** 2
        acc = c2 * lap / a ** 2 - d * H * vel
        vel = vel + dt * acc
        theta = theta + dt * vel
    ts = np.array(ts)
    amps = np.array(amps)
    ks = np.array(ks)
    return ts, amps, ks, L


def fit_slope(ts, amps, t_min=5.0):
    m = ts >= t_min
    if np.count_nonzero(m) < 5:
        return np.nan
    slope = np.polyfit(ts[m], np.log(amps[m]), 1)[0]
    return slope


def main():
    print("=" * 78)
    print("第 1416 号：膨胀背景上的波包衰减装置（摩擦系数 dH 的定向检验）")
    print("=" * 78)

    H0 = 0.01
    # T1 静档
    ts, amps, ks, L = run(0.0, 0.0)
    s1 = fit_slope(ts, amps)
    report("T1", "静档斜率 = %.3e（限 1e-4）" % s1, abs(s1) < 1e-4)

    # T6 基准：d=0 的 WKB 几何项（+H/2）
    t0, a0, k0, _ = run(H0, 0)
    s0 = fit_slope(t0, a0)
    a_end0 = np.exp(H0 * t0[-1])
    report("T6", "d=0 斜率 = %.6f（期望 +H/2=%.6f，偏差 %.3f）；a_end=%.3f"
           % (s0, H0 / 2.0, abs(s0 / (H0 / 2.0) - 1.0), a_end0),
           abs(s0 / (H0 / 2.0) - 1.0) < 0.08 and a_end0 > 1.4)

    # T2 d=1 的摩擦贡献（对 d=0 基准的差值）
    t1, a1, k1, _ = run(H0, 1)
    s2 = fit_slope(t1, a1)
    dm1 = s2 - s0
    report("T2", "d=1 摩擦项 = %.6f（期望 -H/2=%.6f，偏差 %.3f）"
           % (dm1, -H0 / 2.0, abs(dm1 / (-H0 / 2.0) - 1.0)),
           abs(dm1 / (-H0 / 2.0) - 1.0) < 0.08)

    # T3 d=3 的摩擦贡献
    t3, a3, k3, _ = run(H0, 3)
    s3 = fit_slope(t3, a3)
    dm3 = s3 - s0
    report("T3", "d=3 摩擦项 = %.6f（期望 -3H/2=%.6f，偏差 %.3f）"
           % (dm3, -3.0 * H0 / 2.0, abs(dm3 / (-3.0 * H0 / 2.0) - 1.0)),
           abs(dm3 / (-3.0 * H0 / 2.0) - 1.0) < 0.08)

    # T4 两档 H（d=3 的摩擦项比）
    t0b, a0b, _, _ = run(2.0 * H0, 0)
    s0b = fit_slope(t0b, a0b)
    t4, a4, k4, _ = run(2.0 * H0, 3)
    s4 = fit_slope(t4, a4)
    dm4 = s4 - s0b
    ratio = dm4 / dm3
    report("T4", "两档 H 的摩擦项比 = %.4f（期望 2.0，偏差 %.3f）"
           % (ratio, abs(ratio / 2.0 - 1.0)), abs(ratio / 2.0 - 1.0) < 0.08)

    # T5 共动/物理波数
    drift_k = abs(k1[-1] / k1[0] - 1.0)
    a_end = np.exp(H0 * t1[-1])
    report("T5", "共动波数漂移 %.4f（限 0.02）；物理波数比 %.4f（期望 1/a=%.4f）"
           % (drift_k, k1[-1] / k1[0] / a_end, 1.0 / a_end), drift_k < 0.02)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(2, 2, figsize=(10.6, 7.4))

        ax[0, 0].plot(t1, np.log(a1 / a1[0]), lw=1.4, label="d=1")
        ax[0, 0].plot(t3, np.log(a3 / a3[0]), lw=1.4, label="d=3")
        ax[0, 0].plot(t0, np.log(a0 / a0[0]), lw=1.4, label="d=0（几何项）")
        ax[0, 0].plot(t1, -0.5 * H0 * t1 + np.log(a1[0] / a1[0]), "k--", lw=1,
                      label=r"$-Ht/2$")
        ax[0, 0].set_xlabel("t")
        ax[0, 0].set_ylabel(r"$\ln A/A_0$")
        ax[0, 0].set_title("(a) 振幅：几何项与摩擦项叠加")
        ax[0, 0].legend(fontsize=8)

        ax[0, 1].plot(t1, k1, lw=1.4, label=r"$k_{\rm com}$")
        ax[0, 1].plot(t1, k1[0] * np.exp(-H0 * t1), lw=1.4, ls="--",
                      label=r"$k_{\rm phys}=k_{\rm com}/a$")
        ax[0, 1].set_xlabel("t")
        ax[0, 1].set_ylabel("波数")
        ax[0, 1].set_title("(b) 共动不变、物理红移")
        ax[0, 1].legend(fontsize=8)

        ax[1, 0].bar([r"几何项 $d=0$", r"$d=1$ 摩擦", r"$d=3$ 摩擦"],
                     [s0, dm1, dm3], width=0.55)
        ax[1, 0].axhline(0.0, color="k", lw=0.8)
        ax[1, 0].set_ylabel("斜率")
        ax[1, 0].set_title(r"(c) 几何项为正、摩擦项为负、按 $d$ 成比例")

        ax[1, 1].plot(ts, amps, lw=1.4)
        ax[1, 1].set_xlabel("t")
        ax[1, 1].set_ylabel("FFT 峰幅度")
        ax[1, 1].set_title("(d) 静档：幅度不衰减")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1416_expanding_box.png", dpi=150)
        print("figure saved: images/p1416_expanding_box.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("H0 = %.4f ; a_end(d=1) = %.4f" % (H0, np.exp(H0 * 40.0)))
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
