#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1417 号：阻尼 gamma 的频率无关性检验。

膨胀背景共动网格，两档波数比较几何项与摩擦项。
设计与理论期望见 内部草稿/判据设计-阻尼gamma的频率无关性检验（第1417号）.md
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def run(H, d, k0, t_end=40.0, dt=0.01, N=1024, L=200.0, sig=10.0, fake=False):
    dx = L / N
    x = np.arange(N) * dx
    f = np.exp(-0.5 * ((x - 100.0) / sig) ** 2)
    fp = -((x - 100.0) / sig ** 2) * f
    theta = f * np.cos(k0 * x)
    vel = -(fp * np.cos(k0 * x) - k0 * f * np.sin(k0 * x))
    nsteps = int(t_end / dt)
    ts, amps, ks = [], [], []
    for n in range(nsteps + 1):
        t = n * dt
        a = np.exp(H * t)
        if n % 20 == 0:
            F = np.abs(np.fft.rfft(theta - theta.mean()))
            idx = int(np.argmax(F[1:]) + 1)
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
        fac = d * (1.0 + 0.5 * k0 ** 2) if fake else d
        acc = lap / a ** 2 - fac * H * vel
        vel = vel + dt * acc
        theta = theta + dt * vel
    return np.array(ts), np.array(amps), np.array(ks)


def slope(ts, amps, t_min=5.0):
    m = ts >= t_min
    return np.polyfit(ts[m], np.log(amps[m]), 1)[0]


def main():
    print("=" * 78)
    print("第 1417 号：阻尼 gamma 的频率无关性检验")
    print("=" * 78)

    H0 = 0.01
    ks = (0.6, 1.2)
    base = {}
    for k0 in ks:
        t, a, kk = run(H0, 0, k0)
        base[k0] = (slope(t, a), kk)

    # V1 几何项两档
    s0a, s0b = base[0.6][0], base[1.2][0]
    r1 = s0a / s0b
    report("V1", "几何项 k=0.6: %.6f ; k=1.2: %.6f ; 比值 %.4f（期望 1）"
           % (s0a, s0b, r1), abs(r1 - 1.0) < 0.10)

    # V2 摩擦项两档
    dms = {}
    for d in (1, 3):
        vals = []
        for k0 in ks:
            t, a, kk = run(H0, d, k0)
            vals.append(slope(t, a) - base[k0][0])
        dms[d] = vals
        r = vals[0] / vals[1]
        report("V2d%d" % d, "摩擦项 k=0.6: %.6f ; k=1.2: %.6f ; 比值 %.4f（期望 1）"
               % (vals[0], vals[1], r), abs(r - 1.0) < 0.10)

    # V3 共动波数漂移
    drifts = [abs(base[k0][1][-1] / base[k0][1][0] - 1.0) for k0 in ks]
    report("V3", "共动波数漂移 k=0.6: %.4f ; k=1.2: %.4f（限 0.02）"
           % (drifts[0], drifts[1]), max(drifts) < 0.02)

    # V4 恒真：假摩擦频率依赖，判据须 FAIL
    fake_vals = []
    for k0 in ks:
        t, a, _ = run(H0, 1, k0, fake=True)
        fake_vals.append(slope(t, a) - base[k0][0])
    rf = fake_vals[0] / fake_vals[1]
    expect_f = (1.0 + 0.5 * 0.6 ** 2) / (1.0 + 0.5 * 1.2 ** 2)
    report("V4", "假摩擦两档比 = %.4f（期望约 %.4f，偏离 1 即判据有区分力）"
           % (rf, expect_f), abs(rf - 1.0) > 0.15)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        labels = [r"$k=0.6$", r"$k=1.2$"]
        xpos = np.arange(2)
        ax[0].bar(xpos - 0.2, [dms[1][0], dms[1][1]], width=0.38, label=r"$d=1$")
        ax[0].bar(xpos + 0.2, [dms[3][0], dms[3][1]], width=0.38, label=r"$d=3$")
        ax[0].set_xticks(xpos)
        ax[0].set_xticklabels(labels)
        ax[0].axhline(0.0, color="k", lw=0.8)
        ax[0].set_ylabel("摩擦项斜率")
        ax[0].set_title("(a) 两档波数的摩擦项相同")
        ax[0].legend(fontsize=8)

        ax[1].bar(xpos - 0.2, [dms[1][0], dms[1][1]], width=0.38, label="真摩擦")
        ax[1].bar(xpos + 0.2, fake_vals, width=0.38, label="假摩擦（含 $k^2$）")
        ax[1].set_xticks(xpos)
        ax[1].set_xticklabels(labels)
        ax[1].axhline(0.0, color="k", lw=0.8)
        ax[1].set_ylabel("摩擦项斜率")
        ax[1].set_title("(b) 恒真：假摩擦被区分")
        ax[1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1417_gamma_freq.png", dpi=150)
        print("figure saved: images/p1417_gamma_freq.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("期望：几何项 +H/2=%.6f ; 摩擦项 d=1 为 %.6f ; d=3 为 %.6f"
          % (H0 / 2.0, -H0 / 2.0, -3.0 * H0 / 2.0))
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
