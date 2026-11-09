#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1420 号：SO(3) 线性化脉冲的手性与纵向分量。

1D 格点（z 方向），三分量 a^x,a^y,a^z。线性层 d_t^2 a = d_z^2 a（leapfrog，CFL=0.5）。
二阶源注入 a^z：S = g d_z(a^x a^y)。初始为右行圆偏振波包。
判据：L1 群速度校准；L2 a^z ∝ A^2；L3 手性反号；L4 线偏振零源；L5 源沿途积累。

设计与理论期望见 内部草稿/判据设计-SO3线性化脉冲的手性与纵向分量（第1420号）.md
"""
import json
import os

import numpy as np

FAIL = []
RESULTS = {}


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}
    if not ok:
        FAIL.append(tag)


def run(A=0.03, k=None, chirp=1.0, g=1.0, t_end=40.0, N=1200, dx=0.1, z0=8.0, sig=2.5):
    """右行圆偏振波包；返回 (a_x,a_y,a_z) 末态与峰值诊断。"""
    if k is None:
        k = 2.0 * np.pi / 1.5
    dt = 0.5 * dx
    nsteps = int(round(t_end / dt))
    z = np.arange(N) * dx
    f = np.exp(-0.5 * ((z - z0) / sig) ** 2)
    ax = A * f * np.cos(k * z)
    ay = chirp * A * f * np.sin(k * z)
    az = np.zeros(N)
    # 右行初速：v = -v_g d_z
    vg = np.cos(k * dx / 2.0)

    def deriv(u):
        d = np.zeros_like(u)
        d[1:-1] = (u[2:] - u[:-2]) / (2.0 * dx)
        return d

    vx = -vg * deriv(ax)
    vy = -vg * deriv(ay)
    ax0, ay0, az0 = ax.copy(), ay.copy(), az.copy()
    az_peak = 0.0  # 带符号峰值（绝对值最大处的值）
    for n in range(nsteps + 1):
        S = g * deriv(ax * ay)
        lap = np.zeros(N)
        lap[1:-1] = (ax[2:] - 2 * ax[1:-1] + ax[:-2]) / dx ** 2
        lap_y = np.zeros(N)
        lap_y[1:-1] = (ay[2:] - 2 * ay[1:-1] + ay[:-2]) / dx ** 2
        lap_z = np.zeros(N)
        lap_z[1:-1] = (az[2:] - 2 * az[1:-1] + az[:-2]) / dx ** 2
        # 二阶形式：a_{n+1} = 2a_n - a_{n-1} + dt^2 (lap + S)
        if n == 0:
            ax_old = ax - dt * vx
            ay_old = ay - dt * vy
            az_old = az.copy()
        ax_next = 2 * ax - ax_old + dt ** 2 * lap
        ay_next = 2 * ay - ay_old + dt ** 2 * lap_y
        az_next = 2 * az - az_old + dt ** 2 * (lap_z + S)
        ax_old, ay_old, az_old = ax, ay, az
        ax, ay, az = ax_next, ay_next, az_next
        i_abs = int(np.argmax(np.abs(az)))
        if abs(az[i_abs]) > abs(az_peak):
            az_peak = az[i_abs]
    return z, ax, ay, az, az_peak, vg


def l1():
    devs = []
    for k in (2.0 * np.pi / 1.5, 2.0 * np.pi / 2.0):
        z, ax, ay, az, _, vg = run(A=0.03, k=k, chirp=0.0, g=0.0, t_end=30.0)
        idx = int(np.argmax(np.abs(ax)))
        z_meas = z[idx]
        z_exp = 8.0 + vg * 30.0
        dev = abs(z_meas - z_exp) / (z_exp - 8.0)
        devs.append(dev)
        print("    k=%.4f 峰值 z=%.3f 期望=%.3f 相对偏差=%.3e" % (k, z_meas, z_exp, dev))
    report("L1", "群速度校准两档偏差 %s (<=2%%)" % ["%.2e" % d for d in devs], all(d <= 0.02 for d in devs))


def l2():
    peaks = []
    for A in (0.02, 0.04):
        _, _, _, _, p, _ = run(A=A, chirp=1.0, g=1.0, t_end=30.0)
        peaks.append(p)
    ratio = peaks[1] / peaks[0]
    dev = abs(ratio - 4.0) / 4.0
    print("    A=0.02 峰值 %.6e；A=0.04 峰值 %.6e；比值 %.4f" % (peaks[0], peaks[1], ratio))
    report("L2", "a^z 峰值 A^2 标度比值 %.4f (4±15%%)" % ratio, dev <= 0.15)


def l3():
    _, _, _, _, pp, _ = run(A=0.03, chirp=1.0, g=1.0, t_end=30.0)
    _, _, _, _, pm, _ = run(A=0.03, chirp=-1.0, g=1.0, t_end=30.0)
    ratio = pm / pp
    dev = abs(ratio + 1.0)
    print("    手性 +1 峰值 %.6e；手性 -1 峰值 %.6e；比值 %.6f" % (pp, pm, ratio))
    report("L3", "手性反号比值 %.6f (-1±5%%)" % ratio, dev <= 0.05)


def l4():
    _, _, _, _, p, _ = run(A=0.03, chirp=0.0, g=1.0, t_end=30.0)
    rel = p / 0.03
    report("L4", "线偏振 a^z 峰值/振幅 = %.3e (<=1e-10)" % rel, rel <= 1e-10)


def l5():
    # 源 a^x a^y ∝ sin(2kz)，纵向分量谱峰应在 2k（源驱动的频率翻倍签名）。
    k = 2.0 * np.pi / 1.5
    z, ax, ay, az, _, _ = run(A=0.03, k=k, chirp=1.0, g=1.0, t_end=30.0)
    win = slice(100, 900)
    F = np.abs(np.fft.rfft(az[win]))
    kz = 2.0 * np.pi * np.fft.rfftfreq(800, d=0.1)
    idx = int(np.argmax(F[2:]) + 2)
    k_peak = kz[idx]
    ratio = k_peak / (2.0 * k)
    print("    纵向分量谱峰 k=%.4f；2k=%.4f；比值 %.4f" % (k_peak, 2.0 * k, ratio))
    report("L5", "纵向分量谱峰在 2k：比值 %.4f (1±5%%)" % ratio, abs(ratio - 1.0) <= 0.05)


def plot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        z, ax, ay, az, _, _ = run(A=0.03, chirp=1.0, g=1.0, t_end=30.0)
        _, _, _, azm, _, _ = run(A=0.03, chirp=-1.0, g=1.0, t_end=30.0)
        fig, axp = plt.subplots(1, 2, figsize=(10, 4))
        win = slice(0, 700)
        axp[0].plot(z[win], ax[win], label=r"$a^x$")
        axp[0].plot(z[win], ay[win], label=r"$a^y$")
        axp[0].set_xlabel("z")
        axp[0].set_title("圆偏振横向分量")
        axp[0].legend()
        axp[1].plot(z[win], az[win], label="手性 +1")
        axp[1].plot(z[win], azm[win], label="手性 -1")
        axp[1].set_xlabel("z")
        axp[1].set_title("纵向分量随手性反号")
        axp[1].legend()
        fig.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "p1420_holonomy_pulse.png")
        fig.savefig(out, dpi=150)
        print("图已保存:", out)
        RESULTS["figure"] = out
    except Exception as exc:
        print("绘图跳过:", exc)


def main():
    l1()
    l2()
    l3()
    l4()
    l5()
    plot()
    print("\n通过 %d / 失败 %d" % (len(RESULTS) - len(FAIL) - 1, len(FAIL)))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1420_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
    if FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
