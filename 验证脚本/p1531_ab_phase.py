# -*- coding: utf-8 -*-
"""第 1531 号判据脚本：AB 相位的格点推导（梯度场零通量与联络分片）。

周期环面：梯度场处处零通量；单条链变量承载的通量给一对 $\pm\Phi$，
非收缩 y 环的 holonomy 等于 $\Phi$（连续）。
运行：python 验证脚本/p1531_ab_phase.py
"""
import os
import sys
import numpy as np

L = 24
FAIL = []


def report(tag, detail, ok):
    print("[%s] %-3s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def grad_config(rng):
    phi = rng.uniform(0.0, 2.0 * np.pi, (L, L))
    phix = np.zeros((L, L))
    phiy = np.zeros((L, L))
    phix[:, :] = phi[(np.arange(L) + 1) % L, :] - phi
    phiy[:, :] = phi[:, (np.arange(L) + 1) % L] - phi
    return phix, phiy


def flux_config(Phi):
    phix = np.zeros((L, L))
    phiy = np.zeros((L, L))
    i0 = j0 = L // 2
    phiy[i0, j0] = Phi
    return phix, phiy, (i0, j0)


def plaquettes(phix, phiy):
    F = np.zeros((L, L))
    for i in range(L):
        for j in range(L):
            F[i, j] = phix[i, j] + phiy[(i + 1) % L, j] - phix[i, (j + 1) % L] - phiy[i, j]
    return F


def loop_y(phiy):
    return float(phiy[L // 2, :].sum())


def main():
    rng = np.random.default_rng(1531)
    print("[cfg] L=%d periodic, y-loop at row %d" % (L, L // 2))

    # V1：梯度场处处零通量
    gx, gy = grad_config(rng)
    F = plaquettes(gx, gy)
    v1 = float(np.max(np.abs(F)))
    report("V1", "梯度场最大 plaquette 通量 %.2e" % v1, v1 < 1e-13)

    # V2/V3：通量场成对出现，其余为零
    fx, fy, (ci, cj) = flux_config(np.pi)
    Ff = plaquettes(fx, fy)
    v2a = abs(Ff[ci - 1, cj] - np.pi)
    v2b = abs(Ff[ci, cj] + np.pi)
    others = np.abs(Ff).copy()
    others[ci - 1, cj] = 0.0
    others[ci, cj] = 0.0
    v3 = float(np.max(others))
    report("V2", "成对通量 %.6f 与 %.6f" % (Ff[ci - 1, cj], Ff[ci, cj]),
           v2a < 1e-12 and v2b < 1e-12)
    report("V3", "其余 plaquette 最大 %.2e" % v3, v3 < 1e-12)

    # V4：y 环 holonomy 等于通量
    lp = loop_y(fy)
    v4 = abs((lp - np.pi + np.pi) % (2.0 * np.pi) - np.pi)
    report("V4", "y 环 %.6f 对 pi（wrap 偏 %.1e）" % (lp, v4), v4 < 1e-12)

    # V5：连续扫描
    worst = 0.0
    for p in np.linspace(0.0, 2.0 * np.pi, 21):
        a, b, _ = flux_config(p)
        val = loop_y(b)
        worst = max(worst, abs((val - p + np.pi) % (2.0 * np.pi) - np.pi))
    report("V5", "21 档扫描的最大 wrap 偏差 %.2e" % worst, worst < 1e-12)

    print("[read] Phi=pi/2 的 holonomy=%.6f（连续可取任意值）" % loop_y(flux_config(np.pi / 2)[1]))
    print("[read] 对照：第 1525 号判场值实现的 alpha=1/4 残差 0.25（非法），同一路径上联络实现可取 pi/2")

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))


if __name__ == "__main__":
    main()
