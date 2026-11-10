# -*- coding: utf-8 -*-
"""第 1525 号判据脚本：半绕数的可实现性（$S^1$ 单值性禁令）。

B1-B3 判单值性残差与合法绕数的两层闭合差；能量比作读数。
运行：python 验证脚本/p1525_half_winding.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1516_amplitude_holonomy as base

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-3s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def delta_psi(alpha, th, path):
    t = np.array([th[p] for p in path])
    tu = np.unwrap(t)
    return float(alpha * (tu[-1] - tu[0]))


def residual(alpha, th, path):
    d = delta_psi(alpha, th, path)
    n = round(d / (2.0 * np.pi))
    return abs(d - 2.0 * np.pi * n) / (2.0 * np.pi), n, d


def main():
    th = base.fields()
    path = base.loop_path(base.C, base.HALF)
    print("[cfg] grid=%dx%d half=%d path=%d pts"
          % (2 * base.C, 2 * base.C, base.HALF, len(path)))

    alphas = (0.25, 0.5, 1.0, 2.0)
    for a in alphas:
        r, n, d = residual(a, th, path)
        print("[read] alpha=%.2f  Delta_psi=%.9f = 2pi*%.4f  nearest n=%d  residual=%.6f"
              % (a, d, d / (2.0 * np.pi), n, r))

    # B1：整数绕数单值
    r1 = residual(1.0, th, path)[0]
    r2 = residual(2.0, th, path)[0]
    report("B1", "整数绕数残差 %.2e、%.2e" % (r1, r2), r1 < 1e-12 and r2 < 1e-12)

    # B2：分数绕数非单值
    rq = residual(0.5, th, path)[0]
    rh = residual(0.25, th, path)[0]
    report("B2", "alpha=1/2 残差 %.6f（对 0.5 偏 %.1e）、1/4 残差 %.6f"
           % (rq, abs(rq - 0.5), rh),
           abs(rq - 0.5) < 1e-9 and abs(rh - 0.25) < 1e-9)

    # B3：合法绕数的两层闭合差为零
    e0 = base.vector_holonomy(0.0, th, path)[0]
    H0p, H0m, _ = base.tensor_holonomy(0.0, th, path)
    dev_v = 0.0
    dev_t = 0.0
    for a in (1.0, 2.0):
        e, _ = base.vector_holonomy(a, th, path)
        Hp, Hm, _ = base.tensor_holonomy(a, th, path)
        dev_v = max(dev_v, float(np.max(np.abs(e - e0))))
        dev_t = max(dev_t, abs(Hp - H0p), abs(Hm - H0m))
    report("B3", "alpha=1,2 的矢量层最大差 %.2e、张量层 %.2e" % (dev_v, dev_t),
           dev_v < 1e-9 and dev_t < 1e-9)

    # 读数：能量比（不对判据）
    print("[read] 梯度能量比 E(alpha)/E(1) = alpha^2：1/4->%.4f  1/2->%.4f  2->%.4f"
          % (0.25 ** 2, 0.5 ** 2, 2.0 ** 2))

    print("[verdict] %s" % ("ALL PASS" if not FAIL else "FAIL: " + ",".join(FAIL)))


if __name__ == "__main__":
    main()
