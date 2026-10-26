# -*- coding: utf-8 -*-
"""真空涨落斜率与减除项的系数账（第900号）

背景：第 898 号量出 kink 裸零点能差对 ln(1/a) 的斜率是 -1/pi。要把这个发散减掉，需要
质量反项。标准链是
    delta m^2 = (m^2 beta^2 / 4) <phi^2>_vac,
    M_cl = 8 m / beta^2  =>  delta M_mass = m <phi^2>_vac,
而 <phi^2>_vac = (1/2L) sum_k 1/omega_k ~ (1/2 pi) ln(1/a)。

判据：
    S1 真空涨落的对数斜率 = 1/(2 pi)
    S2 与零点能斜率 1/pi 之比 = 2（读数，比例本身是待解释项）
    S3 单调性：<phi^2> 随格距减小单调增
    S4 减除后的剩余斜率 = -1/(2 pi)：按上述标准链，二者斜率不等值，减除后仍发散
运行：python 验证脚本/vacuum_fluctuation_slope.py
"""
import numpy as np

L = 64.0


def omega_of(N, a):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)


def phisq(a):
    """自由场真空涨落 <phi^2> = (1/2L) sum_k 1/omega_k。"""
    N = int(round(L / a))
    om = omega_of(N, a)
    return (1.0 / om).sum() / (2.0 * L)


def main():
    aa = (0.1, 0.05, 0.025)
    vals = [phisq(a) for a in aa]
    slopes = []
    for i in range(len(aa) - 1):
        slopes.append((vals[i + 1] - vals[i]) / np.log(aa[i] / aa[i + 1]))

    target = 1.0 / (2.0 * np.pi)
    ok1 = all(abs(s - target) / target < 0.01 for s in slopes)
    ratio = np.mean(slopes) / (1.0 / np.pi)
    ok2 = abs(ratio - 0.5) < 0.01
    ok3 = bool(all(vals[i + 1] > vals[i] for i in range(len(vals) - 1)))
    # 减除后剩余斜率：零点能 -1/pi 加质量反项 +1/(2pi)
    resid = -1.0 / np.pi + np.mean(slopes)
    ok4 = abs(resid + target) / target < 0.02

    print("真空涨落 <phi^2>_vac 三档：", ", ".join("%.6f" % v for v in vals))
    print("S1 对数斜率 = 1/(2pi)：", "PASS" if ok1 else "FAIL",
          "| 实测 %s，目标 %.6f" % (", ".join("%.6f" % s for s in slopes), target))
    print("S2 与零点能斜率之比 = 0.5：", "PASS" if ok2 else "FAIL",
          "| 实测 %.4f" % ratio)
    print("S3 单调增：", "PASS" if ok3 else "FAIL")
    print("S4 减除后剩余斜率 = -1/(2pi)：", "PASS" if ok4 else "FAIL",
          "| 实测 %+.6f" % resid)

    ok = ok1 and ok2 and ok3 and ok4
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
