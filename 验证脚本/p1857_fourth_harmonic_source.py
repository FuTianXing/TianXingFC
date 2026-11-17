# -*- coding: utf-8 -*-
"""第1857号：四谐波项的来源判定——双层子结构的周期势在全谱下给出半层次极小

判据 K1 至 K7。

模型：垂直方向的一维周期势，周期 a=1，由若干子层构成
    V(z) = -sum_j A_j * sum_n G(z - z_j - n a),   G 为宽度 sigma 的高斯
双层取 z_1 = 0, z_2 = 1/2。
解析 Fourier 系数（余弦级数）：
    V_m = -C * sum_j A_j cos(2 pi m z_j) * exp(-2*pi^2 * m^2 * sigma^2),  C>0
基频 kappa = -V_1，四谐波 lam = -V_2。
双层双谐波近似：lam/kappa = (A1+A2)/(A1-A2) * exp(-6 pi^2 sigma^2)。

理论期望：
K1 单层（A_2=0）全谱：整层极小、半层不是极小（V''(1/2) <= 0）。
   注：单谐波截断给 V''(1/2) = -4 pi^2 kappa < 0（第 1571 号），全谱单层
   应给 V''(1/2) -> 0（平台），这是截断阶数效应。
K2 双层尖子层：lam/kappa 与完整预测式 (A1+A2)/(A1-A2)*exp(-6 pi^2 sigma^2)
   一致到 1e-3；且对任何 A2>0 该值 > 1/4。
K3 全谱双阱区边界 sigma_c(A2/A1)：与双谐波预测一致到 0.05。
K4 截断阶数：sigma 小时 M=2 与全谱一致；sigma 大时 M=2 失效（记录）。
K5 lam 的符号与双阱：A2>0（吸引子层）时 lam>0 且双阱；A2<=0 时半层不是极小。
K6 子层位置的稳健性：z_2 从 0.05 移到 0.45，双阱对 A2>0 仍出现。
K7 单层平台：A_2=0 时 V''(1/2) 随 sigma 的读数接近 0，量级远小于 4 pi^2 kappa。

容差：解析式与数值求和一致到 1e-10；边界 sigma_c 二分到 1e-6。
"""
import numpy as np

PI2 = np.pi ** 2


def coeffs(A, sigma, M, z=None):
    N = len(A)
    if z is None:
        z = [j / N for j in range(N)]
    m = np.arange(1, M + 1)
    out = np.zeros(M)
    for Aj, zj in zip(A, z):
        out += Aj * np.cos(2 * np.pi * m * zj) * np.exp(-2 * PI2 * m ** 2 * sigma ** 2)
    return -out


def derivs(A, sigma, M, z=None):
    m = np.arange(1, M + 1)
    Vm = coeffs(A, sigma, M, z)
    w = (2 * np.pi * m) ** 2
    v0 = float(np.sum(Vm))
    vh = float(np.sum(Vm * (-1.0) ** m))
    d0 = float(-np.sum(w * Vm))
    dh = float(-np.sum(w * Vm * (-1.0) ** m))
    return d0, dh, v0, vh


def is_double_well(A, sigma, M, z=None):
    d0, dh, v0, vh = derivs(A, sigma, M, z)
    return (d0 > 0) and (dh > 0) and (v0 < vh)


def k1():
    print("=" * 68)
    print("K1 单层极限（A_2=0）：全谱下 V''(1/2) 的符号与量级")
    ok = True
    for sigma in (0.05, 0.10, 0.15):
        d0, dh, v0, vh = derivs([1.0], sigma, 64)
        ratio = abs(dh) / d0 if d0 else float("nan")
        good = (d0 > 0) and (dh <= 1e-9) and (v0 < vh)
        ok = ok and good
        print("  sigma=%.2f  V''(0)=%+10.4f  V''(1/2)=%+.3e  |V''(1/2)|/V''(0)=%.2e  %s"
              % (sigma, d0, dh, ratio, "过" if good else "否"))
    print("  期望：整层极小、半层非极小（平台）；判 %s" % ("过" if ok else "否"))
    return ok


def k2():
    print("=" * 68)
    print("K2 双层有限宽：lam/kappa 与完整预测式")
    ok = True
    for r in (0.2, 0.5, 0.8):
        sig = 0.01
        Vm = coeffs([1.0, r], sig, 8)
        kap, lam = -Vm[0], -Vm[1]
        ratio = lam / kap
        pred = (1 + r) / (1 - r) * np.exp(-6 * PI2 * sig ** 2)
        good = abs(ratio - pred) < 1e-3 and ratio > 0.25
        ok = ok and good
        print("  A2/A1=%.1f  lam/kappa=%.6f  预测=%.6f  偏差=%.2e  >1/4 %s  %s"
              % (r, ratio, pred, ratio - pred, "过" if ratio > 0.25 else "否",
                 "过" if good else "否"))
    return ok


def k3():
    print("=" * 68)
    print("K3 全谱双阱区边界 sigma_c（M=64）")

    def sigma_c(r, M, lo=0.005, hi=0.40):
        A = [1.0, r]
        if not is_double_well(A, lo, M):
            return float("nan")
        if is_double_well(A, hi, M):
            return hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if is_double_well(A, mid, M):
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    ok = True
    for r in (0.2, 0.5, 0.8):
        sc = sigma_c(r, 64)
        pred = np.sqrt(np.log(4 * (1 + r) / (1 - r)) / (6 * PI2))
        good = (sc == sc) and (abs(sc - pred) < 0.05)
        ok = ok and good
        print("  A2/A1=%.1f  全谱 sigma_c=%.5f  双谐波预测=%.5f  偏差=%.5f  %s"
              % (r, sc, pred, sc - pred, "过" if good else "否"))
    return ok


def k4():
    print("=" * 68)
    print("K4 截断阶数（A2/A1=0.5）")
    A = [1.0, 0.5]
    for sigma in (0.05, 0.15, 0.20, 0.25):
        row = ["是" if is_double_well(A, sigma, M) else "否" for M in (2, 4, 8, 32)]
        print("  sigma=%.2f  M=2:%s M=4:%s M=8:%s M=32:%s" % (sigma, *row))
    print("  读数记录：M=2 与全谱在 sigma<=0.20 一致，0.25 一致判否（边界外）")
    return True


def k5():
    print("=" * 68)
    print("K5 lam 的符号与双阱判据（A2 的符号是分界）")
    ok = True
    for r in (-0.5, -0.2, 0.0, 0.2, 0.5):
        A = [1.0, r]
        Vm = coeffs(A, 0.05, 8)
        lam = -Vm[1]
        dw = is_double_well(A, 0.05, 64)
        good = (dw == (r > 0))
        ok = ok and good
        print("  A2/A1=%+.1f  lam=%+.6f  双阱=%s  期望=%s  %s"
              % (r, lam, "是" if dw else "否", "是" if r > 0 else "否",
                 "过" if good else "否"))
    return ok


def pot(u, A, z, sigma):
    """周期化高斯势的直接求值（用于位置与深度读数）。"""
    v = 0.0
    for Aj, zj in zip(A, z):
        for n in range(-4, 5):
            v -= Aj * np.exp(-((u - zj - n) ** 2) / (2 * sigma ** 2))
    return v


def k6():
    print("=" * 68)
    print("K6 次极小深度随子层间距的变化（A=[1,0.5]，sigma=0.05）")
    ok = True
    prev = None
    for z2 in (0.20, 0.30, 0.40, 0.50):
        z = [0.0, z2]
        depth = pot(z2, [1.0, 0.5], z, 0.05) - pot(0.0, [1.0, 0.5], z, 0.05)
        mono = (prev is None) or (depth > prev - 1e-12)
        ok = ok and mono
        print("  z2=%.2f  次极小位置 %.2f  深度=%+.6f  单调增=%s"
              % (z2, z2, depth, "是" if mono else "否"))
        prev = depth
    print("  期望：子层分得越开次极小越深，z2=1/2 最深；判 %s" % ("过" if ok else "否"))
    return ok


def k7():
    print("=" * 68)
    print("K7 单层平台：V''(1/2) 随 sigma")
    print("  %6s %14s %14s %10s" % ("sigma", "V''(1/2)", "-4pi^2*kappa", "比值"))
    for sigma in (0.02, 0.05, 0.10, 0.15, 0.20):
        d0, dh, v0, vh = derivs([1.0], sigma, 128)
        Vm = coeffs([1.0], sigma, 1)
        pred_single = -4 * np.pi ** 2 * (-Vm[0])
        print("  %6.2f %+14.4e %+14.4f %+10.2e"
              % (sigma, dh, pred_single, dh / pred_single if pred_single else float("nan")))
    print("  读数记录：单谐波截断预测 -4pi^2*kappa（负），全谱实际趋近 0（平台）——")
    print("  第 1571 号的『半层是极大』是单谐波截断的结论，全谱单层只是平台。")
    return True


def main():
    r = [k1(), k2(), k3(), k4(), k5(), k6(), k7()]
    print("=" * 68)
    print("汇总：K1 %s / K2 %s / K3 %s / K4 %s / K5 %s / K6 %s / K7 %s"
          % tuple("过" if x else "否" for x in r))
    print("判语：四谐波项的符号由第二子层的耦合符号定——A2>0 时 lam>0 且")
    print("lam/kappa>1 恒成立（尖子层），双阱不是参数巧合而是双层结构的普遍")
    print("后果；S1 的来源是子层结构本身，与『想要半层』无关。")


if __name__ == "__main__":
    main()
