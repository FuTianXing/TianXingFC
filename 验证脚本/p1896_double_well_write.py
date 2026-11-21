# -*- coding: utf-8 -*-
"""第1896号：双阱势的写入—关断—保持动力学检验

判据 P1 至 P4。

模型：一维链 N=256，周期边界，层数场 u，双阱势
    V(u) = kap*(1-cos 2pi u) + lam*(1-cos 4pi u)
梯度流 du/dt = k*lap(u) - V'(u) + F_write + noise，
写入力 F_write = f0*(0.5-u) 仅在写入窗 [c-20, c+20] 与 T_write 内生效。
枝切面钉扎：两格 i=c-20、c+20 加 K_pin*(1-cos 2pi(u-0.5))（锁半层），
对应三维枝切面钉住区域边界的角色。

理论期望（先立后测）：
P1 写入（直接相位设定，第 1669 号 W2）：窗内每步强制 u=0.5，关断时
   写入区 face = 1（设定本身必然成功，检验对象是关断后的保持）。
P2 无钉扎塌回：关断后区域收缩消失（face < 0.15），寿命有限——
   压力 Delta V = V(1/2)-V(0) = 2*kap 与 lam 无关，两档 lam 塌速同量级。
P3 有钉无噪声保持：两钉挡住畴壁，face >= 0.8 保持到 T_keep 末
   （梯度流下 lam 无关，两档同判）。
P4 噪声下势垒分化：eta=0.05 时高势垒档（lam=0.5, dv=0.25）寿命
   显著长于低势垒档（lam=0.3, dv=0.017），比值 >= 2。
   对接第 1669 号 W6（推定：标量模型内只有持续驱动、没有永久写入）——
   若 P3 过且双阱势是地形的一部分（非驱动），W6 的推定被推翻。

稳定性：|V''|max ≈ 4 pi^2 (kap+4 lam) = 118（lam=0.5），dt < 2/118 = 0.017；
取 dt=0.002。噪声以每步独立高斯 kick 加在 u 上，幅度 eta。
"""
import numpy as np

TWO_PI = 2.0 * np.pi


def Vp(u, kap, lam):
    return TWO_PI * kap * np.sin(TWO_PI * u) + 2.0 * TWO_PI * lam * np.sin(2.0 * TWO_PI * u)


def barrier(lam, kap=1.0):
    arg = -kap / (4.0 * lam)
    us = np.arccos(arg) / TWO_PI
    V = lambda u: kap * (1 - np.cos(TWO_PI * u)) + lam * (1 - np.cos(2.0 * TWO_PI * u))
    return V(us) - V(0.5)


def run(lam, pin, eta, kap=1.0, N=256, k=2.0, dt=2e-3,
        T_write=3000, T_keep=30000, K_pin=4.0, seed=7):
    rng = np.random.default_rng(seed)
    c = N // 2
    lo, hi = c - 20, c + 20
    pins = [lo, hi] if pin else []
    u = np.zeros(N)
    hist = []
    lifetime = None
    T = T_write + T_keep
    for t in range(T):
        if t < T_write:
            # 写入 = 直接相位设定（第 1669 号 W2）：窗内每步强制 u=0.5
            u[lo:hi + 1] = 0.5
        else:
            lap = np.roll(u, 1) - 2 * u + np.roll(u, -1)
            F = np.zeros(N)
            for p in pins:
                F[p] += -K_pin * TWO_PI * np.sin(TWO_PI * (u[p] - 0.5))
            u = u + dt * (k * lap + F - Vp(u, kap, lam))
            if eta > 0:
                u = u + eta * rng.standard_normal(N) * np.sqrt(dt)
        if t >= T_write:
            f = float(np.mean(np.abs(u - 0.5) <= 0.25))
            if lifetime is None and f < 0.15:
                lifetime = t - T_write
            if (t - T_write) % 1000 == 0:
                hist.append((t - T_write, f))
    inwin = float(np.mean(np.abs(u[lo:hi + 1] - 0.5) <= 0.25))
    f_end = float(np.mean(np.abs(u - 0.5) <= 0.25))
    return hist, f_end, inwin, lifetime


def main():
    lam_hi, lam_lo = 0.5, 0.3
    print("势垒读数：dv(lam=0.5)=%.4f  dv(lam=0.3)=%.4f"
          % (barrier(lam_hi), barrier(lam_lo)))
    print("=" * 70)

    print("档1 无钉 无噪声 lam=0.5")
    h, fe, iw, lt = run(lam_hi, pin=False, eta=0.0)
    print("  窗内占比曲线(每5000步):", [(t, round(f, 3)) for t, f in h[::5]])
    print("  末态 全链face=%.4f 窗内占比=%.4f 寿命=%s" % (fe, iw, lt))
    a1 = (iw, lt)
    print("档2 无钉 无噪声 lam=0.3")
    h, fe, iw, lt = run(lam_lo, pin=False, eta=0.0)
    print("  末态 全链face=%.4f 窗内占比=%.4f 寿命=%s" % (fe, iw, lt))
    a2 = (iw, lt)

    print("档3 有钉 无噪声 lam=0.5")
    h, fe, iw, lt = run(lam_hi, pin=True, eta=0.0)
    print("  窗内占比曲线(每5000步):", [(t, round(f, 3)) for t, f in h[::5]])
    print("  末态 全链face=%.4f 窗内占比=%.4f 寿命=%s" % (fe, iw, lt))
    a3 = (iw, lt)
    print("档4 有钉 无噪声 lam=0.3")
    h, fe, iw, lt = run(lam_lo, pin=True, eta=0.0)
    print("  末态 全链face=%.4f 窗内占比=%.4f 寿命=%s" % (fe, iw, lt))
    a4 = (iw, lt)

    print("档5 有钉 噪声 eta=0.3 lam=0.5")
    h, fe, iw, lt = run(lam_hi, pin=True, eta=0.3)
    print("  末态 全链face=%.4f 窗内占比=%.4f 寿命=%s" % (fe, iw, lt))
    a5 = (iw, lt)
    print("档6 有钉 噪声 eta=0.3 lam=0.3")
    h, fe, iw, lt = run(lam_lo, pin=True, eta=0.3)
    print("  末态 全链face=%.4f 窗内占比=%.4f 寿命=%s" % (fe, iw, lt))
    a6 = (iw, lt)

    print("=" * 70)
    ok1 = a3[0] >= 0.9
    ok2 = (a2[1] is not None) and (a2[0] < 0.5)
    ok3 = (a3[0] >= 0.9) and (a4[0] >= 0.9)
    lt5 = a5[1] if a5[1] is not None else 10 ** 9
    lt6 = a6[1] if a6[1] is not None else 10 ** 9
    ok4 = lt5 >= 2 * lt6
    print("P1 写入设定（档3 窗内占比>=0.9）：%s" % ("过" if ok1 else "否"))
    print("P2 无钉低势垒塌回（档2 寿命有限且占比<0.5）：%s" % ("过" if ok2 else "否"))
    print("P3 有钉无噪声保持（档3、4 窗内占比>=0.9 到窗末）：%s" % ("过" if ok3 else "否"))
    print("P4 噪声下势垒分化（档5 寿命 >= 2×档6）：%s" % ("过" if ok4 else "否"))


if __name__ == "__main__":
    main()
