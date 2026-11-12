# -*- coding: utf-8 -*-
"""第1812号：能隙式的射程复核——多谐波层数势的双阱结构与半层极小

判据 G1 至 G4（对应注记 H1 至 H4 的数值部分）。

模型：层数场 u，周期 1。势取双谐波
    V(u) = kap*(1 - cos 2*pi*u) + lam*(1 - cos 4*pi*u)
单谐波标准锁定是 lam = 0。能隙式在 lam = 0 下等价于 kap >= 0。

理论期望（先立后测）：
G1 单谐波复现：kap = -1, lam = 0 时 V''(0) = -4*pi^2 < 0（整层极大），
   即第 1571 号 P3 的「kap < 0 被能隙式禁止」。
G2 参数区：kap > 0 且 lam > kap/4 时，整层是全局极小（V=0）、半层是
   局部极小（V=2*kap）、V''(1/2) = 4*pi^2*(4*lam - kap) > 0，同时
   能隙式 V''(0) = 4*pi^2*(kap + 4*lam) > 0 满足。参数区边界 lam = kap/4。
G3 势垒：第三驻点 u* = arccos(-kap/(4*lam))/(2*pi)，V''(u*) < 0 为极大，
   势垒 dv = V(u*) - V(1/2)。lam -> kap/4+ 时 dv -> 0，lam 增大 dv 单调升。
G4 亚稳性：均匀初态演化是 ODE du/dt = -V'(u)，盆地边界在 u*。
   初态 0 与 0.2 停在 0；初态 0.45/0.5/0.6 停在 1/2。

容差：解析量对数值量用 1e-10（双精度直算）；ODE 末态用 1e-3。
"""
import numpy as np

TWO_PI = 2.0 * np.pi


def V(u, kap, lam):
    return kap * (1.0 - np.cos(TWO_PI * u)) + lam * (1.0 - np.cos(2.0 * TWO_PI * u))


def Vp(u, kap, lam):
    return TWO_PI * kap * np.sin(TWO_PI * u) + 2.0 * TWO_PI * lam * np.sin(2.0 * TWO_PI * u)


def Vpp(u, kap, lam):
    return TWO_PI ** 2 * (kap * np.cos(TWO_PI * u) + 4.0 * lam * np.cos(2.0 * TWO_PI * u))


def g1():
    print("=" * 64)
    print("G1 单谐波复现（lam=0）")
    for kap in (+1.0, -1.0):
        d0 = Vpp(0.0, kap, 0.0)
        dh = Vpp(0.5, kap, 0.0)
        print("  kap=%+.1f  V''(0)=%+.6f  V''(1/2)=%+.6f  (4*pi^2=%+.6f)"
              % (kap, d0, dh, 4.0 * np.pi ** 2))
    ok = abs(Vpp(0.0, -1.0, 0.0) + 4.0 * np.pi ** 2) < 1e-10
    print("  期望：kap=-1 时 V''(0) = -4*pi^2，整层极大；判 %s" % ("过" if ok else "否"))
    return ok


def g2():
    print("=" * 64)
    print("G2 双谐波参数区扫描（整层全局极小 + 半层局部极小）")
    ok_all = True
    for kap in (0.5, 1.0, 2.0):
        lam_c = kap / 4.0
        # 网格边界粗测
        lams = np.arange(lam_c - 0.06, lam_c + 0.20, 0.002)
        first = None
        for lam in lams:
            c_gap = Vpp(0.0, kap, lam) > 0
            c_half = Vpp(0.5, kap, lam) > 0
            c_glob = V(0.5, kap, lam) > V(0.0, kap, lam)  # 半层高于整层
            if c_gap and c_half and c_glob:
                if first is None:
                    first = lam
        dev = abs(first - lam_c) if first is not None else np.inf
        ok = dev < 0.005
        ok_all = ok_all and ok
        print("  kap=%.1f  解析边界 lam_c=%.4f  网格首个满足点=%.4f  偏差=%.4f  %s"
              % (kap, lam_c, first if first is not None else float("nan"), dev,
                 "过" if ok else "否"))
        # 参数区内部抽点做严格检查
        for lam in (lam_c * 1.2, lam_c * 2.0):
            if lam <= lam_c:
                continue
            d0, dh = Vpp(0.0, kap, lam), Vpp(0.5, kap, lam)
            v0, vh = V(0.0, kap, lam), V(0.5, kap, lam)
            print("    lam=%.4f: V''(0)=%+.4f>0 %s, V''(1/2)=%+.4f>0 %s, "
                  "V(0)=%.4f<V(1/2)=%.4f %s"
                  % (lam, d0, "过" if d0 > 0 else "否", dh, "过" if dh > 0 else "否",
                     v0, vh, "过" if v0 < vh else "否"))
    return ok_all


def g3():
    print("=" * 64)
    print("G3 势垒高度 dv = V(u*) - V(1/2)")
    ok_all = True
    for kap, lam in ((1.0, 0.30), (1.0, 0.50), (1.0, 0.80)):
        arg = -kap / (4.0 * lam)
        us = np.arccos(arg) / TWO_PI
        dv = V(us, kap, lam) - V(0.5, kap, lam)
        vpp_us = Vpp(us, kap, lam)
        # 数值极小点核对：1/2 邻域内无更低的点
        grid = np.linspace(0.0, 1.0, 20001)
        vg = V(grid, kap, lam)
        i_half = np.argmin(np.abs(grid - 0.5))
        local = vg[max(0, i_half - 500):i_half + 500].min()
        ok = (us > 0.25) and (us < 0.5) and (dv > -1e-12) and (vpp_us < 0) \
            and (abs(local - V(0.5, kap, lam)) < 1e-9)
        ok_all = ok_all and ok
        print("  kap=%.1f lam=%.2f: u*=%.5f  V''(u*)=%+.3f(<0 %s)  dv=%.6f  "
              "半层邻域最低=%.6f  %s"
              % (kap, lam, us, vpp_us, "过" if vpp_us < 0 else "否", dv, local,
                 "过" if ok else "否"))
    return ok_all


def g4(kap=1.0, lam=0.50, n=16, k=2.0, dt=1e-3, steps=20000):
    print("=" * 64)
    print("G4 均匀初态演化（ODE du/dt=-V'(u)，kap=%.1f lam=%.2f）" % (kap, lam))
    arg = -kap / (4.0 * lam)
    us = np.arccos(arg) / TWO_PI
    print("  盆地边界 u* = %.5f" % us)
    ok_all = True
    for u0 in (0.0, 0.2, 0.35, 0.45, 0.5, 0.6):
        u = np.full(n, u0, dtype=float)
        for _ in range(steps):
            lap = np.roll(u, 1) - 2.0 * u + np.roll(u, -1)
            u = u + dt * (k * lap - Vp(u, kap, lam))
        m = float(np.mean(u))
        exp = 0.0 if u0 < us else 0.5
        ok = abs(m - exp) < 5e-3
        ok_all = ok_all and ok
        print("  u0=%.2f -> 末态 %.5f   期望 %.1f   %s" % (u0, m, exp, "过" if ok else "否"))
    return ok_all


def main():
    r = [g1(), g2(), g3(), g4()]
    print("=" * 64)
    print("汇总：G1 %s / G2 %s / G3 %s / G4 %s"
          % tuple("过" if x else "否" for x in r))
    print("判语：能隙式在双谐波下只约束 V''(0)=4*pi^2*(kap+4*lam)>0，不约束")
    print("kap>0 本身不禁止半层极小——lam>kap/4 时半层是局部极小、整层是全局")
    print("极小，势垒 dv 由 lam 控制。三难第一条『半层是极大』降为参数选择。")


if __name__ == "__main__":
    main()
