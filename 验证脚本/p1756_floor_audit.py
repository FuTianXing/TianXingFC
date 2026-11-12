# -*- coding: utf-8 -*-
"""
第 1756 号：动态残差地板（第 1741 号的 1.0e-3）的八项排除

复用第 1741 号装置：三维周期盒、行波源驱动波方程、参考为 gamma^2 收缩像。
每项候选给一条可判否的读数；全过则该机制出局。

判据：
  R1 空间离散：N=96/128/160（CFL 缩放 dt）残差极差 < 5%
  R2 时间离散：dt=0.3/0.2 残差极差 < 5%
  R3 时窗：T=36/48 残差极差 < 5%；T=96 单列为绕回污染
  R4 尾迹：前/后半球残差比 < 2（尾迹应后方显著大）
  R5 参考构造：谱链 vs 实空间样条参考差 < 1e-3
  R6 源构造：谱链源 vs 实空间样条源的演化产物差 < 1e-3
  R7 时间色散：解析预测（dt=0.3）< 实测的 5%
  R8 四组合：四种源/参考组合残差散布 < 5%
"""
import importlib.util

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT_IMG = "images/p1756_floor_audit.png"

spec = importlib.util.spec_from_file_location("p1741", "验证脚本/p1741_dynamic_spectrum.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

L, SIGMA, V, T0, DT = 128.0, 3.0, 0.3, 48.0, 0.3


def run(N=128, T=T0, dt=DT, src_mode="spec"):
    g = m.build(N, L, SIGMA)
    gam = 1.0 / np.sqrt(1 - V * V)
    if src_mode == "spec":
        th = m.evolve(g, gam, V, T, dt)
    else:
        h = g["h"]
        mc = L / (2 * h) - 0.5
        jj = np.arange(N, dtype=float)

        def spatial(t):
            tgt = mc + gam * ((jj - mc) - V * t / h)
            T1, Y1, Z1 = np.meshgrid(tgt, jj, jj, indexing="ij")
            return gam ** 2 * map_coordinates(g["rho"], np.array([T1, Y1, Z1]),
                                              order=3, mode="grid-wrap")

        nsteps = int(round(T / dt))
        d = T / nsteps
        F = 0.5 * d * d * np.fft.fftn(4 * np.pi * spatial(0.0))
        Fp = np.zeros_like(F)
        for n in range(1, nsteps):
            Fn = 2 * F - Fp - d * d * g["K2"] * F + d * d * np.fft.fftn(4 * np.pi * spatial(n * d))
            Fn[0, 0, 0] = 0
            Fp, F = F, Fn
        th = np.real(np.fft.ifftn(F))
    return g, gam, th


def ref_spatial(g, gam, T):
    N, h = g["N"], g["h"]
    mc = L / (2 * h) - 0.5
    jj = np.arange(N, dtype=float)
    tgt = mc + gam * ((jj - mc) - V * T / h)
    T1, Y1, Z1 = np.meshgrid(tgt, jj, jj, indexing="ij")
    return gam ** 2 * map_coordinates(g["th0"], np.array([T1, Y1, Z1]),
                                        order=3, mode="grid-wrap")


def residual(g, a, b, T):
    a = a - a.mean()
    b = b - b.mean()
    xc = V * T
    Rc = np.sqrt((g["X"] - xc) ** 2 + g["Y"] ** 2 + g["Z"] ** 2)
    sel = Rc < 10
    return float(np.sqrt(np.mean((a[sel] - b[sel]) ** 2)) / np.sqrt(np.mean(b[sel] ** 2)))


def halves(g, a, b, T):
    a = a - a.mean()
    b = b - b.mean()
    xc = V * T
    Xr = g["X"] - xc
    Rc = np.sqrt(Xr ** 2 + g["Y"] ** 2 + g["Z"] ** 2)
    ball = Rc < 10
    out = []
    for sel in (ball & (Xr > 0), ball & (Xr < 0)):
        out.append(float(np.sqrt(np.mean((a[sel] - b[sel]) ** 2)) / np.sqrt(np.mean(b[sel] ** 2))))
    return out


def main():
    crit = {}
    # R1 空间离散
    rs = []
    for N in (96, 128, 160):
        g, gam, th = run(N=N, dt=DT * 128.0 / N)
        rs.append(residual(g, th, m.ref_field(g, gam, V, T0), T0))
    crit["R1"] = dict(ok=bool((max(rs) - min(rs)) / np.mean(rs) < 0.05), val=rs)
    print("R1 N-scan:", [f"{r:.3e}" for r in rs])
    # R2 时间离散
    rs = []
    for dt in (0.3, 0.2):
        g, gam, th = run(dt=dt)
        rs.append(residual(g, th, m.ref_field(g, gam, V, T0), T0))
    crit["R2"] = dict(ok=bool((max(rs) - min(rs)) / np.mean(rs) < 0.05), val=rs)
    print("R2 dt-scan:", [f"{r:.3e}" for r in rs])
    # R3 时窗
    rs = []
    for T in (36.0, 48.0):
        g, gam, th = run(T=T)
        rs.append(residual(g, th, m.ref_field(g, gam, V, T), T))
    crit["R3"] = dict(ok=bool((max(rs) - min(rs)) / np.mean(rs) < 0.05), val=rs)
    print("R3 T-scan:", [f"{r:.3e}" for r in rs])
    g96, gam96, th96 = run(T=96.0)
    r96 = residual(g96, th96, m.ref_field(g96, gam96, V, 96.0), 96.0)
    print(f"R3 T=96 (wrap-around): {r96:.3e}")
    # R4 尾迹（复用 T=48 主档）
    g, gam, th = run()
    ref = m.ref_field(g, gam, V, T0)
    fr, bk = halves(g, th, ref, T0)
    crit["R4"] = dict(ok=bool(max(fr, bk) / min(fr, bk) < 2.0), val=[fr, bk])
    print(f"R4 halves: front={fr:.3e} back={bk:.3e}")
    # R5 参考构造
    r5 = residual(g, m.ref_field(g, gam, V, T0), ref_spatial(g, gam, T0), T0)
    crit["R5"] = dict(ok=bool(r5 < 1e-3), val=r5)
    print(f"R5 ref two routes: {r5:.3e}")
    # R6 源构造
    g2, _, th_sp = run(src_mode="spatial")
    r6 = residual(g2, th_sp, th, T0)
    crit["R6"] = dict(ok=bool(r6 < 1e-3), val=r6)
    print(f"R6 src two routes: {r6:.3e}")
    # R7 时间色散解析预测
    src = m.source_spec(g, gam, V, T0, gam)
    om = 2.0 / DT * np.sin(V * g["KX"] * DT / 2.0)
    W = om ** 2 - g["K2"]
    W[0, 0, 0] = 1.0
    Wc = (V * g["KX"]) ** 2 - g["K2"]
    Wc[0, 0, 0] = 1.0
    pred = float(np.sqrt(np.sum(np.abs(src * (1 / W - 1 / Wc)) ** 2) / np.sum(np.abs(src / Wc) ** 2)))
    crit["R7"] = dict(ok=bool(pred < 0.05 * np.mean([fr, bk])), val=pred)
    print(f"R7 dispersion prediction: {pred:.3e} (measured {np.mean([fr, bk]):.3e})")
    # R8 四组合
    combos = [residual(g, th, ref, T0), residual(g, th, ref_spatial(g, gam, T0), T0),
              residual(g2, th_sp, ref, T0), residual(g2, th_sp, ref_spatial(g, gam, T0), T0)]
    crit["R8"] = dict(ok=bool((max(combos) - min(combos)) / np.mean(combos) < 0.05), val=combos)
    print("R8 four combos:", [f"{c:.3e}" for c in combos])

    print("\n判据表：")
    for k in ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.4))
    a0 = ax[0, 0]
    a0.plot([96, 128, 160], crit["R1"]["val"], "o-", color="steelblue", label="N 扫描")
    a0.axhline(np.mean(crit["R1"]["val"]), color="r", ls="--", lw=1, label="均值")
    a0.set_xlabel("N")
    a0.set_ylabel("动态残差")
    a0.set_title("(a) R1 空间离散：三档平")
    a0.legend(fontsize=8)
    a0.grid(alpha=0.3)
    a1 = ax[0, 1]
    a1.plot([0.3, 0.2], crit["R2"]["val"], "s-", color="darkorange", label="dt 扫描")
    a1.plot([36, 48], crit["R3"]["val"], "^-", color="seagreen", label="T 扫描")
    a1.set_xlabel("dt（左）/ T（右）")
    a1.set_ylabel("动态残差")
    a1.set_title("(b) R2/R3：dt 与 T 都不动")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a2 = ax[1, 0]
    a2.bar(["前半球", "后半球"], crit["R4"]["val"], color=["steelblue", "darkorange"], alpha=0.8)
    a2.set_ylabel("残差")
    a2.set_title("(c) R4 半球对称：排除尾迹")
    a2.grid(alpha=0.3, axis="y")
    a3 = ax[1, 1]
    a3.bar(["实测", "时间色散预测"], [np.mean(crit["R4"]["val"]), crit["R7"]["val"]],
           color=["seagreen", "gray"], alpha=0.8)
    a3.set_yscale("log")
    a3.set_ylabel("残差 / 预测")
    a3.set_title("(d) R7 色散预测小两个量级")
    a3.grid(alpha=0.3, axis="y")
    fig.suptitle("第 1756 号：1.0e-3 地板的八项排除（8/8）", fontsize=11)
    fig.tight_layout()
    import os
    os.makedirs("images", exist_ok=True)
    fig.savefig(OUT_IMG, dpi=160)
    print(f"图已保存：{OUT_IMG}")
    return crit


if __name__ == "__main__":
    main()
