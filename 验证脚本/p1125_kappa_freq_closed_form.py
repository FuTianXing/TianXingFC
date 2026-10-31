# -*- coding: utf-8 -*-
"""第 1125 号：κ(ω) 频率维闭式（两行表频率维的纸笔题落地）。

第 1115 号 J2 读到 κ(ω) 单调降 47.8%，点名闭式为下一轮纸笔题。本轮从
第 1016 号格林投影口径推导宽源闭式并装置验证：

    κ(ω) = ∫ j₂(ωr) W(r) r² dr / (8π ω² ∫ W(r) r⁴ dr)

薄壳极限（W = δ(r−a)/(4πa²)）→ j₂(ωa)/(8π ω² a²)；小宗量极限
（j₂ ≈ (ωr)²/15）→ 1/(120π)，即第 1016 号闭式。两级极限分别咬合
1115 号 ω=0.25 档实测（0.002629 对 0.0026526，差 0.9%）与 1016 号 M1。

判据：
  G1  六档 κ(ω) 实测对宽源闭式：z=ωa≤1.1 档偏差 <2%，全段 <3%
  G2  小宗量极限衔接：ω=0.25 档 κ 对 1/(120π) 偏差 <2%
  G3  源宽效应分离：宽源式对实测的最大偏差 < 薄壳式（宽源式更优）
  G4  恒真替身：j₀/j₄ 替身预测偏离实测 >10 倍（任一档）
  G5  协议稳定性：om=1.0 档复现 1115 号读数（<1%）+ 换窗口漂移 <1%
运行：python 验证脚本/p1125_kappa_freq_closed_form.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.special import spherical_jn
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p1078", "验证脚本/p1078_inner_boundary_5pt.py")
p1078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1078)

H = p1078.H
FAIL = []
WIN = (100.0, 145.0)
WIN2 = (90.0, 155.0)
PC = dict(nr=2000, dt=0.01, tmax=150.0)
OMS = [0.25, 0.375, 0.5, 0.75, 1.0, 1.25]
KAP_1016 = 1.0 / (120 * np.pi)
KAP_1115_OM1 = 0.001779


def chk(x, tag):
    ok = np.all(np.isfinite(x))
    if not ok:
        print("  [chk] %s 非有限值（验证规范其六，终止读数）" % tag)
    return ok


def run_l2(om, mtot=1.0):
    """l=2 主档单频跑，口径同第 1115 号 run_l2（Q 取源轮廓积分）。"""
    p1078.MTOT = mtot
    p1078.OM = om / 2.0
    p1078.W0 = om
    t, rec, Aq, W, r = p1078.run1d(2, bnd="5pt", **PC)
    if not chk(rec[:, 0], "om=%.3f" % om):
        return None
    z = p1078.amp_cplx(t, rec[:, 0], WIN)
    Q = 8 * np.pi * Aq * 4 * np.pi * np.sum(W * r ** 4 * H)
    return dict(t=t, rec=rec, Aq=Aq, W=W, r=r, z=z, Q=Q)


def kap_meas(d, om):
    return abs(d["z"]) / (2 * om ** 2 * d["Q"])


def kap_wide(om, W, r):
    """宽源闭式：分子 ∫ j₂(ωr) W r² dr，分母 8π ω² ∫ W r⁴ dr。"""
    num = np.sum(spherical_jn(2, om * r) * W * r ** 2 * H)
    den = np.sum(W * r ** 4 * H)
    return num / (8 * np.pi * om ** 2 * den)


def kap_surrogate(om, W, r, ell):
    """替身闭式：把格林投影的 j₂ 换成 j_ell（j₀ 发散型 / j₄ 趋零型）。"""
    num = np.sum(spherical_jn(ell, om * r) * W * r ** 2 * H)
    den = np.sum(W * r ** 4 * H)
    return num / (8 * np.pi * om ** 2 * den)


def kap_thin(om, a):
    """薄壳闭式：j₂(ωa)/(8π ω² a²)。"""
    return spherical_jn(2, om * a) / (8 * np.pi * om ** 2 * a ** 2)


def main():
    print("=" * 78)
    print("第 1125 号：κ(ω) 频率维闭式")
    print("=" * 78)
    a_src = p1078.A_SRC
    print("  装置：p1078 底座，l=2 主档，MTOT=1.0，a_src=%.1f，探针 r=40" % a_src)
    print("  闭式：κ(ω) = ∫j₂(ωr)Wr²dr / (8π ω² ∫Wr⁴dr)")
    print("  参考锚：1/(120π)=%.6f（1016 号），1115 号 om=1.0 档 κ=%.6f"
          % (KAP_1016, KAP_1115_OM1))

    # ---------------- 六档频率扫描 ----------------
    print("\n[G1] 频率六档：κ(ω) 实测 vs 宽源闭式 vs 薄壳式")
    rows = []
    for om in OMS:
        d = run_l2(om)
        if d is None:
            FAIL.append("G1")
            break
        km = kap_meas(d, om)
        kw = kap_wide(om, d["W"], d["r"])
        kt = kap_thin(om, a_src)
        zw = om * a_src
        dev_w = abs(km / kw - 1.0)
        dev_t = abs(km / kt - 1.0)
        rows.append(dict(om=om, km=km, kw=kw, kt=kt, dev_w=dev_w, dev_t=dev_t))
        print("  ω=%.3f（z=%.2f）: κ_实测=%.6f  κ_宽源=%.6f（差%.2f%%）"
              "  κ_薄壳=%.6f（差%.2f%%）"
              % (om, zw, km, kw, dev_w * 100, kt, dev_t * 100))
    if len(rows) == len(OMS):
        budget = [0.02 if x["om"] * a_src <= 1.1 else 0.03 for x in rows]
        g1 = all(x["dev_w"] < b for x, b in zip(rows, budget))
        print("  [G1] %s  按档预算（z≤1.1 档 2%%、过渡区 3%%），"
              "最大偏差 %.2f%%"
              % ("PASS" if g1 else "FAIL",
                 max(x["dev_w"] for x in rows) * 100))
        if not g1:
            FAIL.append("G1")

        # ---------------- G2 小宗量极限衔接 ----------------
        r0 = rows[0]
        dev0 = abs(r0["km"] / KAP_1016 - 1.0)
        g2 = dev0 < 0.02
        print("  [G2] %s  ω=0.25 档 κ=%.6f 对 1/(120π)=%.6f 偏差 %.2f%%"
              "（限 2%%）"
              % ("PASS" if g2 else "FAIL", r0["km"], KAP_1016, dev0 * 100))
        if not g2:
            FAIL.append("G2")

        # ---------------- G3 源宽效应分离 ----------------
        g3 = max(x["dev_w"] for x in rows) < max(x["dev_t"] for x in rows)
        hi = rows[-1]
        print("  [G3] %s  宽源式最大差 %.2f%% < 薄壳式最大差 %.2f%%；"
              "最高档薄壳差 %.2f%% 对宽源差 %.2f%%（源宽效应随 z 增）"
              % ("PASS" if g3 else "FAIL",
                 max(x["dev_w"] for x in rows) * 100,
                 max(x["dev_t"] for x in rows) * 100,
                 hi["dev_t"] * 100, hi["dev_w"] * 100))
        if not g3:
            FAIL.append("G3")

    # ---------------- G4 恒真替身 ----------------
    print("\n[G4] 恒真替身：j₀/j₄ 替身预测（om=0.25 档）")
    d0 = run_l2(0.25)
    if d0 is None:
        FAIL.append("G4")
    else:
        km0 = kap_meas(d0, 0.25)
        k0 = kap_surrogate(0.25, d0["W"], d0["r"], 0)
        k4 = kap_surrogate(0.25, d0["W"], d0["r"], 4)
        r0m = abs(k0 / km0)
        r4m = abs(km0 / k4) if k4 > 0 else float("inf")
        g4 = (r0m > 10) or (r4m > 10)
        print("  j₀ 替身/实测 = %.1f 倍（发散型），实测/j₄ 替身 = %.1f 倍"
              "（趋零型）" % (r0m, r4m))
        print("  [G4] %s  替身显著偏离（限 >10 倍）——G1 内容非恒真"
              % ("PASS" if g4 else "FAIL"))
        if not g4:
            FAIL.append("G4")

    # ---------------- G5 协议稳定性 ----------------
    print("\n[G5] 协议稳定性：1115 号读数复现 + 换窗口漂移")
    d1 = run_l2(1.0)
    if d1 is None:
        FAIL.append("G5")
    else:
        km1 = kap_meas(d1, 1.0)
        dev_ref = abs(km1 / KAP_1115_OM1 - 1.0)
        z2 = p1078.amp_cplx(d1["t"], d1["rec"][:, 0], WIN2)
        km1b = abs(z2) / (2 * 1.0 ** 2 * d1["Q"])
        dev_win = abs(km1b / km1 - 1.0)
        g5 = dev_ref < 0.01 and dev_win < 0.01
        print("  om=1.0 档 κ=%.6f 对 1115 号 0.001779 偏差 %.2f%%（限 1%%）"
              % (km1, dev_ref * 100))
        print("  om=1.0 档换窗口（90,155）：κ=%.6f，漂移 %.2f%%（限 1%%）"
              % (km1b, dev_win * 100))
        print("  [G5] %s" % ("PASS" if g5 else "FAIL"))
        if not g5:
            FAIL.append("G5")

    # 恢复模块常数
    p1078.MTOT = 1.0
    p1078.OM = 0.5
    p1078.W0 = 1.0

    print("\n判据 %d/5" % (5 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1125 号：检验执行完成。")


if __name__ == "__main__":
    main()
