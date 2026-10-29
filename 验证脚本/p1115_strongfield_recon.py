#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1115 号：强场适用边界侦察（势深扫描 + 频率扫描 + 功率标度）。

线性链的解析预言：波方程对源幅严格线性（第 1066 号），κ = v_far/(2ω²Q)
与 MU 无关——「强场偏差」不可能在这条方程的扫描中自发出现，只能来自
度规反馈项进方程（理论层扩链）。本轮实测线性不变域：若 κ 在势深
0.045 至 0.455 全段恒定，强场接续的第一结论 = 方程层扩链；若出现漂移
起点，形态与起点势深是理论线定反馈项量级的第一读数。同时读 κ(ω) 形态
（两行表是否需要频率维）与功率标度 P_dev ∝ MU²。

判据 J1 至 J4（侦察形态：只设低势深回归线，全段只报形态）。设计与
理论期望见 内部草稿/判据设计-强场适用边界侦察（第1115号）.md
"""
import numpy as np
from scipy.special import spherical_jn
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p1078", "验证脚本/p1078_inner_boundary_5pt.py")
p1078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1078)

H = p1078.H
W0 = p1078.W0
FAIL = []
R_PROBE = 40.0
WIN = (100.0, 145.0)
PC = dict(nr=2000, dt=0.01, tmax=150.0)


def chk(x, tag):
    ok = np.all(np.isfinite(x))
    if not ok:
        print("  [chk] %s 非有限值（验证规范其六，终止读数）" % tag)
    return ok


def run_l2(mtot, om=W0):
    """一维 l=2 主档，MTOT 与 OM 注入扫描。

    返回带号复振幅与四极矩 Q——Q 口径对齐第 1016 号（从源轮廓积分：
    Q = 8π Aq · 4π Σ W r⁴ h，随 A_q 线性），不用平衡半径 a_k（装置源壳
    位置由 A_SRC 独立指定，a_k 只进源幅 A_q 的内部公式）。
    """
    p1078.MTOT = mtot
    p1078.OM = om / 2.0
    p1078.W0 = om
    t, rec, Aq, W, r = p1078.run1d(2, bnd="5pt", **PC)
    if not chk(rec[:, 0], "l=2 MU=%.2f om=%.2f" % (mtot, om)):
        return None, None, None
    z = p1078.amp_cplx(t, rec[:, 0], WIN)
    Q = 8 * np.pi * Aq * 4 * np.pi * np.sum(W * r ** 4 * H)
    return z, Q, Aq


def main():
    print("第 1115 号：强场适用边界侦察")
    a_src = p1078.A_SRC
    print("  势深 ε = MU/a_src，a_src=%.1f" % a_src)

    # ---------- J1 势深扫描 ----------
    print("\n[J1] 势深扫描：MTOT 五档，κ 漂移曲线（l=2 主档）")
    kappas = []
    mus = [0.1, 0.3, 0.5, 0.7, 1.0]
    p_devs = []
    q_list = []
    for mu in mus:
        z, Q, Aq = run_l2(mu)
        if z is None:
            FAIL.append("J1")
            break
        kap = abs(z) / (2 * (2 * W0) ** 2 * Q)
        p_dev = 0.5 * (2 * W0) ** 2 * abs(z) ** 2 * p1078.R_PROBE ** 2
        kappas.append(kap)
        p_devs.append(p_dev)
        q_list.append(Q)
        print("  MU=%.1f（ε=%.3f）: |v_far|=%.4e  Q=%.4e  κ=%.6f  P_dev=%.4e"
              % (mu, mu / a_src, abs(z), Q, kap, p_dev))
    if kappas and len(kappas) == 5:
        # 恒真替身：分母钉死 MU=1 档的 Q（不随源缩放），MU=0.1 档假 κ
        # 应偏离真 κ 达 Q(1)/Q(0.1) 倍
        z_ref = None
        p1078.MTOT = 0.1
        p1078.OM = 0.25
        p1078.W0 = 0.5
        t_r, rec_r, *_ = p1078.run1d(2, bnd="5pt", **PC)
        z_ref = p1078.amp_cplx(t_r, rec_r[:, 0], WIN)
        k_fake = abs(z_ref) / (2 * (2 * W0) ** 2 * q_list[-1])
        k_true_low = abs(z_ref) / (2 * (2 * W0) ** 2 * q_list[0])
        fake_ratio = k_true_low / k_fake
        print("  [替身] 分母钉死 MU=1 的 Q：MU=0.1 档假 κ 比真 κ 小 %.4f 倍"
              "（= Q(1)/Q(0.1)，显著偏离 >1.3）" % fake_ratio)
        drift = max(kappas) / min(kappas) - 1.0
        low_dev = abs(kappas[1] / kappas[0] - 1.0)
        print("  低势深两档（ε=0.045/0.136）互差 %.4f（自洽线 0.02）" % low_dev)
        print("  全段极差 %.4f（侦察读数：线性不变域边界）" % drift)
        if low_dev > 0.02 or fake_ratio < 1.3:
            FAIL.append("J1")
            print("  J1 FAIL")
        else:
            print("  J1 PASS：低段线性自洽，全段形态见上（漂移即理论线读数）")
        # ---------- J3 功率标度（同数据） ----------
        print("\n[J3] 功率标度：P_dev 对 MTOT（装置源幅响应实测）")
        p_ratios = [p_devs[i] / mus[i] ** 2 for i in range(5)]
        for i in range(5):
            print("  MU=%.1f: P_dev/MU² = %.4e" % (mus[i], p_ratios[i]))
        # 线性链 + 装置源幅 Aq∝MTOT^{2/3}（Aq=2·MU_const·a_k²·ω²、
        # a_k∝MTOT^{1/3}）⇒ P∝Aq²∝MTOT^{4/3}，P/MU²∝MTOT^{-2/3}
        pred_last = p_ratios[0] * (mus[0] / mus[-1]) ** (2.0 / 3.0)
        print("  预言末端 P/MU² = %.4e（P∝MTOT^{4/3}），实测 %.4e，偏差 %.4f"
              % (pred_last, p_ratios[-1], abs(pred_last / p_ratios[-1] - 1.0)))
        print("  极差 %.4f（= MTOT^{2/3} 标度，源幅次线性响应的结构读数）"
              % (max(p_ratios) / min(p_ratios) - 1.0))

    # ---------- J2 频率扫描 ----------
    print("\n[J2] 频率扫描：ω 三档，κ(ω) 形态")
    k_oms = []
    for om in [0.25, 0.5, 1.0]:
        z, Q, Aq = run_l2(1.0, om=om)
        if z is None:
            FAIL.append("J2")
            break
        kap = abs(z) / (2 * om ** 2 * Q)
        k_oms.append(kap)
        print("  ω=%.2f: |v_far|=%.4e  Q=%.4e  κ=%.6f" % (om, abs(z), Q, kap))
    if len(k_oms) == 3:
        print("  κ(ω) 极差 %.4f（侦察读数：两行表是否需要频率维）"
              % (max(k_oms) / min(k_oms) - 1.0))

    # ---------- 传播抽查（规范其七：扫描档最低/最高） ----------
    print("\n[J4] 传播抽查（MTOT 最低/最高档）")
    ok4 = True
    for mu in [0.1, 1.0]:
        p1078.MTOT = mu
        p1078.OM = 0.25
        p1078.W0 = 0.5
        t, rec, *_ = p1078.run1d(0, bnd="5pt", tmax=40.0, dt=0.005,
                                 nr=800, pulse=(5.0, 1.5, 1.0),
                                 probes=(15.0, 25.0))
        if not chk(rec, "J4 MU=%.1f" % mu):
            ok4 = False
            continue
        v_obs, ta = p1078.measure_speed(t, rec, 5.0, 15.0, 25.0)
        print("  MU=%.1f: 波速 %.5f" % (mu, v_obs))
        ok4 &= bool(abs(v_obs - 1.0) < 0.05)
    if not ok4:
        FAIL.append("J4")
        print("  J4 FAIL")
    else:
        print("  J4 PASS")

    # 恢复模块常数（避免污染后续导入）
    p1078.MTOT = 1.0
    p1078.OM = 0.5
    p1078.W0 = 1.0

    print("\n判据 %d/4" % (4 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
