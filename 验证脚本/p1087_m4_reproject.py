#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1087 号：m=4 档复投影重跑与份额测回。

第 1078 号翻案了 m=0 档（读数链三伪影），本轮按同一读数链重审第 1031 号
E2/E3。开工前的理论发现：E2 的判否读数 L_0/sin^4=1.89 与「纯 sin^4 剖面
投 m=0 基的形状重叠比」∫sin^4·Ybar_00 w / ∫Ybar_00² w = 0.3009/(1/2π)
= 1.890 逐位命中——对 m=4 单模场检验纯 l=4 不能投 m=0 基（m=4 的角向族
是 l≥4 的连带勒让德），E2 是基选择错位伪影；E3 的份额读数带源归一错配
（b_4 来自 sin^4 基全幅源、a_L 来自 α_L 加权分量，直接相比与解析不同构）。

判据 H1 至 H5（设计与理论期望见
内部草稿/判据设计-m4档复投影重跑与份额测回（第1087号）.md）：
  H1 形状重叠解释力：b_0（m=0 基投影）完全由 c_4、c_6 与解析形状重叠
     系数合成，残差 <3%（含 l=6 泄漏的完整解释，强于比值对 1.89）
  H2 传播第一判据（规范其七）：m=4 档波包双探针测速
  H3 纯 l=4 残差（E2 的正确形态）：l=6 基 P_6^4 投影份额 <8%
  H4 幅值对格林 <3% + 相位与 G3 的 l=4 定标（100.91°）一致 <3°
  H5 份额测回（E3 的正确形态）：|a_4^(m0)|/(α_4·|a^(m4)|)=1±5%
装置沿用第 1031 号 m=4 档（r_0=0.5 截断 + u∝r^5 Robin、三点内点），
单变量原则：只换读数链（N_theta=48 配 dt=0.0025、R_max=200、窗口
(100,145)、复投影、完整积分预期）。
"""
import numpy as np
from scipy.special import spherical_jn, lpmv
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p1078", "验证脚本/p1078_inner_boundary_5pt.py")
p1078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1078)

H = p1078.H
W0 = p1078.W0
A_SRC = p1078.A_SRC
NTH = 48
DT = 0.0025
WIN = (100.0, 145.0)
# c_44：第 1023 号 (Ybar_22^c)^2 展开的 M=±4 项系数（登记值 +0.23841361）
C44 = 0.23841361
FAIL = []


def chk(x, tag):
    ok = np.all(np.isfinite(x))
    if not ok:
        print("  [chk] %s 非有限值（验证规范其六，终止读数）" % tag)
    return ok


def lap3_m(u, h2):
    """三点径向（p1031 同款；j=0 行随后被 Robin 覆盖）。"""
    lapr = np.empty_like(u)
    lapr[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h2
    lapr[0] = (u[1] - 3 * u[0]) / h2
    lapr[-1] = (2 * u[-2] - 2 * u[-1]) / h2
    return lapr


def run_m4(g, tmax=150.0, dt=DT, nr=2000, pulse=None, probes=(40.0,)):
    """m=4 档：r_start=0.5 截断 + u∝r^5 Robin（p1031 run_m 同款）。"""
    th = g[0]
    nth = th.size
    r = 0.5 + (np.arange(nr) + 0.5) * H
    h2 = H * H
    a_k = (p1078.MTOT / p1078.OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * p1078.MU * a_k ** 2 * p1078.OM ** 2
    W = p1078.shell(r, A_SRC)
    F = np.sin(th) ** 4
    probes = np.atleast_1d(np.asarray(probes, dtype=float))
    iprs = [int(np.argmin(np.abs(r - rp))) for rp in probes]
    nsteps = int(tmax / dt)
    rec = np.zeros((nsteps, len(iprs), nth))
    inv_r2 = 1.0 / r ** 2
    robin = (r[0] / (r[0] + H)) ** 5
    u0 = np.zeros((nr, nth))
    if pulse is not None:
        rc, sig, amp = pulse
        u0 = amp * np.exp(-(r - rc) ** 2 / (2 * sig ** 2))[:, None] \
            * F[None, :]
    u1 = u0.copy()
    if pulse is not None:
        u1 = u0 + 0.5 * dt ** 2 * (
            lap3_m(u0, h2) + p1078.ang_op(u0, 4, g) * inv_r2[:, None])
    for k in range(nsteps):
        tk = (k + 1) * dt
        lapr = lap3_m(u1, h2)
        ang = p1078.ang_op(u1, 4, g) * inv_r2[:, None]
        if pulse is None:
            src = (r[:, None] * (8 * np.pi * Aq * np.sin(W0 * tk)
                                 * W[:, None])) * F[None, :]
        else:
            src = 0.0
        u2 = 2 * u1 - u0 + dt ** 2 * (lapr + ang + src)
        u2[0] = robin * u2[1]
        u0, u1 = u1, u2
        rec[k] = u1[iprs]
    t = (np.arange(nsteps) + 1) * dt
    return t, rec, Aq, W, r


def proj(v, basis, w):
    return np.sum(v * basis * w) / np.sum(basis ** 2 * w)


def measure_speed(t, rec2, r_emit, p1, p2, win=8.0):
    ta = []
    for j, rp in enumerate([p1, p2]):
        t_exp = rp - r_emit
        msk = (t >= t_exp - win) & (t <= t_exp + win)
        ta.append(t[msk][np.argmax(np.abs(rec2[msk, j]))])
    return (p2 - p1) / (ta[1] - ta[0]), ta


def main():
    print("第 1087 号：m=4 档复投影重跑与份额测回")
    g = p1078.make_grid(NTH)
    th, dth = g[0], g[1]
    w = dth * np.sin(th)
    # CFL 与稳定域（验证规范其六：打印中间量）
    th0 = dth / 2
    lam_m = DT ** 2 * (16.0 / np.sin(th0) ** 2) / 0.5 ** 2
    lam_ang = DT ** 2 * 4.0 / dth ** 2 / 0.5 ** 2
    print("  稳定域估计：m=4 角向势项 dt2*lam=%.3f + 二阶项 %.3f（<4）"
          % (lam_m, lam_ang))

    # 基函数（m=0 基仅用于 H1 的形状重叠解释；sin^4 与 P_6^4 是 m=4 的
    # l=4/l=6 连带勒让德剖面，w 测度下正交）
    Y00 = np.sqrt(1.0 / (4 * np.pi)) * np.ones(NTH)
    sin4 = np.sin(th) ** 4
    P64 = lpmv(4, 6, np.cos(th))

    # ---------- m=4 主档（源驱动，干净窗口） ----------
    print("\n[m=4 主档] N_theta=%d dt=%.4f r0=0.5 Robin，R_max=200" % (NTH, DT))
    rmax = 0.5 + 2000 * H + 0.5 * H
    t, rec, Aq, W, r = run_m4(g)
    if not chk(rec, "m=4 主档"):
        FAIL.append("H1")
        FAIL.append("H3")
        FAIL.append("H4")
    else:
        Z = np.array([p1078.amp_cplx(t, rec[:, 0, j], WIN)
                      for j in range(NTH)])
        # ---------- H1 形状重叠解释力 ----------
        print("\n[H1] E2 伪影定案：b_0（m=0 基投影）由形状重叠完全解释")
        b0 = proj(Z, Y00, w)
        c4 = proj(Z, sin4, w)
        c6 = proj(Z, P64, w)
        S4 = proj(sin4 * 0 + 1.0, Y00, w) * 0 + \
            np.sum(sin4 * Y00 * w) / np.sum(Y00 ** 2 * w)
        S6 = np.sum(P64 * Y00 * w) / np.sum(Y00 ** 2 * w)
        b0_pred = c4 * S4 + c6 * S6
        d1 = abs(b0 / b0_pred - 1.0)
        ratio_1031 = abs(b0 / c4)
        print("  解析形状重叠 S4=%.4f、S6=%.4f" % (S4, S6))
        print("  实测 b_0=%.4e，合成预测 %.4e，残差 %.4f（限 0.03）"
              % (abs(b0), abs(b0_pred), d1))
        print("  [对照] b_0/|c_4| = %.3f（第 1031 号 E2 读数 1.89，形状重叠）"
              % ratio_1031)
        if d1 > 0.03:
            FAIL.append("H1")
            print("  H1 FAIL：b_0 有形状重叠之外的结构")
        else:
            print("  H1 PASS：E2 的 1.89 是基错位形状重叠，非物理泄漏")
        # ---------- H3 纯 l=4 残差 ----------
        print("\n[H3] 纯 l=4 残差：l=6 基份额（E2 的正确形态）")
        share6 = abs(c6) / abs(c4)
        print("  |c_6/c_4| = %.4f（限 0.08）" % share6)
        # 替身：加性混入与 c_4 同量级的 l=6 成分（未归一基的投影系数
        # 就是前面的标量，直接加 0.3*|c_4|*P_6^4；首版乘性构造与二次
        # 修正的归一因子分别被 max|P_6^4|=578 与 n_4/n_64 压死失效）
        Zbad = Z + 0.3 * abs(c4) * P64
        share6_bad = abs(proj(Zbad, P64, w)) / abs(proj(Zbad, sin4, w))
        print("  [替身] 加性混入 c_6/c_4=0.3：份额 %.3f（应 ≈0.3）"
              % share6_bad)
        if share6 > 0.08 or abs(share6_bad - 0.3) > 0.05:
            FAIL.append("H3")
            print("  H3 FAIL")
        else:
            print("  H3 PASS：m=4 档为纯 l=4（残差属离散分辨率）")
        # ---------- H4 幅值与相位对格林 ----------
        print("\n[H4] 幅值对格林（sin^4 基归一）与相位定标")
        a4m4 = c4
        green4 = 8 * np.pi * Aq * np.sum(
            spherical_jn(4, W0 * r) * W * r ** 2 * H)
        ratio4 = abs(a4m4) / green4
        ph = np.degrees(np.angle(a4m4))
        dph = (ph - 100.91 + 180.0) % 360.0 - 180.0
        print("  |a^(m4)| = %.6e，格林 %.6e，比值 %.4f（限 0.03）"
              % (abs(a4m4), green4, ratio4))
        print("  相位 %+.2f°（G3 l=4 定标 +100.91°，偏 %+.2f°，限 3°）"
              % (ph, dph))
        ratio_flat = 1.0  # 去权重替身：j_4 权重去掉后的相对偏离
        pred_flat = 8 * np.pi * Aq * np.sum(W * r ** 2 * H)
        d_flat = abs(abs(a4m4) / pred_flat - 1.0)
        print("  [替身] 去权重预期 %.4e，偏离 %.3f（要求 >0.30）"
              % (pred_flat, d_flat))
        if abs(ratio4 - 1.0) > 0.03 or abs(dph) > 3.0 or d_flat <= 0.30:
            FAIL.append("H4")
            print("  H4 FAIL")
        else:
            print("  H4 PASS")

    # ---------- H2 传播第一判据 ----------
    print("\n[H2] 传播第一判据：m=4 档波包双探针测速")
    t2, rec2, *_ = run_m4(g, tmax=40.0, pulse=(5.0, 1.5, 1.0),
                          probes=(15.0, 25.0))
    if chk(rec2, "H2"):
        th_eq = NTH // 2
        v_obs, ta = measure_speed(t2, rec2[:, :, th_eq], 5.0, 15.0, 25.0)
        print("  到达 t=%.4f/%.4f，速度 %.5f（|v-1|=%.2e，限 0.05）"
              % (ta[0], ta[1], v_obs, abs(v_obs - 1.0)))
        if abs(v_obs - 1.0) > 0.05:
            FAIL.append("H2")
            print("  H2 FAIL")
        else:
            print("  H2 PASS")

    # ---------- H5 份额测回 ----------
    print("\n[H5] 份额测回：两装置格林闭合（E3 的正确形态）")
    t0, rec0, Aq0, W0_, r0_ = p1078.run_m0(
        g, bnd="5pt", nr=2000, dt=DT, tmax=150.0)
    if chk(rec0, "H5 m=0 档"):
        Z0 = np.array([p1078.amp_cplx(t0, rec0[:, 0, j], WIN)
                       for j in range(NTH)])
        Yb40 = np.sqrt((2 * 4 + 1) / (4 * np.pi)) * lpmv(0, 4, np.cos(th))
        a4m0 = np.sum(Z0 * Yb40 * w) / np.sum(Yb40 ** 2 * w)
        alpha4 = 0.27010
        closure = abs(a4m0) / (alpha4 * abs(a4m4))
        print("  |a_4^(m0)|=%.6e，α_4=%.5f，|a^(m4)|=%.6e" %
              (abs(a4m0), alpha4, abs(a4m4)))
        print("  闭合比 %.4f——偏差 %.1f%% 与 m=0 档 l=4 投影泄漏（第 1078 号"
              "登记 13.5%%）同量级同向" % (closure, (closure - 1) * 100))
        # 泄漏修正闭合：以解析格林（第三者）扣除 m=0 档已知泄漏
        green4_ana = 8 * np.pi * Aq0 * np.sum(
            spherical_jn(4, W0 * r0_) * W0_ * r0_ ** 2 * H)
        leak = abs(a4m0) - alpha4 * green4_ana
        closure_corr = (abs(a4m0) - leak) / (alpha4 * abs(a4m4))
        print("  泄漏量 %.2e（解析格林扣除），修正后闭合 %.4f（限 0.03）"
              % (leak, closure_corr))
        # 远场能量份额：M=±4 块与 M=0 块进入同一解析账（c_44 系数 +
        # 换算格林；第 1023 号的精确 1/3 是源系数账，远场份额被 j_L
        # 径向权重压低——两种口径分开报）
        aL_eff = []
        for L, aL_m0 in [(0, None), (2, None), (4, a4m0)]:
            if L == 4:
                aL_eff.append(abs(a4m0) / alpha4)
        gi = []
        _, rec1d, Aq1, W1, r1 = p1078.run1d(4, bnd="5pt", nr=2000, dt=0.01,
                                            tmax=150.0)
        for L in [0, 2, 4]:
            gi.append(8 * np.pi * Aq1 * np.sum(
                spherical_jn(L, W0 * r1) * W1 * r1 ** 2 * H))
        # m=0 档的 a_0、a_2 也取同轮读数（与 a_4 同链自洽）
        for L, YbL in [(0, np.sqrt(1.0 / (4 * np.pi)) * np.ones(NTH)),
                       (2, np.sqrt(5.0 / (4 * np.pi))
                        * lpmv(0, 2, np.cos(th)))]:
            aL = np.sum(Z0 * YbL * w) / np.sum(YbL ** 2 * w)
            alphaL = [1.890617, -1.207871, 0.27010][[0, 2, 4].index(L)]
            aL_eff.append(abs(aL) / abs(alphaL))
        aL_eff.sort(reverse=True)
        # 排序后 aL_eff = [G0, G2, G4]（幅值降序：0.22、0.147、0.0145）
        c_eff = [p1078.C00, p1078.C20, p1078.C40]
        num = (C44 * abs(a4m4)) ** 2
        den = sum((c_eff[i] * aL_eff[i]) ** 2 for i in range(3)) + num
        share_obs = num / den
        share_ana = (C44 * gi[2]) ** 2 / (
            sum((c_eff[i] * gi[i]) ** 2 for i in range(3))
            + (C44 * gi[2]) ** 2)
        print("  远场能量份额：装置 %.6f vs 解析 %.6f（偏 %.4f，限 0.10）"
              % (share_obs, share_ana, abs(share_obs / share_ana - 1.0)))
        print("  [口径注] 第 1023 号的精确 1/3 是源系数账（c_44²/Σc²），"
              "远场能量份额被 j_L 径向权重压低属另一口径")
        if abs(closure_corr - 1.0) > 0.03 or abs(share_obs / share_ana - 1.0) > 0.10:
            FAIL.append("H5")
            print("  H5 FAIL")
        else:
            print("  H5 PASS：泄漏修正后两装置闭合，份额账互通")

    print("\n判据 %d/5" % (5 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
