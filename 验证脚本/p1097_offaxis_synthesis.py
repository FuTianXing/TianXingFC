#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1097 号：非轴向观测的方向依赖合成。

两档装置（m=0 与 m=4）剖面读数按球谐合成任意观测方向的远场波形：

  u_phys(θ,φ) ∝ Z^(m0)(θ) + Z^(m4)(θ)·cos4φ

（两档装置源都是解析二阶源对应块的 32π/15 倍，归一因子在比值判据中
消去；解析侧 c_L0/c_44 取第 1023 号闭式、格林取一维积分。）

判据 I1 至 I4。设计与理论期望见
内部草稿/判据设计-非轴向观测的方向依赖合成（第1097号）.md
"""
import numpy as np
from scipy.special import spherical_jn, lpmv
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p1078", "验证脚本/p1078_inner_boundary_5pt.py")
p1078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1078)
spec87 = importlib.util.spec_from_file_location(
    "p1087", "验证脚本/p1087_m4_reproject.py")
p1087 = importlib.util.module_from_spec(spec87)
spec87.loader.exec_module(p1087)

H = p1078.H
W0 = p1078.W0
NTH = p1087.NTH
DT = p1087.DT
WIN = p1087.WIN
FAIL = []


def chk(x, tag):
    ok = np.all(np.isfinite(x))
    if not ok:
        print("  [chk] %s 非有限值（验证规范其六，终止读数）" % tag)
    return ok


def main():
    print("第 1097 号：非轴向观测的方向依赖合成")
    g = p1078.make_grid(NTH)
    th, dth = g[0], g[1]
    w = dth * np.sin(th)

    # ---------- 两档剖面读数（干净窗口，复投影） ----------
    print("\n[剖面读数] m=0 档与 m=4 档（N_theta=%d，dt=%.4f）" % (NTH, DT))
    pc25 = dict(nr=2000, dt=DT, tmax=150.0)
    t0, rec0, Aq, W, r = p1078.run_m0(g, bnd="5pt", **pc25)
    if not chk(rec0, "m=0 档"):
        return
    Z0 = np.array([p1078.amp_cplx(t0, rec0[:, 0, j], WIN) for j in range(NTH)])
    t4, rec4, *_ = p1087.run_m4(g, tmax=150.0)
    if not chk(rec4, "m=4 档"):
        return
    Z4 = np.array([p1078.amp_cplx(t4, rec4[:, 0, j], WIN) for j in range(NTH)])

    # ---------- 解析合成基 ----------
    Y = {}
    for L in [0, 2, 4]:
        Y[L] = np.sqrt((2 * L + 1) / (4 * np.pi)) * lpmv(0, L, np.cos(th))
    Y44c = 3.0 * np.sqrt(35.0) / (16 * np.sqrt(np.pi)) * np.sin(th) ** 4
    c = [1.0 / np.sqrt(4 * np.pi),
         -(2.0 / 7.0) * np.sqrt(5.0 / (4 * np.pi)),
         1.0 / (7.0 * np.sqrt(4 * np.pi)),
         (1.0 / 14.0) * np.sqrt(35.0 / np.pi)]
    G = []
    for L in [0, 2, 4]:
        G.append(8 * np.pi * Aq * np.sum(
            spherical_jn(L, W0 * r) * W * r ** 2 * H))
    # 解析合成剖面（φ=0）：各阶带出射相位（验证规范其八：sin 源约定下
    # 相对相位 -Lπ/2 + L(L+1)/(2ωr_p)，G3 定标；全局源相位在比值中消去，
    # 取 φ_0=0）。M=±4 块与 M=0 的 L=4 同径向解、同相位。
    ph = {0: 0.0, 2: -2 * np.pi / 2 + 2 * 3.0 / (2 * W0 * 40.0),
          4: -4 * np.pi / 2 + 4 * 5.0 / (2 * W0 * 40.0)}
    SRC_SCALE = 32.0 * np.pi / 15.0  # 装置源强 = 解析二阶源块的 32π/15 倍
    U_ana_phi0 = SRC_SCALE * (G[0] * c[0] * Y[0] * np.exp(1j * ph[0])
                              + G[1] * c[1] * Y[2] * np.exp(1j * ph[2])
                              + G[2] * c[2] * Y[4] * np.exp(1j * ph[4])
                              + G[2] * c[3] * Y44c * np.exp(1j * ph[4]))

    # 装置与解析的公共复相位对齐：用极轴近区方向的相位差作全局参考
    # （sin 源约定下全场共用同一源相位因子）
    j0 = 0  # θ_0 = dθ/2，近极轴
    # ---------- I1 方向波幅合成 ----------
    print("\n[I1] 方向波幅合成（φ=0，三个观测方向）")
    ths = np.arccos(np.cos(th))
    i_pole, i_mid, i_eq = 0, NTH // 4, NTH // 2
    ok1 = True
    for tag, i in [("近极轴", i_pole), ("中纬", i_mid), ("赤道", i_eq)]:
        u_dev = Z0[i] + Z4[i]
        u_ana = U_ana_phi0[i]
        dph = np.angle(u_dev / u_ana)
        ratio = abs(u_dev) / abs(u_ana)
        print("  %s（θ=%.2f°）: 装置 %.4e，解析 %.4e，幅值比 %.4f，相位差 %+.2f°"
              % (tag, np.degrees(ths[i]), abs(u_dev), abs(u_ana),
                 ratio, np.degrees(dph)))
        ok1 &= bool(abs(ratio - 1.0) < 0.01)
    if not ok1:
        FAIL.append("I1")
        print("  I1 FAIL")
    else:
        print("  I1 PASS：三方向波幅对解析合成式闭合")

    # ---------- I2 方位调制（赤道，cos4φ 结构） ----------
    print("\n[I2] 方位调制：赤道 φ 扫描，cos4φ 结构")
    # 装置合成：u(φ) = Z0[eq] + Z4[eq]·cos4φ（两档单模的实调和）
    phis = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    u_dev = np.array([abs(Z0[i_eq] + Z4[i_eq] * np.cos(4 * p))
                      for p in phis])
    # 拟合 {1, cos4φ, cos2φ, sin4φ}；判据两层：cos4φ 分量对解析
    # c_44·G_4·Ȳ_44^c(赤道) 闭合；cos2φ 假结构 <5%
    M = np.column_stack([np.ones_like(phis), np.cos(4 * phis),
                         np.cos(2 * phis), np.sin(4 * phis)])
    coef, *_ = np.linalg.lstsq(M, u_dev, rcond=None)
    e4 = abs(coef[1])
    e2 = abs(coef[2])
    e4_ana = abs(SRC_SCALE * G[2] * c[3] * Y44c[i_eq])
    print("  拟合：均值 %.4e，cos4φ 分量 %.4e，cos2φ 假结构 %.2e" %
          (abs(coef[0]), e4, e2))
    print("  解析 cos4φ 分量 %.4e，比值 %.4f（限 0.10）"
          % (e4_ana, e4 / e4_ana))
    # 替身：cos2φ 调制（结构错误必须被拟合计数抓住）
    u_bad = np.array([abs(Z0[i_eq] + Z4[i_eq] * np.cos(2 * p))
                      for p in phis])
    coef_bad, *_ = np.linalg.lstsq(M, u_bad, rcond=None)
    e4_bad = abs(coef_bad[1])
    e2_bad = abs(coef_bad[2])
    print("  [替身] cos2φ 调制：cos4φ 分量 %.3e < cos2φ 分量 %.3e（应反超）"
          % (e4_bad, e2_bad))
    if abs(e4 / e4_ana - 1.0) > 0.10 or e2 > 0.05 * e4 or e4_bad > e2_bad:
        FAIL.append("I2")
        print("  I2 FAIL")
    else:
        print("  I2 PASS：方位调制为纯 cos4φ 结构且幅值闭合")

    # ---------- I3 极轴与赤道比 ----------
    print("\n[I3] 极轴与赤道波幅比")
    u_pole = abs(Z0[i_pole] + Z4[i_pole])
    u_eq0 = abs(Z0[i_eq] + Z4[i_eq])
    r_dev = u_pole / u_eq0
    r_ana = abs(U_ana_phi0[i_pole]) / abs(U_ana_phi0[i_eq])
    print("  装置 %.4f，解析 %.4f，偏差 %.4f（限 0.10）"
          % (r_dev, r_ana, abs(r_dev / r_ana - 1.0)))
    if abs(r_dev / r_ana - 1.0) > 0.10:
        FAIL.append("I3")
        print("  I3 FAIL")
    else:
        print("  I3 PASS")

    # ---------- I4 恒真汇总 ----------
    print("\n[I4] 恒真链")
    ok4 = True
    # I1 替身：m=4 项极性反转（等价 M=±4 块相对相位错 π——若两档的
    # 相位结构错误，方向依赖合成即崩）
    u_dev_bad = abs(Z0[i_eq] - Z4[i_eq])
    d_bad = abs(u_dev_bad / abs(U_ana_phi0[i_eq]) - 1.0)
    print("  [替身] m=4 项极性反转：赤道偏差 %.4f（I1 限 0.01，应显著超）"
          % d_bad)
    ok4 &= bool(d_bad > 0.20)
    if not ok4:
        FAIL.append("I4")
        print("  I4 FAIL：替身不偏离，I1 方向依赖无内容")
    else:
        print("  I4 PASS：替身结构错误被方向依赖判据抓住")

    print("\n判据 %d/4" % (4 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
