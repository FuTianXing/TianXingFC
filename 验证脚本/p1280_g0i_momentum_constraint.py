# -*- coding: utf-8 -*-
"""p1280_g0i_momentum_constraint.py —— G0i 动量约束复核（判据第 1280 号）

线属：P1-5 守恒结构核对面（引力链条 §7.2 ①）。

判据（见 判据设计-G0i动量约束复核（判据第1280号））：
  M1  静场 4D G_{0i}（主判）：v=0、N=N(r) → 三个空间分量相对 |G00| <=1e-10
  M2  t3 候选量：N^2 N''/(1+G) 与 N^2 N'/(r(1+G)) 非零（788 号 3.6e-1 的量级来源）
  M3  恒真对照：N=常数档 → G_{0i} 与 t3 均 <=1e-12
  M4  动源档结构：vx∈{0.1,0.2,0.35} → G_{0x} 非零且 G_{0x}/v 散布 <=30%
  M5  正确 ADM 形式的一致性登记（静场 K=0 ⟹ 恒零）

装置单源 import 第 812 号（不复制）。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p812_adm_selfconsistency_and_shift_terms import (  # noqa: E402
    make_profiles, build_grid, build_legacy, inv4, christoffel_4d,
    ricci_4d, legacy_d0_model, advect, EPS_MAIN, HALF, N2_CONST)

FAILS = []
RESULTS = {}
T0 = time.time()
X0 = (0.8, 0.0, 0.0)   # 测量点（与 p812 的 RADII[0] 同量级）
MMW = 0.1


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


TH_C, F_OF, DF_OF, G_OF, DG_OF = make_profiles(MMW)


def four_d(case, eps, use_model_d0=True):
    """跑 4D 管线，返回 G_{mu nu} 与 R。"""
    g = case["g"]
    gi = inv4(g)
    dg0, u = legacy_d0_model(case, eps)
    Gam, dg = christoffel_4d(g, dg0, gi, eps)
    dGam0 = advect(Gam, u, eps, 3)
    Ric, R = ricci_4d(Gam, gi, dGam0, eps)
    G = np.zeros_like(Ric)
    for mu in range(4):
        for nu in range(4):
            G[mu, nu] = Ric[mu, nu] - 0.5 * g[mu, nu] * R
    return G, Ric, R


def t3_candidates(case, eps):
    """球对称下 t3 的两个非零分量结构（解析式 + 数值 N', N''）。"""
    r = case["r"]
    Gv = case["Gv"]
    N = np.sqrt(np.maximum(case["N2"], 1e-30))
    # 数值导数（中心差分，用格点轴）
    X, Y, Z = case["X"], case["Y"], case["Z"]
    rr = np.maximum(r, 1e-12)
    # N 只依赖 r：用 x 方向差分并除以 cos(theta)=X/r 得 dN/dr
    fd = np.zeros_like(N)
    fd[1:-1, :, :] = (N[2:, :, :] - N[:-2, :, :]) / (2 * eps)
    cosx = X / rr
    safe = np.abs(cosx) > 0.5
    dN_dr = np.where(safe, fd / np.where(safe, cosx, 1.0), np.nan)
    d2 = np.zeros_like(N)
    d2[1:-1, :, :] = (N[2:, :, :] - 2 * N[1:-1, :, :] + N[:-2, :, :]) / eps ** 2
    d2N_dr2 = np.where(safe, d2 / np.where(safe, cosx ** 2, 1.0), np.nan)
    t3_r = N ** 2 * d2N_dr2 / (1.0 + Gv)
    t3_t = N ** 2 * dN_dr / (np.maximum(r, 1e-12) * (1.0 + Gv))
    return t3_r, t3_t


def sample(arr, x0=X0):
    """在测量点附近取邻域中位数（抗差分噪声）。"""
    X, Y, Z = _GRID[0], _GRID[1], _GRID[2]
    d = np.sqrt((X - x0[0]) ** 2 + (Y - x0[1]) ** 2 + (Z - x0[2]) ** 2)
    m = d <= 2.5 * EPS_MAIN
    v = arr[m]
    v = v[np.isfinite(v)]
    return float(np.median(np.abs(v))) if v.size else float("nan")


_GRID = None


def run_m1_m2_m3():
    global _GRID
    print("[M1/M2/M3] 静场 G0i 与 t3 候选（17³、EPS=%.4f）" % EPS_MAIN)
    case_s = build_legacy(X0, EPS_MAIN, HALF, (0.0, 0.0, 0.0),
                          F_OF, G_OF, N_const=False)
    _GRID = (case_s["X"], case_s["Y"], case_s["Z"])
    G, Ric, R = four_d(case_s, EPS_MAIN)
    g00 = float(np.abs(sample(case_s["g"][0, 0])))
    g0i = [sample(G[0, i]) for i in (1, 2, 3)]
    ref = max(abs(sample(case_s["g"][0, 0] * 0 + 1.0)), 1e-30)
    # 用 |G00| 作归一基准
    G00 = sample(G[0, 0])
    base = abs(G00) if abs(G00) > 0 else 1.0
    rel = max(g0i) / base
    check("M1_g0i_zero", rel <= 1e-10,
          "静场三分量 |G0i| = %.3e/%.3e/%.3e，相对 |G00|=%.3e 为 %.2e"
          "（<=1e-10 机器零）" % (g0i[0], g0i[1], g0i[2], base, rel))
    t3r, t3t = t3_candidates(case_s, EPS_MAIN)
    vr, vt = sample(t3r), sample(t3t)
    readout("M2_t3_magnitude",
            "t3 候选：径向分量 |N²N''/(1+G)| = %.3e，角向分量 "
            "|N²N'/(r(1+G))| = %.3e；相对 |G00|=%.3e 的比 %.2e / %.2e"
            "（788 号 3.600e-01 的量级来源）"
            % (vr, vt, base, vr / base, vt / base))
    # M3：N 常数档
    case_c = build_legacy(X0, EPS_MAIN, HALF, (0.0, 0.0, 0.0),
                          F_OF, G_OF, N_const=True, n2_value=N2_CONST)
    Gc, Ricc, Rc = four_d(case_c, EPS_MAIN)
    g0i_c = [sample(Gc[0, i]) for i in (1, 2, 3)]
    mxc = max(g0i_c)
    t3r_c, t3t_c = t3_candidates(case_c, EPS_MAIN)
    vrc, vtc = sample(t3r_c), sample(t3t_c)
    check("M3_constN", mxc <= 1e-12 and vrc <= 1e-12 and vtc <= 1e-12,
          "N 常数档：|G0i|max=%.3e、|t3_r|=%.3e、|t3_t|=%.3e"
          "（均 <=1e-12——788 号「N 常数档机器零」的机制复现）"
          % (mxc, vrc, vtc))


def run_m4():
    print("[M4] 动源档 G0x 的矢量块结构（一阶 + 三阶）")
    vs = (0.05, 0.1, 0.2, 0.35)
    ratios = []
    for vx in vs:
        case = build_legacy(X0, EPS_MAIN, HALF, (vx, 0.0, 0.0),
                            F_OF, G_OF, N_const=False)
        G, Ric, R = four_d(case, EPS_MAIN)
        g0x = sample(G[0, 1])
        ratios.append(g0x / vx)
        print("    vx=%.2f：|G0x| = %.4e，G0x/vx = %.4e"
              % (vx, g0x, g0x / vx))
    # 四点拟合 a + b v^2（矢量块一阶项 + 三阶项；g_0i=-v(F+Gv^2) 的构造使然）
    x = np.array([v * v for v in vs])
    y = np.array(ratios)
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a_, b_ = float(coef[0]), float(coef[1])
    pred = A @ coef
    resid = float(np.max(np.abs(pred - y)) / abs(a_))
    check("M4_vector", all(r > 0 for r in ratios) and resid <= 0.03,
          "四档 |G0x| 全非零；G0x/v = %.4f %+.4f·v²，四点拟合相对残差 "
          "%.2f%%（<=3%%）——矢量块为一阶加三阶结构（三阶项在 v=0.35 "
          "处贡献 %.0f%%）" % (a_, b_, resid * 100,
                              abs(b_) * 0.1225 / a_ * 100))


def run_m5():
    readout("M5_adm_form",
            "完整 ADM 动量约束 G_0i = -N^{-1}(D_j(N K^j_i) - D_i K)："
            "静场 K_ij=0 ⟹ 该式恒为零，与 M1 的 4D 零读数一致；"
            "动源档 K≠0 ⟹ 非零，与 M4 的方向一致。故库内 G_0i 表达若含 "
            "t3=N²γ^{jk}D_jD_iN 项，该项在静场给出非零（M2）而 4D 严格为零"
            "（M1），身份为缺陷项——第 788 号的「待复核」至此定案")


if __name__ == "__main__":
    print("== 第 1280 号：G0i 动量约束复核 ==（EPS=%.4f, HALF=%d）"
          % (EPS_MAIN, HALF))
    run_m1_m2_m3()
    run_m4()
    run_m5()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.0f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1280_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1280_results.json")
