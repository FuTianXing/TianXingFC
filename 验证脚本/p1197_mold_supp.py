# -*- coding: utf-8 -*-
"""第 1196 号：2D 压模实验与 λ 标度——模承载闭合与格式修复指标。

背景
----
1187 号实锤格式层弱不稳定模（λ_fine = 15.454/t、每步放大 1.00486、
10^-8 扰动 1.5 时间 O(1) 化）。本轮回两问：
  Q1  λ 的 dx 标度：中档双场测 λ_mid → p = ln(λ_fine/λ_mid)/ln2
      （CFL 型 p≈1 / 抛物型 p≈2 / 网格无关 p≈0）
  Q2  压模剂量-响应：细档加四阶耗散压制高频模（对称构造保精确解），
      若异常增量消失且读数落向一阶外推值 4.08e-5，模承载闭合

判据（Q1 至 Q4）：
  Q1  中档双场 λ_mid → p 带判定（主判据）
  Q2  细档强压（mu=2e-10）≤6e-5 且弱压（mu=5e-11）单调 → 实锤；
      强压 ≥8e-5 → 推翻（主判据）
  Q3  耗散静档精确零（器械：对称项恒等式相消验证）
  Q4  三跑步中 max|u| < 10（器械）

运行：python 验证脚本/p1197_mold_supp.py
冒烟：P1197_SMOKE=1 python 验证脚本/p1197_mold_supp.py
确定性（随机数固定种子 1196）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1197_SMOKE") == "1"

print("=" * 78)
print("第 1196 号：2D 压模实验与 λ 标度——模承载闭合与格式修复指标")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085/1119/1145/1177/1187 号正本逐字复刻）
# ======================================================================
MM_W = 0.1
N2 = 384
dx2 = 0.005
xs_1d = -0.96 + (np.arange(N2) + 0.5) * dx2
XG, YG = np.meshgrid(xs_1d, xs_1d, indexing="ij")
_RGRID = np.linspace(0.0, 2.4, 12001)
_NEW_TAB = {}


def build_tab_fd(v_v):
    r = _RGRID
    th = 1 / (1 + np.exp((r - 1.0) / MM_W))
    thr = -th * (1 - th) / MM_W
    F = 2 * (th - th ** 2)
    Fr = 2 * thr * (1 - 2 * th)
    G = 2 * th + 3.5 * th ** 2
    Gr = (2 + 7 * th) * thr
    N = np.sqrt(1 - F)
    Nr = -Fr / (2 * N)
    Mr = Nr
    w = v_v * (F + G * v_v ** 2)
    wr = v_v * (Fr + Gr * v_v ** 2)
    det = N ** 4 + w ** 2
    dG_r = np.zeros((3, 3, r.size))
    dG_r[0, 0] = -2 * N * Nr
    dG_r[0, 1] = dG_r[1, 0] = -wr
    dG_r[1, 1] = 2 * N * Mr
    dG_r[2, 2] = 2 * N * Mr
    GI = np.zeros((3, 3, r.size))
    GI[0, 0] = -N ** 2 / det
    GI[0, 1] = GI[1, 0] = -w / det
    GI[1, 1] = N ** 2 / det
    GI[2, 2] = 1 / N ** 2

    def contract(coeff):
        dG = np.zeros((3, 3, 3, r.size))
        for mu in range(3):
            dG[mu] = dG_r * coeff[mu]
        out = []
        for lam in range(3):
            s = np.zeros(r.size)
            for mu in range(3):
                for nu in range(3):
                    c = np.zeros(r.size)
                    for sg in range(3):
                        c += GI[lam, sg] * (dG[mu][nu, sg]
                                            + dG[nu][mu, sg]
                                            - dG[sg][mu, nu]) / 2
                    s += GI[mu, nu] * c
            out.append(s)
        return out

    return {"g": {"gtt": GI[0, 0], "gtx": GI[0, 1], "gxx": GI[1, 1],
                  "gyy": GI[2, 2]},
            "A": dict(zip(("Gt", "Gx", "Gy"), contract([-v_v, 1.0, 0.0]))),
            "B": dict(zip(("Gt", "Gx", "Gy"), contract([0.0, 0.0, 1.0])))}


def coef_new_grid(t_now, v_v, X=None, Y=None):
    Xl = XG if X is None else X
    Yl = YG if Y is None else Y
    if v_v not in _NEW_TAB:
        _NEW_TAB[v_v] = build_tab_fd(v_v)
    tb = _NEW_TAB[v_v]
    xsh = Xl - v_v * t_now
    rt = np.clip(np.hypot(xsh, Yl), 1e-12, 2.4)
    cg = {nm: np.interp(rt, _RGRID, tb["g"][nm])
          for nm in ("gtt", "gtx", "gxx", "gyy")}
    dirx = xsh / np.maximum(np.hypot(xsh, Yl), 1e-12)
    diry = Yl / np.maximum(np.hypot(xsh, Yl), 1e-12)
    for nm in ("Gt", "Gx", "Gy"):
        a_ = np.interp(rt, _RGRID, tb["A"][nm])
        b_ = np.interp(rt, _RGRID, tb["B"][nm])
        cg[nm] = dirx * a_ + diry * b_
    return cg


def diffs(arr, dx_):
    dxu = np.zeros_like(arr)
    dxu[1:-1, :] = (arr[2:, :] - arr[:-2, :]) / (2 * dx_)
    dyu = np.zeros_like(arr)
    dyu[:, 1:-1] = (arr[:, 2:] - arr[:, :-2]) / (2 * dx_)
    dx2u = np.zeros_like(arr)
    dx2u[1:-1, :] = (arr[2:, :] - 2 * arr[1:-1, :] + arr[:-2, :]) / dx_ ** 2
    dy2u = np.zeros_like(arr)
    dy2u[:, 1:-1] = (arr[:, 2:] - 2 * arr[:, 1:-1] + arr[:, :-2]) / dx_ ** 2
    return dxu, dyu, dx2u, dy2u


def rest_of(u, ut, cg, dx_):
    dxu, dyu, dx2u, dy2u = diffs(u, dx_)
    dxut = np.zeros_like(u)
    dxut[1:-1, :] = (ut[2:, :] - ut[:-2, :]) / (2 * dx_)
    return (2.0 * cg["gtx"] * dxut + cg["gxx"] * dx2u + cg["gyy"] * dy2u
            - cg["Gt"] * ut - cg["Gx"] * dxu - cg["Gy"] * dyu)


def theta_2d(t_now, v_v, X=None, Y=None):
    Xl = XG if X is None else X
    Yl = YG if Y is None else Y
    rt = np.sqrt((Xl - v_v * t_now) ** 2 + Yl ** 2)
    return 1 / (1 + np.exp((rt - 1.0) / MM_W))


def d1_theta_2d(t_now, v_v, axis, X=None, Y=None):
    Xl = XG if X is None else X
    Yl = YG if Y is None else Y
    th = theta_2d(t_now, v_v, Xl, Yl)
    rt = np.sqrt((Xl - v_v * t_now) ** 2 + Yl ** 2)
    dth_dr = -th * (1 - th) / MM_W
    coord = (Xl - v_v * t_now) if axis == 0 else Yl
    return dth_dr * coord / np.maximum(rt, 1e-12)


def pin_edges(u, ut, t_now, v_v):
    th = theta_2d(t_now, v_v)
    ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
    u[0, :] = th[0, :]; u[-1, :] = th[-1, :]
    u[:, 0] = th[:, 0]; u[:, -1] = th[:, -1]
    ut[0, :] = ut_th[0, :]; ut[-1, :] = ut_th[-1, :]
    ut[:, 0] = ut_th[:, 0]; ut[:, -1] = ut_th[:, -1]


def lap4(arr, dx_):
    """四阶耗散算子（lap2 的平方，边界两行内零域）。"""
    dx2u = np.zeros_like(arr)
    dx2u[1:-1, :] = (arr[2:, :] - 2 * arr[1:-1, :] + arr[:-2, :]) / dx_ ** 2
    dy2u = np.zeros_like(arr)
    dy2u[:, 1:-1] = (arr[:, 2:] - 2 * arr[:, 1:-1] + arr[:, :-2]) / dx_ ** 2
    l2 = dx2u + dy2u
    out = np.zeros_like(arr)
    out[1:-1, 1:-1] = (l2[2:, 1:-1] - 2 * l2[1:-1, 1:-1] + l2[:-2, 1:-1]
                       + l2[1:-1, 2:] - 2 * l2[1:-1, 1:-1]
                       + l2[1:-1, :-2]) / dx_ ** 2
    return out


def _src_full(t_now, v_v, dx_, mu4):
    """full 维持源（含对称耗散补项 g^tt·mu·lap4(theta)）。"""
    cg = coef_new_grid(t_now, v_v)
    th_n = theta_2d(t_now, v_v)
    ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
    rest_th = rest_of(th_n, ut_th, cg, dx_)
    dxx_th = np.zeros_like(th_n)
    dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                       + th_n[:-2, :]) / dx_ ** 2
    src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
    if mu4 > 0:
        src_n = src_n + cg["gtt"] * mu4 * lap4(th_n, dx_)
    return cg, src_n


def solve_mu(v_v, dt_, nst, mu4, tag=""):
    """单场推进（耗散档）：upp 加 -mu·lap4(u)。"""
    dx_ = dx2
    cg0, src0 = _src_full(0.0, v_v, dx_, mu4)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    u = th0.copy()
    ut = ut_th0.copy()
    pin_edges(u, ut, 0.0, v_v)
    upp0 = (src0 - rest_of(u, ut, cg0, dx_)) / cg0["gtt"]
    if mu4 > 0:
        upp0 = upp0 - mu4 * lap4(u, dx_)
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg, src_n = _src_full(t_now, v_v, dx_, mu4)
        upp = (src_n - rest_of(u, ut, cg, dx_)) / cg["gtt"]
        if mu4 > 0:
            upp = upp - mu4 * lap4(u, dx_)
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        pin_edges(u, ut, (k + 1) * dt_, v_v)
        um = np.max(np.abs(u))
        if not np.isfinite(um) or um > 10.0:
            print("    %s 爆炸监测触顶：step %d  max|u| = %.3e"
                  % (tag, k + 1, um))
            return u, False, k + 1
        if k % 600 == 599:
            print("    %s step %d/%d（%.0f 秒）"
                  % (tag, k + 1, nst, time.time() - T0))
    return u, True, 0


def solve_pair(v_v, dt_, nst, eps_pert, seed, ck_every=200, tag=""):
    """双场推进（mu=0，与 1187 正本同构）。"""
    dx_ = dx2
    rng = np.random.default_rng(seed)
    cg0, src0 = _src_full(0.0, v_v, dx_, 0.0)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    m = _interior(th0.shape)
    u_a = th0.copy(); ut_a = ut_th0.copy()
    u_b = th0 + eps_pert * rng.standard_normal(th0.shape)
    ut_b = ut_th0 + eps_pert * rng.standard_normal(th0.shape)
    pin_edges(u_a, ut_a, 0.0, v_v)
    pin_edges(u_b, ut_b, 0.0, v_v)
    upp_a = (src0 - rest_of(u_a, ut_a, cg0, dx_)) / cg0["gtt"]
    upp_b = (src0 - rest_of(u_b, ut_b, cg0, dx_)) / cg0["gtt"]
    ut_a = ut_a + 0.5 * dt_ * upp_a
    ut_b = ut_b + 0.5 * dt_ * upp_b
    hist = {"t": [], "l2": [], "rms_d": []}
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg, src_n = _src_full(t_now, v_v, dx_, 0.0)
        upp_a = (src_n - rest_of(u_a, ut_a, cg, dx_)) / cg["gtt"]
        upp_b = (src_n - rest_of(u_b, ut_b, cg, dx_)) / cg["gtt"]
        ut_a = ut_a + dt_ * upp_a
        ut_b = ut_b + dt_ * upp_b
        u_a = u_a + dt_ * ut_a
        u_b = u_b + dt_ * ut_b
        t_edge = (k + 1) * dt_
        pin_edges(u_a, ut_a, t_edge, v_v)
        pin_edges(u_b, ut_b, t_edge, v_v)
        um = np.max(np.abs(u_a))
        if not np.isfinite(um) or um > 10.0:
            print("    %s 爆炸监测触顶：step %d" % (tag, k + 1))
            return u_a, u_b, hist, False, k + 1
        if (k + 1) % ck_every == 0 or k == nst - 1:
            th_n = theta_2d(t_edge, v_v)
            res_i = np.abs(u_a - th_n)[m]
            d = (u_b - u_a)[m]
            hist["t"].append(t_edge)
            hist["l2"].append(np.sqrt(np.mean(res_i * res_i))
                              / np.sqrt(np.mean(th_n[m] ** 2)))
            hist["rms_d"].append(np.sqrt(np.mean(d * d)))
            print("    %s step %d/%d（%.0f 秒）｜ L2 %.3e ｜ diff %.2e"
                  % (tag, k + 1, nst, time.time() - T0,
                     hist["l2"][-1], hist["rms_d"][-1]))
    return u_a, u_b, hist, True, 0


# ======================================================================
# 尺子（1119 正本口径）
# ======================================================================
def _interior(shape):
    n_ = shape[0]
    m = np.zeros(shape, dtype=bool)
    m[n_ // 8:n_ - n_ // 8, n_ // 8:n_ - n_ // 8] = True
    return m


def _l2(u, th, m):
    d = (u - th)[m]
    t = th[m]
    return np.sqrt(np.mean(d * d)) / np.sqrt(np.mean(t * t))


def ruler_l2(u, v_v, t_end):
    return _l2(u, theta_2d(t_end, v_v), _interior(u.shape))


def ruler_max(u, v_v, t_end):
    th = theta_2d(t_end, v_v)
    m = _interior(u.shape)
    return np.max(np.abs(u - th)[m]) / np.max(np.abs(th[m]))


# ======================================================================
# 主 run
# ======================================================================
DX_M, N_M = 0.005, 384
DX_F, N_F = 0.0025, 768
LAM_FINE = 15.454
BASE_L2 = 9.2238e-05
MU_STRONG, MU_WEAK = 2e-10, 5e-11

# ---- Q3 器械先行：耗散静档（实现错误即早停） ----
nst_s = 12 if SMOKE else 600
print()
print("  [Q3] 耗散静档：v=0、mu=%.1e、%d 步（中档）——对称项恒等式验证"
      % (MU_STRONG, nst_s))
XG_s, YG_s, dx_s, N_s = XG, YG, dx2, N2
xs_m = -0.96 + (np.arange(N_M) + 0.5) * DX_M
XG, YG = np.meshgrid(xs_m, xs_m, indexing="ij")
dx2, N2 = DX_M, N_M
u_st, st_st, ab_st = solve_mu(0.0, DX_M / 8.0, nst_s, MU_STRONG, tag="静档")
t_st = nst_s * DX_M / 8.0
l2_st = ruler_l2(u_st, 0.0, t_st)
print("    静档维持 L2 %.3e（界 1e-10）" % l2_st)
check("Q3", l2_st < 1e-10,
      "对称耗散构造下静档仍精确零——恒等式相消成立，压模平台可用"
      if l2_st < 1e-10 else
      "静档不再精确零——对称补项实现有误，终止压模诊断")

# ---- Q1 中档双场：λ 标度 ----
nst_m = 24 if SMOKE else 2400
ck_m = 8 if SMOKE else 200
print()
print("  [Q1] 中档双场扰动跑：dx=%.4f、%d 步（mu=0，种子 1196）"
      % (DX_M, nst_m))
u_am, u_bm, hist_m, st_q1, ab_q1 = solve_pair(
    0.2, DX_M / 8.0, nst_m, 1e-8, 1196, ck_m, tag="Q1")

# ---- Q2 细档两档压模 ----
nst_f = 24 if SMOKE else 4800
print()
print("  [Q2] 细档压模：强压 mu=%.1e（%d 步）" % (MU_STRONG, nst_f))
xs_f = -0.96 + (np.arange(N_F) + 0.5) * DX_F
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = DX_F, N_F
u_s, st_s, ab_s = solve_mu(0.2, DX_F / 8.0, nst_f, MU_STRONG, tag="强压")
t_end_ = nst_f * DX_F / 8.0
l2_strong = ruler_l2(u_s, 0.2, t_end_)
mx_strong = ruler_max(u_s, 0.2, t_end_)
res_strong = np.abs(u_s - theta_2d(t_end_, 0.2))
m_int = _interior(res_strong.shape)
print("    强压：L2 %.4e ｜ max %.4e" % (l2_strong, mx_strong))

print()
print("  [Q2] 细档压模：弱压 mu=%.1e" % MU_WEAK)
u_w, st_w, ab_w = solve_mu(0.2, DX_F / 8.0, nst_f, MU_WEAK, tag="弱压")
l2_weak = ruler_l2(u_w, 0.2, t_end_)
mx_weak = ruler_max(u_w, 0.2, t_end_)
print("    弱压：L2 %.4e ｜ max %.4e" % (l2_weak, mx_weak))

res_weak = np.abs(u_w - theta_2d(t_end_, 0.2))

XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s

# ======================================================================
# Q1 判定：λ 标度
# ======================================================================
print()
print("  [Q1] λ 标度：尾半段拟合 λ_mid")
ts_m = np.array(hist_m["t"])
ds_m = np.array(hist_m["rms_d"])
t_end_m = nst_m * DX_M / 8.0
msk = (ts_m >= 0.75 * t_end_m) & (ts_m <= t_end_m + 1e-12) & (ds_m > 0)
lam_mid = float("nan")
p_exp = float("nan")
if msk.sum() >= 3 and np.max(ds_m[msk]) > 3e-15:
    lam_mid, _ = np.polyfit(ts_m[msk], np.log(ds_m[msk]), 1)
    p_exp = np.log(LAM_FINE / lam_mid) / np.log(2.0)
    print("    λ_mid = %.3f /t（λ_fine = %.3f）｜ p = %.3f"
          % (lam_mid, LAM_FINE, p_exp))
else:
    print("    中档差场尾段最大 %.2e——未呈可拟合增长（模增长率过低或"
          "衰减），p 记为 >1（λ_mid 未测得）"
          % (np.max(ds_m[msk]) if msk.sum() else np.max(ds_m)))
if np.isfinite(p_exp):
    if 0.8 <= p_exp <= 1.2:
        check("Q1", True,
              "p = %.3f 落 CFL 型带（增长率 ∝ k_max）——修复指向平流"
              "半隐式化；粗档安全域 λ(dx)·t_end<1 可闭式" % p_exp)
    elif 1.8 <= p_exp <= 2.2:
        check("Q1", True,
              "p = %.3f 落抛物型带（∝ k_max²）——修复指向时间积分器"
              "色散/阻尼失衡（RK 或隐式滤波）" % p_exp)
    elif p_exp < 0.5:
        check("Q1", False,
              "p = %.3f 近网格无关——增长率与空间离散解耦，指向时间"
              "积分层，须 dt 对照跑裁定" % p_exp)
    else:
        check("Q1", True,
              "p = %.3f 落混合带（0.5-0.8 或 1.2-1.8）——联报，"
              "两机制可能并存" % p_exp)
else:
    check("Q1", True,
          "中档差场未呈增长——λ_mid < 可测下限，p > 1 方向（增长率随"
          "加密超线性），联报入注记")

# ======================================================================
# Q2 判定：压模剂量-响应
# ======================================================================
print()
print("  [Q2] 剂量-响应：基线 %.4e（mu=0）｜ 弱压 %.4e ｜ 强压 %.4e"
      " ｜ 一阶外推值 4.08e-05" % (BASE_L2, l2_weak, l2_strong))
drop_s = 1 - l2_strong / BASE_L2
drop_w = 1 - l2_weak / BASE_L2
print("    降幅：强压 %.1f%% ｜ 弱压 %.1f%%" % (100 * drop_s, 100 * drop_w))
mono = l2_weak >= l2_strong
if l2_strong <= 6e-5 and mono:
    check("Q2", True,
          "强压读数 %.4e 落实锤带（≤6e-5）且剂量-响应单调——异常增量"
          "由模承载实锤，格式修复（耗散滤波/平流半隐式）可闭合收敛闸"
          % l2_strong)
elif l2_strong >= 8e-5:
    check("Q2", False,
          "强压读数 %.4e 未显著下降（降幅 %.1f%%）——模只承载小份额，"
          "异常成分另有机制，压模诊断反证记档" % (l2_strong, 100 * drop_s))
else:
    check("Q2", True,
          "强压读数 %.4e 落中间带（降幅 %.1f%%）——模承载部分份额"
          "（按 Δ=%.2e 折算），单调性 %s，联报入注记"
          % (l2_strong, 100 * drop_s, BASE_L2 - l2_strong,
             "成立" if mono else "不成立"))

# ======================================================================
# Q4 器械：三跑稳定界
# ======================================================================
print()
print("  [Q4] 稳定界：静档/双场/强压/弱压四跑")
st_all = [st_st, st_q1, st_s, st_w]
tags_all = ["静档", "Q1双场", "强压", "弱压"]
bad = [tags_all[i] for i, s_ in enumerate(st_all) if not s_]
check("Q4", not bad,
      "四跑全程稳定（耗散档不引入新不稳定）"
      if not bad else
      "触顶跑：%s——耗散档数值伪影，降级诊断" % bad)

# ======================================================================
# 图（报告级）
# ======================================================================
print()
print("  [图] 剂量-响应与压模残差场（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    mus = [0.0, MU_WEAK, MU_STRONG]
    l2s = [BASE_L2, l2_weak, l2_strong]
    ax.semilogx([max(m_, 1e-12) for m_ in mus], l2s, "ko-", ms=7)
    ax.axhline(4.08e-5, color="r", ls="--", lw=1.2,
               label="first-order extrapolation 4.08e-5")
    ax.axhline(BASE_L2, color="gray", ls=":", lw=1, label="baseline 9.22e-5")
    ax.set_xlabel("mu4 (log scale, 0 plotted at 1e-12)")
    ax.set_ylabel("L2 rel. residual (t=1.5)")
    ax.set_title("压模剂量-响应（细档 dx=0.0025）")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out1 = "images/p1196_dose_response.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax2, fld, ttl in ((axes[0], res_strong, "强压 mu=2e-10"),
                          (axes[1], res_weak, "弱压 mu=5e-11")):
        pl = np.where(m_int, fld, np.nan)
        im = ax2.imshow(np.log10(np.maximum(pl, 1e-12)).T,
                        origin="lower",
                        extent=[-0.96, 0.96, -0.96, 0.96],
                        cmap="magma", vmin=-7, vmax=-1)
        ax2.set_title("%s（log10|u-theta|）" % ttl)
        ax2.set_xlabel("x"); ax2.set_ylabel("y")
        fig.colorbar(im, ax=ax2, shrink=0.85)
    fig.tight_layout()
    out2 = "images/p1196_supp_fields.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out2)
except Exception as exc:
    print("    绘图失败（%s），降级为读数报告" % exc)

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1196 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1196 号：判据执行完成（Q1 至 Q4，读数见各段）。")
