# -*- coding: utf-8 -*-
"""第 1238 号：2D 装配截断指纹与 T1' 稳定界内重跑——同频带源归属收口。

背景
----
1220 号两判负：带符号对表与谱征分家（同频带不同相位 corr −0.038，
陡坡截断线性承载否证）、R3c 全四阶 CFL 爆炸（dt/dx=0.125 落四阶界外，
收编问题未答）。本轮回两问：
  U1  完整装配截断场指纹：τ_rest = rest(θ) 二阶差分版 − 全解析版，
      分 τ_kin（二阶导组：g^xx·dxx + g^yy·dyy + 2g^tx·dx ut）与
      τ_1st（一阶导组：Γx·dxθ + Γy·dyθ）两组，各与残差对表——
      同频带源归属的正面锁定
  U2  T1' 稳定界内重跑：dt/dx=0.09（四阶界 0.108 之内）全四阶
      6667 步——异常收编问题补答；时间分量随 dt 缩水至 2.96e-05，
      判定带据此校准

判据（U1 至 U4）：
  U1  corr(τ_rest) > 0.7 且份额 > 0.3 → 空间装配截断承载主体，
      分组 corr 指名主导环节；< 0.3 → 指向时-空耦合/边界（主判据）
  U2  全四阶 L2 < 6e-05 收编实锤 / > 8.5e-05 异常非空间截断（主判据）
  U3  基线重跑复现 1187 P4（器械，同时供存场）
  U4  相位对表图与响应柱状（报告级）

运行：python 验证脚本/p1239_fingerprint_t1b.py
冒烟：P1239_SMOKE=1 python 验证脚本/p1239_fingerprint_t1b.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1239_SMOKE") == "1"

print("=" * 78)
print("第 1238 号：2D 装配截断指纹与 T1' 稳定界内重跑——同频带源归属收口")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085/1119/1145/1177/1187/1197/1202/1221 号正本逐字复刻）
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


def _fd4_axis(arr, dx_, axis, deriv):
    n_ = arr.shape[axis]

    def shift(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(2 + k, n_ - 2 + k)
        return arr[tuple(sl)]

    if deriv == 1:
        core = (-shift(2) + 8 * shift(1) - 8 * shift(-1) + shift(-2)) \
            / (12 * dx_)
    else:
        core = (-shift(2) + 16 * shift(1) - 30 * shift(0)
                + 16 * shift(-1) - shift(-2)) / (12 * dx_ ** 2)
    out = np.zeros_like(arr)
    sl = [slice(None), slice(None)]
    sl[axis] = slice(2, n_ - 2)
    out[tuple(sl)] = core
    return out


def diffs4(arr, dx_):
    return (_fd4_axis(arr, dx_, 0, 1), _fd4_axis(arr, dx_, 1, 1),
            _fd4_axis(arr, dx_, 0, 2), _fd4_axis(arr, dx_, 1, 2))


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


def rest_of(u, ut, cg, dx_, th_exact=None):
    if th_exact is not None:
        dxu, dyu = th_exact["dxu"], th_exact["dyu"]
        dx2u, dy2u = th_exact["dx2u"], th_exact["dy2u"]
        dxut = th_exact["dxut"]
    else:
        dxu, dyu, dx2u, dy2u = diffs(u, dx_)
        dxut = np.zeros_like(u)
        dxut[1:-1, :] = (ut[2:, :] - ut[:-2, :]) / (2 * dx_)
    return (2.0 * cg["gtx"] * dxut + cg["gxx"] * dx2u + cg["gyy"] * dy2u
            - cg["Gt"] * ut - cg["Gx"] * dxu - cg["Gy"] * dyu)


def rest_of4(u, ut, cg, dx_):
    dxu, dyu, dx2u, dy2u = diffs4(u, dx_)
    dxut = _fd4_axis(ut, dx_, 0, 1)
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


def d2_theta_2d(t_now, v_v, axis, X=None, Y=None):
    Xl = XG if X is None else X
    Yl = YG if Y is None else Y
    u = Xl - v_v * t_now
    w_ = Yl
    r = np.maximum(np.hypot(u, w_), 1e-9)
    th = 1 / (1 + np.exp((r - 1.0) / MM_W))
    d1 = -th * (1 - th) / MM_W
    d2 = th * (1 - th) * (1 - 2 * th) / MM_W ** 2
    if axis == 0:
        return d2 * (u / r) ** 2 + d1 * (w_ ** 2) / r ** 3
    return d2 * (w_ / r) ** 2 + d1 * (u ** 2) / r ** 3


def theta_fd4_derivs(t_now, v_v, dx_, ut_th):
    th = theta_2d(t_now, v_v)
    dxu = _fd4_axis(th, dx_, 0, 1)
    dyu = _fd4_axis(th, dx_, 1, 1)
    dx2u = _fd4_axis(th, dx_, 0, 2)
    dy2u = _fd4_axis(th, dx_, 1, 2)
    dxut = -v_v * dx2u
    return {"dxu": dxu, "dyu": dyu, "dx2u": dx2u, "dy2u": dy2u,
            "dxut": dxut}


def pin_edges(u, ut, t_now, v_v):
    th = theta_2d(t_now, v_v)
    ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
    u[0, :] = th[0, :]; u[-1, :] = th[-1, :]
    u[:, 0] = th[:, 0]; u[:, -1] = th[:, -1]
    ut[0, :] = ut_th[0, :]; ut[-1, :] = ut_th[-1, :]
    ut[:, 0] = ut_th[:, 0]; ut[:, -1] = ut_th[:, -1]


def solve_gen(v_v, dt_, nst, mode="fd", tag=""):
    """mode = "fd"（正本二阶）/ "fd4full"（R3c 全四阶，含 rest_u）。"""
    dx_ = dx2
    cg0 = coef_new_grid(0.0, v_v)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    if mode == "fd4full":
        ex0 = theta_fd4_derivs(0.0, v_v, dx_, ut_th0)
        rest_th_n_fn = lambda tn, cgn, thn, utn: rest_of(
            thn, utn, cgn, dx_, th_exact=theta_fd4_derivs(tn, v_v, dx_, utn))
        dxx_th_fn = lambda thn: _fd4_axis(thn, dx_, 0, 2)
        rest_u_fn = lambda un, utn, cgn: rest_of4(un, utn, cgn, dx_)
    else:
        ex0 = None
        rest_th_n_fn = lambda tn, cgn, thn, utn: rest_of(thn, utn, cgn, dx_)
        dxx_th_fn = lambda thn: diffs(thn, dx_)[2]
        rest_u_fn = lambda un, utn, cgn: rest_of(un, utn, cgn, dx_)
    rest0 = rest_of(th0, ut_th0, cg0, dx_,
                    th_exact=(theta_fd4_derivs(0.0, v_v, dx_, ut_th0)
                              if mode == "fd4full" else None))
    dxx_th = dxx_th_fn(th0)
    src0 = rest0 + cg0["gtt"] * v_v ** 2 * dxx_th
    u = th0.copy()
    ut = ut_th0.copy()
    pin_edges(u, ut, 0.0, v_v)
    upp0 = (src0 - rest_u_fn(u, ut, cg0)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_new_grid(t_now, v_v)
        th_n = theta_2d(t_now, v_v)
        ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
        src_n = rest_th_n_fn(t_now, cg, th_n, ut_th) \
            + cg["gtt"] * v_v ** 2 * dxx_th_fn(th_n)
        rest_u = rest_u_fn(u, ut, cg)
        upp = (src_n - rest_u) / cg["gtt"]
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
DX_F, N_F = 0.0025, 768
BASE_F_L2, BASE_F_MX = 9.2238e-05, 7.9237e-04

# ---- U3 基线重跑存场 ----
nst_f = 24 if SMOKE else 4800
print()
print("  [U3] 细档基线重跑：dx=%.4f、%d 步（正本纯二阶，存场）"
      % (DX_F, nst_f))
XG_s, YG_s, dx_s, N_s = XG, YG, dx2, N2
xs_f = -0.96 + (np.arange(N_F) + 0.5) * DX_F
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = DX_F, N_F
u_ref, st_u3, ab_u3 = solve_gen(0.2, DX_F / 8.0, nst_f, mode="fd", tag="U3")
t_ef = nst_f * DX_F / 8.0
l2_ref = ruler_l2(u_ref, 0.2, t_ef)
mx_ref = ruler_max(u_ref, 0.2, t_ef)
th_f = theta_2d(t_ef, 0.2)
res_signed = u_ref - th_f
m_int = _interior(res_signed.shape)
print("    U3：L2 %.6e ｜ max %.6e" % (l2_ref, mx_ref))
dev_u3 = max(abs(l2_ref - BASE_F_L2) / BASE_F_L2,
             abs(mx_ref - BASE_F_MX) / BASE_F_MX)
check("U3", dev_u3 < 1e-4,
      "基线重跑钉住（%.2e）——指纹对表与 U2 对照有效" % dev_u3
      if dev_u3 < 1e-4 else
      "基线未复现（%.2e）——先查再续" % dev_u3)

# ======================================================================
# U1 完整装配截断场指纹
# ======================================================================
print()
print("  [U1] 装配截断场指纹：τ_kin（二阶导组）与 τ_1st（一阶导组）"
      "各与残差对表")
m_win = m_int & (np.hypot(XG - 0.3, YG) > 0.95) \
    & (np.hypot(XG - 0.3, YG) < 1.05)
cg_e = coef_new_grid(t_ef, 0.2)
dxx_ex = d2_theta_2d(t_ef, 0.2, 0)
dyy_ex = d2_theta_2d(t_ef, 0.2, 1)
dx_ex = d1_theta_2d(t_ef, 0.2, 0)
dy_ex = d1_theta_2d(t_ef, 0.2, 1)
d_fd = diffs(th_f, DX_F)
ut_th_f = -0.2 * dx_ex
dxut_ex = -0.2 * dxx_ex
dxut_fd = np.zeros_like(th_f)
dxut_fd[1:-1, :] = (ut_th_f[2:, :] - ut_th_f[:-2, :]) / (2 * DX_F)
tau_kin = (2.0 * cg_e["gtx"] * (dxut_fd - dxut_ex)
           + cg_e["gxx"] * (d_fd[2] - dxx_ex)
           + cg_e["gyy"] * (d_fd[3] - dyy_ex))
tau_1st = -cg_e["Gx"] * (d_fd[0] - dx_ex) - cg_e["Gy"] * (d_fd[1] - dy_ex)
tau_rest = tau_kin + tau_1st
res_w = res_signed[m_win]


def cmp_tau(tau_f, name):
    tw = tau_f[m_win]
    c_ = float(np.corrcoef(res_w, tw)[0, 1])
    same_ = float(np.mean(np.sign(res_w) == np.sign(tw)))
    a_ = float(np.dot(res_w, tw) / max(np.dot(tw, tw), 1e-300))
    r2_ = c_ ** 2
    rms_ = float(np.sqrt(np.mean(tw ** 2)))
    print("    %s：corr %+.3f ｜ 同号率 %.2f ｜ α %+.3f ｜ 份额 %.2f ｜ "
          "RMS %.3e" % (name, c_, same_, a_, r2_, rms_))
    return c_, r2_, rms_


c_kin, r2_kin, rms_kin = cmp_tau(tau_kin, "τ_kin 二阶导组")
c_1st, r2_1st, rms_1st = cmp_tau(tau_1st, "τ_1st 一阶导组")
c_rest, r2_rest, rms_rest = cmp_tau(tau_rest, "τ_rest 完整")
rms_res = float(np.sqrt(np.mean(res_w ** 2)))
print("    残差窗内 RMS %.3e ｜ 幅值比 res/τ_rest %.2f"
      % (rms_res, rms_res / max(rms_rest, 1e-300)))
if c_rest > 0.7 and r2_rest > 0.3:
    lead = "τ_kin（二阶导组）" if c_kin >= c_1st else "τ_1st（一阶导组）"
    check("U1", True,
          "corr(τ_rest) = %+.3f > 0.7 且份额 %.2f > 0.3——空间装配截断"
          "承载残差主体，分组 corr 指名 %s 相对主导"
          % (c_rest, r2_rest, lead))
elif c_rest < 0.3:
    check("U1", False,
          "corr(τ_rest) = %+.3f < 0.3（τ_kin %+.3f、τ_1st %+.3f）——"
          "空间截断整体非主成分，异常指向时-空耦合/边界/钉边"
          % (c_rest, c_kin, c_1st))
else:
    check("U1", True,
          "corr(τ_rest) = %+.3f 落中间带（份额 %.2f）——空间截断承载"
          "部分份额，多源叠加，联报" % (c_rest, r2_rest))

# ======================================================================
# U2 T1' 稳定界内全四阶
# ======================================================================
nst_b = 96 if SMOKE else 6667
dt_b = DX_F * 0.09
print()
print("  [U2] T1' 稳定界内：全四阶、dt/dx=0.09、%d 步（t=1.5）"
      % nst_b)
u_b, st_u2, ab_u2 = solve_gen(0.2, dt_b, nst_b, mode="fd4full", tag="U2")
t_eb = nst_b * dt_b
if st_u2:
    l2_b = ruler_l2(u_b, 0.2, t_eb)
    mx_b = ruler_max(u_b, 0.2, t_eb)
    print("    U2：L2 %.4e（基线 %.4e）｜ max %.4e"
          % (l2_b, l2_ref, mx_b))
    t_slice = 4.11e-05 * (0.09 / 0.125)
    drop = 1 - l2_b / l2_ref
    if l2_b < 6e-05:
        check("U2", True,
              "读数 %.4e < 6e-05——异常被全四阶化收编实锤（时间分量约 "
              "%.2e 保留），空间装配截断承载异常，格式改进路线立"
              % (l2_b, t_slice))
    elif l2_b > 8.5e-05:
        check("U2", False,
              "读数 %.4e > 8.5e-05（降幅 %.1f%%）——异常非空间截断"
              "（指向时-空耦合 O(dt·dx) 或更深），如实登记"
              % (l2_b, 100 * drop))
    else:
        check("U2", True,
              "读数 %.4e 落中间带（降幅 %.1f%%）——空间截断承载部分"
              "份额，联报" % (l2_b, 100 * drop))
else:
    check("U2", False,
          "触顶步 %d（dt/dx=0.09 仍爆）——四阶界估计失效，全四阶路线"
          "关闭，异常定案移交 U1 单独承载" % ab_u2)

XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s

# ======================================================================
# U4 图（报告级）
# ======================================================================
print()
print("  [U4] 分组指纹图（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    vmax = np.max(np.abs(res_signed[m_int]))
    for ax2, fld, ttl in ((axes[0], tau_kin, "τ_kin 二阶导组"),
                          (axes[1], tau_1st, "τ_1st 一阶导组")):
        pl = np.where(m_int, fld, np.nan)
        im = ax2.imshow(pl.T, origin="lower",
                        extent=[-0.96, 0.96, -0.96, 0.96],
                        cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax2.set_title("%s（带符号，与残差同色标）" % ttl)
        ax2.set_xlabel("x"); ax2.set_ylabel("y")
        fig.colorbar(im, ax=ax2, shrink=0.85)
    fig.tight_layout()
    out1 = "images/p1238_fingerprints.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out1)

    if st_u2:
        fig, ax = plt.subplots(figsize=(6.0, 4.2))
        vals = [l2_ref, l2_b]
        bars = ax.bar(["baseline (fd2)", "all-fd4 dt/dx=0.09"], vals,
                      color=["gray", "tab:blue"], width=0.5)
        ax.axhline(2.96e-05, color="r", ls="--", lw=1.2,
                   label="time-slice (dt-scaled) 2.96e-5")
        for b_, v_ in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v_, "%.2e" % v_,
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("L2 rel. residual (t=1.5)")
        ax.set_title("U2 全四阶稳定界内响应（细档）")
        ax.legend(); ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        out2 = "images/p1238_t1b_response.png"
        fig.savefig(out2, dpi=130)
        plt.close(fig)
        print("    已存 %s" % out2)
    else:
        print("    U2 爆炸，响应柱状跳过")
except Exception as exc:
    print("    绘图失败（%s），U4 降级为读数报告" % exc)

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1238 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1238 号：判据执行完成（U1 至 U4，读数见各段）。")
