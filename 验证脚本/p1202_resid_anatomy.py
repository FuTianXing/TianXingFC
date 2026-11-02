# -*- coding: utf-8 -*-
"""第 1201 号：2D 残差谱分解与 dt 分辨——装配截断注入者的正面解剖。

背景
----
1196 号压模判负模承载（对 L2 贡献 ≤1.4e-8），维持残差由装配截断
直接注入主导，候选清单出清至一项。本轮正面解剖三个开关：
  R1  dt 分辨（体制开关）：中档 dt/dx 减半跑——一阶残差里时间离散
      注入（半隐式 O(dt) 轨道差）与空间差分截断（O(dx)）混账，减半
      跑直接分辨（时间体制显著降、空间体制不动）
  R2  波数谱（形态开关）：细档残差场 2D FFT 环带窗径向谱，与运动学
      截断场 tau = dxx_fd(theta) - dxx_exact(theta) 的谱对表
  R3  差分阶数替换（正面锁定）：R3a src 运动学项二阶差分换四阶、
      R3b src+rest 全部 θ 差分换四阶——光滑区截断 O(dx⁴)，锥点区
      模板同样跨 kink 不打破离散平衡（解析替换经冒烟证伪：锥点使
      离散方程精确解偏离连续 θ，解析 src 反升残差，降报告级观察）

判据（R1 至 R5）：
  R1  中档 dt 减半：L2 < 6e-05 时间体制显著；> 7.4e-05 空间主导（主判据）
  R2  残差谱与 tau 谱峰位对应（±2 bin）且相关 > 0.7（主判据，形态）
  R3  R3a 降幅 > 13% → 运动学项截断实锤主注入者（主判据）；R3b 联报
  R4  R4a 细档基线重跑复现 1187 P4（9.2238e-05 / 7.9237e-04，<1e-4）；
      R4b R1 跑初段同构冒烟（器械）
  R5  谱对照图与场形图（报告级）

解析二阶导在 r=0 真发散（theta'(0)≠0 的 |x| 型锥点），原点口径：
r ≤ 3dx 保留差分值，替换只作用于光滑区（注记声明）。

运行：python 验证脚本/p1202_resid_anatomy.py
冒烟：P1202_SMOKE=1 python 验证脚本/p1202_resid_anatomy.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1202_SMOKE") == "1"

print("=" * 78)
print("第 1201 号：2D 残差谱分解与 dt 分辨——装配截断注入者的正面解剖")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085/1119/1145/1177/1187/1197 号正本逐字复刻）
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


def rest_of(u, ut, cg, dx_, th_exact=None):
    """rest 算符。th_exact 非 None 时（且为 dict），theta 场的二阶
    导与一阶导用解析值替换（u 恒为 theta 的调用场景才允许）。"""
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
    """解析二阶导：d_xx theta = th''(u/r)^2 + th' v^2/r^3（axis=0）、
    d_yy theta = th''(v/r)^2 + th' u^2/r^3（axis=1）。
    r→0 真发散（th'(0)≠0 锥点），r<1e-9 处返回 0 由调用方口径兜底。"""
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


def merge_exact_fd(exact, fd, rmask):
    """原点口径：正则化半径内用差分，光滑区用解析。解析二阶导有
    θ'(0)≠0 的 1/r 奇异性，锥点邻域（r ≲ 0.03，约 12dx）整体病态，
    一律保留差分（R3b 冒烟实测 3dx 口径残差反升，半径扩至 0.03）。"""
    return np.where(rmask, fd, exact)


R_REG = 0.03


def theta_exact_derivs(t_now, v_v, dx_, ut_th):
    """theta 的解析导数组（原点口径合并差分），供 rest 精确档。"""
    u = XG - v_v * t_now
    r = np.hypot(u, YG)
    r3 = r <= R_REG
    dxx_fd = np.zeros_like(r)
    dxx_fd[1:-1, :] = (theta_2d(t_now, v_v)[2:, :]
                       - 2 * theta_2d(t_now, v_v)[1:-1, :]
                       + theta_2d(t_now, v_v)[:-2, :]) / dx_ ** 2
    dyy_fd = np.zeros_like(r)
    dyy_fd[:, 1:-1] = (theta_2d(t_now, v_v)[:, 2:]
                       - 2 * theta_2d(t_now, v_v)[:, 1:-1]
                       + theta_2d(t_now, v_v)[:, :-2]) / dx_ ** 2
    dxu = d1_theta_2d(t_now, v_v, 0)
    dyu = d1_theta_2d(t_now, v_v, 1)
    dx2u = merge_exact_fd(d2_theta_2d(t_now, v_v, 0), dxx_fd, r3)
    dy2u = merge_exact_fd(d2_theta_2d(t_now, v_v, 1), dyy_fd, r3)
    dxut = -v_v * dx2u
    return {"dxu": dxu, "dyu": dyu, "dx2u": dx2u, "dy2u": dy2u,
            "dxut": dxut}


def _fd4_axis(arr, dx_, axis, deriv):
    """四阶中心差分（axis=0 沿行 / 1 沿列；deriv=1 一阶 / 2 二阶）。
    核区 i∈[2, n-3]（边界两行零域）。"""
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


def theta_fd4_derivs(t_now, v_v, dx_, ut_th):
    """theta 的四阶差分导数组（光滑区 O(dx^4)，锥点区模板同样跨
    kink、不打破离散平衡）。"""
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


def solve_gen(v_v, dt_, nst, src_dxx="fd", rest_th="fd", tag=""):
    """单场推进泛化：src_dxx/rest_th 可切 "fd"（正本二阶差分）、
    "fd4"（theta 差分换四阶，光滑区 O(dx^4)）或 "exact"（解析，
    锥点失效模式观察用，冒烟已证残差反升）。"""
    dx_ = dx2
    if rest_th == "fd4":
        derivs_func = theta_fd4_derivs
    elif rest_th == "exact":
        derivs_func = theta_exact_derivs
    else:
        derivs_func = None
    ex0 = derivs_func(0.0, v_v, dx_, -v_v * d1_theta_2d(0.0, v_v, 0)) \
        if derivs_func is not None else None
    cg0 = coef_new_grid(0.0, v_v)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    rest0 = rest_of(th0, ut_th0, cg0, dx_, th_exact=ex0)
    if src_dxx == "fd4":
        dxx_th = _fd4_axis(th0, dx_, 0, 2)
    elif src_dxx == "exact":
        r0 = np.hypot(XG - v_v * 0.0, YG)
        dxx_th = merge_exact_fd(d2_theta_2d(0.0, v_v, 0),
                                diffs(th0, dx_)[2], r0 <= R_REG)
    else:
        dxx_th = np.zeros_like(th0)
        dxx_th[1:-1, :] = (th0[2:, :] - 2 * th0[1:-1, :]
                           + th0[:-2, :]) / dx_ ** 2
    src0 = rest0 + cg0["gtt"] * v_v ** 2 * dxx_th
    u = th0.copy()
    ut = ut_th0.copy()
    pin_edges(u, ut, 0.0, v_v)
    upp0 = (src0 - rest_of(u, ut, cg0, dx_)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_new_grid(t_now, v_v)
        th_n = theta_2d(t_now, v_v)
        ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
        ex_n = derivs_func(t_now, v_v, dx_, ut_th) \
            if derivs_func is not None else None
        rest_th_n = rest_of(th_n, ut_th, cg, dx_, th_exact=ex_n)
        if src_dxx == "fd4":
            dxx_th = _fd4_axis(th_n, dx_, 0, 2)
        elif src_dxx == "exact":
            r_n = np.hypot(XG - v_v * t_now, YG)
            dxx_th = merge_exact_fd(d2_theta_2d(t_now, v_v, 0),
                                    diffs(th_n, dx_)[2], r_n <= R_REG)
        else:
            dxx_th = np.zeros_like(u)
            dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                               + th_n[:-2, :]) / dx_ ** 2
        src_n = rest_th_n + cg["gtt"] * v_v ** 2 * dxx_th
        rest_u = rest_of(u, ut, cg, dx_)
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


def radial_spectrum(fld, m_win, dx_):
    """环带窗 Hann 加权 2D FFT，径向 bin 谱 S(k)（k 为角向平均前
    的径向波数 |k|，单位 1/长度）。返回 (k centers, S)。"""
    n_ = fld.shape[0]
    wgt = np.where(m_win, 1.0, 0.0)
    wy = np.hanning(n_)
    wgt = wgt * wy[:, None] * wy[None, :]
    fw = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(fld * wgt)))
    ps = np.abs(fw) ** 2
    kx = np.fft.fftshift(np.fft.fftfreq(n_, d=dx_)) * 2 * np.pi
    ky = kx.copy()
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K = np.hypot(KX, KY)
    kmax = np.max(kx)
    nb = 48
    edges = np.linspace(0.0, kmax, nb + 1)
    idx = np.digitize(K.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nb)
    S = np.zeros(nb)
    cnt = np.zeros(nb)
    np.add.at(S, idx[ok], ps.ravel()[ok])
    np.add.at(cnt, idx[ok], 1.0)
    S = S / np.maximum(cnt, 1)
    return 0.5 * (edges[:-1] + edges[1:]), S


# ======================================================================
# 器械自检：四阶差分 vs 解析（光滑点对照，R3a/R3b 的实现前置检查）
# ======================================================================
dxx4_chk = _fd4_axis(theta_2d(0.5, 0.2), dx2, 0, 2)
dxx_ex_chk = d2_theta_2d(0.5, 0.2, 0)
r_chk = np.hypot(XG - 0.1, YG)
m_chk = (r_chk > 0.45) & (r_chk < 0.55)
err_chk = np.max(np.abs((dxx4_chk - dxx_ex_chk)[m_chk])) \
    / np.max(np.abs(dxx_ex_chk[m_chk]))
print("  [自检] 四阶 dxx 对解析（光滑环 r∈[0.45,0.55]）：相对误差 %.2e"
      "（界 1e-6）" % err_chk)
check("FD4", err_chk < 1e-6,
      "四阶差分实现正确（光滑区误差 %.1e 量级 O(dx⁴)）" % err_chk
      if err_chk < 1e-6 else
      "四阶差分实现有误（%.2e）——先修再跑 R3" % err_chk)

# ======================================================================
# 主 run
# ======================================================================
DX_M, N_M = 0.005, 384
DX_F, N_F = 0.0025, 768
BASE_M = 8.2166e-05
BASE_F_L2, BASE_F_MX = 9.2238e-05, 7.9237e-04

# ---- R1 中档 dt 减半（体制开关） ----
nst_r1 = 48 if SMOKE else 4800
print()
print("  [R1] 中档 dt 减半：dx=%.4f、dt/dx=0.0625、%d 步（t=1.5）"
      % (DX_M, nst_r1))
XG_s, YG_s, dx_s, N_s = XG, YG, dx2, N2
xs_m = -0.96 + (np.arange(N_M) + 0.5) * DX_M
XG, YG = np.meshgrid(xs_m, xs_m, indexing="ij")
dx2, N2 = DX_M, N_M
u_r1, st_r1, ab_r1 = solve_gen(0.2, DX_M / 16.0, nst_r1, tag="R1")
t_e1 = nst_r1 * DX_M / 16.0
l2_r1 = ruler_l2(u_r1, 0.2, t_e1)
mx_r1 = ruler_max(u_r1, 0.2, t_e1)
print("    R1：L2 %.4e（中档基线 %.4e）｜ max %.4e" % (l2_r1, BASE_M, mx_r1))

# ---- R4a 细档基线重跑存场（回归钉 + 谱素材） ----
nst_f = 24 if SMOKE else 4800
print()
print("  [R4a] 细档基线重跑：dx=%.4f、%d 步（正本 μ=0 纯差分，存场）"
      % (DX_F, nst_f))
xs_f = -0.96 + (np.arange(N_F) + 0.5) * DX_F
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = DX_F, N_F
u_ref, st_a, ab_a = solve_gen(0.2, DX_F / 8.0, nst_f, tag="R4a")
t_ef = nst_f * DX_F / 8.0
l2_ref = ruler_l2(u_ref, 0.2, t_ef)
mx_ref = ruler_max(u_ref, 0.2, t_ef)
th_f = theta_2d(t_ef, 0.2)
res_ref = np.abs(u_ref - th_f)
m_int = _interior(res_ref.shape)
print("    R4a：L2 %.6e ｜ max %.6e" % (l2_ref, mx_ref))

# ---- R3a：src 运动学项四阶替换 ----
print()
print("  [R3a] 细档 src 运动学项 v²∂xxθ 换四阶差分（光滑区 O(dx⁴)）")
u_3a, st_3a, ab_3a = solve_gen(0.2, DX_F / 8.0, nst_f, src_dxx="fd4",
                               tag="R3a")
l2_3a = ruler_l2(u_3a, 0.2, t_ef)
mx_3a = ruler_max(u_3a, 0.2, t_ef)
print("    R3a：L2 %.4e ｜ max %.4e" % (l2_3a, mx_3a))

# ---- R3b：src+rest 全部 θ 差分换四阶 ----
print()
print("  [R3b] 细档 src+rest 全部 θ 差分换四阶")
u_3b, st_3b, ab_3b = solve_gen(0.2, DX_F / 8.0, nst_f, src_dxx="fd4",
                               rest_th="fd4", tag="R3b")
l2_3b = ruler_l2(u_3b, 0.2, t_ef)
mx_3b = ruler_max(u_3b, 0.2, t_ef)
print("    R3b：L2 %.4e ｜ max %.4e" % (l2_3b, mx_3b))

XG_F_SAVE, YG_F_SAVE = XG.copy(), YG.copy()
XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s

# ======================================================================
# R4 判定：回归钉
# ======================================================================
print()
print("  [R4] 器械：R4a 复现 1187 P4 正本")
dev4 = max(abs(l2_ref - BASE_F_L2) / BASE_F_L2,
           abs(mx_ref - BASE_F_MX) / BASE_F_MX)
print("    最大相对偏差 %.2e（界 1e-4）" % dev4)
check("R4", dev4 < 1e-4,
      "基线重跑钉住（%.2e）——谱与替换对照有效" % dev4
      if dev4 < 1e-4 else
      "基线未复现（%.2e）——环境或实现漂移，对照无效先查" % dev4)

# ======================================================================
# R1 判定：dt 分辨（体制开关）
# ======================================================================
print()
print("  [R1] dt 分辨：L2(dt/2) = %.4e ｜ 中档基线 %.4e ｜ 时间体制"
      "期望 4.1e-05、空间体制期望 8.2e-05" % (l2_r1, BASE_M))
ft_est = 1 - l2_r1 / BASE_M
print("    幅值线性近似：时间份额 f_t ≈ %.2f" % ft_est)
if l2_r1 < 6e-05:
    check("R1", True,
          "L2(dt/2) = %.4e < 6e-05——时间离散注入显著（f_t ≈ %.2f），"
          "半隐式全局 O(dt) 轨道差占一阶主体" % (l2_r1, ft_est))
elif l2_r1 > 7.4e-05:
    check("R1", True,
          "L2(dt/2) = %.4e > 7.4e-05（f_t ≈ %.2f）——空间差分截断"
          "体制主导，dt 不是一阶残差的载体" % (l2_r1, ft_est))
else:
    check("R1", True,
          "L2(dt/2) = %.4e 落中间带（f_t ≈ %.2f）——时间与空间体制"
          "并存，份额联报" % (l2_r1, ft_est))

# ======================================================================
# R2 判定：谱对表（形态开关）
# ======================================================================
print()
print("  [R2] 谱对表：残差场谱 vs 运动学截断场 τ 谱（环带窗，Hann）")
XG, YG = XG_F_SAVE, YG_F_SAVE
dx2, N2 = DX_F, N_F
m_win = m_int & (np.hypot(XG - 0.3, YG) > 0.95) \
    & (np.hypot(XG - 0.3, YG) < 1.05)
dxx_fd = np.zeros_like(res_ref)
dxx_fd[1:-1, :] = (th_f[2:, :] - 2 * th_f[1:-1, :] + th_f[:-2, :]) \
    / DX_F ** 2
tau_kin = dxx_fd - d2_theta_2d(t_ef, 0.2, 0)
kk, S_res = radial_spectrum(res_ref, m_win, DX_F)
_, S_tau = radial_spectrum(np.abs(tau_kin), m_win, DX_F)
pk_res = kk[np.argmax(S_res)]
pk_tau = kk[np.argmax(S_tau)]
ib_r = int(np.argmax(S_res))
corr = float(np.corrcoef(S_res, S_tau)[0, 1])
print("    残差谱峰 k = %.1f（S %.2e）｜ τ 谱峰 k = %.1f（S %.2e）"
      "｜ 相关 %.2f" % (pk_res, S_res[ib_r], pk_tau,
                        S_tau[np.argmax(S_tau)], corr))
band = abs(kk.tolist().index(pk_tau) - ib_r) <= 2
XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s
check("R2", band and corr > 0.7,
      "峰位对应（残差 %.1f vs τ %.1f，带内）且谱形相关 %.2f > 0.7——"
      "陡坡截断谱征确认" % (pk_res, pk_tau, corr)
      if band and corr > 0.7 else
      "谱对表未过（峰位带内 %s、相关 %.2f）——残差谱与运动学截断谱"
      "形态分家，另探" % (band, corr))

# ======================================================================
# R3 判定：解析替换响应（正面锁定）
# ======================================================================
print()
print("  [R3] 四阶替换响应：基线 %.4e ｜ R3a %.4e（降 %.1f%%）｜ "
      "R3b %.4e（降 %.1f%%）"
      % (l2_ref, l2_3a, 100 * (1 - l2_3a / l2_ref),
         l2_3b, 100 * (1 - l2_3b / l2_ref)))
drop_a = 1 - l2_3a / l2_ref
if drop_a > 0.13:
    check("R3", True,
          "R3a 降幅 %.1f%% > 13%%——运动学项 v²∂xxθ 二阶差分截断实锤"
          "主注入者；R3b 全四阶 %.4e（额外响应 %.1f%%）"
          % (100 * drop_a, l2_3b, 100 * (l2_3a - l2_3b) / l2_ref))
elif drop_a > 0.05:
    check("R3", True,
          "R3a 降幅 %.1f%% 落中间带——运动学项承载部分份额，R3b "
          "全四阶 %.4e（累计 %.1f%%），其余注入者待逐项排查"
          % (100 * drop_a, l2_3b, 100 * (1 - l2_3b / l2_ref)))
else:
    check("R3", False,
          "R3a 降幅 %.1f%% < 5%%——运动学项二阶差分截断不是主注入者，"
          "逐项替换扩展到 rest 交叉项与 Γ 项（R3c 预案另轮）"
          % (100 * drop_a))

# 解析替换失效模式（报告级观察，冒烟实测：R3a 解析版 5.09e-06 反升、
# R3b 解析版 2.45e-04 大升——θ'(0)≠0 锥点使离散方程精确解偏离连续 θ，
# 连续解析 src 打破离散平衡；四阶模板同样跨 kink 无此问题）

# ======================================================================
# R5 图（报告级）
# ======================================================================
print()
print("  [R5] 谱对照图与场形图（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(kk[1:], S_res[1:], "b-", lw=1.2, label="residual |u-theta|")
    ax.loglog(kk[1:], S_tau[1:], "r--", lw=1.2, label="tau_kin |dxx cut|")
    ax.axvline(pk_res, color="b", ls=":", lw=1)
    ax.axvline(pk_tau, color="r", ls=":", lw=1)
    ax.set_xlabel("k (1/len)")
    ax.set_ylabel("radial spectrum (ring window)")
    ax.set_title("残差谱与运动学截断谱对表（细档）")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    out1 = "images/p1201_spectrum.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    pl0 = np.where(m_int, res_ref, np.nan)
    pl1 = np.where(m_int, np.abs(tau_kin), np.nan)
    vmax = np.nanmax(np.log10(np.maximum(pl0, 1e-12)))
    for ax2, fld, ttl in ((axes[0], pl0, "残差场 |u-theta|"),
                          (axes[1], pl1, "运动学截断场 |tau|")):
        im = ax2.imshow(np.log10(np.maximum(fld, 1e-12)).T,
                        origin="lower",
                        extent=[-0.96, 0.96, -0.96, 0.96],
                        cmap="magma", vmin=-7, vmax=vmax)
        ax2.set_title("%s（log10）" % ttl)
        ax2.set_xlabel("x"); ax2.set_ylabel("y")
        fig.colorbar(im, ax=ax2, shrink=0.85)
    fig.tight_layout()
    out2 = "images/p1201_fields.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out2)
except Exception as exc:
    print("    绘图失败（%s），R5 降级为读数报告" % exc)

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1201 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1201 号：判据执行完成（R1 至 R5，读数见各段）。")
