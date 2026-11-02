# -*- coding: utf-8 -*-
"""第 1220 号：2D 带符号 τ 对表与 R3c 配对修复——陡坡截断份额的定量收口。

背景
----
1201 号账本闭合（细档 9.2238e-05 = 时间分量 4.11e-05 + 异常 5.11e-05）
与谱征确认（残差与运动学截断场 τ 同谱形、相关 1.00，但 τ 取绝对值、
幅值比 0.42 偏大口径）；R3 四阶替换判负根因为 src/rest 替换配对缺陷
（rest_u 的 u 差分未同步四阶）。本轮回两问：
  T2  带符号 τ 幅值对表：corr、同号率、投影份额 corr²——陡坡截断
      承载异常几成的定量读数
  T1  R3c 配对修复版：整个离散方程所有空间导数统一四阶化
      （src 的 θ 差分 + rest(θ) 的 θ 差分 + rest_u 的 u 差分与 ut
      差分），若异常由陡坡截断承载，读数应跌向时间分量 4.11e-05

判据（T1 至 T5）：
  T1  全四阶跑 L2 < 6e-05 实锤 / > 8.5e-05 另有载体（主判据）
  T2  带符号 τ：corr > 0.7 且 corr² > 0.3 主体承载（主判据）
  T3  基线重跑复现 1187 P4（器械，同时供存场）
  T4  配对断言：u=θ 时 rest_of4 与 rest_of(fd4 θ导数) 两路径
      光滑环相对差 < 1e-6（器械，1201 号配对缺陷的反例构型）
  T5  相位对表图与响应柱状（报告级）

运行：python 验证脚本/p1221_tau_signed_r3c.py
冒烟：P1221_SMOKE=1 python 验证脚本/p1221_tau_signed_r3c.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1221_SMOKE") == "1"

print("=" * 78)
print("第 1220 号：2D 带符号 τ 对表与 R3c 配对修复——陡坡截断份额定量收口")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085/1119/1145/1177/1187/1197/1202 号正本逐字复刻）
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


def diffs4(arr, dx_):
    """u 场的全四阶导数组（配对修复的关键件）。"""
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
    """u 场全四阶 rest（R3c 配对修复件：与 src/rest(θ) 的四阶化同步）。"""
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
    """解析二阶导（θ″=θ(1−θ)(1−2θ)/w²，1201 号 FD4 自检钉过符号）。
    r→0 真发散（锥点），r<1e-9 返回 0 由调用方口径兜底。"""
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


def solve_gen(v_v, dt_, nst, mode="fd", tag=""):
    """单场推进泛化：mode = "fd"（正本二阶）/ "fd4full"（R3c 全四阶：
    src 的 θ 差分 + rest(θ) 的 θ 导数组 + rest_u 的 u 差分全部四阶）。"""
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
# T4 配对断言（前置器械：u=θ 时两路径一致性）
# ======================================================================
print()
print("  [T4] 配对断言：u=θ 时 rest_of4 与 rest_of(fd4 θ导数) 两路径")
XG_s, YG_s, dx_s, N_s = XG, YG, dx2, N2
DX_F, N_F = 0.0025, 768
xs_f = -0.96 + (np.arange(N_F) + 0.5) * DX_F
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = DX_F, N_F
cg_chk = coef_new_grid(0.5, 0.2)
th_chk = theta_2d(0.5, 0.2)
ut_chk = -0.2 * d1_theta_2d(0.5, 0.2, 0)
r4_chk = rest_of4(th_chk, ut_chk, cg_chk, DX_F)
ex_chk = theta_fd4_derivs(0.5, 0.2, DX_F, ut_chk)
r4b_chk = rest_of(th_chk, ut_chk, cg_chk, DX_F, th_exact=ex_chk)
m_smooth = (np.hypot(XG - 0.1, YG) > 0.45) & (np.hypot(XG - 0.1, YG) < 0.55)
dev_pair = np.max(np.abs((r4_chk - r4b_chk)[m_smooth])) \
    / np.max(np.abs(r4b_chk[m_smooth]))
print("    光滑环相对差 %.2e（界 1e-6）" % dev_pair)
check("T4", dev_pair < 1e-6,
      "两路径配对一致（%.1e）——R3c 全四阶离散自洽" % dev_pair
      if dev_pair < 1e-6 else
      "配对仍有缺口（%.2e）——先修再跑 T1" % dev_pair)

# ======================================================================
# T3 基线重跑存场（器械 + τ 对表素材）
# ======================================================================
nst_f = 24 if SMOKE else 4800
print()
print("  [T3] 细档基线重跑：dx=%.4f、%d 步（正本 μ=0 纯二阶，存场）"
      % (DX_F, nst_f))
u_ref, st_t3, ab_t3 = solve_gen(0.2, DX_F / 8.0, nst_f, mode="fd", tag="T3")
t_ef = nst_f * DX_F / 8.0
l2_ref = ruler_l2(u_ref, 0.2, t_ef)
mx_ref = ruler_max(u_ref, 0.2, t_ef)
th_f = theta_2d(t_ef, 0.2)
res_signed = u_ref - th_f
m_int = _interior(res_signed.shape)
print("    T3：L2 %.6e ｜ max %.6e" % (l2_ref, mx_ref))
BASE_F_L2, BASE_F_MX = 9.2238e-05, 7.9237e-04
dev_t3 = max(abs(l2_ref - BASE_F_L2) / BASE_F_L2,
             abs(mx_ref - BASE_F_MX) / BASE_F_MX)
check("T3", dev_t3 < 1e-4,
      "基线重跑钉住（%.2e）——对表与 T1 对照有效" % dev_t3
      if dev_t3 < 1e-4 else
      "基线未复现（%.2e）——先查再续" % dev_t3)

# ======================================================================
# T2 带符号 τ 幅值对表
# ======================================================================
print()
print("  [T2] 带符号 τ 对表：环带窗（r_t∈[0.95,1.05]，光滑区）")
m_win = m_int & (np.hypot(XG - 0.3, YG) > 0.95) \
    & (np.hypot(XG - 0.3, YG) < 1.05)
dxx_fd = np.zeros_like(th_f)
dxx_fd[1:-1, :] = (th_f[2:, :] - 2 * th_f[1:-1, :] + th_f[:-2, :]) \
    / DX_F ** 2
tau_signed = dxx_fd - d2_theta_2d(t_ef, 0.2, 0)
res_w = res_signed[m_win]
tau_w = tau_signed[m_win]
corr = float(np.corrcoef(res_w, tau_w)[0, 1])
same = float(np.mean(np.sign(res_w) == np.sign(tau_w)))
# 最小二乘投影：res ≈ α·τ → 份额 = corr²（单成分线性假设）
alpha = float(np.dot(res_w, tau_w) / max(np.dot(tau_w, tau_w), 1e-300))
frac_var = corr ** 2
l2_tau = np.sqrt(np.mean(tau_w ** 2))
l2_res_w = np.sqrt(np.mean(res_w ** 2))
print("    corr %.3f ｜ 同号率 %.2f ｜ 投影 α %.3f ｜ 份额 corr² %.2f"
      % (corr, same, alpha, frac_var))
print("    窗内 RMS：残差 %.3e ｜ τ %.3e（幅值比 %.2f）"
      % (l2_res_w, l2_tau, l2_res_w / max(l2_tau, 1e-300)))
if corr > 0.7 and frac_var > 0.3:
    check("T2", True,
          "corr %.3f > 0.7 且份额 %.2f > 0.3——运动学截断承载残差主体"
          "（线性单成分口径，份额为下界）" % (corr, frac_var))
elif corr < 0.3:
    check("T2", False,
          "corr %.3f < 0.3——带符号对表与谱形相关分家，τ 不是残差的"
          "线性主成分，如实登记" % corr)
else:
    check("T2", True,
          "corr %.3f 落中间带（份额 %.2f）——τ 承载部分份额，"
          "多成分叠加，联报" % (corr, frac_var))

# ======================================================================
# T1 R3c 全四阶跑（主判据）
# ======================================================================
print()
print("  [T1] R3c 全四阶：src/rest(θ)/rest_u 全部空间导数四阶化、%d 步"
      % nst_f)
u_r3c, st_t1, ab_t1 = solve_gen(0.2, DX_F / 8.0, nst_f, mode="fd4full",
                                tag="T1")
l2_r3c = ruler_l2(u_r3c, 0.2, t_ef)
mx_r3c = ruler_max(u_r3c, 0.2, t_ef)
print("    T1：L2 %.4e（基线 %.4e）｜ max %.4e" % (l2_r3c, l2_ref, mx_r3c))
drop = 1 - l2_r3c / l2_ref
if l2_r3c > l2_ref * 1.05:
    check("T1", False,
          "全四阶读数反升（×%.2f）——四阶离散弱模增强或配对仍有缺口，"
          "降级诊断" % (l2_r3c / l2_ref))
elif l2_r3c < 6e-05:
    check("T1", True,
          "读数 %.4e < 6e-05——陡坡截断实锤异常主体（时间分量 4.11e-05 "
          "保留，异常 %.2e 被全四阶化收编 %.0f%%），格式改进路线立"
          % (l2_r3c, l2_ref - l2_r3c, 100 * drop))
elif l2_r3c > 8.5e-05:
    check("T1", False,
          "读数 %.4e > 8.5e-05（降幅 %.1f%%）——异常另有载体（四阶化"
          "够不着：边界/钉边/锥点区），如实登记" % (l2_r3c, 100 * drop))
else:
    check("T1", True,
          "读数 %.4e 落中间带（降幅 %.1f%%）——陡坡截断承载部分份额，"
          "联报" % (l2_r3c, 100 * drop))

# ======================================================================
# T5 图（报告级）
# ======================================================================
print()
print("  [T5] 相位对表图与响应柱状（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    labels = ["baseline (fd2)", "R3c all-fd4"]
    vals = [l2_ref, l2_r3c]
    bars = ax.bar(labels, vals, color=["gray", "tab:blue"], width=0.5)
    ax.axhline(4.11e-05, color="r", ls="--", lw=1.2,
               label="time-slice 4.11e-5")
    for b_, v_ in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v_, "%.2e" % v_,
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("L2 rel. residual (t=1.5)")
    ax.set_title("R3c 全四阶响应（细档）")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out1 = "images/p1220_r3c_response.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    vmax = np.max(np.abs(res_signed[m_int]))
    for ax2, fld, ttl in ((axes[0], res_signed, "残差带符号场"),
                          (axes[1], tau_signed, "τ 运动学截断带符号场")):
        pl = np.where(m_int, fld, np.nan)
        im = ax2.imshow(pl.T, origin="lower",
                        extent=[-0.96, 0.96, -0.96, 0.96],
                        cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax2.set_title("%s（环带窗内）" % ttl)
        ax2.set_xlabel("x"); ax2.set_ylabel("y")
        fig.colorbar(im, ax=ax2, shrink=0.85)
    fig.tight_layout()
    out2 = "images/p1220_signed_fields.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out2)
except Exception as exc:
    print("    绘图失败（%s），T5 降级为读数报告" % exc)

XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1220 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1220 号：判据执行完成（T1 至 T5，读数见各段）。")
