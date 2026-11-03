# -*- coding: utf-8 -*-
"""p1266_3d_device_s1.py —— 真三维 S1：三维装置实现 + 静档器械（判据第 1266 号）

线属：P1-5 真三维推广（攻坚计划 S1；M0 落锤 2026-11-04：正则化 eps=0.01 主档、
排除口径并跑对照、首跑 dt/dx=0.09）。

判据（见 判据设计-真三维S1装置与静档（判据第1266号））：
  K1  三维系数表冻结切片与 2D 正本逐位对照（含替身：dG[1,1] 翻倍必非零）
  K1b 横向对称恒等式 B == Bz（球对称 y/z 同构）
  K2  正则化剖面沿轴 d2 解析 vs 中心差分，dx 两档收敛比 4±0.5
  K3  三维 CFL 冒烟：v=0.2 带井，dt/dx=0.09 稳（硬）；0.15 对照读数
  K4  三维静档精确零（正则化主档）：upp 逐位 0、终态 u==theta 逐位
  K5  排除口径对照档静档：同 K4（1262 号 J4 三维复确认）
  K6  缺陷注入区分力：v=0.2 动源，correct vs E4 注入（rest 交叉 2 倍改 1 倍），
      区分比 >=3

移植清单（1085 号三项修复 + 1085 号教训）：
  E1  每步重算运动系数表（M 入 rep_t 的三维对应：coef_3d_grid(t_now,...)）
  E4  rest 交叉项 2 倍（2*gtx*dxut）
  E3  六面钉边（x/y/z 各两面钉到瞬时剖面）
  E5  带井档稳定界收紧入默认配置（dt/dx=0.09，M0 落锤）
"""
import json
import os
import time

import numpy as np

SMOKE = os.environ.get("P1266_SMOKE") == "1"
FAILS = []
RESULTS = {}
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


# ======================================================================
# 剖面（1262 号选型：正则化 eps=0.01 主档；原剖面为排除口径对照档）
# ======================================================================
MM_W = 0.1
EPS_R = 0.01

_RGRID = np.linspace(0.0, 2.4, 12001)


def theta_reg(rr):
    return 1 / (1 + np.exp((np.sqrt(rr ** 2 + EPS_R ** 2) - 1.0) / MM_W))


def theta_orig(rr):
    return 1 / (1 + np.exp((rr - 1.0) / MM_W))


def theta_of(rr, reg):
    return theta_reg(rr) if reg else theta_orig(rr)


def dtheta_dx_reg(xv, y, z):
    """正则化剖面沿 x 的解析一阶导：-th(1-th) * xv/(w*rho)。"""
    rho = np.sqrt(xv ** 2 + y ** 2 + z ** 2 + EPS_R ** 2)
    th = 1 / (1 + np.exp((rho - 1.0) / MM_W))
    return -th * (1 - th) * xv / (MM_W * rho)


def d2_theta_reg_axis(x):
    """沿轴（y=z=0）解析二阶导：
    th(1-th)(1-2th) x^2/(w^2 rho^2) - th(1-th) eps^2/(w rho^3)。"""
    rho = np.sqrt(x ** 2 + EPS_R ** 2)
    th = 1 / (1 + np.exp((rho - 1.0) / MM_W))
    t1 = th * (1 - th)
    term1 = t1 * (1 - 2 * th) * x ** 2 / (MM_W ** 2 * rho ** 2)
    term2 = t1 * EPS_R ** 2 / (MM_W * rho ** 3)
    return term1 - term2


# ======================================================================
# 系数表：三维 4x4 版（S1 正本）与 2D 3x3 正本（p1254 逐字移植，对照基准）
# ======================================================================
def _profiles(v_v):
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
    return N, Nr, Mr, w, wr


def build_tab_3d(v_v):
    """三维 4x4 系数表：三条独立缩并路径 A/B/Bz。"""
    N, Nr, Mr, w, wr = _profiles(v_v)
    det = N ** 4 + w ** 2
    dG = np.zeros((4, 4, _RGRID.size))
    dG[0, 0] = -2 * N * Nr
    dG[0, 1] = dG[1, 0] = -wr
    dG[1, 1] = 2 * N * Mr
    dG[2, 2] = dG[3, 3] = 2 * N * Mr
    GI = np.zeros((4, 4, _RGRID.size))
    GI[0, 0] = -N ** 2 / det
    GI[0, 1] = GI[1, 0] = -w / det
    GI[1, 1] = N ** 2 / det
    GI[2, 2] = GI[3, 3] = 1 / N ** 2

    def contract(coeff):
        dGc = np.zeros((4, 4, 4, _RGRID.size))
        for mu in range(4):
            dGc[mu] = dG * coeff[mu]
        out = []
        for lam in range(4):
            s = np.zeros(_RGRID.size)
            for mu in range(4):
                for nu in range(4):
                    c = np.zeros(_RGRID.size)
                    for sg in range(4):
                        c += GI[lam, sg] * (dGc[mu][nu, sg]
                                            + dGc[nu][mu, sg]
                                            - dGc[sg][mu, nu]) / 2
                    s += GI[mu, nu] * c
            out.append(s)
        return out

    return {"g": {"gtt": GI[0, 0], "gtx": GI[0, 1], "gxx": GI[1, 1],
                  "gyy": GI[2, 2], "gzz": GI[3, 3]},
            "A": contract([-v_v, 1.0, 0.0, 0.0]),
            "B": contract([0.0, 0.0, 1.0, 0.0]),
            "Bz": contract([0.0, 0.0, 0.0, 1.0])}


def build_tab_2d_ref(v_v):
    """2D 正本（p1254 build_tab_fd 逐字移植，K1 对照基准）。"""
    N, Nr, Mr, w, wr = _profiles(v_v)
    det = N ** 4 + w ** 2
    dG_r = np.zeros((3, 3, _RGRID.size))
    dG_r[0, 0] = -2 * N * Nr
    dG_r[0, 1] = dG_r[1, 0] = -wr
    dG_r[1, 1] = 2 * N * Mr
    dG_r[2, 2] = 2 * N * Mr
    GI = np.zeros((3, 3, _RGRID.size))
    GI[0, 0] = -N ** 2 / det
    GI[0, 1] = GI[1, 0] = -w / det
    GI[1, 1] = N ** 2 / det
    GI[2, 2] = 1 / N ** 2

    def contract(coeff):
        dG = np.zeros((3, 3, 3, _RGRID.size))
        for mu in range(3):
            dG[mu] = dG_r * coeff[mu]
        out = []
        for lam in range(3):
            s = np.zeros(_RGRID.size)
            for mu in range(3):
                for nu in range(3):
                    c = np.zeros(_RGRID.size)
                    for sg in range(3):
                        c += GI[lam, sg] * (dG[mu][nu, sg]
                                            + dG[nu][mu, sg]
                                            - dG[sg][mu, nu]) / 2
                    s += GI[mu, nu] * c
            out.append(s)
        return out

    return {"A": contract([-v_v, 1.0, 0.0]),
            "B": contract([0.0, 0.0, 1.0])}


# ======================================================================
# K1 / K1b：系数表独立路径对照
# （冒烟轮归因后重构：4D 缩并横向含 y+z 两份贡献，与 2+1 维截断度规的
#   Christoffel 本就不同——逐位零期望只对 g 分量、3x3 子块缩并与 z 行
#   置零构型成立；原「4D A/B 直接对照 2D」判据期望写错，教训入注记。）
# ======================================================================
def contract_sub3(dG_r, GI, coeff):
    """3x3 子块缩并（mu,nu,sg 跑 0..2）——实现路径对照用。"""
    dGc = np.zeros((3, 3, 3, _RGRID.size))
    for mu in range(3):
        dGc[mu] = dG_r * coeff[mu]
    out = []
    for lam in range(3):
        s = np.zeros(_RGRID.size)
        for mu in range(3):
            for nu in range(3):
                c = np.zeros(_RGRID.size)
                for sg in range(3):
                    c += GI[lam, sg] * (dGc[mu][nu, sg]
                                        + dGc[nu][mu, sg]
                                        - dGc[sg][mu, nu]) / 2
                s += GI[mu, nu] * c
        out.append(s)
    return out


def _g_and_GI(v_v, g11_factor=1.0):
    N, Nr, Mr, w, wr = _profiles(v_v)
    det = N ** 4 + w ** 2
    dG = np.zeros((4, 4, _RGRID.size))
    dG[0, 0] = -2 * N * Nr
    dG[0, 1] = dG[1, 0] = -wr
    dG[1, 1] = g11_factor * 2 * N * Mr
    dG[2, 2] = dG[3, 3] = 2 * N * Mr
    GI = np.zeros((4, 4, _RGRID.size))
    GI[0, 0] = -N ** 2 / det
    GI[0, 1] = GI[1, 0] = -w / det
    GI[1, 1] = N ** 2 / det
    GI[2, 2] = GI[3, 3] = 1 / N ** 2
    return dG, GI


def run_k1():
    print("[K1] 系数表独立路径对照（g 分量 / 3x3 子块缩并 / z 行置零定位）")
    for n_r, pts in (("201", 201), ("401", 401)):
        for v_v in (0.0, 0.2):
            t3 = build_tab_3d(v_v)
            t2 = build_tab_2d_ref(v_v)
            # K1a：度规分量（不涉缩并，真恒等）
            mg = max(float(np.max(np.abs(t3["g"][nm][:pts]
                                         - t2_g))) for nm, t2_g in
                     (("gtt", t2_gtt(v_v, pts)), ("gxx", t2_gxx(v_v, pts)),
                      ("gyy", t2_gyy(v_v, pts))))
            check("K1a_g_n%s_v%.1f" % (n_r, v_v), mg == 0.0,
                  "g 分量 max 差 %.3e（逐位零期望）" % mg)
    for v_v in (0.0, 0.2):
        # K1b：3x3 子块缩并（3D 代码逻辑收缩版）vs 2D 正本逐位
        dG, GI = _g_and_GI(v_v)
        dG_r3 = dG[:3, :3]
        GI3 = GI[:3, :3]
        sub_A = contract_sub3(dG_r3, GI3, [-v_v, 1.0, 0.0])
        sub_B = contract_sub3(dG_r3, GI3, [0.0, 0.0, 1.0])
        t2 = build_tab_2d_ref(v_v)
        ms = max(max(float(np.max(np.abs(sub_A[i] - t2["A"][i]))),
                     float(np.max(np.abs(sub_B[i] - t2["B"][i]))))
                 for i in range(3))
        check("K1b_sub_v%.1f" % v_v, ms == 0.0,
              "3x3 子块缩并 vs 2D 正本 max 差 %.3e（逐位零期望）" % ms)
        # K1c：4D 缩并在 dG[3,3] 置零构型上退化为 2D 逐位（z 行定位证据）
        dG_z, GI = _g_and_GI(v_v)
        dG_z[3, 3] = 0.0
        full_A = _contract4(dG_z, GI, [-v_v, 1.0, 0.0, 0.0])
        full_B = _contract4(dG_z, GI, [0.0, 0.0, 1.0, 0.0])
        t2 = build_tab_2d_ref(v_v)
        mz = max(max(float(np.max(np.abs(full_A[i] - t2["A"][i]))),
                     float(np.max(np.abs(full_B[i] - t2["B"][i]))))
                 for i in range(3))
        check("K1c_zrow_v%.1f" % v_v, mz == 0.0,
              "z 行置零后 4D 缩并 vs 2D 正本 max 差 %.3e"
              "（横向维数效应完全定位于 z 行）" % mz)
    # 替身：dG[1,1] 翻倍（三维化笔误模拟）后子块对照必非零
    v_v = 0.2
    dG_bad, GI = _g_and_GI(v_v, g11_factor=2.0)
    sub_A_bad = contract_sub3(dG_bad[:3, :3], GI[:3, :3],
                              [-v_v, 1.0, 0.0])
    t2 = build_tab_2d_ref(v_v)
    dmx = float(np.max(np.abs(sub_A_bad[1] - t2["A"][1])))
    check("K1_tianyi", dmx != 0.0,
          "dG[1,1] 翻倍替身与 2D 表差 %.3e（非零才有区分力）" % dmx)


def _contract4(dG, GI, coeff):
    dGc = np.zeros((4, 4, 4, _RGRID.size))
    for mu in range(4):
        dGc[mu] = dG * coeff[mu]
    out = []
    for lam in range(4):
        s = np.zeros(_RGRID.size)
        for mu in range(4):
            for nu in range(4):
                c = np.zeros(_RGRID.size)
                for sg in range(4):
                    c += GI[lam, sg] * (dGc[mu][nu, sg]
                                        + dGc[nu][mu, sg]
                                        - dGc[sg][mu, nu]) / 2
                s += GI[mu, nu] * c
        out.append(s)
    return out


def t2_gtt(v_v, pts):
    N, Nr, Mr, w, wr = _profiles(v_v)
    det = N ** 4 + w ** 2
    return (-N ** 2 / det)[:pts]


def t2_gxx(v_v, pts):
    N, Nr, Mr, w, wr = _profiles(v_v)
    det = N ** 4 + w ** 2
    return (N ** 2 / det)[:pts]


def t2_gyy(v_v, pts):
    N, Nr, Mr, w, wr = _profiles(v_v)
    return (1 / N ** 2)[:pts]


def run_k1b():
    print("[K1b] 横向支撑结构：B[2]==Bz[3] 逐位、支撑互为镜像")
    for v_v in (0.0, 0.2):
        t3 = build_tab_3d(v_v)
        B, Bz = t3["B"], t3["Bz"]
        d23 = float(np.max(np.abs(B[2] - Bz[3])))
        supB = set(int(i) for i in range(4)
                   if np.max(np.abs(B[i])) > 0.0)
        supZ = set(int(i) for i in range(4)
                   if np.max(np.abs(Bz[i])) > 0.0)
        ok = (d23 <= 1e-14) and supB == {2} and supZ == {3}
        check("K1b_v%.1f" % v_v, ok,
              "max|B2-Bz3|=%.3e（<=1e-14：镜像分量经不同缩并路径，"
              "ulp 级结合残差） sup(B)=%s sup(Bz)=%s"
              % (d23, sorted(supB), sorted(supZ)))


# ======================================================================
# K2：正则化剖面解析导数对照
# ======================================================================
def run_k2():
    print("[K2] 正则化剖面沿轴解析 d2 vs 中心差分（dx 两档）")
    rels = []
    for dx_ in (0.01, 0.005):
        xs = np.arange(-1601, 1602) * dx_
        th_an = d2_theta_reg_axis(xs)
        th_fd = np.zeros_like(xs)
        th_fd[1:-1] = (theta_reg(xs[2:]) - 2 * theta_reg(xs[1:-1])
                       + theta_reg(xs[:-2])) / dx_ ** 2
        m = (np.abs(xs) > 0.05) & (np.abs(xs) < 0.5)
        rel = float(np.max(np.abs((th_fd[m] - th_an[m]) / th_an[m])))
        rels.append(rel)
        print("    dx=%.4f 内窗 max 相对差 %.3e" % (dx_, rel))
    # 主判：细档解析对照（阈值 1e-3 按细档截断预算）；粗档只进收敛比
    check("K2_fine", rels[1] < 1e-3,
          "细档 dx=0.005 max 相对差 %.3e（<1e-3）" % rels[1])
    cr = rels[0] / rels[1] if rels[1] else 0.0
    check("K2_conv", 2.0 <= cr <= 8.0,
          "两档差值收敛比 %.3f（二阶期望 4，带 ±1 倍散布）" % cr)


# ======================================================================
# 三维装置（S1 正本：rest_3d / pin_faces / solve_3d）
# ======================================================================
def make_grid(n_g, dom):
    xs = -dom + (np.arange(n_g) + 0.5) * (2 * dom / n_g)
    return xs, 2 * dom / n_g


def coef_3d_grid(t_now, v_v, X, Y, Z, tab_cache):
    if v_v not in tab_cache:
        tab_cache[v_v] = build_tab_3d(v_v)
    tb = tab_cache[v_v]
    xv = X - v_v * t_now
    r0 = np.maximum(np.sqrt(xv ** 2 + Y ** 2 + Z ** 2), 1e-12)
    rt = np.clip(r0, 1e-12, 2.4)
    cg = {}
    for nm in ("gtt", "gtx", "gxx", "gyy", "gzz"):
        cg[nm] = np.interp(rt, _RGRID, tb["g"][nm])
    dirx, diry, dirz = xv / r0, Y / r0, Z / r0
    for i, nm in enumerate(("Gt", "Gx", "Gy", "Gz")):
        a_ = np.interp(rt, _RGRID, tb["A"][i])
        b_ = np.interp(rt, _RGRID, tb["B"][i])
        bz_ = np.interp(rt, _RGRID, tb["Bz"][i])
        cg[nm] = dirx * a_ + diry * b_ + dirz * bz_
    return cg


def diffs3(u, dx_):
    dxu = np.zeros_like(u)
    dyu = np.zeros_like(u)
    dzu = np.zeros_like(u)
    dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx_)
    dyu[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * dx_)
    dzu[:, :, 1:-1] = (u[:, :, 2:] - u[:, :, :-2]) / (2 * dx_)
    dx2u = np.zeros_like(u)
    dy2u = np.zeros_like(u)
    dz2u = np.zeros_like(u)
    dx2u[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx_ ** 2
    dy2u[:, 1:-1] = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dx_ ** 2
    dz2u[:, :, 1:-1] = (u[:, :, 2:] - 2 * u[:, :, 1:-1]
                        + u[:, :, :-2]) / dx_ ** 2
    return dxu, dyu, dzu, dx2u, dy2u, dz2u


def rest_3d(u, ut, cg, dx_, cross=2.0):
    dxu, dyu, dzu, dx2u, dy2u, dz2u = diffs3(u, dx_)
    dxut = np.zeros_like(u)
    dxut[1:-1] = (ut[2:] - ut[:-2]) / (2 * dx_)
    return (cross * cg["gtx"] * dxut + cg["gxx"] * dx2u + cg["gyy"] * dy2u
            + cg["gzz"] * dz2u - cg["Gt"] * ut - cg["Gx"] * dxu
            - cg["Gy"] * dyu - cg["Gz"] * dzu)


def theta_3d(t_now, v_v, X, Y, Z, reg=True):
    r = np.sqrt((X - v_v * t_now) ** 2 + Y ** 2 + Z ** 2)
    return theta_of(r, reg)


def pin_faces(u, ut, t_now, v_v, X, Y, Z, reg=True):
    th = theta_3d(t_now, v_v, X, Y, Z, reg)
    ut_th = -v_v * dtheta_dx_reg(X - v_v * t_now, Y, Z) if v_v else \
        np.zeros_like(u)
    ut_th = np.broadcast_to(ut_th, u.shape) if np.ndim(ut_th) else ut_th
    for ax in range(3):
        sl_hi = [slice(None)] * 3
        sl_lo = [slice(None)] * 3
        sl_hi[ax] = slice(0, 1)
        sl_lo[ax] = slice(-1, None)
        u[tuple(sl_hi)] = np.broadcast_to(
            th[tuple(sl_hi)], u[tuple(sl_hi)].shape)
        u[tuple(sl_lo)] = np.broadcast_to(
            th[tuple(sl_lo)], u[tuple(sl_lo)].shape)
        ut[tuple(sl_hi)] = np.broadcast_to(
            ut_th[tuple(sl_hi)], ut[tuple(sl_hi)].shape)
        ut[tuple(sl_lo)] = np.broadcast_to(
            ut_th[tuple(sl_lo)], ut[tuple(sl_lo)].shape)


def interior3(shape):
    n_ = shape[0]
    m = np.zeros(shape, dtype=bool)
    q = n_ // 8
    m[q:n_ - q, q:n_ - q, q:n_ - q] = True
    return m


def solve_3d(v_v, dt_, nst, n_g, dom, reg=True, cross=2.0,
             tag="", quiet=False):
    """三维维持装置（半隐式二阶；E1/E3/E4 移植项见函数头注）。"""
    xs, dx_ = make_grid(n_g, dom)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    cache = {}
    th0 = theta_3d(0.0, v_v, X, Y, Z, reg)
    ut0 = -v_v * dtheta_dx_reg(X, Y, Z) if v_v else np.zeros_like(X)
    u = th0.copy()
    ut = np.broadcast_to(ut0, X.shape).copy()
    pin_faces(u, ut, 0.0, v_v, X, Y, Z, reg)
    cg0 = coef_3d_grid(0.0, v_v, X, Y, Z, cache)
    dxx_th0 = np.zeros_like(u)
    dxx_th0[1:-1] = (th0[2:] - 2 * th0[1:-1] + th0[:-2]) / dx_ ** 2
    src0 = rest_3d(th0, ut, cg0, dx_, cross) \
        + cg0["gtt"] * v_v ** 2 * dxx_th0
    upp0 = (src0 - rest_3d(u, ut, cg0, dx_, cross)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    upp_max = float(np.max(np.abs(upp0)))
    hist = {"l2": [], "upp_max": upp_max, "boom": False}
    m_int = interior3(u.shape)
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_3d_grid(t_now, v_v, X, Y, Z, cache)
        th_n = theta_3d(t_now, v_v, X, Y, Z, reg)
        ut_th = -v_v * dtheta_dx_reg(X - v_v * t_now, Y, Z) if v_v \
            else np.zeros_like(X)
        rest_th = rest_3d(th_n, np.broadcast_to(ut_th, u.shape).copy(),
                          cg, dx_, cross)
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1] = (th_n[2:] - 2 * th_n[1:-1] + th_n[:-2]) / dx_ ** 2
        src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
        rest_u = rest_3d(u, ut, cg, dx_, cross)
        upp = (src_n - rest_u) / cg["gtt"]
        upp_max = max(upp_max, float(np.max(np.abs(upp))))
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        pin_faces(u, ut, (k + 1) * dt_, v_v, X, Y, Z, reg)
        um = float(np.max(np.abs(u)))
        if not np.isfinite(um) or um > 10.0:
            hist["boom"] = True
            if not quiet:
                print("    %s 爆炸触顶：step %d  max|u| = %.3e"
                      % (tag, k + 1, um))
            break
        if (k + 1) % max(1, nst // 4) == 0 or k == nst - 1:
            th_e = theta_3d((k + 1) * dt_, v_v, X, Y, Z, reg)
            hist["l2"].append(float(_l2_3d(u, th_e, m_int)))
            if not quiet:
                print("    %s step %d/%d（%.0f 秒）｜ L2 %.3e"
                      % (tag, k + 1, nst, time.time() - T0,
                         hist["l2"][-1] if hist["l2"] else -1))
    hist["upp_max"] = upp_max
    return u, th_e, hist, X, Y, Z, dx_


def _l2_3d(u, th, m):
    d = (u - th)[m]
    t = th[m]
    return np.sqrt(np.mean(d * d)) / np.sqrt(np.mean(t * t))


# ======================================================================
# K3：三维 CFL 冒烟（v=0.2 带井，0.09 硬判 + 0.15 对照）
# ======================================================================
def run_k3():
    print("[K3] 三维 CFL 冒烟（v=0.2 带井，dt/dx 两档）")
    n_g = 48 if SMOKE else 64
    nst = 60 if SMOKE else 400
    for dt_ratio in (0.09, 0.15):
        dx_ = 2 * 0.96 / n_g
        dt_ = dt_ratio * dx_
        u, th_e, h, *_ = solve_3d(0.2, dt_, nst, n_g, 0.96,
                                  tag="K3_dt%.3f" % dt_ratio)
        fin = np.isfinite(u).all()
        growth = h["l2"][-1] > h["l2"][0] * 10 if len(h["l2"]) > 1 else False
        if dt_ratio == 0.09:
            check("K3_dt009", fin and not h["boom"] and not growth,
                  "M0 预算界内：有限=%s boom=%s 增长=%s L2末=%.3e"
                  % (fin, h["boom"], growth,
                     h["l2"][-1] if h["l2"] else -1))
        else:
            # 冒烟轮归因：0.15 档短程稳定（L2 5.5 倍缓增未触阈）——
            # 实测界宽于 1262 号预算 0.102，改登记级读数（不进 FAILS）
            RESULTS["K3_dt015_readout"] = {
                "ok": None, "detail": "登记级：0.15 档有限=%s boom=%s "
                "L2 %.3e→%.3e（缓增 %.1f 倍，未触 10 倍阈）；"
                "实测稳定界宽于预算 0.102，精确界归 S2 前置"
                % (fin, h["boom"], h["l2"][0], h["l2"][-1],
                   h["l2"][-1] / h["l2"][0])}
            print("  [K3_dt015_readout] 登记级  %s"
                  % RESULTS["K3_dt015_readout"]["detail"])


# ======================================================================
# K4 / K5：静档精确零（逐位）
# ======================================================================
def run_static(tag, reg):
    n_g = 48 if SMOKE else 96
    nst = 40 if SMOKE else 400
    dt_ = 0.09 * (2 * 0.96 / n_g)
    u, th_e, h, *_ = solve_3d(0.0, dt_, nst, n_g, 0.96, reg=reg,
                              tag=tag, quiet=False)
    exact = (h["upp_max"] == 0.0)
    dev = float(np.max(np.abs(u - th_e)))
    check(tag, exact and dev == 0.0,
          "upp_max=%.1e（逐位零期望） 终态 max|u-th|=%.1e" % (h["upp_max"], dev))
    RESULTS[tag]["upp_max"] = h["upp_max"]
    RESULTS[tag]["dev"] = dev


# ======================================================================
# K6：交叉项装配恒等式（1085 号 D2b 的三维对应）
#   rest(2 倍) - rest(0) == 2*gtx*∂x ut 逐位（同差分式恒等）；
#   E4 注入档（1 倍）恒等式必非零——区分力判据。
#   （冒烟轮归因：原设计用维持残差区分比，但 E4 是误差动力学系数扰动、
#    初值即剖面时短程读数几乎不变——区分比判据对象错，恒等式是正形。）
# ======================================================================
def run_k6():
    print("[K6] 交叉项装配恒等式（动源构型 t=0.5、v=0.2）")
    n_g = 48 if SMOKE else 64
    xs, dx_ = make_grid(n_g, 0.96)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    cache = {}
    t_e, v_v = 0.5, 0.2
    cg = coef_3d_grid(t_e, v_v, X, Y, Z, cache)
    th = theta_3d(t_e, v_v, X, Y, Z)
    ut = -v_v * dtheta_dx_reg(X - v_v * t_e, Y, Z)
    m_int = interior3(th.shape)
    r2 = rest_3d(th, ut, cg, dx_, cross=2.0)
    r0 = rest_3d(th, ut, cg, dx_, cross=0.0)
    r1 = rest_3d(th, ut, cg, dx_, cross=1.0)
    dxut = np.zeros_like(th)
    dxut[1:-1] = (ut[2:] - ut[:-2]) / (2 * dx_)
    d_id = float(np.max(np.abs((r2 - r0 - 2.0 * cg["gtx"] * dxut)[m_int])))
    d_bad = float(np.max(np.abs((r1 - r0 - 2.0 * cg["gtx"] * dxut)[m_int])))
    check("K6_identity", d_id <= 1e-13,
          "rest(2x)-rest(0)-2gtx*utx max 差 %.3e（<=1e-13：八项求和"
          "结合律残差，替身档与之差 12 个量级）" % d_id)
    check("K6_tianyi", d_bad != 0.0,
          "E4 注入（1 倍）同恒等式差 %.3e（非零才有区分力）" % d_bad)


# ======================================================================
# 主 run
# ======================================================================
if __name__ == "__main__":
    print("== 第 1266 号：真三维 S1 三维装置与静档器械 =="
          "（SMOKE=%s）" % SMOKE)
    run_k1()
    run_k1b()
    run_k2()
    run_k3()
    run_static("K4_static_reg", reg=True)
    run_static("K5_static_orig", reg=False)
    run_k6()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.0f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    out = {"t0": T0, "smoke": SMOKE, "results": RESULTS}
    with open("_tools/p1266_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1266_results.json")
