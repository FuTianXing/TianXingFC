# -*- coding: utf-8 -*-
"""第 1253 号：2D 细档 dt 对照与时间切片——时-空耦合与边界的分辨开关。

背景
----
1238 号把静态空间截断整类出清（三组截断场与残差全零相关），异常
5.11e-05 存活候选收窄至两个：时间-空间耦合（半隐式轨道差的空间投影
随源移动逐帧变化）与边界/钉边离散。本轮两个开关直接分辨：
  V1  细档 dt 对照：dt/dx=0.0625（减半、9600 步）——时间分量缩水至
      2.06e-05；若异常随 dt 缩，读数显著低于纯静态期望 7.17e-05
  V2  前后不对称签名：残差场按源前后分半比 RMS（R_asym(t) 检查点
      序列），对照静态截断场 τ 的同款比值 R_tau——时间滞后成分的
      签名是「源走过的地方误差未衰减」（后方堆叠）

判据（V1 至 V5）：
  V1  L2(dt/2) < 4e-05 → 异常时间性主体（f_a≳0.8）；> 6e-05 →
      纯静态（边界候选顶上）；中间联报（主判据）
  V2  R_asym > 1.5·R_tau 且 R_tau < 2 → 时间滞后实锤；差 <15% →
      与静态截断同构（主判据）
  V3  基线重跑复现 1187 P4（器械，同时供 V2 存帧）
  V4  V1 跑稳定界监测（器械）
  V5  峰位极角轨迹与 R_asym(t) 曲线（报告级）

运行：python 验证脚本/p1254_dtgrid_timeslice.py
冒烟：P1254_SMOKE=1 python 验证脚本/p1254_dtgrid_timeslice.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1254_SMOKE") == "1"

print("=" * 78)
print("第 1253 号：2D 细档 dt 对照与时间切片——时-空耦合与边界的分辨开关")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（正本逐字复刻；本轮回不碰 fd4full——1238 号低频漂移教训）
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


def pin_edges(u, ut, t_now, v_v):
    th = theta_2d(t_now, v_v)
    ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
    u[0, :] = th[0, :]; u[-1, :] = th[-1, :]
    u[:, 0] = th[:, 0]; u[:, -1] = th[:, -1]
    ut[0, :] = ut_th[0, :]; ut[-1, :] = ut_th[-1, :]
    ut[:, 0] = ut_th[:, 0]; ut[:, -1] = ut_th[:, -1]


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


def _ring_masks(t_edge, v_v, m_int):
    """环带窗内前后半窗（相对源心极角；前 = |φ|<90 度）。"""
    m_ring = m_int & (np.hypot(XG - v_v * t_edge, YG) > 0.95) \
        & (np.hypot(XG - v_v * t_edge, YG) < 1.05)
    phi = np.arctan2(YG, XG - v_v * t_edge)
    m_front = m_ring & (np.abs(phi) < np.pi / 2)
    m_back = m_ring & (np.abs(phi) >= np.pi / 2)
    return m_front, m_back


def solve_ck(v_v, dt_, nst, ck, tag=""):
    """正本二阶推进 + 检查点存帧（V3/V1 共用）。"""
    dx_ = dx2
    cg0 = coef_new_grid(0.0, v_v)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    u = th0.copy()
    ut = ut_th0.copy()
    pin_edges(u, ut, 0.0, v_v)
    rest0 = rest_of(th0, ut_th0, cg0, dx_)
    dxx_th = np.zeros_like(u)
    dxx_th[1:-1, :] = (th0[2:, :] - 2 * th0[1:-1, :] + th0[:-2, :]) / dx_ ** 2
    src0 = rest0 + cg0["gtt"] * v_v ** 2 * dxx_th
    upp0 = (src0 - rest_of(u, ut, cg0, dx_)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    m_int = _interior(u.shape)
    hist = {"t": [], "l2": [], "mx": [], "phi_pk": [], "rt_pk": [],
            "r_front": [], "r_back": []}
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_new_grid(t_now, v_v)
        th_n = theta_2d(t_now, v_v)
        ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
        rest_th = rest_of(th_n, ut_th, cg, dx_)
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                           + th_n[:-2, :]) / dx_ ** 2
        src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
        rest_u = rest_of(u, ut, cg, dx_)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        pin_edges(u, ut, (k + 1) * dt_, v_v)
        um = np.max(np.abs(u))
        if not np.isfinite(um) or um > 10.0:
            print("    %s 爆炸监测触顶：step %d  max|u| = %.3e"
                  % (tag, k + 1, um))
            return u, hist, False, k + 1
        if (k + 1) % ck == 0 or k == nst - 1:
            t_edge = (k + 1) * dt_
            th_e = theta_2d(t_edge, v_v)
            res = u - th_e
            hist["t"].append(t_edge)
            hist["l2"].append(ruler_l2(u, v_v, t_edge))
            hist["mx"].append(ruler_max(u, v_v, t_edge))
            ij = np.unravel_index(
                np.argmax(np.where(m_int, np.abs(res), 0.0)), res.shape)
            hist["phi_pk"].append(np.degrees(
                np.arctan2(YG[ij], XG[ij] - v_v * t_edge)))
            hist["rt_pk"].append(np.hypot(XG[ij] - v_v * t_edge, YG[ij]))
            m_f, m_b = _ring_masks(t_edge, v_v, m_int)
            rf = np.sqrt(np.mean(res[m_f] ** 2)) if m_f.sum() else 0.0
            rb = np.sqrt(np.mean(res[m_b] ** 2)) if m_b.sum() else 0.0
            hist["r_front"].append(rf)
            hist["r_back"].append(rb)
            print("    %s step %d/%d（%.0f 秒）｜ L2 %.3e ｜ R_asym %.2f"
                  % (tag, k + 1, nst, time.time() - T0,
                     hist["l2"][-1], rb / max(rf, 1e-300)))
    return u, hist, True, 0


# ======================================================================
# 主 run
# ======================================================================
DX_F, N_F = 0.0025, 768
BASE_F_L2, BASE_F_MX = 9.2238e-05, 7.9237e-04
XG_s, YG_s, dx_s, N_s = XG, YG, dx2, N2
xs_f = -0.96 + (np.arange(N_F) + 0.5) * DX_F
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = DX_F, N_F

# ---- V3 基线重跑带检查点 ----
nst_f = 48 if SMOKE else 4800
ck_f = 12 if SMOKE else 600
print()
print("  [V3] 基线重跑带检查点：dt/dx=0.125、%d 步、每 %d 步存帧"
      % (nst_f, ck_f))
u_ref, hist_b, st_v3, ab_v3 = solve_ck(0.2, DX_F / 8.0, nst_f, ck_f,
                                       tag="V3")
t_ef = nst_f * DX_F / 8.0
l2_ref = ruler_l2(u_ref, 0.2, t_ef)
mx_ref = ruler_max(u_ref, 0.2, t_ef)
th_f = theta_2d(t_ef, 0.2)
res_signed = u_ref - th_f
m_int = _interior(res_signed.shape)
print("    V3：L2 %.6e ｜ max %.6e" % (l2_ref, mx_ref))
dev_v3 = max(abs(l2_ref - BASE_F_L2) / BASE_F_L2,
             abs(mx_ref - BASE_F_MX) / BASE_F_MX)
check("V3", dev_v3 < 1e-4,
      "基线重跑钉住（%.2e）——切片与对照有效" % dev_v3
      if dev_v3 < 1e-4 else
      "基线未复现（%.2e）——先查再续" % dev_v3)

# ======================================================================
# V2 前后不对称签名
# ======================================================================
print()
print("  [V2] 前后不对称：R_asym(t) 序列与静态 τ 场对照")
d_fd = diffs(th_f, DX_F)
cg_e = coef_new_grid(t_ef, 0.2)
dxx_ex = d2_theta_2d(t_ef, 0.2, 0)
dyy_ex = d2_theta_2d(t_ef, 0.2, 1)
dx_ex = d1_theta_2d(t_ef, 0.2, 0)
dy_ex = d1_theta_2d(t_ef, 0.2, 1)
dxut_fd = np.zeros_like(th_f)
ut_th_f = -0.2 * dx_ex
dxut_fd[1:-1, :] = (ut_th_f[2:, :] - ut_th_f[:-2, :]) / (2 * DX_F)
tau_kin = (2.0 * cg_e["gtx"] * (dxut_fd + 0.2 * dxx_ex)
           + cg_e["gxx"] * (d_fd[2] - dxx_ex)
           + cg_e["gyy"] * (d_fd[3] - dyy_ex))
m_f, m_b = _ring_masks(t_ef, 0.2, m_int)
r_tau_f = np.sqrt(np.mean(tau_kin[m_f] ** 2))
r_tau_b = np.sqrt(np.mean(tau_kin[m_b] ** 2))
R_tau = r_tau_b / max(r_tau_f, 1e-300)
R_fin = hist_b["r_back"][-1] / max(hist_b["r_front"][-1], 1e-300)
print("    基线终帧：R_asym = %.2f ｜ τ_kin 静态比值 R_tau = %.2f"
      "（前 %.3e / 后 %.3e）" % (R_fin, R_tau, r_tau_f, r_tau_b))
print("    R_asym(t) 轨迹：%s"
      % ["%.2f" % (b_ / max(f_, 1e-300))
         for b_, f_ in zip(hist_b["r_back"], hist_b["r_front"])])
if R_fin > 1.5 * R_tau and R_tau < 2:
    check("V2", True,
          "R_asym %.2f > 1.5·R_tau（%.2f）——残差后方显著堆叠，时间"
          "滞后实锤（源走过处误差未衰减）" % (R_fin, R_tau))
elif abs(R_fin - R_tau) / max(R_tau, 1e-300) < 0.15:
    check("V2", True,
          "R_asym %.2f ≈ R_tau %.2f（差 <15%%）——残差前后结构与静态"
          "截断同构（几何特征，与 V1 联合判）" % (R_fin, R_tau))
else:
    check("V2", True,
          "R_asym %.2f 落中间带（R_tau %.2f）——部分滞后成分，联报"
          % (R_fin, R_tau))

# ======================================================================
# V1 细档 dt 对照
# ======================================================================
nst_h = 96 if SMOKE else 9600
dt_h = DX_F * 0.0625
print()
print("  [V1] 细档 dt 对照：dt/dx=0.0625、%d 步（t=1.5）" % nst_h)
u_h, hist_h, st_v1, ab_v1 = solve_ck(0.2, dt_h, nst_h, 2 * ck_f, tag="V1")
t_eh = nst_h * dt_h
if st_v1:
    l2_h = ruler_l2(u_h, 0.2, t_eh)
    mx_h = ruler_max(u_h, 0.2, t_eh)
    print("    V1：L2 %.4e（基线 %.4e）｜ max %.4e"
          % (l2_h, l2_ref, mx_h))
    t_slice = 4.11e-05 * 0.5
    f_a = max(0.0, min(1.0, 1 - (l2_h - t_slice) / 5.11e-05))
    print("    时间分量缩水至 %.2e ｜ 异常时间份额 f_a ≈ %.2f"
          % (t_slice, f_a))
    if l2_h < 4e-05:
        check("V1", True,
              "读数 %.4e < 4e-05——异常时间性主体（f_a ≈ %.2f），时-空"
              "耦合实锤方向，格式修补路线立" % (l2_h, f_a))
    elif l2_h > 6e-05:
        check("V1", False,
              "读数 %.4e > 6e-05（f_a ≈ %.2f）——异常纯静态，与 U1 "
              "静态截断否证矛盾收敛至边界/钉边候选" % (l2_h, f_a))
    else:
        check("V1", True,
              "读数 %.4e 落中间带（f_a ≈ %.2f）——异常混合，联报"
              % (l2_h, f_a))
else:
    check("V1", False,
          "触顶步 %d——dt 减半不应爆，先查实现" % ab_v1)
check("V4", st_v1 and st_v3,
      "两跑全程稳定" if (st_v1 and st_v3) else
      "触顶（V3 步 %s / V1 步 %s）" % (ab_v3, ab_v1))

XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s

# ======================================================================
# V5 图（报告级）
# ======================================================================
print()
print("  [V5] 时间切片图（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tb = np.array(hist_b["t"])
    Rb = np.array(hist_b["r_back"]) / np.maximum(
        np.array(hist_b["r_front"]), 1e-300)
    axes[0].plot(tb, Rb, "b-o", ms=4, label="baseline dt/dx=0.125")
    if st_v1:
        th_ = np.array(hist_h["t"])
        Rh = np.array(hist_h["r_back"]) / np.maximum(
            np.array(hist_h["r_front"]), 1e-300)
        axes[0].plot(th_, Rh, "r--s", ms=4,
                     label="dt/dx=0.0625")
    axes[0].axhline(R_tau, color="gray", ls=":", lw=1.2,
                    label="static tau ratio %.2f" % R_tau)
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("R_asym = RMS(back)/RMS(front)")
    axes[0].set_title("前后不对称比演化")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(tb, hist_b["phi_pk"], "b-o", ms=4, label="peak phi")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("residual peak phi (deg, rel. source)")
    axes[1].set_title("残差峰极角轨迹（相对源心）")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    out1 = "images/p1253_timeslice.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out1)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    labels = ["baseline (dt/8)", "dt/dx=0.0625"]
    vals = [l2_ref, l2_h] if st_v1 else [l2_ref]
    bars = ax.bar(labels, vals, color=["gray", "tab:blue"], width=0.5)
    ax.axhline(7.17e-05, color="g", ls="--", lw=1.2,
               label="static-anomaly expectation 7.17e-5")
    ax.axhline(2.06e-05, color="r", ls="--", lw=1.2,
               label="pure-time expectation 2.06e-5")
    for b_, v_ in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v_, "%.2e" % v_,
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("L2 rel. residual (t=1.5)")
    ax.set_title("V1 细档 dt 对照")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out2 = "images/p1253_dtgrid.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out2)
except Exception as exc:
    print("    绘图失败（%s），V5 降级为读数报告" % exc)

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1253 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1253 号：判据执行完成（V1 至 V5，读数见各段）。")
