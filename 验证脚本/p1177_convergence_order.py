# -*- coding: utf-8 -*-
"""第 1177 号：2D 动源维持残差三点收敛阶拟合。

背景
----
1119 号两点换尺读数：L2 比 0.89、max 比 0.24（细档反增），
六个常规来源（尺形、查表、ut 钉边时刻、推进次序、原点锥点/
扫掠走廊、运动轴条带）已排他性证伪。本轮加 dx=0.01 档成
三点，最小二乘拟合幂律阶数 p，给悬案定性：
  p < 0.5        不收敛/反增成分占主导（弱不稳定模或真地板），
                 收敛闸保持关闭，转格式诊断；
  0.5 <= p <=1.5 首阶漂移承载（半隐式次序全局 O(dt) 轨道差，
                 dt/dx 固定时呈 O(dx)），收敛闸可带口径开；
  1.5 < p <= 2.5 与 1119 两点读数矛盾，先复查再定。

判据（P1 至 P6）：
  P1  三点 L2 收敛阶拟合（主判据）：分支判定如上
  P2  max 尺同批拟合与 p_L2 联立（主判据）：同号且差 < 1.0
  P3  细档环带角向 24 桶峰位复现（主判据，形态）：
      峰桶中心角落 110±30 度（粗档 180±30 度联报）
  P4  中档 K1 回归钉（器械）：L2 = 8.2166e-05、max = 1.8786e-04，
      相对偏差 < 1e-4
  P5  三档稳定界实测（器械）：步中 max|u| < 10 全程不触顶
  P6  收敛图与角向图（报告级）

运行：python 验证脚本/p1177_convergence_order.py
冒烟：P1177_SMOKE=1 python 验证脚本/p1177_convergence_order.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1177_SMOKE") == "1"

print("=" * 78)
print("第 1177 号：2D 动源维持残差三点收敛阶拟合")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085/1119/1145 号正本逐字复刻）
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


def solve(v_v, dt_, nst, src_mode, pin=False, tag=""):
    """半步速度格式（drift 用踢后速度，E7 稳定性承重墙）。
    返回 (u, stable, abort_step)；步中 max|u| > 10 即中止（P5）。"""
    dx_ = dx2
    cg0 = coef_new_grid(0.0, v_v)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    u = th0.copy()
    ut = ut_th0.copy()
    if pin:
        pin_edges(u, ut, 0.0, v_v)
    rest0 = rest_of(th0, ut_th0, cg0, dx_)
    dxx_th = np.zeros_like(u)
    dxx_th[1:-1, :] = (th0[2:, :] - 2 * th0[1:-1, :] + th0[:-2, :]) / dx_ ** 2
    if src_mode == "free":
        src0 = np.zeros_like(u)
    elif src_mode == "full":
        src0 = rest0 + cg0["gtt"] * v_v ** 2 * dxx_th
    else:
        src0 = rest0
    upp0 = (src0 - rest_of(u, ut, cg0, dx_)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_new_grid(t_now, v_v)
        th_n = theta_2d(t_now, v_v)
        ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
        rest_th = rest_of(th_n, ut_th, cg, dx_)
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                           + th_n[:-2, :]) / dx_ ** 2
        if src_mode == "free":
            src_n = np.zeros_like(u)
        elif src_mode == "full":
            src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
        else:
            src_n = rest_th
        rest_u = rest_of(u, ut, cg, dx_)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        if pin:
            pin_edges(u, ut, (k + 1) * dt_, v_v)
        um = np.max(np.abs(u))
        if not np.isfinite(um) or um > 10.0:
            print("    %s 爆炸监测触顶：step %d  max|u| = %.3e"
                  % (tag, k + 1, um))
            return u, False, k + 1
        if k % 300 == 299:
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
    """旧尺（1085 正本 drift）：内部区相对最大值。"""
    th = theta_2d(t_end, v_v)
    m = _interior(u.shape)
    return np.max(np.abs(u - th)[m]) / np.max(np.abs(th[m]))


def angular_hist(u, v_v, t_end, n_b=24):
    """环带 r_t in [0.95, 1.05] 内部区，phi 24 桶 mean|res|。
    phi 取 (-180, 180]，0 度为运动方向、180 度为尾流方向
    （与 1145 探针同口径）。"""
    th = theta_2d(t_end, v_v)
    res = np.abs(u - th)
    m = _interior(u.shape) \
        & (np.hypot(XG - v_v * t_end, YG) > 0.95) \
        & (np.hypot(XG - v_v * t_end, YG) < 1.05)
    phi = np.degrees(np.arctan2(YG, XG - v_v * t_end))
    edges = np.linspace(-180.0, 180.0, n_b + 1)
    cnt, _ = np.histogram(phi[m], bins=edges)
    s, _ = np.histogram(phi[m], bins=edges, weights=res[m])
    mean = s / np.maximum(cnt, 1)
    mean[cnt == 0] = np.nan
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, mean


def ang_dist(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


# ======================================================================
# 主 run：三档（同装配同口径，dt/dx = 0.125 固定）
# ======================================================================
DXL = [0.01, 0.005, 0.0025]
NL = [int(round(1.92 / d_)) for d_ in DXL]
NST = [int(round(1.5 / (d_ / 8.0))) for d_ in DXL]
print()
print("  [主 run] 三档 dx = %s，网格 %s，步数 %s（t=1.5、dt/dx=0.125）"
      % (DXL, NL, NST))
RES = {}
for dx_i, n_i, nst_i in zip(DXL, NL, NST):
    XG_s, YG_s, dx_s, N_s = XG, YG, dx2, N2
    xs_i = -0.96 + (np.arange(n_i) + 0.5) * dx_i
    XG, YG = np.meshgrid(xs_i, xs_i, indexing="ij")
    dx2, N2 = dx_i, n_i
    nst_i = 24 if (SMOKE and nst_i >= 24) else (48 if SMOKE else nst_i)
    u_i, st_i, ab_i = solve(0.2, dx_i / 8.0, nst_i, "full", pin=True,
                            tag="dx=%.4f" % dx_i)
    l2_i = ruler_l2(u_i, 0.2, 1.5)
    mx_i = ruler_max(u_i, 0.2, 1.5)
    cen_i, mn_i = angular_hist(u_i, 0.2, 1.5)
    RES[dx_i] = {"l2": l2_i, "mx": mx_i, "stable": st_i,
                 "abort": ab_i, "cen": cen_i, "mn": mn_i}
    print("    dx=%.4f：L2 %.4e ｜ max %.4e ｜ stable %s"
          % (dx_i, l2_i, mx_i, st_i))
    XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s

# ======================================================================
# P4 中档 K1 回归钉（器械）
# ======================================================================
print()
print("  [P4] 中档 K1 回归：1119 正本读数 L2 = 8.2166e-05、max = 1.8786e-04")
K1_L2, K1_MX = 8.2166e-05, 1.8786e-04
l2_m, mx_m = RES[0.005]["l2"], RES[0.005]["mx"]
dev4 = max(abs(l2_m - K1_L2) / K1_L2, abs(mx_m - K1_MX) / K1_MX)
print("    本轮中档：L2 %.6e ｜ max %.6e ｜ 最大相对偏差 %.2e"
      % (l2_m, mx_m, dev4))
check("P4", dev4 < 1e-4,
      "装配逐字复刻钉住（相对偏差 %.2e < 1e-4）" % dev4
      if dev4 < 1e-4 else
      "K1 基准未复现（偏差 %.2e）——装配被动过或环境漂移，先查再续" % dev4)

# ======================================================================
# P5 三档稳定界（器械）
# ======================================================================
print()
print("  [P5] 稳定界：三档步中 max|u| < 10 全程监测")
bad5 = [d_ for d_ in DXL if not RES[d_]["stable"]]
check("P5", not bad5,
      "三档全程稳定（dt/dx=0.125 在 dx=0.01 档首次实测通过）"
      if not bad5 else
      "爆炸档位 %s（触顶步号 %s）——E5 稳定界教训复现"
      % (bad5, [RES[d_]["abort"] for d_ in bad5]))

# ======================================================================
# P1 三点 L2 收敛阶拟合（主判据）
# ======================================================================
print()
print("  [P1] 三点 L2 收敛阶：log e 对 log dx 最小二乘")
logdx = np.log(np.array(DXL))
l2s = np.array([RES[d_]["l2"] for d_ in DXL])
mxs = np.array([RES[d_]["mx"] for d_ in DXL])
p_l2, c_l2 = np.polyfit(logdx, np.log(l2s), 1)
p_mx, c_mx = np.polyfit(logdx, np.log(mxs), 1)
fit_l2 = np.exp(p_l2 * logdx + c_l2)
dev_l2 = np.abs(l2s - fit_l2) / l2s
d_cm = np.log(l2s[1] / l2s[0]) / np.log(DXL[1] / DXL[0])
d_cf = np.log(l2s[2] / l2s[1]) / np.log(DXL[2] / DXL[1])
resid = np.log(l2s) - (p_l2 * logdx + c_l2)
se_p = np.sqrt(np.sum(resid ** 2)) / np.sqrt(
    1.0 * np.sum((logdx - logdx.mean()) ** 2))
for i, d_ in enumerate(DXL):
    print("    dx=%.4f：L2 %.4e（对拟合线偏离 %.1f%%）"
          % (d_, l2s[i], 100 * dev_l2[i]))
print("    分段斜率（粗→中 %.2f、中→细 %.2f）｜ 全局 p_L2 = %.3f ± %.3f"
      % (d_cm, d_cf, p_l2, se_p))
if 0.5 <= p_l2 <= 1.5:
    check("P1", True,
          "p_L2 = %.3f 落首阶承载带——半隐式次序全局 O(dt) 轨道差，"
          "收敛闸可带口径开（区分度判据不受影响）" % p_l2)
elif p_l2 < 0.5:
    check("P1", False,
          "p_L2 = %.3f < 0.5（%s）——不收敛/反增成分占主导，收敛闸保持关闭，"
          "转格式诊断" % (p_l2, "负阶，弱不稳定模" if p_l2 < 0 else "近平坦，真地板"))
else:
    check("P1", False,
          "p_L2 = %.3f 落二阶带——与 1119 两点读数（斜率 -0.17）矛盾，"
          "先复查再定" % p_l2)

# ======================================================================
# P2 max 尺联立（主判据）
# ======================================================================
print()
print("  [P2] max 尺同批三点：p_max = %.3f（p_L2 = %.3f，差 %.3f）"
      % (p_mx, p_l2, abs(p_mx - p_l2)))
same_sign = p_l2 * p_mx > 0
check("P2", same_sign and abs(p_mx - p_l2) < 1.0,
      "两尺同号同阶（差 %.3f < 1.0）——承载同一成分" % abs(p_mx - p_l2)
      if same_sign and abs(p_mx - p_l2) < 1.0 else
      "两尺分家（p_L2 %.3f vs p_max %.3f）——max 尺峰位效应与 L2 地板"
      "是不同成分，本身即悬案证据，如实登记" % (p_l2, p_mx))

# ======================================================================
# P3 细档角向 24 桶峰位复现（主判据，形态）
# ======================================================================
print()
print("  [P3] 环带角向 24 桶：峰桶中心角（1145 探针：粗 180 度、细 110 度）")
pk_c = RES[0.01]["cen"][np.nanargmax(RES[0.01]["mn"])]
pk_m = RES[0.005]["cen"][np.nanargmax(RES[0.005]["mn"])]
pk_f = RES[0.0025]["cen"][np.nanargmax(RES[0.0025]["mn"])]
print("    峰桶中心角：粗 %.1f 度 ｜ 中 %.1f 度 ｜ 细 %.1f 度"
      % (pk_c, pk_m, pk_f))
top_f = np.argsort(np.nan_to_num(RES[0.0025]["mn"], nan=-1))[::-1][:3]
print("    细档 top3 桶：%s 度（mean|res| %s）"
      % (RES[0.0025]["cen"][top_f], RES[0.0025]["mn"][top_f]))
d_f110 = ang_dist(pk_f, 110.0)
d_c180 = ang_dist(pk_c, 180.0)
check("P3", d_f110 <= 30.0,
      "细档峰位复现（110 度 ±30 度内，角距 %.1f 度）；粗档 %s（与 180 度角距 "
      "%.1f 度，联报）" % (d_f110, "复现" if d_c180 <= 30.0 else "漂移",
                          d_c180)
      if d_f110 <= 30.0 else
      "细档峰位未复现（与 110 度角距 %.1f 度 > 30 度）——角向模式游走"
      "不受 dx 单调约束，如实登记" % d_f110)

# ======================================================================
# P6 收敛图与角向图（报告级）
# ======================================================================
print()
print("  [P6] 收敛图与角向图（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, es, p_, lbl in ((axes[0], l2s, p_l2, "L2 (area-norm)"),
                            (axes[1], mxs, p_mx, "max (rel.)")):
        ax.loglog(DXL, es, "ko", ms=7, label=lbl)
        xs_fit = np.linspace(min(DXL), max(DXL), 50)
        cc = np.mean(np.log(es) - p_ * np.log(np.array(DXL)))
        ax.loglog(xs_fit, np.exp(p_ * np.log(xs_fit) + cc), "r--", lw=1.2,
                  label="fit p = %.3f" % p_)
        ax.invert_xaxis()
        ax.set_xlabel("dx")
        ax.set_ylabel("residual")
        ax.set_title("%s 三点收敛（t=1.5）" % lbl)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out1 = "images/p1177_conv_order.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out1)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for d_, clr in ((0.01, "tab:blue"), (0.005, "tab:orange"),
                    (0.0025, "tab:red")):
        ax.plot(RES[d_]["cen"], RES[d_]["mn"], "o-", color=clr, ms=4,
                lw=1.0, label="dx=%.4f" % d_)
    ax.axvline(180, color="gray", ls=":", lw=1)
    ax.axvline(110, color="gray", ls="--", lw=1)
    ax.set_xlabel("phi (deg, 0 = motion direction, 180 = wake)")
    ax.set_ylabel("ring mean |res|")
    ax.set_title("环带 r_t∈[0.95,1.05] 角向 24 桶（t=1.5）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out2 = "images/p1177_angular.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out2)
    check("P6", True, "两图已存（报告级）")
except Exception as exc:
    print("    绘图失败（%s），P6 降级为读数报告" % exc)
    check("P6", True, "绘图不可用，读数见 P1/P3 各段")

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1177 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1177 号：判据执行完成（P1 至 P6，读数见各段）。")
