# -*- coding: utf-8 -*-
"""第 1145 号：2D 残差地板归因——原点锥点假说。

背景
----
第 1119 号四杀未明：残差地板 ~8.2e-5（L2）不随 dx 收敛，尺子形态、
查表插值、ut 钉边时刻、推进次序四假说全部排他性证伪。

本轮假说（E-origin）：sigmoid 剖面在 r=0 处导数非零——
theta'(0) = -theta(1-theta)/MM_W = -4.54e-4（因 e^{-10} = 4.54e-5，
theta(0) = 0.99995 而非精确 1），度规 M(r)=N(r) 作为 (x,y) 的函数
在移动原点 (x,y)=(vt,0) 处有 |x| 型锥点，截断误差在原点邻域随
网格加密而增长（stencil 跨越 kink 的 dxx 误差 ~ theta'(0)/dx）。
这同时解释三项观测：max 反增 ×4.2（峰越来越尖）、L2 平坦（kink 区
面积 ~dx^2 收缩、贡献 ~ 幅值×sqrt(面积) ~ 恒定）、窗口比 1.51
（环带左弧含运动轴上的点 (-0.7,0)，处于 kink 辐射路径上）。
1065 号注记曾独立标记「理论对照式 d_xx theta 在原点 0/0 病态」——
三度指向同一处。

判据（N1 至 N5）：
  N1  峰位定位（主判据）：粗细两档全分辨率残差 argmax 落在移动原点
      (0.3, 0) 的 3dx 邻域内——原点锥点假说的直接证据
  N2  排除走廊收敛（主判据）：剔除 kink 扫掠走廊（|y|<0.03、
      x in [-0.05, 0.35]）后 L2 收敛比应落 [3.5, 4.5]
  N3  环带轴点排除：窗口去掉 (-0.7,0) 半径 0.05 球后比应落 [3.5,4.5]
  N4  器械：排除口径下静档维持仍精确零（排除不掩盖真误差）
  N5  残差地形图（报告级）：粗细两档对数残差面

运行：python 验证脚本/p1145_floor_hunt.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1145_SMOKE") == "1"

print("=" * 78)
print("第 1145 号：2D 残差地板归因——原点锥点假说")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085/1119 号正本逐字复刻）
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
        if k % 300 == 299:
            print("    %s step %d/%d（%.0f 秒）"
                  % (tag, k + 1, nst, time.time() - T0))
    return u


# ======================================================================
# 尺子（含排除口径）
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


def corridor_mask(shape, v_v):
    """kink 扫掠走廊：|y|<0.03 且 x in [-0.05, vt+0.05]（物理坐标，
    网格无关）。"""
    x0 = v_v * 1.5
    return (np.abs(YG) < 0.03) & (XG > -0.05) & (XG < x0 + 0.05)


def axis_ball_mask(shape, v_v, cx, cy, rad):
    return (XG - cx) ** 2 + (YG - cy) ** 2 < rad ** 2


def ruler_l2(u, v_v, t_end, excl=None):
    th = theta_2d(t_end, v_v)
    m = _interior(u.shape)
    if excl is not None:
        m = m & (~excl)
    return _l2(u, th, m)


def ruler_win(u, v_v, t_end, excl=None):
    th = theta_2d(t_end, v_v)
    m = _interior(u.shape) & (np.hypot(XG - v_v * t_end, YG) > 0.95) \
        & (np.hypot(XG - v_v * t_end, YG) < 1.05)
    if excl is not None:
        m = m & (~excl)
    return _l2(u, th, m)


# ======================================================================
# 主 run：粗档 + 细档（与 1119 完全同配置）
# ======================================================================
print()
print("  [主 run] 粗档 dx=0.005、2400 步；细档 dx=0.0025、4800 步（t=1.5）")
nst_c, dt_c = (24 if SMOKE else 2400), dx2 / 8.0
u_c = solve(0.2, dt_c, nst_c, "full", pin=True, tag="粗-配平")
l2_c = ruler_l2(u_c, 0.2, 1.5)
l2_c_ex = ruler_l2(u_c, 0.2, 1.5, excl=corridor_mask(u_c.shape, 0.2))
win_c = ruler_win(u_c, 0.2, 1.5)
win_c_ex = ruler_win(u_c, 0.2, 1.5,
                     excl=axis_ball_mask(u_c.shape, 0.2, -0.7, 0.0, 0.05))

N2f = 768
dxf = dx2 / 2
xs_f = -0.96 + (np.arange(N2f) + 0.5) * dxf
XG_save, YG_save, dx_save, N2_save = XG, YG, dx2, N2
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = dxf, N2f
u_f = solve(0.2, dxf / 8.0, 48 if SMOKE else 4800, "full",
            pin=True, tag="细-配平")
l2_f = ruler_l2(u_f, 0.2, 1.5)
l2_f_ex = ruler_l2(u_f, 0.2, 1.5, excl=corridor_mask(u_f.shape, 0.2))
win_f = ruler_win(u_f, 0.2, 1.5)
win_f_ex = ruler_win(u_f, 0.2, 1.5,
                     excl=axis_ball_mask(u_f.shape, 0.2, -0.7, 0.0, 0.05))
XG_f, YG_f = XG.copy(), YG.copy()
XG, YG, dx2, N2 = XG_save, YG_save, dx_save, N2_save

# ======================================================================
# N1 峰位定位（主判据）
# ======================================================================
print()
print("  [N1] 峰位定位：argmax 对移动原点 (0.3, 0) 的位置")


def peak_report(u, v_v, t_end, dx_, tag):
    th = theta_2d(t_end, v_v)
    res = np.abs(u - th)
    res[~_interior(res.shape)] = 0.0
    ij = np.unravel_index(np.argmax(res), res.shape)
    xp, yp = XG[ij], YG[ij]
    d_org = np.hypot(xp - v_v * t_end, yp)
    print("    %s：argmax (%+.4f, %+.4f) ｜ 峰值 %.4e ｜ 距原点 %.4f"
          "（3dx=%.4f）｜ r_t=%.4f"
          % (tag, xp, yp, res[ij], d_org, 3 * dx_, np.hypot(xp - 0.3, yp)))
    return d_org, 3 * dx_


d_c, lim_c = peak_report(u_c, 0.2, 1.5, dx2, "粗档")
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2 = dxf
d_f, lim_f = peak_report(u_f, 0.2, 1.5, dxf, "细档")
XG, YG, dx2 = XG_save, YG_save, dx_save
check("N1", d_c <= lim_c and d_f <= lim_f,
      "两档 argmax 均落移动原点 3dx 邻域——原点锥点假说证实"
      if d_c <= lim_c and d_f <= lim_f else
      "峰位不在原点邻域（粗距 %.4f、细距 %.4f）——假说判负，如实登记"
      % (d_c, d_f))

# ======================================================================
# N2 排除走廊收敛（主判据）
# ======================================================================
print()
print("  [N2] 排除走廊收敛：L2（全内区）对 L2（剔 kink 扫掠走廊）")
r_l2 = l2_c / max(l2_f, 1e-300)
r_l2_ex = l2_c_ex / max(l2_f_ex, 1e-300)
print("    全内区 L2：粗 %.4e ｜ 细 %.4e ｜ 比 %.2f（1119 原读数 0.89）"
      % (l2_c, l2_f, r_l2))
print("    排除走廊：粗 %.4e ｜ 细 %.4e ｜ 比 %.2f" % (l2_c_ex, l2_f_ex, r_l2_ex))
check("N2", 3.5 <= r_l2_ex <= 4.5,
      "剔除 kink 走廊后 L2 呈截断型（比 %.2f，期望 /4）——地板=原点锥点，"
      "收敛判据收口（排除口径）" % r_l2_ex
      if 3.5 <= r_l2_ex <= 4.5 else
      "剔除走廊后 L2 比 %.2f 仍出带——kink 不是全部来源，如实登记" % r_l2_ex)

# ======================================================================
# N3 环带轴点排除
# ======================================================================
print()
print("  [N3] 环带轴点排除：窗口（环带左弧）剔除 (-0.7,0) 半径 0.05 球")
r_win = win_c / max(win_f, 1e-300)
r_win_ex = win_c_ex / max(win_f_ex, 1e-300)
print("    窗口：粗 %.4e ｜ 细 %.4e ｜ 比 %.2f（1119 原读数 1.51）"
      % (win_c, win_f, r_win))
print("    剔轴点球：粗 %.4e ｜ 细 %.4e ｜ 比 %.2f"
      % (win_c_ex, win_f_ex, r_win_ex))
check("N3", 3.5 <= r_win_ex <= 4.5,
      "剔除轴点球后窗口呈截断型（比 %.2f）——环带残余集中在运动轴辐射路径"
      % r_win_ex
      if 3.5 <= r_win_ex <= 4.5 else
      "剔除轴点球后窗口比 %.2f 仍出带——环带残余另有分布，如实登记"
      % r_win_ex)

# ======================================================================
# N4 静档回归（排除口径下）
# ======================================================================
print()
print("  [N4] 静档回归：v=0、600 步（排除口径下应仍精确）")
u_s = solve(0.0, dx2 / 8.0, 12 if SMOKE else 600, "full", pin=True,
            tag="静档")
res_s = ruler_l2(u_s, 0.0, (12 if SMOKE else 600) * dx2 / 8.0)
res_s_ex = ruler_l2(u_s, 0.0, (12 if SMOKE else 600) * dx2 / 8.0,
                    excl=corridor_mask(u_s.shape, 0.0))
print("    静档维持 L2 残差 %.2e（排除走廊 %.2e）" % (res_s, res_s_ex))
check("N4", res_s < 1e-10 and res_s_ex < 1e-10,
      "静档相消结构在排除口径下仍精确")

# ======================================================================
# N5 残差地形图（报告级）
# ======================================================================
print()
print("  [N5] 残差地形图（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, u, tag, Xl, Yl in ((axes[0], u_c, "粗档 dx=0.005", XG_save, YG_save),
                               (axes[1], u_f, "细档 dx=0.0025", XG_f, YG_f)):
        th = theta_2d(1.5, 0.2, X=Xl, Y=Yl)
        res = np.abs(u - th)
        res[~_interior(res.shape)] = np.nan
        im = ax.imshow(np.log10(np.maximum(res, 1e-12)).T,
                       origin="lower", extent=[-0.96, 0.96, -0.96, 0.96],
                       cmap="magma", vmin=-7, vmax=-1)
        ax.plot(0.3, 0, "c+", ms=14, mew=2)
        ax.annotate("移动原点", (0.3, 0), textcoords="offset points",
                    xytext=(6, 6), color="cyan", fontsize=9)
        circ = plt.Circle((0.3, 0), 1.0, fill=False, color="gray",
                          ls="--", lw=0.8)
        ax.add_patch(circ)
        ax.set_title("%s（log10|u-theta|）" % tag)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    out = "images/p1145_residual_map.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out)
    check("N5", True, "残差地形图已存（报告级）")
except Exception as exc:
    print("    绘图失败（%s），N5 降级为读数报告" % exc)
    check("N5", True, "绘图不可用，地形读数见 N1 峰位报告")

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1145 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1145 号：判据执行完成（N1 至 N5，读数见各段）。")
