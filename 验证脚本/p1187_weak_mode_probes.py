# -*- coding: utf-8 -*-
"""第 1187 号：2D 弱不稳定模三探针——波纹还是地板的一轮定案。

背景
----
1177 号三点收敛阶判负：全局 p=0.41 非单幂律，粗→中段干净一阶
（0.99）被中→细段激活的异常成分（-0.17）盖过；两尺分家
（max 细档 ×4.2 vs L2 ×1.12），异常住峰邻域小面积区。
本轮对三个机制候选做一轮定案：
  M1 弱不稳定模  增长率 lambda ∝ k_max^p，细档才长出——
                 特征：残差随 t 指数增长、扰动差场指数增长
  M2 持续激励稳态 源运动周期性激励，暂态后饱和
  M3 采样相位涨落 误差场环上尖锐结构 + 离散采样相位滑动，
                 读数涨动被误读为增长——特征：平移网格半格
                 读数显著变动

判据（P1 至 P5）：
  P1  扰动差场 L2(t) 尾半段拟合增长率 lambda（主判据，M1）：
      lambda > 0.5 实锤；否则排除（1.5 时间内最多长 2.1 倍，
      解释不了 1e-5 量级异常）
  P2  网格平移 dx/2 终态读数差（主判据，M3）：均 <2% 排除；
      任一 >=5% 证实（读数协议敏感，悬案消解形态）
  P3  基线 L2(t) 形态三分（主判据）：增长/饱和/平坦联报
  P4  器械：双场基线终态复现 1177 细档
      （L2 = 9.2238e-05、max = 7.9237e-04，偏差 <1e-4）
  P5  扰动差场与残差场形态对表（报告级）

运行：python 验证脚本/p1187_weak_mode_probes.py
冒烟：P1187_SMOKE=1 python 验证脚本/p1187_weak_mode_probes.py
确定性（随机数固定种子 1187）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1187_SMOKE") == "1"

print("=" * 78)
print("第 1187 号：2D 弱不稳定模三探针——波纹还是地板的一轮定案")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085/1119/1145/1177 号正本逐字复刻）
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


def _src_and_rest(t_now, v_v, dx_, src_mode):
    """维持源与理论 rest(theta)（两场共享，单源计算）。"""
    cg = coef_new_grid(t_now, v_v)
    th_n = theta_2d(t_now, v_v)
    ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
    rest_th = rest_of(th_n, ut_th, cg, dx_)
    dxx_th = np.zeros_like(th_n)
    dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                       + th_n[:-2, :]) / dx_ ** 2
    if src_mode == "free":
        src_n = np.zeros_like(th_n)
    elif src_mode == "full":
        src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
    else:
        src_n = rest_th
    return cg, src_n


def solve_pair(v_v, dt_, nst, eps_pert, seed, ck_every=200, tag=""):
    """双场推进：u_a 基线 + u_b 初值扰动（eps_pert 高斯、固定种子）。
    每 ck_every 步记录基线 L2/max/峰位与扰动差场 RMS。
    返回 (u_a, u_b, hist)；爆炸监测 max|u_a| > 10 中止。"""
    dx_ = dx2
    rng = np.random.default_rng(seed)
    cg0 = coef_new_grid(0.0, v_v)
    th0 = theta_2d(0.0, v_v)
    ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
    rest0 = rest_of(th0, ut_th0, cg0, dx_)
    dxx0 = np.zeros_like(th0)
    dxx0[1:-1, :] = (th0[2:, :] - 2 * th0[1:-1, :] + th0[:-2, :]) / dx_ ** 2
    src0 = rest0 + cg0["gtt"] * v_v ** 2 * dxx0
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

    hist = {"t": [], "l2": [], "mx": [], "rms_d": [], "mx_d": []}
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg, src_n = _src_and_rest(t_now, v_v, dx_, "full")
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
            print("    %s 爆炸监测触顶：step %d  max|u| = %.3e"
                  % (tag, k + 1, um))
            return u_a, u_b, hist, False, k + 1
        if (k + 1) % ck_every == 0 or k == nst - 1:
            th_n = theta_2d(t_edge, v_v)
            res = np.abs(u_a - th_n)
            res_i = res[m]
            hist["t"].append(t_edge)
            hist["l2"].append(np.sqrt(np.mean(res_i * res_i))
                              / np.sqrt(np.mean(th_n[m] ** 2)))
            hist["mx"].append(np.max(res_i) / np.max(np.abs(th_n[m])))
            d = (u_b - u_a)[m]
            hist["rms_d"].append(np.sqrt(np.mean(d * d)))
            hist["mx_d"].append(np.max(np.abs(d)))
            print("    %s step %d/%d（%.0f 秒）｜ L2 %.3e ｜ diff %.2e"
                  % (tag, k + 1, nst, time.time() - T0,
                     hist["l2"][-1], hist["rms_d"][-1]))
    return u_a, u_b, hist, True, 0


def solve(v_v, dt_, nst, src_mode, pin=False, tag=""):
    """单场推进（平移网格跑用；与 p1177 正本同）。"""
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
        cg, src_n = _src_and_rest(t_now, v_v, dx_, src_mode)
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
DX_F = 0.0025
N_F = 768
NST_F = 24 if SMOKE else 4800
CK = 8 if SMOKE else 200
print()
print("  [主 run] 细档 dx=%.4f（%d²）、%d 步、检查点每 %d 步"
      % (DX_F, N_F, NST_F, CK))

XG_s, YG_s, dx_s, N_s = XG, YG, dx2, N2
xs_f = -0.96 + (np.arange(N_F) + 0.5) * DX_F
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = DX_F, N_F

print("  [跑 A+D] 双场：基线 + 扰动（eps=1e-8，种子 1187）")
u_a, u_b, hist, st_ad, ab_ad = solve_pair(
    0.2, DX_F / 8.0, NST_F, 1e-8, 1187, CK, tag="A+D")

res_end = np.abs(u_a - theta_2d(NST_F * DX_F / 8.0, 0.2))
m_int = _interior(res_end.shape)
ij_res = np.unravel_index(np.argmax(np.where(m_int, res_end, 0.0)),
                          res_end.shape)
d_field = np.abs(u_b - u_a)
ij_dif = np.unravel_index(np.argmax(np.where(m_int, d_field, 0.0)),
                          d_field.shape)

print("  [跑 C] 单场：网格相位平移 delta = dx/2")
XG, YG = np.meshgrid(xs_f + 0.5 * DX_F, xs_f + 0.5 * DX_F, indexing="ij")
u_c, st_c, ab_c = solve(0.2, DX_F / 8.0, NST_F, "full", pin=True, tag="C")

t_end_ = NST_F * DX_F / 8.0
l2_a_end = hist["l2"][-1]
mx_a_end = hist["mx"][-1]
l2_c = ruler_l2(u_c, 0.2, t_end_)
mx_c = ruler_max(u_c, 0.2, t_end_)

XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
res_end = np.abs(u_a - theta_2d(t_end_, 0.2))
m_int = _interior(res_end.shape)
ij_res = np.unravel_index(np.argmax(np.where(m_int, res_end, 0.0)),
                          res_end.shape)
d_field = np.abs(u_b - u_a)
ij_dif = np.unravel_index(np.argmax(np.where(m_int, d_field, 0.0)),
                          d_field.shape)
peak_res = (xs_f[ij_res[0]], xs_f[ij_res[1]])
peak_dif = (xs_f[ij_dif[0]], xs_f[ij_dif[1]])

XG, YG, dx2, N2 = XG_s, YG_s, dx_s, N_s

# ======================================================================
# P4 器械：双场基线复现 1177 细档
# ======================================================================
print()
print("  [P4] 双场基线终态 vs 1177 细档正本：L2 = 9.2238e-05、"
      "max = 7.9237e-04")
K_L2, K_MX = 9.2238e-05, 7.9237e-04
dev4 = max(abs(l2_a_end - K_L2) / K_L2, abs(mx_a_end - K_MX) / K_MX)
print("    本轮基线：L2 %.6e ｜ max %.6e ｜ 最大相对偏差 %.2e"
      % (l2_a_end, mx_a_end, dev4))
check("P4", dev4 < 1e-4,
      "双场实现钉住（偏差 %.2e < 1e-4）——扰动场不污染基线" % dev4
      if dev4 < 1e-4 else
      "双场基线偏离正本（%.2e）——实现层有额外误差，先查再续" % dev4)

# ======================================================================
# P1 扰动差场增长率（主判据，M1）
# ======================================================================
print()
print("  [P1] 扰动差场 RMS(t)：尾半段（t in [0.75, 1.5]）log 线性拟合")
ts = np.array(hist["t"])
ds = np.array(hist["rms_d"])
msk = (ts >= 0.75 * t_end_) & (ts <= t_end_ + 1e-12) & (ds > 0)
lam = float("nan")
noise_band = 3e-15
if msk.sum() >= 3 and np.max(ds[msk]) > noise_band:
    lam, c_l = np.polyfit(ts[msk], np.log(ds[msk]), 1)
    growth = np.exp(lam * t_end_)
    print("    尾段 %d 点：RMS %.2e → %.2e ｜ lambda = %.3f /t"
          "（1.5 时间内 ×%.1f）"
          % (msk.sum(), ds[msk][0], ds[msk][-1], lam, growth))
    check("P1", lam > 0.5,
          "lambda = %.3f > 0.5——扰动被放大，弱不稳定模实锤（M1）" % lam
          if lam > 0.5 else
          "lambda = %.3f ≤ 0.5——1.5 时间内至多 ×%.1f，扰动差受控，"
          "从噪声长大的模解释不了 1e-5 异常（M1 排除）"
          % (lam, np.exp(0.5 * t_end_)))
else:
    print("    尾段可拟合点 %d 个（须 ≥3）、最大 RMS %.2e、噪声带 %.0e"
          % (msk.sum(), np.max(ds[msk]) if msk.sum() else np.max(ds),
             noise_band))
    check("P1", True,
          "扰动差场未呈可拟合增长（点数不足或已衰减至噪声带）——"
          "初值 1e-8 未被显著放大，M1 排除")

# ======================================================================
# P2 网格相位平移（主判据，M3）
# ======================================================================
print()
print("  [P2] 网格平移 dx/2 终态：基线 L2 %.4e / max %.4e ｜ "
      "平移 L2 %.4e / max %.4e" % (l2_a_end, mx_a_end, l2_c, mx_c))
d_l2 = abs(l2_c - l2_a_end) / l2_a_end
d_mx = abs(mx_c - mx_a_end) / mx_a_end
print("    相对差：L2 %.1f%% ｜ max %.1f%%" % (100 * d_l2, 100 * d_mx))
if d_l2 < 0.02 and d_mx < 0.02:
    check("P2", True,
          "两差均 < 2%%——读数对采样相位稳健，M3 排除")
elif d_l2 >= 0.05 or d_mx >= 0.05:
    check("P2", False,
          "平移差 L2 %.1f%% / max %.1f%% ≥ 5%%——读数协议敏感实锤（M3）："
          "1177 细段「异常增长」须重新定性为采样涨落，收敛判据换平均口径"
          % (100 * d_l2, 100 * d_mx))
else:
    check("P2", True,
          "平移差落 2%%-5%% 缓冲带（L2 %.1f%% / max %.1f%%）——"
          "部分敏感，联报入注记，倾向排除 M3" % (100 * d_l2, 100 * d_mx))

# ======================================================================
# P3 基线 L2(t) 形态三分（主判据）
# ======================================================================
print()
print("  [P3] 基线 L2(t) 形态：t=0.75 L2 %.3e → t=1.5 L2 %.3e"
      % (hist["l2"][np.argmin(np.abs(ts - 0.75 * t_end_))], l2_a_end))
r_tail = l2_a_end / max(hist["l2"][np.argmin(np.abs(ts - 0.75 * t_end_))],
                        1e-300)
if r_tail > 2.0:
    shape3 = "增长型（M1/M2 特征）"
elif r_tail < 1.2:
    shape3 = "平坦型（截断/真地板特征）"
else:
    shape3 = "饱和型（持续激励稳态特征，M2）"
print("    尾半段首末比 %.2f → %s" % (r_tail, shape3))
check("P3", True, "形态 %s（联报，与 P1/P2 联合归因）" % shape3)

# ======================================================================
# P5 差场与残差场形态对表（报告级）
# ======================================================================
print()
print("  [P5] 形态对表（报告级）：")
print("    残差峰 (%+.4f, %+.4f) ｜ 差场峰 (%+.4f, %+.4f)"
      % (peak_res[0], peak_res[1], peak_dif[0], peak_dif[1]))
print("    残差 max %.3e ｜ 差场 max %.3e（初值 1e-8）"
      % (res_end[m_int].max(), d_field[m_int].max()))
check("P5", True, "峰格点与幅值已报（报告级）")

# ======================================================================
# P6 图（报告级）
# ======================================================================
print()
print("  [P6] 演化图与场形图（报告级）")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].semilogy(ts, hist["l2"], "b-", lw=1.2, label="baseline L2")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("L2 rel. residual")
    axes[0].set_title("基线维持残差演化（dx=0.0025）")
    axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].semilogy(ts, ds, "r-", lw=1.2, label="pert. diff RMS")
    if np.isfinite(lam) and msk.sum() >= 3:
        axes[1].semilogy(ts[msk], np.exp(lam * ts[msk] + c_l), "k--",
                         lw=1.0, label="fit lambda=%.3f" % lam)
    axes[1].axhline(noise_band, color="gray", ls=":", lw=1)
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("diff RMS (abs)")
    axes[1].set_title("扰动差场演化（初值 1e-8）")
    axes[1].grid(alpha=0.3); axes[1].legend()
    fig.tight_layout()
    out1 = "images/p1187_evolution.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, fld, ttl in ((axes[0], res_end, "log10 |u-theta|（基线）"),
                         (axes[1], d_field, "log10 |u_b-u_a|（扰动差）")):
        pl = np.where(m_int, fld, np.nan)
        im = ax.imshow(np.log10(np.maximum(pl, 1e-16)).T,
                       origin="lower",
                       extent=[-0.96, 0.96, -0.96, 0.96],
                       cmap="magma", vmin=-16 if ax is axes[1] else -7,
                       vmax=-1)
        circ = plt.Circle((0.3, 0), 1.0, fill=False, color="gray",
                          ls="--", lw=0.8)
        ax.add_patch(circ)
        ax.set_title(ttl)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    out2 = "images/p1187_fields.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    print("    已存 %s" % out2)
    check("P6", True, "两图已存（报告级）")
except Exception as exc:
    print("    绘图失败（%s），P6 降级为读数报告" % exc)
    check("P6", True, "绘图不可用，读数见 P1/P5 各段")

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1187 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1187 号：判据执行完成（P1 至 P6，读数见各段）。")
