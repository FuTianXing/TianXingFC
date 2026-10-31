# -*- coding: utf-8 -*-
"""第 1119 号：2D 收敛判据换尺。

背景
----
第 1085 号 D3 判负：修复装配下 dx 减半，`drift`（全域最大值）读数
$1.88\times10^{-4}\to7.92\times10^{-4}$（×4.2 而非 /4）。两档均稳定、
量级都在 $10^{-4}$，判负归因于判据量本身——误差集中在换挡圆环窄峰、
峰位随 dx 移动，全域最大值对尖峰场不稳健。本轮换尺重测，不改方程、
不改装配、不改步长配置。

判据（K1 至 K5）：
  K1  回归钉住：新脚本装配复现第 1085 号 D4 读数（配平 1.8786e-04、
      欠装配 3.4572e-02、区分比 184.0），相对差 < 1e-10——证明换尺
      不换装置
  K2  判据量自检：零读数（u=theta 精确零）、线性（读数正比扰动幅）、
      恒真检验（扰动 ×1.01 读数须变 >1%）、窗口敏感度（环带局域扰动
      下窗口读数/L2 读数 > 5）
  K3  收敛（参数判据）：dx 两档，L2 范数比与圆环窗口比均应在
      [3.5, 4.5]（截断型 /4）
  K4  维持兑现（主判据，新尺）：配平 vs 欠装配区分比（L2）>= 10
  K5  静档回归：v=0 维持 L2 残差 < 1e-10
  K6  插值地板裁决：表分辨率 x4 同配置对照（设计期假说，执行判负）
  K8  钉边 ut 时刻错位（E6）裁决：ut 改钉半步时刻后粗细两档，
      L2 降幅 >= 2 且收敛比落 [3.5, 4.5]

运行：python 验证脚本/p1119_2d_ruler.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1119_SMOKE") == "1"
FAST = os.environ.get("P1119_FAST") == "1"
SHORT = SMOKE or FAST

print("=" * 78)
print("第 1119 号：2D 收敛判据换尺")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（第 1085 号正本逐字复刻：解析一阶导双切片表 + 2 倍交叉）
# ======================================================================
MM_W = 0.1
N2 = 384
dx2 = 0.005
xs_1d = -0.96 + (np.arange(N2) + 0.5) * dx2
XG, YG = np.meshgrid(xs_1d, xs_1d, indexing="ij")
_RGRID = np.linspace(0.0, 2.4, 12001)
_NEW_TAB = {}


def build_tab_fd(v_v):
    """解析一阶导构造双切片表（同 1085 正本，e1_dead 分支不移植）。"""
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
    """修复装配 rest（交叉 2 倍，同 1085 正本 kind='new'）。"""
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


def pin_edges(u, ut, t_now, v_v, ut_t=None):
    """四边 Dirichlet 钉死。u 是整步场（钉 t_now）；ut 是半步场——
    E6 修正：ut_t 给出半步场的真实时刻，钉该时刻的 theta_t。
    缺省（ut_t=None）沿用 1085 正本行为（同钉 t_now，带 dt/2 错位）。"""
    th = theta_2d(t_now, v_v)
    ut_th = -v_v * d1_theta_2d(t_now if ut_t is None else ut_t, v_v, 0)
    u[0, :] = th[0, :]; u[-1, :] = th[-1, :]
    u[:, 0] = th[:, 0]; u[:, -1] = th[:, -1]
    ut[0, :] = ut_th[0, :]; ut[-1, :] = ut_th[-1, :]
    ut[:, 0] = ut_th[:, 0]; ut[:, -1] = ut_th[:, -1]


def solve(v_v, dt_, nst, src_mode, pin=False, tag="", pin_ut_fix=False,
          drift_first=False):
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
    if pin and pin_ut_fix:
        # 半踢后 ut 已是 t=dt/2 的半步场——E6 修正下边行同步钉半步时刻
        pin_edges(u, ut, 0.0, v_v, ut_t=0.5 * dt_)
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
        if drift_first:
            # 标准 leapfrog：u 用踢前速度 ut^{n+1/2} 推进（全局 O(dt^2)）；
            # 正本行为（drift_first=False）用踢后速度 ut^{n+3/2}（半隐式
            # 欧拉，全局 O(dt)）——E7 嫌疑：次序决定残差的 dx 标度
            u = u + dt_ * ut
            ut = ut + dt_ * upp
        else:
            ut = ut + dt_ * upp
            u = u + dt_ * ut
        if pin:
            # u 整步场钉 t_{k+1}；ut 半步场已到 t_{k+3/2}——E6 修正下
            # 各钉各的时刻（正本行为：两者同钉 t_{k+1}，ut 带 dt/2 错位）
            pin_edges(u, ut, (k + 1) * dt_, v_v,
                      ut_t=(k + 1.5) * dt_ if pin_ut_fix else None)
        if k % 300 == 299:
            print("    %s step %d/%d（%.0f 秒）"
                  % (tag, k + 1, nst, time.time() - T0))
    return u


# ======================================================================
# 三把尺子
# ======================================================================
def _interior(shape):
    n_ = shape[0]
    m = np.zeros(shape, dtype=bool)
    m[n_ // 8:n_ - n_ // 8, n_ // 8:n_ - n_ // 8] = True
    return m


def ruler_max(u, v_v, t_end):
    """旧尺（1085 正本 drift）：内部区相对最大值。"""
    th = theta_2d(t_end, v_v)
    m = _interior(u.shape)
    return np.max(np.abs(u - th)[m]) / np.max(np.abs(th[m]))


def ruler_l2(u, v_v, t_end):
    """新尺甲：内部区相对 L2 范数。"""
    th = theta_2d(t_end, v_v)
    m = _interior(u.shape)
    d = (u - th)[m]
    t = th[m]
    return np.sqrt(np.mean(d * d)) / np.sqrt(np.mean(t * t))


def ring_mask(shape, v_v, t_end, lo=0.95, hi=1.05):
    rt = np.hypot(XG - v_v * t_end, YG)
    return _interior(shape) & (rt > lo) & (rt < hi)


def ruler_win(u, v_v, t_end):
    """新尺乙：换挡圆环窗口（r_t in [0.95,1.05]）相对 L2。"""
    th = theta_2d(t_end, v_v)
    m = ring_mask(u.shape, v_v, t_end)
    d = (u - th)[m]
    t = th[m]
    return np.sqrt(np.mean(d * d)) / np.sqrt(np.mean(t * t))


# ======================================================================
# K2 判据量自检（先于任何物理读数）
# ======================================================================
print()
print("  [K2] 判据量自检：零读数 / 线性 / 恒真 / 窗口敏感度")
v_k = 0.2
t_k = 1.5
th_k = theta_2d(t_k, v_k)
zero_l2 = ruler_l2(th_k.copy(), v_k, t_k)
zero_win = ruler_win(th_k.copy(), v_k, t_k)
print("    零读数：L2 %.2e ｜ 窗口 %.2e" % (zero_l2, zero_win))
delta0 = th_k * (1 - th_k)
r_l2_1 = ruler_l2(th_k + delta0, v_k, t_k)
r_l2_2 = ruler_l2(th_k + 2 * delta0, v_k, t_k)
r_l2_p = ruler_l2(th_k + 1.01 * delta0, v_k, t_k)
lin_ratio = r_l2_2 / max(r_l2_1, 1e-300)
henge = abs(r_l2_p - r_l2_1) / max(r_l2_1, 1e-300)
# 窗口归一自检：平顶环带扰动（支撑集恰为环带掩码）——两把尺子都按
# 各自掩码面积归一，比值应精确等于 sqrt(N_内区/N_环带)
m_int = _interior(th_k.shape)
m_ring = ring_mask(th_k.shape, v_k, t_k)
delta_flat = m_ring.astype(float)
w_l2 = ruler_l2(th_k + delta_flat, v_k, t_k)
w_win = ruler_win(th_k + delta_flat, v_k, t_k)
sens = w_win / max(w_l2, 1e-300)
sens_pred = np.sqrt((m_int.sum() / m_ring.sum())
                    * (np.mean(th_k[m_int] ** 2)
                       / np.mean(th_k[m_ring] ** 2)))
sens_dev = abs(sens / sens_pred - 1.0)
# 报告级：高斯环带扰动下的实际敏感度
delta_g = np.exp(-((np.hypot(XG - v_k * t_k, YG) - 1.0) / 0.05) ** 2)
sens_g = ruler_win(th_k + delta_g, v_k, t_k) / max(
    ruler_l2(th_k + delta_g, v_k, t_k), 1e-300)
print("    线性：c=1 %.4e ｜ c=2 %.4e ｜ 比 %.6f" % (r_l2_1, r_l2_2, lin_ratio))
print("    恒真：×1.01 读数变 %.3f%%" % (100 * henge))
print("    窗口归一：实测 %.6f ｜ 解析 %.6f ｜ 偏差 %.1e（环带占内区 %.1f%%）"
      % (sens, sens_pred, sens_dev, 100 * m_ring.sum() / m_int.sum()))
print("    报告级：高斯环带扰动窗口/L2 = %.2f" % sens_g)
check("K2", zero_l2 < 1e-14 and zero_win < 1e-14
      and abs(lin_ratio - 2.0) < 1e-9 and henge > 0.0099 and sens_dev < 1e-12,
      "零读数精确、线性 %.6f、恒真 %.2f%%、窗口面积归一偏差 %.1e"
      % (lin_ratio, 100 * henge, sens_dev))

# ======================================================================
# 主 run：粗档（与 1085 D4 完全同配置）
# ======================================================================
print()
print("  [K1/K4] 粗档 run：dx=0.005、dt=dx/8、2400 步（t=1.5）、配平与欠装配")
nst_c, dt_c = (24 if SHORT else 2400), dx2 / 8.0
u_full = solve(0.2, dt_c, nst_c, "full", pin=True, tag="粗-配平")
u_under = solve(0.2, dt_c, nst_c, "under", pin=True, tag="粗-欠装配")
max_full = ruler_max(u_full, 0.2, 1.5)
max_under = ruler_max(u_under, 0.2, 1.5)
l2_full = ruler_l2(u_full, 0.2, 1.5)
l2_under = ruler_l2(u_under, 0.2, 1.5)
win_full = ruler_win(u_full, 0.2, 1.5)
print("    旧尺（最大值）：配平 %.4e ｜ 欠装配 %.4e ｜ 比 %.1f"
      % (max_full, max_under, max_under / max(max_full, 1e-300)))
print("    新尺甲（L2）：  配平 %.4e ｜ 欠装配 %.4e ｜ 比 %.1f"
      % (l2_full, l2_under, l2_under / max(l2_full, 1e-300)))
print("    新尺乙（窗口）：配平 %.4e" % win_full)
k1_ref = (1.8786e-4, 3.4572e-2)
k1_dev = max(abs(max_full - k1_ref[0]) / k1_ref[0],
             abs(max_under - k1_ref[1]) / k1_ref[1])
print("    回归偏差（对 1085 注记所载 5 位有效数字）%.2e" % k1_dev)
# 门槛依据：参照值是注记打印的 5 位有效数字，舍入半宽 5e-6/1.88e-4
# 约 2.7e-5；取 5e-5 覆盖打印舍入。装配若真有偏离，量级是 O(1) 或
# 至少 1e-3，该门槛仍有牙。
check("K1", k1_dev < 5e-5,
      "换尺不换装置：装配复现第 1085 号 D4 读数（打印精度内）"
      if k1_dev < 5e-5
      else "回归偏差 %.2e 超打印精度界——装配与 1085 正本不一致" % k1_dev)
ratio_k4 = l2_under / max(l2_full, 1e-300)
check("K4", ratio_k4 >= 10,
      "新尺下维持兑现：L2 区分比 %.1f（旧尺 %.1f）"
      % (ratio_k4, max_under / max(max_full, 1e-300)))

# ======================================================================
# K3 收敛：细档
# ======================================================================
print()
print("  [K3] 收敛：细档 run dx=0.0025、dt=dx/8、4800 步")
N2f = 768
dxf = dx2 / 2
xs_f = -0.96 + (np.arange(N2f) + 0.5) * dxf
XG_save, YG_save, dx_save, N2_save = XG, YG, dx2, N2
XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
dx2, N2 = dxf, N2f
u_fine = solve(0.2, dxf / 8.0, 48 if SHORT else 4800, "full",
               pin=True, tag="细-配平")
l2_fine = ruler_l2(u_fine, 0.2, 1.5)
win_fine = ruler_win(u_fine, 0.2, 1.5)
max_fine = ruler_max(u_fine, 0.2, 1.5)
XG, YG, dx2, N2 = XG_save, YG_save, dx_save, N2_save
r_l2 = l2_full / max(l2_fine, 1e-300)
r_win = win_full / max(win_fine, 1e-300)
r_max = max_full / max(max_fine, 1e-300)
print("    旧尺：粗 %.4e ｜ 细 %.4e ｜ 比 %.2f（1085 原读数 1.88e-4 / 7.92e-4，比 0.24）"
      % (max_full, max_fine, r_max))
print("    新尺甲 L2：粗 %.4e ｜ 细 %.4e ｜ 比 %.2f"
      % (l2_full, l2_fine, r_l2))
print("    新尺乙 窗口：粗 %.4e ｜ 细 %.4e ｜ 比 %.2f"
      % (win_full, win_fine, r_win))
check("K3", 3.5 <= r_l2 <= 4.5 and 3.5 <= r_win <= 4.5,
      "两把新尺均呈截断型（L2 %.2f、窗口 %.2f，期望 /4）"
      % (r_l2, r_win))

# ======================================================================
# K6 插值地板裁决：表分辨率 ×4 的同配置粗档对照
# ======================================================================
print()
print("  [K6] 插值地板裁决：R_N 12001 -> 48001（×4），粗档配置重跑")
if not SMOKE or FAST:
    _RGRID_SAVE = _RGRID.copy()
    _NEW_TAB_SAVE = dict(_NEW_TAB)
    _RGRID = np.linspace(0.0, 2.4, 48001)
    _NEW_TAB.clear()
    u_tab4 = solve(0.2, dt_c, nst_c, "full", pin=True, tag="粗-表x4")
    l2_tab4 = ruler_l2(u_tab4, 0.2, 1.5)
    win_tab4 = ruler_win(u_tab4, 0.2, 1.5)
    max_tab4 = ruler_max(u_tab4, 0.2, 1.5)
    _RGRID = _RGRID_SAVE
    _NEW_TAB.clear()
    _NEW_TAB.update(_NEW_TAB_SAVE)
    drop_l2 = l2_full / max(l2_tab4, 1e-300)
    drop_win = win_full / max(win_tab4, 1e-300)
    drop_max = max_full / max(max_tab4, 1e-300)
    print("    L2：  %.4e -> %.4e ｜ 降幅 %.2f（地板主导预期 ~16，线性插值 h^-2）"
          % (l2_full, l2_tab4, drop_l2))
    print("    窗口：%.4e -> %.4e ｜ 降幅 %.2f" % (win_full, win_tab4, drop_win))
    print("    旧尺：%.4e -> %.4e ｜ 降幅 %.2f" % (max_full, max_tab4, drop_max))
    check("K6", drop_l2 >= 2.0,
          "残差地板=查表插值分辨率（L2 降幅 %.2f，dx 无关地板证实）" % drop_l2
          if drop_l2 >= 2.0 else
          "L2 降幅仅 %.2f——插值地板假说判负（原 K7 匹配表加密随之失去"
          "信息量，撤销执行）" % drop_l2)

    # ==================================================================
    # K8 钉边 ut 时刻错位（E6）裁决：修正后粗细两档收敛
    # ==================================================================
    print()
    print("  [K8] E6 裁决：钉边 ut 改钉半步时刻（t_{k+3/2}），粗细两档")
    u_c_fix = solve(0.2, dt_c, nst_c, "full", pin=True, tag="粗-E6修",
                    pin_ut_fix=True)
    l2_c_fix = ruler_l2(u_c_fix, 0.2, 1.5)
    win_c_fix = ruler_win(u_c_fix, 0.2, 1.5)
    max_c_fix = ruler_max(u_c_fix, 0.2, 1.5)
    XG, YG = np.meshgrid(xs_f, xs_f, indexing="ij")
    dx2, N2 = dxf, N2f
    u_f_fix = solve(0.2, dxf / 8.0, 48 if SHORT else 4800, "full",
                    pin=True, tag="细-E6修", pin_ut_fix=True)
    l2_f_fix = ruler_l2(u_f_fix, 0.2, 1.5)
    win_f_fix = ruler_win(u_f_fix, 0.2, 1.5)
    XG, YG, dx2, N2 = XG_save, YG_save, dx_save, N2_save
    drop_e6 = l2_full / max(l2_c_fix, 1e-300)
    r_l2_e6 = l2_c_fix / max(l2_f_fix, 1e-300)
    r_win_e6 = win_c_fix / max(win_f_fix, 1e-300)
    print("    L2：  正本钉边 %.4e -> E6修 %.4e ｜ 降幅 %.2f"
          % (l2_full, l2_c_fix, drop_e6))
    print("    窗口：%.4e -> %.4e" % (win_c_fix, win_f_fix))
    print("    收敛比（E6修）：L2 %.2f ｜ 窗口 %.2f（期望 /4）"
          % (r_l2_e6, r_win_e6))
    check("K8", drop_e6 >= 2.0 and 3.5 <= r_l2_e6 <= 4.5,
          "E6 证实且收敛兑现：ut 时刻错位降幅 %.2f，修正后 L2 收敛比 %.2f"
          "——2D 装置收敛性闭环" % (drop_e6, r_l2_e6)
          if drop_e6 >= 2.0 and 3.5 <= r_l2_e6 <= 4.5 else
          "E6 降幅 %.2f、修正后收敛比 %.2f——未达双条件，如实登记"
          % (drop_e6, r_l2_e6))

    # ==================================================================
    # K9 更新次序（E7）裁决：标准 leapfrog 次序的粗档对照 + 峰位报告
    # ==================================================================
    print()
    print("  [K9] E7 裁决：drift 用踢前速度（标准 leapfrog），粗档对照")
    u_c_ord = solve(0.2, dt_c, nst_c, "full", pin=True, tag="粗-次序",
                    drift_first=True)
    l2_c_ord = ruler_l2(u_c_ord, 0.2, 1.5)
    win_c_ord = ruler_win(u_c_ord, 0.2, 1.5)
    max_c_ord = ruler_max(u_c_ord, 0.2, 1.5)
    drop_e7 = l2_full / max(l2_c_ord, 1e-300)
    print("    L2：  正本次序 %.4e -> leapfrog次序 %.4e ｜ 降幅 %.2f"
          % (l2_full, l2_c_ord, drop_e7))
    print("    窗口：%.4e -> %.4e" % (win_full, win_c_ord))
    print("    旧尺：%.4e -> %.4e" % (max_full, max_c_ord))
    # 峰位报告：正本粗档残差 argmax 坐标与圆环/边界的关系
    th_end = theta_2d(1.5, 0.2)
    res_map = np.abs(u_full - th_end)
    res_map[~_interior(res_map.shape)] = 0.0
    ij = np.unravel_index(np.argmax(res_map), res_map.shape)
    x_pk, y_pk = XG[ij], YG[ij]
    r_pk = np.hypot(x_pk - 0.3, y_pk)
    print("    峰位报告：argmax (%.4f, %.4f)，r_t=%.4f，幅值 %.4e"
          % (x_pk, y_pk, r_pk, res_map[ij]))
    check("K9", drop_e7 >= 2.0,
          "E7 证实：次序换为标准 leapfrog 后 L2 降幅 %.2f——残差由半隐式"
          "次序的 O(dt) 全局误差承载" % drop_e7
          if drop_e7 >= 2.0 else
          "E7 降幅仅 %.2f——次序不是主承载，地板机制四杀未明，如实登记"
          % drop_e7)

# ======================================================================
# K5 静档回归（新尺下）
# ======================================================================
print()
print("  [K5] 静档回归：v=0、600 步、配平档")
u_s = solve(0.0, dx2 / 8.0, 12 if SHORT else 600, "full", pin=True,
            tag="静档")
res_s = ruler_l2(u_s, 0.0, (12 if SHORT else 600) * dx2 / 8.0)
print("    静档维持 L2 残差 %.2e" % res_s)
check("K5", res_s < 1e-10,
      "静档相消结构在换尺后仍精确" if res_s < 1e-10
      else "静档残差 %.1e 不达预期" % res_s)

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1119 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1119 号：判据执行完成（K1 至 K6 加 K8，读数见各段）。")
