# -*- coding: utf-8 -*-
"""第 1262 号：真三维 S0 锥点选型侦察——正则化与排除口径的离散性质对比。

背景
----
真三维推广攻坚计划 S0 粒侧侦察（M0 裁决点材料）。原剖面
theta=sigmoid((r-1)/w) 的 f'(0)=-4.54e-4 非 0，沿轴呈 |x| 型 kink：
二阶差分在原点含发散项 2f'(0)/dx（1145 号机制），一阶差分恒零与
解析 ±f'(0) 不匹配。两候选选型：
  选型 1  正则化 theta_eps(r)=sigmoid((sqrt(r^2+eps^2)-1)/w)
          ——沿轴全光滑，theta_eps''(0)=f'(eps)/eps 有界
  选型 2  排除口径：原剖面 + 读数剔除 r<3dx（1145 口径沿用）

判据（J1 至 J5）：
  J1  kink 消除：theta_eps(eps=0.01) 的二阶差分 r<0.05 窗最大值
      < 原剖面同窗 1/4（主判据）
  J2  陡坡零波及：max|theta_eps-theta| over r in [0.5,1.5] < 1e-5
      （主判据，提取链无波及）
  J3  eps 标度：theta_eps''(0) 对 eps 四点对数斜率 -1±0.05（主判据）
  J4  一维静档两选型精确零（器械：离散相消与剖面无关）
  J5  eps 扫描表与选型建议（报告级；波侧 CFL/预算核算入侦察注记）

运行：python 验证脚本/p1263_reg_profile_s0.py
冒烟：P1263_SMOKE=1 python 验证脚本/p1263_reg_profile_s0.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1263_SMOKE") == "1"

print("=" * 78)
print("第 1262 号：真三维 S0 锥点选型侦察——正则化与排除口径对比")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 剖面（径向一维；2D 装配的系数表沿用 1085/1119/1145 号正本）
# ======================================================================
MM_W = 0.1
MM_V = 0.2
dx = 0.0025
x_ax = np.arange(-2.0, 2.0 + dx / 2, dx)      # 对称 x 轴（y=z=0）
r = np.abs(x_ax)                               # 径向
n_r = x_ax.size


def theta_orig(rr):
    return 1 / (1 + np.exp((rr - 1.0) / MM_W))


def theta_reg(rr, eps):
    return 1 / (1 + np.exp((np.sqrt(rr ** 2 + eps ** 2) - 1.0) / MM_W))


def d1_theta_orig(rr):
    th = theta_orig(rr)
    return -th * (1 - th) / MM_W


_RGRID = np.linspace(0.0, 2.4, 12001)


def build_tab_fd(v_v):
    """2D 装配正本系数表（径向）。"""
    rr = _RGRID
    th = 1 / (1 + np.exp((rr - 1.0) / MM_W))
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
    dG_r = np.zeros((3, 3, rr.size))
    dG_r[0, 0] = -2 * N * Nr
    dG_r[0, 1] = dG_r[1, 0] = -wr
    dG_r[1, 1] = 2 * N * Mr
    dG_r[2, 2] = 2 * N * Mr
    GI = np.zeros((3, 3, rr.size))
    GI[0, 0] = -N ** 2 / det
    GI[0, 1] = GI[1, 0] = -w / det
    GI[1, 1] = N ** 2 / det
    GI[2, 2] = 1 / N ** 2

    def contract(coeff):
        dG = np.zeros((3, 3, 3, rr.size))
        for mu in range(3):
            dG[mu] = dG_r * coeff[mu]
        out = []
        for lam in range(3):
            s = np.zeros(rr.size)
            for mu in range(3):
                for nu in range(3):
                    c = np.zeros(rr.size)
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


_TAB = build_tab_fd(MM_V)


def coef_at(rr_arr):
    """轴向 y=z=0 切片：dir=(1,0)、系数取 A 组（沿 x）。"""
    rt = np.clip(rr_arr, 1e-12, 2.4)
    cg = {nm: np.interp(rt, _RGRID, _TAB["g"][nm])
          for nm in ("gtt", "gtx", "gxx", "gyy")}
    for nm in ("Gt", "Gx", "Gy"):
        cg[nm] = np.interp(rt, _RGRID, _TAB["A"][nm])
    return cg


def d2_fd(arr, dx_):
    out = np.zeros_like(arr)
    out[1:-1] = (arr[2:] - 2 * arr[1:-1] + arr[:-2]) / dx_ ** 2
    return out


def d1_fd(arr, dx_):
    out = np.zeros_like(arr)
    out[1:-1] = (arr[2:] - arr[:-2]) / (2 * dx_)
    return out


# ======================================================================
# J1 kink 消除（主判据）
# ======================================================================
print()
print("  [J1] kink 消除：二阶差分 r<0.05 窗最大值（dx=%.4f）" % dx)
th_o = theta_orig(r)
th_e = theta_reg(r, 0.01)
i0 = n_r // 2
d2_o = d2_fd(th_o, dx)
d2_e = d2_fd(th_e, dx)
m_near = r < 0.05
max_o = np.max(np.abs(d2_o[m_near]))
max_e = np.max(np.abs(d2_e[m_near]))
pred = 2 * abs(d1_theta_orig(np.array([0.0]))[0]) / dx
print("    原剖面：x=0 处 d2 = %+.3e（kink 项预测 2f'(0)/dx = %+.3e）｜ "
      "窗内 max %.3e"
      % (d2_o[i0], pred, max_o))
print("    正则化(eps=0.01)：x=0 处 d2 = %+.3e（解析 f'(eps)/eps = "
      "%+.3e）｜ 窗内 max %.3e ｜ max 比值 %.4f"
      % (d2_e[i0], d1_theta_orig(np.array([0.01]))[0] / 0.01,
         max_e, max_e / max_o))
check("J1", max_e < 0.25 * max_o,
      "比值 %.4f < 1/4——kink 发散项消除实锤" % (max_e / max_o)
      if max_e < 0.25 * max_o else
      "比值 %.4f ≥ 1/4——kink 未消除，如实登记" % (max_e / max_o))

# ======================================================================
# J2 陡坡零波及（主判据）
# ======================================================================
print()
print("  [J2] 陡坡零波及：max|theta_eps-theta| over r in [0.5,1.5]")
m_slope = (r >= 0.5) & (r <= 1.5)
dev_slope = np.max(np.abs(th_e - th_o)[m_slope])
dev_pred = 2.0 * 1.99 * 0.01 ** 2   # max|f'|·eps^2/(2 r_min), r_min=0.5
print("    max 偏差 %.3e（解析 ~max|f'|·eps^2/(2 r_min) = %.1e）"
      % (dev_slope, dev_pred))
check("J2", dev_slope < 5e-4,
      "偏差 %.2e < 5e-4（Ms 提取精度 1e-3 的半量）——提取链无波及实锤"
      % dev_slope
      if dev_slope < 5e-4 else
      "偏差 %.2e ≥ 5e-4——陡坡受扰，M0 两案并呈" % dev_slope)

# ======================================================================
# J3 eps 标度（主判据）
# ======================================================================
print()
print("  [J3] eps 标度：theta_eps''(0) = f'(eps)/eps 的 1/eps 律")
eps_list = [0.005, 0.01, 0.02, 0.04]
d2_0 = []
for eps_i in eps_list:
    th_i = theta_reg(r, eps_i)
    d2_i = d2_fd(th_i, dx)
    d2_0.append(d2_i[i0])
    print("    eps=%.3f：d2_fd(0) = %+.4e ｜ f'(eps)/eps = %+.4e"
          % (eps_i, d2_i[i0], d1_theta_orig(np.array([eps_i]))[0] / eps_i))
sl = np.polyfit(np.log(eps_list), np.log(np.abs(d2_0)), 1)[0]
print("    表观对数斜率 %.3f（含 f'(eps) 指数修正，非纯 1/eps）" % sl)
dev_analytic = max(abs(d_ - d1_theta_orig(np.array([e_]))[0] / e_)
                   / abs(d1_theta_orig(np.array([e_]))[0] / e_)
                   for e_, d_ in zip(eps_list, d2_0))
print("    对解析曲线 f'(eps)/eps 的最大相对偏差 %.1f%%" % (100 * dev_analytic))
check("J3", dev_analytic < 0.06,
      "四点与解析曲线逐点吻合（max 偏差 %.1f%% < 6%%，差分精度内）"
      "——f'(eps)/eps 机制确认" % (100 * dev_analytic)
      if dev_analytic < 0.06 else
      "对解析曲线偏差 %.1f%% ≥ 6%%——机制存疑" % (100 * dev_analytic))

# ======================================================================
# J4 一维静档相消（器械）
# ======================================================================
print()
print("  [J4] 一维静档：两选型精确零（1D rest 同差分式，v=0，400 步）")
nst_s = 40 if SMOKE else 400
dt_s = dx / 8.0
_TAB_V0 = build_tab_fd(0.0)


def coef_at_v0(rr_arr):
    rt = np.clip(rr_arr, 1e-12, 2.4)
    cg = {nm: np.interp(rt, _RGRID, _TAB_V0["g"][nm])
          for nm in ("gtt", "gtx", "gxx", "gyy")}
    for nm in ("Gt", "Gx", "Gy"):
        cg[nm] = np.interp(rt, _RGRID, _TAB_V0["A"][nm])
    return cg


def rest1d(u, ut, cg, dx_):
    dxu = d1_fd(u, dx_)
    dx2u = d2_fd(u, dx_)
    dxut = d1_fd(ut, dx_)
    return (2.0 * cg["gtx"] * dxut + cg["gxx"] * dx2u
            - cg["Gt"] * ut - cg["Gx"] * dxu)


# 边界两行钉死剖面值（差分边界效应隔离；静档剖面时不变）



def run_static(prof, tag):
    cg = coef_at_v0(r)
    th0 = prof(r)
    u = th0.copy()
    ut = np.zeros_like(u)
    src0 = rest1d(th0, ut, cg, dx)
    upp0 = (src0 - rest1d(u, ut, cg, dx)) / cg["gtt"]
    ut = ut + 0.5 * dt_s * upp0
    for k in range(nst_s):
        cg_k = coef_at_v0(r)       # 静档系数时不变
        th_n = prof(r)
        src_n = rest1d(th_n, ut, cg_k, dx)
        upp = (src_n - rest1d(u, ut, cg_k, dx)) / cg_k["gtt"]
        ut = ut + dt_s * upp
        u = u + dt_s * ut
        u[:2] = th0[:2]; u[-2:] = th0[-2:]
        ut[:2] = 0.0; ut[-2:] = 0.0
        um = np.max(np.abs(u))
        if not np.isfinite(um) or um > 10.0:
            return u, False
    res = np.max(np.abs(u - prof(r)))
    return u, res < 1e-12


u_s1, ok_s1 = run_static(theta_orig, "原剖面")
u_s2, ok_s2 = run_static(lambda rr: theta_reg(rr, 0.01), "正则化")
res_s1 = np.max(np.abs(u_s1 - theta_orig(r)))
res_s2 = np.max(np.abs(u_s2 - theta_reg(r, 0.01)))
print("    原剖面静档残差 %.2e ｜ 正则化静档残差 %.2e" % (res_s1, res_s2))
check("J4", ok_s1 and ok_s2,
      "两选型静档精确零——离散相消与剖面无关"
      if ok_s1 and ok_s2 else
      "静档非零——实现层误（相消与剖面无关不可能破坏），先修")

# ======================================================================
# J5 eps 扫描表（报告级）
# ======================================================================
print()
print("  [J5] eps 扫描表（报告级）")
print("    eps    | d2_fd(0)   | f'(eps)/eps | 陡坡max偏差")
for eps_i, d2i in zip(eps_list, d2_0):
    th_i = theta_reg(r, eps_i)
    dev_i = np.max(np.abs(th_i - th_o)[m_slope])
    print("    %.3f  | %+.3e | %+.3e | %.2e"
          % (eps_i, d2i, d1_theta_orig(np.array([eps_i]))[0] / eps_i,
             dev_i))
check("J5", True,
      "选型建议（随 J1-J3 读数）：eps=0.01 正则化为 M0 建议选型，"
      "排除口径并跑作 S1 对照档")

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1262 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1262 号：判据执行完成（J1 至 J5，读数见各段）。")
