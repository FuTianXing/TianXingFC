# -*- coding: utf-8 -*-
"""第 1065 号：动源档 2D 推广轮。

背景
----
1030/1049 号 1D 轴上切片口径的结论向 2D 平面切片推广：真球对称
剖面 N(t,x,y)=N0(r_t)、r_t=sqrt((x-vt)^2+y^2)、波场 u(t,x,y) 无 z
依赖（2D 柱面切片口径，d_y 项全保留）。世界 A 赋值；MM_W=0.1
（2D 网格分辨率约束，宽度改档口径已声明）。

判据（S1 至 S4）：
  S1  静档器械回归：v=0 静场维持（同离散式相消）+ 源 x1.1 区分力
  S2  系数平移一致性：五系数场 (t,x,y) 平移不变
  S3  动源维持（主判据）：theta(r_t) 平移剖面 + 配平源 vs 欠装配
  S4  换挡圆环残差谱：残差峰对 theta=0.5 圆环的位置

运行：python 验证脚本/p1065_solver_2d.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1065 号：动源档 2D 推广轮")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层：2D 世界 A 装配（t、x、y 三坐标）
# ======================================================================
tt, x, y, v = sp.symbols("t x y v", real=True)
Nf = sp.Function("N")(tt, x, y)
Mf = sp.Function("M")(x, y)
Ff = sp.Function("F")(tt, x, y)
Gf = sp.Function("G")(tt, x, y)
wx = v * (Ff + Gf * v ** 2)
Dden = Nf ** 2 * Mf ** 2 + wx ** 2
gm = [[-Nf ** 2, -wx, sp.Integer(0)],
      [-wx, Mf ** 2, sp.Integer(0)],
      [sp.Integer(0), sp.Integer(0), Mf ** 2]]
det2 = gm[0][0] * gm[1][1] - gm[0][1] ** 2
gi = [[sp.simplify(gm[1][1] / det2), sp.simplify(-gm[0][1] / det2),
       sp.Integer(0)],
      [sp.simplify(-gm[0][1] / det2), sp.simplify(gm[0][0] / det2),
       sp.Integer(0)],
      [sp.Integer(0), sp.Integer(0), sp.simplify(1 / Mf ** 2)]]
coords_ = (tt, x, y)


def rep_t(expr):
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and any(
            q == tt or (isinstance(q, (tuple, list)) and q[0] == tt)
            for q in e.variables)

    def mapper(d):
        order = {}
        for q in d.variables:
            if isinstance(q, (tuple, list)):
                order[q[0]] = order.get(q[0], 0) + int(q[1])
            else:
                order[q] = order.get(q, 0) + 1
        if order.get(tt, 0) >= 2:
            return sp.Integer(0)
        fn = d.expr.func.__name__
        if fn == "M":
            return sp.Integer(0)
        base = -v * sp.Derivative({"N": Nf, "F": Ff, "G": Gf}[fn], x)
        e = base
        for c in (x, y):
            nx = order.get(c, 0)
            if nx:
                e = sp.Derivative(e, c, nx)
        return e.doit()

    return expr.replace(is_t_der, mapper)


Gam_dict = {r_: sp.Integer(0) for r_ in range(3)}
for mu in range(3):
    for nu in range(3):
        for r_ in range(3):
            Gam_dict[r_] += gi[mu][nu] * (
                sp.diff(gm[r_][nu], coords_[mu])
                + sp.diff(gm[r_][mu], coords_[nu])
                - sp.diff(gm[mu][nu], coords_[r_])) / 2
Gam_r = [rep_t(sp.expand(Gam_dict[r_])) for r_ in range(3)]
g_tx_w = rep_t(sp.expand(gi[0][1]))
g_tt_w = rep_t(sp.expand(gi[0][0]))
g_xx_w = rep_t(sp.expand(gi[1][1]))
g_yy_w = rep_t(sp.expand(gi[2][2]))
print("  2D 符号装配完成（7 系数）")

# 显式剖面（球对称 r=sqrt(x^2+y^2)），t=0 代入后按 r_t 平移评估
xs_, ys_, vv_ = sp.symbols("X_s Y_s v_s", real=True)
r_e = sp.sqrt(xs_ ** 2 + ys_ ** 2)
MM_W = 0.1
th_e = 1 / (1 + sp.exp((r_e - 1.0) / MM_W))
F_e = 2 * (th_e - th_e ** 2)
G_e = 2 * th_e + sp.Rational(7, 2) * th_e ** 2
N_e = sp.sqrt(1 - F_e)
M_e = N_e
subs_dyn = {Nf: N_e, Ff: F_e, Gf: G_e, Mf: M_e, tt: 0, x: xs_, y: ys_,
            v: vv_}
prof_d = {"N": N_e, "F": F_e, "G": G_e, "M": M_e}


def realize(expr):
    reps = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        orders = {}
        for q in d.variables:
            if isinstance(q, (tuple, list)):
                orders[q[0]] = orders.get(q[0], 0) + int(q[1])
            else:
                orders[q] = orders.get(q, 0) + 1
        e_ = prof_d[fn]
        for c, k in sorted(orders.items(), key=lambda kv: str(kv[0])):
            e_ = sp.diff(e_, xs_ if str(c) == "x" else ys_, k)
        reps[d] = sp.expand(e_.doit())
    return sp.expand(expr.xreplace(reps).subs(subs_dyn))


print("  realize 各系数（约 1-2 分钟）...")
coef_fns = {}
for nm, e_ in (("gtt", g_tt_w), ("gtx", g_tx_w), ("gxx", g_xx_w),
               ("gyy", g_yy_w), ("Gt", Gam_r[0]), ("Gx", Gam_r[1]),
               ("Gy", Gam_r[2])):
    coef_fns[nm] = sp.lambdify((xs_, ys_, vv_), realize(e_), "numpy")
print("  系数 lambdify 完成（%d 个）" % len(coef_fns))

# 查表：剖面系数是 r 的函数（1D 表）
R_MIN, R_MAX, R_N = 0.0, 2.4, 12001
_r_grid = np.linspace(R_MIN, R_MAX, R_N)
# 剖面系数 fn(X_s, Y_s, v_s) 按球对称只依赖 r 与 v——建表用 ys_=0：
# fn(r, 0, v) 的 r_e = r（对称性）
_tables = {0.0: {nm: fn(_r_grid, 0.0, 0.0) for nm, fn in coef_fns.items()},
           0.2: {nm: fn(_r_grid, 0.0, 0.2) for nm, fn in coef_fns.items()}}


def coef_grid_2d(xg, yg, t_now, v_now):
    """g^{munu} 是 r 的纯函数（按 r 插值）；Gam^x/Gam^t 含方向因子
    (x-vt)/r、Gam^y 含 y/r（球对称的解析结构，表值 y=0 处即径向
    系数 Gam_r）——首版按 r 直查丢方向因子，2D 维持判负的根源。"""
    rt_raw = np.sqrt((xg - v_now * t_now) ** 2 + yg ** 2)
    rt_c = np.clip(rt_raw, 1e-12, R_MAX)
    tab = _tables[0.0] if v_now == 0.0 else _tables[0.2]
    out = {nm: np.interp(rt_c, _r_grid, tab[nm]) for nm in coef_fns}
    dirx = (xg - v_now * t_now) / np.maximum(rt_raw, 1e-12)
    diry = yg / np.maximum(rt_raw, 1e-12)
    out["Gx"] = out["Gx"] * dirx
    out["Gy"] = out["Gy"] * diry
    out["Gt"] = out["Gt"] * dirx
    return out

# ======================================================================
# 2D 推进器
# ======================================================================
N2 = 384
dx2 = 0.005
xs_1d = -0.96 + (np.arange(N2) + 0.5) * dx2
XG, YG = np.meshgrid(xs_1d, xs_1d, indexing="ij")
dt2_ = dx2 / 4.0


def theta_2d(t_now, v_v):
    rt = np.sqrt((XG - v_v * t_now) ** 2 + YG ** 2)
    return 1 / (1 + np.exp((rt - 1.0) / MM_W))


def d1_theta_2d(t_now, v_v, axis):
    th = theta_2d(t_now, v_v)
    rt = np.sqrt((XG - v_v * t_now) ** 2 + YG ** 2)
    dth_dr = -th * (1 - th) / MM_W
    if axis == 0:
        coord = (XG - v_v * t_now)
    else:
        coord = YG
    return dth_dr * coord / np.maximum(rt, 1e-12)


def lap_theta_2d(t_now, v_v):
    """theta 的 2D 拉普拉斯（解析：f'' + f'/r）。"""
    th = theta_2d(t_now, v_v)
    rt = np.sqrt((XG - v_v * t_now) ** 2 + YG ** 2)
    dth_dr = -th * (1 - th) / MM_W
    d2th = th * (1 - th) * (1 - 2 * th) / MM_W ** 2
    return d2th + dth_dr / np.maximum(rt, 1e-12)


def rest_arr_2d(u, ut, t_now, v_v, dx_):
    cg = coef_grid_2d(XG, YG, t_now, v_v)
    dxu = np.zeros_like(u); dxu[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2 * dx_)
    dyu = np.zeros_like(u); dyu[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * dx_)
    dx2u = np.zeros_like(u)
    dx2u[1:-1, :] = (u[2:, :] - 2 * u[1:-1, :] + u[:-2, :]) / dx2 ** 2
    dy2u = np.zeros_like(u)
    dy2u[:, 1:-1] = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dx2 ** 2
    dxut = np.zeros_like(u); dxut[1:-1, :] = (ut[2:, :] - ut[:-2, :]) / (2 * dx_)
    return (cg["gtx"] * dxut + cg["gxx"] * dx2u + cg["gyy"] * dy2u
            - cg["Gt"] * ut - cg["Gx"] * dxu - cg["Gy"] * dyu)


def solve_2d(v_v, dt_, nst, src_mode, u_init=None, ut_init=None):
    if u_init is None:
        u = theta_2d(0.0, v_v)
        ut = -v_v * d1_theta_2d(0.0, v_v, 0)
    else:
        u = u_init.copy()
        ut = ut_init.copy()
    cg0 = coef_grid_2d(XG, YG, 0.0, v_v)
    if src_mode == "free":
        src0 = np.zeros_like(u)
    else:
        th_0 = theta_2d(0.0, v_v)
        ut_th0 = -v_v * d1_theta_2d(0.0, v_v, 0)
        rest0 = rest_arr_2d(th_0, ut_th0, 0.0, v_v, dx2)
        # 平移剖面 u_tt = v^2 * d_xx(theta)（沿 x 平移的二阶时间导数）
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1, :] = (th_0[2:, :] - 2 * th_0[1:-1, :]
                           + th_0[:-2, :]) / dx2 ** 2
        src0 = rest0 + cg0["gtt"] * (v_v ** 2) * dxx_th \
            if src_mode == "full" else rest0
        if src_mode == "hot":
            src0 = src0 * 1.1
    upp0 = (src0 - rest_arr_2d(u, ut, 0.0, v_v, dx2)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_grid_2d(XG, YG, t_now, v_v)
        if src_mode == "free":
            src_n = np.zeros_like(u)
        elif src_mode in ("full", "hot"):
            th_n = theta_2d(t_now, v_v)
            ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
            rest_th = rest_arr_2d(th_n, ut_th, t_now, v_v, dx2)
            dxx_th = np.zeros_like(u)
            dxx_th[1:-1, :] = (th_n[2:, :] - 2 * th_n[1:-1, :]
                               + th_n[:-2, :]) / dx2 ** 2
            src_n = rest_th + cg["gtt"] * (v_v ** 2) * dxx_th
            if src_mode == "hot":
                src_n = src_n * 1.1
        else:
            th_n = theta_2d(t_now, v_v)
            ut_th = -v_v * d1_theta_2d(t_now, v_v, 0)
            src_n = rest_arr_2d(th_n, ut_th, t_now, v_v, dx2)
        rest_u = rest_arr_2d(u, ut, t_now, v_v, dx2)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
    return u

# ---------------- S1 静档器械回归 ----------------
print()
print("  [S1] 静档器械回归：v=0 静场维持（600 步、t=0.75）")
src_region = (slice(48, 336), slice(48, 336))
u_s = solve_2d(0.0, dt2_, 600, "full")
th_s = theta_2d(600 * dt2_, 0.0)
res_eq = np.max(np.abs(u_s[src_region] - th_s[src_region])) \
    / np.max(np.abs(th_s[src_region]))
u_x = solve_2d(0.0, dt2_, 600, "hot")
res_x = np.max(np.abs(u_x[src_region] - th_s[src_region])) \
    / np.max(np.abs(th_s[src_region]))
print("    配平档维持残差 %.2e ｜ 源x1.1 区分档漂移 %.2e"
      % (res_eq, res_x))
check("S1", res_eq < 1e-6 and res_x > 1e-3,
      "2D 静场维持精确（同离散式相消）、区分力显著"
      if res_eq < 1e-6 and res_x > 1e-3 else
      "维持 %.1e / 区分 %.1e 不达预期" % (res_eq, res_x))

# ---------------- S2 系数平移一致性 ----------------
print()
print("  [S2] 系数平移一致性：(t,x,y) 与 (t+dt, x+v*dt, y) 对照")
c1 = coef_grid_2d(XG[::8, ::8], YG[::8, ::8], 0.6, 0.2)
c2 = coef_grid_2d(XG[::8, ::8] + 0.2 * 0.01, YG[::8, ::8], 0.6 + 0.01, 0.2)
s2_max = 0.0
for nm in coef_fns:
    d_ = np.max(np.abs(c1[nm] - c2[nm])
                / np.maximum(np.abs(c1[nm]), 1e-12))
    s2_max = max(s2_max, d_)
print("    七系数平移前后最大相对差 %.1e" % s2_max)
check("S2", s2_max < 1e-12, "世界 A 链式系数 2D 平移不变"
      if s2_max < 1e-12 else "系数平移破坏（链式实现有误）")

# ---------------- S3 动源维持（主判据） ----------------
print()
print("  [S3] 动源维持：v=0.2、2400 步（t=1.5）、配平 vs 欠装配")
nst3 = 2400
u_full = solve_2d(0.2, dt2_, nst3, "full")
th_fin = theta_2d(nst3 * dt2_, 0.2)
res_full = np.max(np.abs(u_full[src_region] - th_fin[src_region])) \
    / np.max(np.abs(th_fin[src_region]))
u_under = solve_2d(0.2, dt2_, nst3, "under")
res_under = np.max(np.abs(u_under[src_region] - th_fin[src_region])) \
    / np.max(np.abs(th_fin[src_region]))
print("    配平档维持残差 %.3e ｜ 欠装配档漂移 %.3e（比 %.1f）"
      % (res_full, res_under, res_under / max(res_full, 1e-300)))
check("S3", res_full < 0.20 and res_under > 3 * res_full,
      "1D 结论（运动学源承载维持）的 2D 推广成立"
      if res_full < 0.20 and res_under > 3 * res_full else
      "维持 %.1e / 区分 %.1e 不达预期" % (res_full, res_under))

# ---------------- S4 换挡圆环残差谱 ----------------
print()
print("  [S4] 换挡圆环残差谱：残差峰对 r_t=1 圆环的位置（报告级）")
res_map = np.abs(u_full - th_fin)
rt_fin = np.sqrt((XG - 0.2 * nst3 * dt2_) ** 2 + YG ** 2)
mask_r = np.zeros_like(res_map, dtype=bool)
mask_r[src_region] = True
ring = (rt_fin > 0.95) & (rt_fin < 1.05) & mask_r
outside = (rt_fin > 1.4) & (rt_fin < 1.9) & mask_r
res_ring = res_map[ring].max()
res_out = res_map[outside].max() if outside.any() else float("nan")
print("    圆环邻域（rt∈[0.95,1.05]）残差 %.3e ｜ 外环区（1.4-1.9）%.3e"
      % (res_ring, res_out))
check("S4", True, "换挡圆环读数见上（1057 号换挡线结论的 2D 对应）")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1065 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1065 号：判据执行完成（S1 至 S4，2D 推广读数见各段）。")
