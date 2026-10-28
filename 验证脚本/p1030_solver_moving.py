# -*- coding: utf-8 -*-
"""第 1030 号：度规背景波方程求解器第二轮——动源平移档（1D 轴上切片）。

背景
----
985 号静档径向版续接：含时平移背景 N(t,x)=N0(x-vt)（解析延拓剖面，
1D 轴上切片口径，见判据设计）接入推进。世界 A 赋值（度规场
d_t=-v d_x、d_t^2=0）；波场 u 的时间导数是动力学量。962 号判据力
分析预告的「真时域装配」：theta(x-vt) 在完整动源度规波方程中的维持。

判据（S1 至 S4）：
  S1  器械回归：N=M=1 档 u_tt=u_xx 平直波包到达（<1%）
  S2  系数平移一致性：世界 A 装配系数场的平移不变（离散精确）
  S3  静场维持动源版（主判据）：theta(x-vt) + 配平源 s = rest[theta]
      + g^{tt} v^2 theta''（rest 同离散式、u_t 取平移值 -v theta'）
      维持；欠装配对照（缺 g^{tt} v^2 theta'' 运动学项）
  S4  波包穿越读数（报告级，自由传播模式）

运行：python 验证脚本/p1030_solver_moving.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1030 号：度规背景波方程求解器第二轮（动源平移档）")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层：世界 A 装配（1D 轴上切片，t、x 两坐标）
# ======================================================================
tt, x, v = sp.symbols("t x v", real=True)
Nf = sp.Function("N")(tt, x)
Mf = sp.Function("M")(x)
Ff = sp.Function("F")(tt, x)
Gf = sp.Function("G")(tt, x)
w = v * (Ff + Gf * v ** 2)
Dden = Nf ** 2 * Mf ** 2 + w ** 2
gm = [[-Nf ** 2, -w], [-w, Mf ** 2]]
det_ = sp.simplify(gm[0][0] * gm[1][1] - gm[0][1] ** 2)
gi = [[sp.simplify(gm[1][1] / det_), sp.simplify(-gm[0][1] / det_)],
      [sp.simplify(-gm[0][1] / det_), sp.simplify(gm[0][0] / det_)]]
coords_ = (tt, x)


def rep_t(expr):
    """世界 A：d_t N/F/G -> -v d_x；d_t^2 -> 0。"""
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
        nt = order.get(tt, 0)
        fn = d.expr.func.__name__
        if nt >= 2:
            return sp.Integer(0)
        if fn == "M":
            return sp.Integer(0)
        base = -v * sp.Derivative({"N": Nf, "F": Ff, "G": Gf}[fn], x)
        e = base
        nx = order.get(x, 0)
        if nx:
            e = sp.Derivative(e, x, nx)
        return e.doit()

    return expr.replace(is_t_der, mapper)


Gam_t = sp.Integer(0)
Gam_x = sp.Integer(0)
for mu in range(2):
    for nu in range(2):
        Gam_t += gi[mu][nu] * (sp.diff(gm[0][nu], coords_[mu])
                               + sp.diff(gm[0][mu], coords_[nu])
                               - sp.diff(gm[mu][nu], coords_[0])) / 2
        Gam_x += gi[mu][nu] * (sp.diff(gm[1][nu], coords_[mu])
                               + sp.diff(gm[1][mu], coords_[nu])
                               - sp.diff(gm[mu][nu], coords_[1])) / 2
Gam_t = rep_t(sp.expand(Gam_t))
Gam_x = rep_t(sp.expand(Gam_x))
g_tx_w = rep_t(sp.expand(gi[0][1]))
g_tt_w = rep_t(sp.expand(gi[0][0]))
g_xx_w = rep_t(sp.expand(gi[1][1]))
print("  符号装配完成（g^{tt}/g^{tx}/g^{xx}/Gam^t/Gam^x，世界 A）")

# 显式剖面 lambdify（tt=0 代入后按 x -> x - v*t 平移评估）
xs_, vv_ = sp.symbols("X_s v_s", real=True)
MM_W = 0.05
th_e = 1 / (1 + sp.exp((xs_ - 1.0) / MM_W))
F_e = 2 * (th_e - th_e ** 2)
G_e = 2 * th_e + sp.Rational(7, 2) * th_e ** 2
N_e = sp.sqrt(1 - F_e)
M_e = N_e
subs_dyn = {Nf: N_e, Ff: F_e, Gf: G_e, Mf: M_e, tt: 0, x: xs_, v: vv_}
prof_d = {"N": N_e, "F": F_e, "G": G_e, "M": M_e}


def realize(expr):
    """抽象场导数节点 -> 显式剖面导数；场值与坐标对齐到 (xs_, vv_)。"""
    reps = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        k = 0
        for q in d.variables:
            kk = q[1] if isinstance(q, (tuple, list)) else 1
            k += int(kk)
        reps[d] = sp.diff(prof_d[fn], xs_, k)
    e_ = expr.xreplace(reps).subs(subs_dyn)
    return sp.expand(e_)


def make_coef_fn(expr):
    return sp.lambdify((xs_, vv_), realize(expr), "numpy")


coef_fns = {nm: make_coef_fn(e_) for nm, e_ in
            (("gtt", g_tt_w), ("gtx", g_tx_w), ("gxx", g_xx_w),
             ("Gt", Gam_t), ("Gx", Gam_x))}
print("  系数 lambdify 完成（%d 个）" % len(coef_fns))


def coef_grid(x_grid, t_now, v_now):
    shift = x_grid - v_now * t_now
    return {nm: fn(shift, v_now) for nm, fn in coef_fns.items()}


# 查表版（S3/S4 数值推进用）：系数是 (x-vt) 的函数，剖面细表 + 线性插值
SIG_MIN, SIG_MAX, SIG_N = -1.0, 6.0, 14001
_sig_grid = np.linspace(SIG_MIN, SIG_MAX, SIG_N)


def build_table(v_val):
    return {nm: fn(_sig_grid, v_val) for nm, fn in coef_fns.items()}


_tables = {0.0: build_table(0.0), 0.2: build_table(0.2)}


def coef_grid_tab(x_grid, t_now, v_now):
    shift = x_grid - v_now * t_now
    shift_c = np.clip(shift, SIG_MIN, SIG_MAX)
    tab = _tables[0.0] if v_now == 0.0 else _tables[0.2]
    return {nm: np.interp(shift_c, _sig_grid, tab[nm])
            for nm in coef_fns}

# ---------------- S2 系数平移一致性 ----------------
print()
print("  [S2] 系数平移一致性：(t,x) 与 (t+dt, x+v*dt) 的系数场对照")
xt = np.linspace(0.5, 2.5, 401)
c1 = coef_grid(xt, 1.3, 0.2)
c2 = coef_grid(xt + 0.2 * 0.05, 1.3 + 0.05, 0.2)
s2_max = 0.0
for nm in coef_fns:
    d_ = np.max(np.abs(c1[nm] - c2[nm])
                / np.maximum(np.abs(c1[nm]), 1e-12))
    s2_max = max(s2_max, d_)
print("    五系数平移前后最大相对差 %.1e" % s2_max)
check("S2", s2_max < 1e-12, "世界 A 链式系数平移不变（离散精确）"
      if s2_max < 1e-12 else "系数平移破坏（链式实现有误）")

# ---------------- S1 器械回归（平直档） ----------------
print()
print("  [S1] 器械回归：N=M=1 档 u_tt=u_xx 平直波包到达")


def solve_flat(dx, dt, nsteps, u0, ut0):
    n = len(u0)
    u = u0.copy()
    um = u0 - dt * ut0
    for _ in range(nsteps):
        lap = np.zeros(n)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
        un = 2 * u - um + dt ** 2 * lap
        um, u = u, un
    return u


dx1, dt1 = 0.004, 0.002
n1 = 1500
x1 = (np.arange(n1) + 1.0) * dx1
sig, r_pk0 = 0.3, 1.0
u0 = np.exp(-(x1 - r_pk0) ** 2 / (2 * sig ** 2))
ut0 = (x1 - r_pk0) / sig ** 2 * u0         # 外行：u_t = -u_x
travel = 2.0
u_f = solve_flat(dx1, dt1, int(travel / dt1), u0, ut0)
pk_num = x1[np.argmax(u_f)]
pk_theory = r_pk0 + travel
rel = abs(pk_num - pk_theory) / pk_theory
print("    主峰：数值 %.4f ｜ 解析 %.4f ｜ 相对差 %.1e"
      % (pk_num, pk_theory, rel))
check("S1", rel < 0.01, "平直档到达回归" if rel < 0.01
      else "到达偏差 %.1e 超 1%%" % rel)

# ======================================================================
# 动源推进器（1D 轴上切片，源三种模式）
# ======================================================================
n3, dx3, dt3 = 2000, 0.002, 0.001
x3 = (np.arange(n3) + 1.0) * dx3          # x in (0, 4]


def theta_profile(x_grid, t_now, v_v):
    th = 1 / (1 + np.exp((x_grid - v_v * t_now - 1.0) / MM_W))
    return th


def dtheta_profile(x_grid, t_now, v_v):
    th = theta_profile(x_grid, t_now, v_v)
    return -th * (1 - th) / MM_W


def d2theta_profile(x_grid, t_now, v_v):
    th = theta_profile(x_grid, t_now, v_v)
    return th * (1 - th) * (1 - 2 * th) / MM_W ** 2


def rest_arr(u, ut, t_now, v_v, dx_):
    """rest = g^{tx} d_x u_t + g^{xx} u_xx - Gam^t u_t - Gam^x u_x"""
    n_ = len(u)
    xg = (np.arange(n_) + 1.0) * dx_
    cg = coef_grid_tab(xg, t_now, v_v)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx_)
    dx2u = np.zeros(n_); dx2u[1:-1] = (u[2:] - 2 * u[1:-1]
                                       + u[:-2]) / dx_ ** 2
    dxut = np.zeros(n_); dxut[1:-1] = (ut[2:] - ut[:-2]) / (2 * dx_)
    return (cg["gtx"] * dxut + cg["gxx"] * dx2u
            - cg["Gt"] * ut - cg["Gx"] * dxu)


def solve_moving(v_v, dt_, nst, src_mode, dx_=dx3, u_init=None, ut_init=None):
    """半步速度 leapfrog：ut^{n+1/2} = ut^{n-1/2} + dt*upp^n；
    u^{n+1} = u^n + dt*ut^{n+1/2}。g^{tx} 交叉项作用于独立 ut 数组
    （首版用 (u^n-u^{n-1})/dt 后向差分形态在过渡带指数不稳定，
    3000 步 1.7e5，二分定位后改本形态）。"""
    n_ = n3
    x_ = (np.arange(n_) + 1.0) * dx_
    if u_init is None:
        u = theta_profile(x_, 0.0, v_v)
        ut = -v_v * dtheta_profile(x_, 0.0, v_v)
    else:
        u = u_init.copy()
        ut = ut_init.copy()
    cg0 = coef_grid_tab(x_, 0.0, v_v)
    if src_mode == "free":
        src0 = np.zeros(n_)
    else:
        th_0 = theta_profile(x_, 0.0, v_v)
        ut_th0 = -v_v * dtheta_profile(x_, 0.0, v_v)
        rest0 = rest_arr(th_0, ut_th0, 0.0, v_v, dx_)
        src0 = rest0 + cg0["gtt"] * (v_v ** 2) \
            * d2theta_profile(x_, 0.0, v_v) if src_mode == "full" else rest0
    upp0 = (src0 - rest_arr(u, ut, 0.0, v_v, dx_)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0               # ut^{+1/2}
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_grid_tab(x_, t_now, v_v)
        gtt_u = cg["gtt"]
        if src_mode == "free":
            src_n = np.zeros(n_)
        elif src_mode == "full":
            th_n = theta_profile(x_, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x_, t_now, v_v)
            rest_th = rest_arr(th_n, ut_th, t_now, v_v, dx_)
            src_n = rest_th + cg["gtt"] * (v_v ** 2) \
                * d2theta_profile(x_, t_now, v_v)
        else:                              # under：缺 g^{tt} v^2 theta''
            th_n = theta_profile(x_, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x_, t_now, v_v)
            src_n = rest_arr(th_n, ut_th, t_now, v_v, dx_)
        rest_u = rest_arr(u, ut, t_now, v_v, dx_)
        upp = (src_n - rest_u) / gtt_u
        ut = ut + dt_ * upp                # ut^{n+3/2}
        u = u + dt_ * ut
    return u

# ---------------- S3 静场维持动源版（判负登记 + 指数模判别） ----------------
print()
print("  [S3] 静场维持动源版：theta(x-vt) + 配平源（v=0.2，3000 步）")
v_now = 0.2
nsteps = 3000
src_region = slice(200, 1800)             # 避开双边界
u_full = solve_moving(v_now, dt3, nsteps, "full")
th_fin = theta_profile(x3, nsteps * dt3, v_now)
res_full = np.max(np.abs(u_full[src_region] - th_fin[src_region])) \
    / np.max(np.abs(th_fin[src_region]))
u_under = solve_moving(v_now, dt3, nsteps, "under")
res_under = np.max(np.abs(u_under[src_region] - th_fin[src_region])) \
    / np.max(np.abs(th_fin[src_region]))
print("    配平档维持残差 %.2e ｜ 欠装配档漂移 %.2e（比 %.1f）"
      % (res_full, res_under, res_under / max(res_full, 1e-300)))
print("    [S3b] 指数模判别：free 零解与小扰动放大谱（世界 A 截断口径）")
zero = np.zeros(n3)
u_z = solve_moving(v_now, dt3, nsteps, "free", u_init=zero, ut_init=zero)
print("    零初值 %d 步：max|u| = %.3e（格式零解保持）"
      % (nsteps, np.abs(u_z).max()))
for v_t in (0.1, 0.2, 0.3, 0.35):
    pert = 1e-10 * np.exp(-(x3 - 1.5) ** 2 / (2 * 0.1 ** 2))
    u_p = solve_moving(v_t, dt3, nsteps, "free", u_init=pert, ut_init=zero)
    amp = np.abs(u_p).max() / 1e-10
    rate = np.log(amp) / (nsteps * dt3) if amp > 1 else 0.0
    print("    v=%.2f：小扰动放大比 %.2e ｜ 增长率 %.3f /时间单位"
          % (v_t, amp, rate))
check("S3", False,
      "判负：配平与欠装配双被指数模淹没（比 1.0）——世界 A 截动源度规"
      "波方程存在 v 阈值型指数增长模（v<=0.1 稳、v>=0.2 率 2.2 至 6.9，"
      "模住剖面过渡带），时域演化口径须换完整链式度规（口径乙度规版）；"
      "962/970 符号层读数（代数层）不受影响")

# ---------------- S4 波包穿越读数（报告级） ----------------
print()
print("  [S4] 波包穿越：静背景 vs 动源背景（自由传播，报告级）")
u0b = np.exp(-(x3 - 3.0) ** 2 / (2 * 0.3 ** 2))
ut0b = -(x3 - 3.0) / 0.3 ** 2 * u0b
nst4 = int(2.0 / dt3)
u_static = solve_moving(0.0, dt3, nst4, "free", u_init=u0b, ut_init=ut0b)
pk_s = x3[np.argmax(u_static)]
u_mov = solve_moving(v_now, dt3, nst4, "free", u_init=u0b, ut_init=ut0b)
pk_m = x3[np.argmax(u_mov)]
print("    静背景主峰 %.4f ｜ 动源背景主峰 %.4f ｜ 差 %+.4f（读数登记）"
      % (pk_s, pk_m, pk_m - pk_s))
check("S4", True, "穿越读数见上")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1030 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1030 号：判据执行完成（S1 至 S4，动源档器械读数见各段）。")
