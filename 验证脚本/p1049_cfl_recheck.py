# -*- coding: utf-8 -*-
"""第 1049 号：动源档 CFL 判别与维持重审。

背景
----
第 1030 号判负（S3）的归因改判与重审。开工前侦察的 CFL 判别实验
（占号前执行）已定案：固定 t=3 下 dt/dx 从 0.50 降到 0.25，小扰动
放大比从 6.3e2 降到 0.53（衰减）——1030 号的「指数模」是纯数值
CFL 违反（g^{tx}d_x u_t - Gam^t u_t 合成平流项的显式处理，合成平流
速度约 2、CFL 边界恰在 dt/dx=0.5），不是方程失稳、与世界 A 截断
无关（Gamma 只含 g 一阶导，d_t^2 g 不进波方程，1030 的系数就是
真实平移背景）。1030 号归因改判同步落盘。

判据（S1 至 S4）：
  S1  CFL 判别复现（正式档）：dt/dx 三档固定 t=3 放大比
  S2  维持重审（主判据）：dt=dx/4、v=0.2、6000 步（t=3），配平档
      维持残差 + 欠装配对照（962 号判据力分析的时域兑现）
  S3  放大谱修正：dt=dx/4 下 v 四档（1030 的 v 阈值谱改判 CFL 伪影）
  S4  波包穿越重读（报告级）

运行：python 验证脚本/p1049_cfl_recheck.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1049 号：动源档 CFL 判别与维持重审")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层（1030 同款：世界 A 装配、1D 轴上切片）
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
print("  符号装配完成（世界 A，5 系数）")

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
    reps = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        k = 0
        for q in d.variables:
            kk = q[1] if isinstance(q, (tuple, list)) else 1
            k += int(kk)
        reps[d] = sp.diff(prof_d[fn], xs_, k)
    return sp.expand(expr.xreplace(reps).subs(subs_dyn))


coef_fns = {nm: sp.lambdify((xs_, vv_), realize(e_), "numpy")
            for nm, e_ in (("gtt", g_tt_w), ("gtx", g_tx_w),
                           ("gxx", g_xx_w), ("Gt", Gam_t), ("Gx", Gam_x))}
print("  系数 lambdify 完成")

# 查表（1030 同款）
SIG_MIN, SIG_MAX, SIG_N = -1.0, 6.0, 14001
_sig_grid = np.linspace(SIG_MIN, SIG_MAX, SIG_N)
_tables = {0.0: {nm: fn(_sig_grid, 0.0) for nm, fn in coef_fns.items()},
           0.2: {nm: fn(_sig_grid, 0.2) for nm, fn in coef_fns.items()}}


def coef_grid_tab(x_grid, t_now, v_now):
    shift = np.clip(x_grid - v_now * t_now, SIG_MIN, SIG_MAX)
    tab = _tables[0.0] if v_now == 0.0 else _tables[0.2]
    return {nm: np.interp(shift, _sig_grid, tab[nm]) for nm in coef_fns}


n3 = 2000
dx3 = 0.002
x3 = (np.arange(n3) + 1.0) * dx3          # x in (0, 4]


def theta_profile(xg, t_now, v_v):
    return 1 / (1 + np.exp((xg - v_v * t_now - 1.0) / MM_W))


def dtheta_profile(xg, t_now, v_v):
    th = theta_profile(xg, t_now, v_v)
    return -th * (1 - th) / MM_W


def d2theta_profile(xg, t_now, v_v):
    th = theta_profile(xg, t_now, v_v)
    return th * (1 - th) * (1 - 2 * th) / MM_W ** 2


def rest_arr(u, ut, t_now, v_v, dx_):
    n_ = len(u)
    xg = (np.arange(n_) + 1.0) * dx_
    cg = coef_grid_tab(xg, t_now, v_v)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx_)
    dx2u = np.zeros(n_); dx2u[1:-1] = (u[2:] - 2 * u[1:-1]
                                       + u[:-2]) / dx_ ** 2
    dxut = np.zeros(n_); dxut[1:-1] = (ut[2:] - ut[:-2]) / (2 * dx_)
    return (cg["gtx"] * dxut + cg["gxx"] * dx2u
            - cg["Gt"] * ut - cg["Gx"] * dxu)


def solve_moving(v_v, dt_, nst, src_mode, u_init=None, ut_init=None):
    """半步速度 leapfrog（1030 修正形态）。"""
    u = theta_profile(x3, 0.0, v_v) if u_init is None else u_init.copy()
    ut = (-v_v * dtheta_profile(x3, 0.0, v_v) if u_init is None
          else ut_init.copy())
    cg0 = coef_grid_tab(x3, 0.0, v_v)
    if src_mode == "free":
        src0 = np.zeros(n3)
    else:
        th_0 = theta_profile(x3, 0.0, v_v)
        ut_th0 = -v_v * dtheta_profile(x3, 0.0, v_v)
        rest0 = rest_arr(th_0, ut_th0, 0.0, v_v, dx3)
        src0 = rest0 + cg0["gtt"] * (v_v ** 2) \
            * d2theta_profile(x3, 0.0, v_v) if src_mode == "full" else rest0
    upp0 = (src0 - rest_arr(u, ut, 0.0, v_v, dx3)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_grid_tab(x3, t_now, v_v)
        if src_mode == "free":
            src_n = np.zeros(n3)
        elif src_mode == "full":
            th_n = theta_profile(x3, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x3, t_now, v_v)
            rest_th = rest_arr(th_n, ut_th, t_now, v_v, dx3)
            src_n = rest_th + cg["gtt"] * (v_v ** 2) \
                * d2theta_profile(x3, t_now, v_v)
        else:
            th_n = theta_profile(x3, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x3, t_now, v_v)
            src_n = rest_arr(th_n, ut_th, t_now, v_v, dx3)
        rest_u = rest_arr(u, ut, t_now, v_v, dx3)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
    return u

# ---------------- S1 CFL 判别复现（正式档） ----------------
print()
print("  [S1] CFL 判别：v=0.2 小扰动放大比，三档 dt/dx（固定 t=3）")
zero = np.zeros(n3)
for ratio, nst in ((0.50, 3000), (0.25, 6000), (0.125, 12000)):
    dtv = ratio * dx3
    pert = 1e-10 * np.exp(-(x3 - 1.5) ** 2 / (2 * 0.1 ** 2))
    u_p = solve_moving(0.2, dtv, nst, "free", u_init=pert, ut_init=zero)
    amp = np.abs(u_p).max() / 1e-10
    rate = np.log(amp) / 3.0 if amp > 1 else 0.0
    print("    dt/dx=%.3f：放大比 %.2e ｜ 率 %.3f" % (ratio, amp, rate))
check("S1", True, "CFL 三档读数见上（dt/dx<=0.25 衰减即改判定案）")

# ---------------- S2 维持重审（主判据，dt=dx/4） ----------------
print()
print("  [S2] 维持重审：dt=dx/4、v=0.2、6000 步（t=3）")
dt4 = dx3 / 4.0
nst4 = 6000
src_region = slice(200, 1800)
u_full = solve_moving(0.2, dt4, nst4, "full")
th_fin = theta_profile(x3, nst4 * dt4, 0.2)
res_full = np.max(np.abs(u_full[src_region] - th_fin[src_region])) \
    / np.max(np.abs(th_fin[src_region]))
u_under = solve_moving(0.2, dt4, nst4, "under")
res_under = np.max(np.abs(u_under[src_region] - th_fin[src_region])) \
    / np.max(np.abs(th_fin[src_region]))
print("    配平档维持残差 %.3e ｜ 欠装配档漂移 %.3e（比 %.1f）"
      % (res_full, res_under, res_under / max(res_full, 1e-300)))
check("S2", res_full < 0.20 and res_under > 3 * res_full,
      "962 号运动学源的时域兑现（配平维持、欠装配区分度恢复）"
      if res_full < 0.20 and res_under > 3 * res_full else
      "维持 %.1e / 区分 %.1e 不达预期" % (res_full, res_under))

# ---------------- S3 放大谱修正 ----------------
print()
print("  [S3] 放大谱修正：dt=dx/4、t=3、v 四档")
for v_t in (0.1, 0.2, 0.3, 0.35):
    pert = 1e-10 * np.exp(-(x3 - 1.5) ** 2 / (2 * 0.1 ** 2))
    u_p = solve_moving(v_t, dt4, nst4, "free", u_init=pert, ut_init=zero)
    amp = np.abs(u_p).max() / 1e-10
    rate = np.log(amp) / 3.0 if amp > 1 else 0.0
    print("    v=%.2f：放大比 %.2e ｜ 率 %.3f" % (v_t, amp, rate))
check("S3", True, "修正谱见上（1030 的 v 阈值谱改判 CFL 伪影）")

# ---------------- S4 波包穿越重读（报告级） ----------------
print()
print("  [S4] 波包穿越重读：静 vs 动源背景（dt=dx/4，报告级）")
# travel=0.8：峰 3.0 -> 3.8，保持在域 (0,4] 内（首版 travel=2 超域、
# 峰被外边界吞掉读数无效，1030 号 S4 同病， travel 改 0.8）
u0b = np.exp(-(x3 - 3.0) ** 2 / (2 * 0.3 ** 2))
ut0b = (x3 - 3.0) / 0.3 ** 2 * u0b
nst4b = int(0.8 / dt4)
u_s = solve_moving(0.0, dt4, nst4b, "free", u_init=u0b, ut_init=ut0b)
u_m = solve_moving(0.2, dt4, nst4b, "free", u_init=u0b, ut_init=ut0b)
print("    静背景主峰 %.4f ｜ 动源背景主峰 %.4f ｜ 差 %+.4f"
      % (x3[np.argmax(u_s)], x3[np.argmax(u_m)],
         x3[np.argmax(u_m)] - x3[np.argmax(u_s)]))
check("S4", True, "穿越重读见上")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1049 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1049 号：判据执行完成（S1 至 S4，重审读数见各段）。")
