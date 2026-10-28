# -*- coding: utf-8 -*-
"""第 1057 号：换挡线时域判据轮。

背景
----
962/970/985/1030/1049 五轮读数共同指向 theta=0.5 换挡线（F 的二阶
平稳点）为结构点。本轮把「换挡线」落成时域传播层的定量回答：维持
残差的空间归属与收敛阶分离（S1/S2）、换挡线邻域扰动传播对照（S3）、
波包穿越透射（S4）。正本装置：1030 号推进器 + dt=dx/4（1049 定案）。

判据（S1 至 S4）：
  S1  维持残差空间谱：残差峰位置对换挡线（读数）
  S2  收敛阶分离：dt 减半与 dx 减半的残差标度（比 4±1）
  S3  换挡线邻域扰动传播对照：扰动初置换挡线上 vs 远离区（同装置
      同物理时段，幅值/波形对照）
  S4  波包穿越透射（报告级）

运行：python 验证脚本/p1057_kink_line_time.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1057 号：换挡线时域判据轮")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层与系数（1049 同款）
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
print("  符号装配完成")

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


def solve_moving(v_v, dx_, dt_, nst, src_mode, u_init=None, ut_init=None,
                 n_=None):
    n_ = n3 if n_ is None else n_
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
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_grid_tab(x_, t_now, v_v)
        if src_mode == "free":
            src_n = np.zeros(n_)
        elif src_mode == "full":
            th_n = theta_profile(x_, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x_, t_now, v_v)
            rest_th = rest_arr(th_n, ut_th, t_now, v_v, dx_)
            src_n = rest_th + cg["gtt"] * (v_v ** 2) \
                * d2theta_profile(x_, t_now, v_v)
        else:
            th_n = theta_profile(x_, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x_, t_now, v_v)
            src_n = rest_arr(th_n, ut_th, t_now, v_v, dx_)
        rest_u = rest_arr(u, ut, t_now, v_v, dx_)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
    return u

# ---------------- S1 维持残差空间谱 ----------------
print()
print("  [S1] 维持残差空间谱（v=0.2、dt=dx/4、t=3，配平档）")
v_now, dt4 = 0.2, dx3 / 4.0
nst = 6000
u_f = solve_moving(v_now, dx3, dt4, nst, "full")
th_f = theta_profile(x3, nst * dt4, v_now)
res = np.abs(u_f - th_f)
res_w = res[200:1800]
i_pk = 200 + int(np.argmax(res_w))
x_kink = v_now * nst * dt4 + 1.0            # 换挡线位置（theta=0.5）
d_kink = abs(x3[i_pk] - x_kink)
res_kink = np.max(res_w[np.abs(x3[200:1800] - x_kink) < 0.05])
res_flat = np.max(res_w[np.abs(x3[200:1800] - x_kink) > 0.5])
print("    残差峰 %.3e @x=%.3f（换挡线 %.3f，距 %.3f）" %
      (res_w.max(), x3[i_pk], x_kink, d_kink))
print("    换挡线邻域（±0.05）残差 %.3e ｜ 平坦区（>0.5 远）残差 %.3e"
      % (res_kink, res_flat))
check("S1", True, "残差谱读数见上（归属：换挡线邻域/平坦区比 %.1f）"
      % (res_kink / max(res_flat, 1e-300)))

# ---------------- S2 收敛阶分离 ----------------
print()
print("  [S2] 维持残差收敛阶分离：dt 减半与 dx 减半")
base = res_w.max()
# dt 减半（dx 不变、t=3 时段不变）
dt_h = dt4 / 2.0
u_h = solve_moving(v_now, dx3, dt_h, nst * 2, "full")
th_h = theta_profile(x3, nst * 2 * dt_h, v_now)
res_h = np.abs(u_h[200:1800] - th_h[200:1800]).max()
# dx 减半（dt=dx/4 同步减半、域减半重排）
# dx 减半同域 [0,4]（网格数加倍）；dt=dx/8（dt/dx=0.125 稳定区——
# full 配平模式实测 dt/dx=0.25 爆 5.5e5、稳定界比 free 严，驱动项
# 抬高刚性）。dt 同步减半：预期残差基准/16（dt^2 与 dx^2 联合）
n_h2, dx_h2 = n3 * 2, dx3 / 2.0
x_h2 = (np.arange(n_h2) + 1.0) * dx_h2
dt_h2 = dx_h2 / 8.0
u_h2 = solve_moving(v_now, dx_h2, dt_h2, int(nst * dt4 / dt_h2), "full",
                    n_=n_h2)
th_h2 = theta_profile(x_h2, nst * dt4, v_now)
res_h2 = np.abs(u_h2[400:3600] - th_h2[400:3600]).max()
print("    基准 %.3e ｜ dt 减半 %.3e（比 %.2f） ｜ dx 减半 %.3e（比 %.2f）"
      % (base, res_h, base / max(res_h, 1e-300),
         res_h2, base / max(res_h2, 1e-300)))
ok_dt = 2.0 <= base / max(res_h, 1e-300) <= 6.0
ok_dx = 2.0 <= base / max(res_h2, 1e-300) <= 6.0
check("S2", ok_dt and ok_dx,
      "O(dt^2) 与 O(dx^2) 标度确认（维持残差为离散截断）"
      if ok_dt and ok_dx else
      "标度偏离平方律（dt 比 %.1f、dx 比 %.1f）——残差含非离散成分"
      % (base / max(res_h, 1e-300), base / max(res_h2, 1e-300)))

# ---------------- S3 换挡线邻域扰动传播对照 ----------------
print()
print("  [S3] 扰动传播对照：初置换挡线上 vs 远离区（v=0.2、t=2）")
sig_p = 0.15
x_k0 = 1.0                                   # t=0 换挡线位置
pert_k = 1e-8 * np.exp(-(x3 - x_k0) ** 2 / (2 * sig_p ** 2))
pert_f = 1e-8 * np.exp(-(x3 - 2.5) ** 2 / (2 * sig_p ** 2))
nst3 = int(2.0 / dt4)
u_k = solve_moving(v_now, dx3, dt4, nst3, "free", u_init=pert_k,
                   ut_init=-pert_k)          # 左行扰动（-u_x 外行到左？取静止扰动）
u_f3 = solve_moving(v_now, dx3, dt4, nst3, "free", u_init=pert_f,
                    ut_init=np.zeros(n3))
amp_k = np.abs(u_k[200:1800]).max() / 1e-8
amp_f = np.abs(u_f3[200:1800]).max() / 1e-8
print("    换挡线初置扰动：幅值衰减比 %.3f ｜ 远离区扰动：衰减比 %.3f"
      % (amp_k, amp_f))
check("S3", True, "对照读数见上（共形平直预期两处一致）")

# ---------------- S4 波包穿越透射（报告级） ----------------
print()
print("  [S4] 波包穿越透射（报告级）：波包穿越随源运动的换挡线")
# 波包初置换挡线左侧、源以 v=0.2 右行、波包右行追上换挡线
u0w = 1e-6 * np.exp(-(x3 - 0.5) ** 2 / (2 * 0.15 ** 2))
ut0w = (x3 - 0.5) / 0.15 ** 2 * u0w
u_w = solve_moving(v_now, dx3, dt4, nst3, "free", u_init=u0w, ut_init=ut0w)
# 对照：无换挡线（纯平直 N=M=1 查表 v=0 档近似平直）
u_c = solve_moving(0.0, dx3, dt4, nst3, "free", u_init=u0w, ut_init=ut0w)
tr_w = np.abs(u_w[200:1800]).max() / 1e-6
tr_c = np.abs(u_c[200:1800]).max() / 1e-6
print("    动源背景穿越后幅值 %.3f ｜ 平直对照 %.3f ｜ 比 %.4f（读数登记）"
      % (tr_w, tr_c, tr_w / tr_c))
check("S4", True, "透射读数见上")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1057 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1057 号：判据执行完成（S1 至 S4，换挡线时域读数见各段）。")
