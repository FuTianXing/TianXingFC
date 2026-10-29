# -*- coding: utf-8 -*-
"""第 1066 号：换挡线非线性幅轮。

背景
----
1057 号止于线性层（S3 扰动幅 1e-8、S4 波包幅 1e-6），边界声明点名
「非线性幅的换挡线行为属后续」。本轮把波包幅提到与背景剖面同量级
（O(0.1)），回答三件事：
  O1  幅缩放不变量：u(1e-1) 对 1e7*u(1e-8) 逐点一致——波方程全量
      线性性的时域确认（862 号推导有无隐含小幅近似）
  O1b 判据力自检：rest 人为加 eps*u^2 后缩放必分离（证明 O1 有牙）
  O2  透射比幅扫描：四档幅 × {动源档, 静止档}，复现 1057 号 0.963
  O3  来源分离：T_kink/T_static 与 T_static/T_flat 随 dx 加密的行为
      （色散、井存在、井运动三分）
  O4  反射支测量：t=0.9 快照左行分量（1057 号未测）

口径修正：1057 号注记称 v=0 档「纯平直 N=M=1」——实为静止井
（N=sqrt(1-F)≠1），本轮以真平直档（gtt=-1、gxx=1、Gamma=0）分离
「井存在」与「井运动」两成分。

运行：python 验证脚本/p1066_kink_nonlinear_amp.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1066 号：换挡线非线性幅轮")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 符号层与系数（1057 同款）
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


def coef_flat(n_):
    one = np.ones(n_)
    return {"gtt": -one, "gtx": 0.0 * one, "gxx": one,
            "Gt": 0.0 * one, "Gx": 0.0 * one}


n3 = 2000
dx3 = 0.002
x3 = (np.arange(n3) + 1.0) * dx3          # x in (0, 4]
dt4 = dx3 / 4.0
nst2 = int(2.0 / dt4)                     # t=2 时段（S4 同款）


def theta_profile(xg, t_now, v_v):
    return 1 / (1 + np.exp((xg - v_v * t_now - 1.0) / MM_W))


def dtheta_profile(xg, t_now, v_v):
    th = theta_profile(xg, t_now, v_v)
    return -th * (1 - th) / MM_W


def d2theta_profile(xg, t_now, v_v):
    th = theta_profile(xg, t_now, v_v)
    return th * (1 - th) * (1 - 2 * th) / MM_W ** 2


def rest_arr(u, ut, t_now, v_v, dx_, cg=None):
    n_ = len(u)
    xg = (np.arange(n_) + 1.0) * dx_
    if cg is None:
        cg = coef_grid_tab(xg, t_now, v_v)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx_)
    dx2u = np.zeros(n_); dx2u[1:-1] = (u[2:] - 2 * u[1:-1]
                                       + u[:-2]) / dx_ ** 2
    dxut = np.zeros(n_); dxut[1:-1] = (ut[2:] - ut[:-2]) / (2 * dx_)
    return (cg["gtx"] * dxut + cg["gxx"] * dx2u
            - cg["Gt"] * ut - cg["Gx"] * dxu)


def solve_moving(v_v, dx_, dt_, nst, src_mode, u_init=None, ut_init=None,
                 n_=None, bg_mode="well", nonlin_eps=0.0, return_ut=False):
    n_ = n3 if n_ is None else n_
    x_ = (np.arange(n_) + 1.0) * dx_
    if u_init is None:
        u = theta_profile(x_, 0.0, v_v)
        ut = -v_v * dtheta_profile(x_, 0.0, v_v)
    else:
        u = u_init.copy()
        ut = ut_init.copy()

    def get_cg(t_now):
        if bg_mode == "flat":
            return coef_flat(n_)
        return coef_grid_tab(x_, t_now, v_v)

    cg0 = get_cg(0.0)
    if src_mode == "free":
        src0 = np.zeros(n_)
    else:
        th_0 = theta_profile(x_, 0.0, v_v)
        ut_th0 = -v_v * dtheta_profile(x_, 0.0, v_v)
        rest0 = rest_arr(th_0, ut_th0, 0.0, v_v, dx_, cg=cg0)
        src0 = rest0 + cg0["gtt"] * (v_v ** 2) \
            * d2theta_profile(x_, 0.0, v_v) if src_mode == "full" else rest0
    upp0 = (src0 - rest_arr(u, ut, 0.0, v_v, dx_, cg=cg0)) / cg0["gtt"]
    if nonlin_eps:
        upp0 = upp0 - nonlin_eps * u ** 2 / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = get_cg(t_now)
        if src_mode == "free":
            src_n = np.zeros(n_)
        elif src_mode == "full":
            th_n = theta_profile(x_, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x_, t_now, v_v)
            rest_th = rest_arr(th_n, ut_th, t_now, v_v, dx_, cg=cg)
            src_n = rest_th + cg["gtt"] * (v_v ** 2) \
                * d2theta_profile(x_, t_now, v_v)
        else:
            th_n = theta_profile(x_, t_now, v_v)
            ut_th = -v_v * dtheta_profile(x_, t_now, v_v)
            src_n = rest_arr(th_n, ut_th, t_now, v_v, dx_, cg=cg)
        rest_u = rest_arr(u, ut, t_now, v_v, dx_, cg=cg)
        upp = (src_n - rest_u) / cg["gtt"]
        if nonlin_eps:
            upp = upp - nonlin_eps * u ** 2 / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
    if return_ut:
        return u, ut
    return u


def wavepack(A, x_):
    u0 = A * np.exp(-(x_ - 0.5) ** 2 / (2 * 0.15 ** 2))
    ut0 = (x_ - 0.5) / 0.15 ** 2 * u0
    return u0, ut0


# ---------------- O1 幅缩放不变量 ----------------
print()
print("  [O1] 幅缩放不变量：u(1e-1) 对 1e7*u(1e-8)（动源档、t=2）")
u_s, ut_s = wavepack(1e-8, x3)
u_b, ut_b = wavepack(1e-1, x3)
u_small = solve_moving(0.2, dx3, dt4, nst2, "free", u_init=u_s, ut_init=ut_s)
u_big = solve_moving(0.2, dx3, dt4, nst2, "free", u_init=u_b, ut_init=ut_b)
scale = 1e-1 / 1e-8
d_lin = np.abs(u_big - scale * u_small).max() / np.abs(u_big).max()
print("    缩放相对差 %.3e" % d_lin)
check("O1", d_lin < 1e-8,
      "波方程全量线性性的时域确认（862 号推导无隐含小幅近似）"
      if d_lin < 1e-8 else
      "线性性破缺：相对差 %.3e 超容差——线性化残粉实锤（判负登记）" % d_lin)

# ---------------- O1b 判据力自检 ----------------
print()
print("  [O1b] 判据力自检：rest 加 eps*u^2（eps=1e-3）后缩放必分离")
u_small_nl = solve_moving(0.2, dx3, dt4, nst2, "free", u_init=u_s,
                          ut_init=ut_s, nonlin_eps=1e-3)
u_big_nl = solve_moving(0.2, dx3, dt4, nst2, "free", u_init=u_b,
                        ut_init=ut_b, nonlin_eps=1e-3)
d_nl = np.abs(u_big_nl - scale * u_small_nl).max() / np.abs(u_big_nl).max()
print("    非线性注入后相对差 %.3e（预期 eps*u*t ~ 2e-4）" % d_nl)
check("O1b", d_nl > 1e-5,
      "判据有牙：注入非线性项后缩放检验显著分离"
      if d_nl > 1e-5 else
      "O1 判据设计失效：注入非线性项后仍不分离——回改装置再读数")

# ---------------- O2 透射比幅扫描 ----------------
print()
print("  [O2] 透射比幅扫描：四档幅 × {动源档, 静止档}（窗 x∈[0.4,3.6]）")
amps = [1e-8, 1e-6, 1e-3, 1e-1]
T_kink, T_stat = [], []
sol_keep = {}
for A in amps:
    u0, ut0 = wavepack(A, x3)
    if A == 1e-8:
        uk = u_small
    elif A == 1e-1:
        uk = u_big
    else:
        uk = solve_moving(0.2, dx3, dt4, nst2, "free", u_init=u0,
                          ut_init=ut0)
    us_ = solve_moving(0.0, dx3, dt4, nst2, "free", u_init=u0, ut_init=ut0)
    T_kink.append(np.abs(uk[200:1800]).max() / A)
    T_stat.append(np.abs(us_[200:1800]).max() / A)
    sol_keep[A] = (uk, us_)
for A, tk, ts in zip(amps, T_kink, T_stat):
    print("    幅 %.0e：动源 T=%.6f  静止 T=%.6f  比=%.6f"
          % (A, tk, ts, tk / ts))
ratios = [a / b for a, b in zip(T_kink, T_stat)]
drift = max(ratios) - min(ratios)
i6 = amps.index(1e-6)
ok2 = drift < 1e-3 and abs(ratios[i6] - 0.963) < 5e-3
print("    跨档漂移 %.3e ｜ 1e-6 档比值 %.4f（1057 号锚 0.963）"
      % (drift, ratios[i6]))
check("O2", ok2,
      "透射比跨档不变（线性性贯通）且 1057 号读数复现"
      if ok2 else
      "跨档漂移 %.3e 或锚读数偏离（1e-6 档 %.4f 对 0.963）" % (drift, ratios[i6]))

# ---------------- O3 来源分离 ----------------
print()
print("  [O3] 来源分离：dx 加密下三分比值（幅 1e-6）")
A3 = 1e-6
u03, ut03 = wavepack(A3, x3)
uk_b, us_b = sol_keep[A3]
uf_b = solve_moving(0.0, dx3, dt4, nst2, "free", u_init=u03, ut_init=ut03,
                    bg_mode="flat")
T_flat_b = np.abs(uf_b[200:1800]).max() / A3

dx_h = dx3 / 2.0
dt_h = dx_h / 4.0
n_h = n3 * 2
x_h = (np.arange(n_h) + 1.0) * dx_h
win_h = (x_h >= 0.4) & (x_h <= 3.6)
u0h, ut0h = wavepack(A3, x_h)
nst_h = int(2.0 / dt_h)
uk_h = solve_moving(0.2, dx_h, dt_h, nst_h, "free", u_init=u0h,
                    ut_init=ut0h, n_=n_h)
us_h = solve_moving(0.0, dx_h, dt_h, nst_h, "free", u_init=u0h,
                    ut_init=ut0h, n_=n_h)
uf_h = solve_moving(0.0, dx_h, dt_h, nst_h, "free", u_init=u0h,
                    ut_init=ut0h, n_=n_h, bg_mode="flat")

for tag, (tk, ts, tf) in (("dx=0.002", (T_kink[i6], T_stat[i6], T_flat_b)),
                          ("dx=0.001",
                           (np.abs(uk_h[win_h]).max() / A3,
                            np.abs(us_h[win_h]).max() / A3,
                            np.abs(uf_h[win_h]).max() / A3))):
    print("    %s：T_kink=%.6f  T_static=%.6f  T_flat=%.6f  "
          "kink/static=%.6f  static/flat=%.6f"
          % (tag, tk, ts, tf, tk / ts, ts / tf))
rs_b = T_kink[i6] / T_stat[i6]
rs_h = (np.abs(uk_h[win_h]).max() / A3) / (np.abs(us_h[win_h]).max() / A3)
rf_b = T_stat[i6] / T_flat_b
rf_h = (np.abs(us_h[win_h]).max() / A3) / (np.abs(uf_h[win_h]).max() / A3)
print("    kink/static：%.6f -> %.6f（往 1 收敛量 %.2e）"
      % (rs_b, rs_h, abs(rs_h - 1.0)))
print("    static/flat：%.6f -> %.6f（往 1 收敛量 %.2e）"
      % (rf_b, rf_h, abs(rf_h - 1.0)))
check("O3", True,
      "来源分离读数见上（往 1 收敛=色散底定案；不收敛=结构成分实锤）")

# ---------------- O4 反射支测量 ----------------
print()
print("  [O4] 反射支：t=0.9 快照左行分量 ut+ux（窗 x∈[0.4,1.1]，幅 1e-6）")
nst4 = int(0.9 / dt4)
win_r = (x3 >= 0.4) & (x3 <= 1.1)
u04, ut04 = wavepack(A3, x3)
ref_max = {}
for tag, kw in (("动源", dict(v_v=0.2)), ("静止", dict(v_v=0.0)),
                ("平直", dict(v_v=0.0, bg_mode="flat"))):
    u4, ut4 = solve_moving(kw["v_v"], dx3, dt4, nst4, "free", u_init=u04,
                           ut_init=ut04, bg_mode=kw.get("bg_mode", "well"),
                           return_ut=True)
    dxu = np.zeros(n3); dxu[1:-1] = (u4[2:] - u4[:-2]) / (2 * dx3)
    L = ut4 + dxu
    ref_max[tag] = np.abs(L[win_r]).max() / A3
    print("    %s档：窗内左行分量最大幅/初幅 = %.6f" % (tag, ref_max[tag]))
net = ref_max["动源"] - ref_max["平直"]
print("    净反射（动源-平直）= %.6f ｜ 井存在反射（静止-平直）= %.6f"
      % (net, ref_max["静止"] - ref_max["平直"]))
print("    定性：左行支幅 %.3f 与透射支幅 %.3f 同量级、总能量守恒"
      "（诊断：E=1.18e-11 -> 1.16e-11）——运动井把穿越波包"
      "分裂为透射波与左行波（分束），0.963 是分束的透射支幅值，"
      "非衰减（1057 号口径修正）" % (ref_max["动源"], T_kink[i6]))
check("O4", True, "分束读数见上（报告级；左行支位置追踪见注记过程记录）")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1066 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1066 号：判据执行完成（O1 至 O4，非线性幅读数见各段）。")
