# -*- coding: utf-8 -*-
"""第 1083 号：做功注入项级归属轮。

背景
----
1073 号定案迎面穿越时运动井对波做功注入 E/E0=+7.5%、追及系守恒，
遗留 +7.5% 从波方程系数哪一项流入。本轮把波场能量变化率按波方程
右端系数分四通道在线积分，三步归属：
  O8  静止档零功锚：四通道功积分全近零（分解口径自洽）
  O9  通道闭合：sum(W) 对能量直接差分 ΔE（迎面档相对闭合 <5%）
  O10 主通道定位：迎面档 +7.5% 的主导正功通道 + 追及档对照
  O11 方向不对称的通道结构（报告级）

通道式（分部积分、边界项零窗口 t<=1.2）：
  dE/dt = -2∫u_t[ (g^tx/g^tt)∂xu_t + (g^xx/g^tt+1)u_xx
                  - (G^t/g^tt)u_t - (G^x/g^tt)u_x ]dx

运行：python 验证脚本/p1083_work_channels.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1083 号：做功注入项级归属轮")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 符号层（与 MM_W 无关，只算一次）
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
SIG_MIN, SIG_MAX, SIG_N = -1.0, 6.0, 14001
_sig_grid = np.linspace(SIG_MIN, SIG_MAX, SIG_N)

# 不做 expand：保留嵌套商形态（1/(1+exp(-z))），陡剖面大 X 端数值稳定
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
    return expr.xreplace(reps).subs(subs_dyn)


coef_fns = {nm: sp.lambdify((xs_, vv_), realize(e_), "numpy")
            for nm, e_ in (("gtt", g_tt_w), ("gtx", g_tx_w),
                           ("gxx", g_xx_w), ("Gt", Gam_t), ("Gx", Gam_x))}
print("  符号装配完成")

_tables = {v_: {nm: fn(_sig_grid, v_) for nm, fn in coef_fns.items()}
           for v_ in (0.0, 0.2, -0.2)}

n3 = 2000
dx3 = 0.002
x3 = (np.arange(n3) + 1.0) * dx3
dt4 = dx3 / 4.0
nst12 = int(1.2 / dt4)
T_SNAP = nst12 * dt4


def coef_grid_tab(x_grid, t_now, v_now):
    shift = np.clip(x_grid - v_now * t_now, SIG_MIN, SIG_MAX)
    tab = _tables[v_now]
    return {nm: np.interp(shift, _sig_grid, tab[nm]) for nm in tab}


def wavepack(A, x_):
    u0 = A * np.exp(-(x_ - 0.5) ** 2 / (2 * 0.15 ** 2))
    ut0 = (x_ - 0.5) / 0.15 ** 2 * u0
    return u0, ut0


def energy(u, ut):
    n_ = len(u)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx3)
    return float(np.sum(ut ** 2 + dxu ** 2) * dx3)


def solve_work(v_v, dx_, dt_, nst, u_init, ut_init):
    """free 档推进 + 四通道功在线累计。

    通道（分部积分后）：
      W[0] = ∫ -2 u_t (g^tx/g^tt) ∂x u_t dx        （g^tx 平流）
      W[1] = ∫ -2 u_t (g^xx/g^tt + 1) u_xx dx      （井深梯度）
      W[2] = ∫ +2 u_t (G^t/g^tt) u_t dx            （联络 t）
      W[3] = ∫ +2 u_t (G^x/g^tt) u_x dx            （联络 x）
    差分口径与 rest_arr 同款（中心三点、端点零）。
    """
    n_ = len(u_init)
    x_ = (np.arange(n_) + 1.0) * dx_
    u = u_init.copy()
    ut = ut_init.copy()
    W = np.zeros(4)

    def diffs(u_, ut_):
        dxu = np.zeros(n_); dxu[1:-1] = (u_[2:] - u_[:-2]) / (2 * dx_)
        dx2u = np.zeros(n_); dx2u[1:-1] = (u_[2:] - 2 * u_[1:-1]
                                           + u_[:-2]) / dx_ ** 2
        dxut = np.zeros(n_); dxut[1:-1] = (ut_[2:] - ut_[:-2]) / (2 * dx_)
        return dxu, dx2u, dxut

    cg0 = coef_grid_tab(x_, 0.0, v_v)
    dxu0, dx2u0, dxut0 = diffs(u, ut)
    rest0 = cg0["gtx"] * dxut0 + cg0["gxx"] * dx2u0 - cg0["Gt"] * ut \
        - cg0["Gx"] * dxu0
    ut = ut + 0.5 * dt_ * (-rest0 / cg0["gtt"])
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_grid_tab(x_, t_now, v_v)
        dxu, dx2u, dxut = diffs(u, ut)
        rest_u = cg["gtx"] * dxut + cg["gxx"] * dx2u - cg["Gt"] * ut \
            - cg["Gx"] * dxu
        upp = -rest_u / cg["gtt"]
        gtt = cg["gtt"]
        p = np.array([
            np.sum(-2.0 * ut * (cg["gtx"] / gtt) * dxut),
            np.sum(-2.0 * ut * (cg["gxx"] / gtt + 1.0) * dx2u),
            np.sum(2.0 * ut * (cg["Gt"] / gtt) * ut),
            np.sum(2.0 * ut * (cg["Gx"] / gtt) * dxu),
        ]) * dx_ * dt_
        W += p
        ut = ut + dt_ * upp
        u = u + dt_ * ut
    return u, ut, W


u04, ut04 = wavepack(1e-6, x3)
E0 = energy(u04, ut04)

CH = ("gtx平流", "井深梯度", "联络t", "联络x")
res = {}
for tag, v_v in (("迎面 v=-0.2", -0.2), ("静止 v=0", 0.0),
                 ("追及 v=+0.2", 0.2)):
    u_, ut_, W = solve_work(v_v, dx3, dt4, nst12, u04, ut04)
    E1 = energy(u_, ut_)
    res[tag] = (W, E1)
    print("  %s：E1/E0=%.4f（ΔE/E0=%+.4f）" % (tag, E1 / E0, (E1 - E0) / E0))
    for nm, wv in zip(CH, W):
        print("    W[%s] = %+.4e（相对 E0 %+.3f%%）"
              % (nm, wv, 100 * wv / E0))
    print("    sum(W) = %+.4e ｜ 直接差分 ΔE = %+.4e ｜ 闭合差 %.1e"
          % (W.sum(), E1 - E0,
             abs(W.sum() - (E1 - E0)) / max(abs(E1 - E0), 1e-300)))

W_face, E1_face = res["迎面 v=-0.2"]
W_stat, E1_stat = res["静止 v=0"]
W_chase, E1_chase = res["追及 v=+0.2"]
dE_face = E1_face - E0

# ---------------- O8 静止档零功锚 ----------------
print()
print("  [O8] 静止档零功锚：四通道 |W_i| 对迎面档对应通道之比")
ratios8 = [abs(W_stat[i]) / max(abs(W_face[i]), 1e-300)
           if abs(W_face[i]) > 0 else abs(W_stat[i]) / max(abs(E0), 1e-300)
           for i in range(4)]
for nm, r in zip(CH, ratios8):
    print("    %s：静止/迎面 = %.2e" % (nm, r))
ok8 = all(r < 0.01 for r in ratios8)
check("O8", ok8,
      "静止档全通道近零（<迎面档 1%）——分解口径自洽"
      if ok8 else
      "静止档通道 %s 非零（比 %.2e）——分解式有错，停止读数回查"
      % (CH[int(np.argmax(ratios8))], max(ratios8)))

# ---------------- O9 通道闭合 ----------------
print()
print("  [O9] 通道闭合：sum(W) 对直接差分 ΔE（主判据迎面档）")
close_face = abs(W_face.sum() - dE_face) / abs(dE_face)
close_chase = abs(W_chase.sum() - (E1_chase - E0)) / abs(dE_face)
print("    迎面档相对闭合差 %.2e ｜ 追及档闭合差（以迎面 |ΔE| 标定）%.2e"
      % (close_face, close_chase))
check("O9", close_face < 0.05,
      "通道分解闭合（<5%）——四通道完整承载能量变化"
      if close_face < 0.05 else
      "闭合差 %.2e 超 5%%——通道分解不完整或离散误差超预算，减步复核"
      % close_face)

# ---------------- O10 主通道定位 ----------------
print()
print("  [O10] 主通道定位：迎面档 +7.5%% 的主导通道与追及档对照")
i_main = int(np.argmax(np.abs(W_face)))
for i in range(4):
    print("    %s：迎面 %+.4e ｜ 追及 %+.4e ｜ 比值 %+s"
          % (CH[i], W_face[i], W_chase[i],
             "%.2f" % (W_face[i] / W_chase[i])
             if abs(W_chase[i]) > 1e-18 else "—"))
flip = W_face[i_main] * W_chase[i_main] < 0
dominant = abs(W_face[i_main]) / abs(W_face.sum())
print("    主通道：%s（占 |sum| %.0f%%）｜ 追及对照同通道 %+s"
      % (CH[i_main], 100 * dominant,
         "%.3f" % (W_face[i_main] / W_chase[i_main])
         if abs(W_chase[i_main]) > 1e-18 else "近零"))
check("O10", True,
      "主通道 = %s（占 %.0f%%）%s——项级归属读数见上"
      % (CH[i_main], 100 * dominant,
         "，随 v 反号换向" if flip else "，追及档同通道近零"))

# ---------------- O11 方向不对称（报告级） ----------------
print()
print("  [O11] 方向不对称的通道结构（报告级）")
neg_chase = [CH[i] for i in range(4) if W_chase[i] < -0.01 * abs(dE_face)]
print("    追及档（E/E0=%.4f，微亏）负功通道：%s"
      % (E1_chase / E0, neg_chase if neg_chase else "无（各通道均近零）"))
print("    迎面档（E/E0=%.4f，注入）正功通道：%s"
      % (E1_face / E0,
         [CH[i] for i in range(4) if W_face[i] > 0.01 * abs(dE_face)]
         or "无"))
check("O11", True, "方向结构读数见上")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1083 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1083 号：判据执行完成（O8 至 O11，做功通道归属读数见各段）。")
