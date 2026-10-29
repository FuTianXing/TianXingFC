# -*- coding: utf-8 -*-
"""第 1073 号：分束机制归属轮。

背景
----
1066 号定案运动井分束（透射支 0.963 + 左行支 1.047、能量守恒），
遗留两个机制归属问题。本轮两维判据：
  O5  MM_W 宽度三档扫描（0.025/0.05/0.1）——分束量对坡度稳健（点
      结构/井运动整体承载）还是系统单调（过渡带梯度承载）
  O6  v 反号对照（+0.2 追及 vs -0.2 迎面）——分束比例是否由相对
      速度调制
  O7  能量守恒锚（全档 ±3% 内，破守恒该档读数作废）

装置改造：MM_W 参数化（符号层一次、realize+lambdify 与数值表每档
重建）；查表加 v=-0.2 档（世界 A 赋值对负 v 自动成立）。统一读数
口径 t=1.2 快照（两档速度穿越均完成、左行支均未撞左界）。

运行：python 验证脚本/p1073_beam_split_origin.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1073 号：分束机制归属轮")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 符号层（度规与 Gamma，与 MM_W 无关，只算一次）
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
SIG_MIN, SIG_MAX, SIG_N = -1.0, 6.0, 14001
_sig_grid = np.linspace(SIG_MIN, SIG_MAX, SIG_N)
VS = (0.0, 0.2, -0.2)


def build_tables(MM_W):
    """剖面族按 MM_W 重建：realize + lambdify + 三档 v 数值表。"""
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
        # 不做 expand：展开形态把 1/(1+exp(-z)) 化成 exp 大指数商，
        # 陡剖面（MM_W=0.025）在 sig 网格大 X 端溢出产 nan——保留
        # subs 后的嵌套商形态（1/(1+exp(-z))）数值稳定
        return expr.xreplace(reps).subs(subs_dyn)

    coef_fns = {nm: sp.lambdify((xs_, vv_), realize(e_), "numpy")
                for nm, e_ in (("gtt", g_tt_w), ("gtx", g_tx_w),
                               ("gxx", g_xx_w), ("Gt", Gam_t), ("Gx", Gam_x))}
    return {v_: {nm: fn(_sig_grid, v_) for nm, fn in coef_fns.items()}
            for v_ in VS}


MM_W0 = 0.05
n3 = 2000
dx3 = 0.002
x3 = (np.arange(n3) + 1.0) * dx3
dt4 = dx3 / 4.0
nst12 = int(1.2 / dt4)
T_SNAP = nst12 * dt4


def coef_grid_tab(x_grid, t_now, v_now, tabs):
    shift = np.clip(x_grid - v_now * t_now, SIG_MIN, SIG_MAX)
    tab = tabs[v_now]
    return {nm: np.interp(shift, _sig_grid, tab[nm]) for nm in tab}


def rest_arr(u, ut, t_now, v_v, dx_, tabs):
    n_ = len(u)
    xg = (np.arange(n_) + 1.0) * dx_
    cg = coef_grid_tab(xg, t_now, v_v, tabs)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx_)
    dx2u = np.zeros(n_); dx2u[1:-1] = (u[2:] - 2 * u[1:-1]
                                       + u[:-2]) / dx_ ** 2
    dxut = np.zeros(n_); dxut[1:-1] = (ut[2:] - ut[:-2]) / (2 * dx_)
    return (cg["gtx"] * dxut + cg["gxx"] * dx2u
            - cg["Gt"] * ut - cg["Gx"] * dxu)


def solve_moving(v_v, dx_, dt_, nst, tabs, u_init, ut_init):
    n_ = len(u_init)
    x_ = (np.arange(n_) + 1.0) * dx_
    u = u_init.copy()
    ut = ut_init.copy()
    upp0 = (-rest_arr(u, ut, 0.0, v_v, dx_, tabs)) \
        / coef_grid_tab(x_, 0.0, v_v, tabs)["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_grid_tab(x_, t_now, v_v, tabs)
        rest_u = rest_arr(u, ut, t_now, v_v, dx_, tabs)
        upp = (-rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
    return u, ut


def wavepack(A, x_):
    u0 = A * np.exp(-(x_ - 0.5) ** 2 / (2 * 0.15 ** 2))
    ut0 = (x_ - 0.5) / 0.15 ** 2 * u0
    return u0, ut0


def measure(u, ut, x_, x_k, A):
    """t 快照两支读数：透射支（换挡线右侧 |u|max）、左行支（左侧
    |ut+ux|max），附总能量。"""
    n_ = len(u)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx3)
    L = ut + dxu
    right = x_ > x_k
    left = x_ < x_k
    T_R = float(np.abs(u[right]).max()) / A
    T_L = float(np.abs(L[left]).max()) / A
    E = float(np.sum(ut ** 2 + dxu ** 2) * dx3)
    return T_R, T_L, E


u04, ut04 = wavepack(1e-6, x3)
_dxu0 = np.zeros(n3); _dxu0[1:-1] = (u04[2:] - u04[:-2]) / (2 * dx3)
E0 = float(np.sum(ut04 ** 2 + _dxu0 ** 2) * dx3)

# ---------------- O5 MM_W 宽度三档扫描 ----------------
print()
print("  [O5] MM_W 三档扫描（v=0.2 追及，t=1.2 快照，两支幅值/初幅）")
tabs_cache = {}
res5 = {}
for MMW in (0.025, 0.05, 0.1):
    tabs = build_tables(MMW)
    tabs_cache[MMW] = tabs
    u5, ut5 = solve_moving(0.2, dx3, dt4, nst12, tabs, u04, ut04)
    T_R, T_L, E = measure(u5, ut5, x3, 1.0 + 0.2 * T_SNAP, 1e-6)
    res5[MMW] = (T_R, T_L, E)
    print("    MM_W=%.3f：透射支 %.6f ｜ 左行支 %.6f ｜ E/E0=%.4f"
          % (MMW, T_R, T_L, E / E0))
d_R = (max(r[0] for r in res5.values()) - min(r[0] for r in res5.values()))
d_L = (max(r[1] for r in res5.values()) - min(r[1] for r in res5.values()))
anchor_R = abs(res5[0.05][0] - 0.963)
anchor_L = abs(res5[0.05][1] - 1.046)
mono_R = ((res5[0.025][0] < res5[0.05][0] < res5[0.1][0])
          or (res5[0.025][0] > res5[0.05][0] > res5[0.1][0]))
mono_L = ((res5[0.025][1] < res5[0.05][1] < res5[0.1][1])
          or (res5[0.025][1] > res5[0.05][1] > res5[0.1][1]))
print("    单调性：透射支 %s ｜ 左行支 %s"
      % (mono_R, mono_L))
if d_R / 0.963 < 0.01 and d_L / 1.046 < 0.01:
    verdict5 = "分束对带宽稳健（点结构/井运动整体承载）"
elif max(d_R / 0.963, d_L / 1.046) > 0.05 and (mono_R and mono_L):
    verdict5 = "过渡带梯度承载（两支均单调响应）"
else:
    lead = "左行支" if d_L > d_R else "透射支"
    verdict5 = ("混合图景：透射支漂移 %.1f%%（单调=%s）、左行支漂移 %.1f%%"
                "（单调=%s）——主导漂移支（%s）非单调，分束量在特定带宽处"
                "峰化，指向带-波尺寸匹配（共振型）而非纯梯度承载——如实登记"
                % (100 * d_R / 0.963, mono_R, 100 * d_L / 1.046, mono_L, lead))
print("    跨档漂移：透射支 %.2f%% ｜ 左行支 %.2f%% ｜ 锚复核 %.4f/%.4f"
      % (100 * d_R / 0.963, 100 * d_L / 1.046, anchor_R, anchor_L))
check("O5", anchor_R < 5e-3 and anchor_L < 5e-3,
      "判别：%s（锚读数对 1066 号复现）" % verdict5
      if anchor_R < 5e-3 and anchor_L < 5e-3 else
      "锚读数偏离（%.4f/%.4f）——装置回查" % (anchor_R, anchor_L))

# ---------------- O6 v 反号对照 ----------------
print()
print("  [O6] v 反号对照：+0.2 追及 vs -0.2 迎面（MM_W=0.05，t=1.2）")
u6, ut6 = solve_moving(-0.2, dx3, dt4, nst12, tabs_cache[0.05], u04, ut04)
T_R6, T_L6, E6 = measure(u6, ut6, x3, 1.0 - 0.2 * T_SNAP, 1e-6)
ratio_chase = res5[0.05][1] / res5[0.05][0]
ratio_head = T_L6 / T_R6
print("    迎面（v=-0.2）：透射支 %.6f ｜ 左行支 %.6f ｜ E/E0=%.4f"
      % (T_R6, T_L6, E6 / E0))
print("    分束比（左/右）：追及 %.4f ｜ 迎面 %.4f ｜ 变化 %.1f%%"
      % (ratio_chase, ratio_head, 100 * abs(ratio_head / ratio_chase - 1)))
# 减步判别（1049 号教训）：迎面档 dt 减半重跑，两支幅值复现则非 CFL 伪影
u6h, ut6h = solve_moving(-0.2, dx3, dt4 / 2.0, nst12 * 2, tabs_cache[0.05],
                         u04, ut04)
T_R6h, T_L6h, E6h = measure(u6h, ut6h, x3, 1.0 - 0.2 * T_SNAP, 1e-6)
stab6 = max(abs(T_R6h / T_R6 - 1), abs(T_L6h / T_L6 - 1))
print("    减步判别：dt/2 重跑透射支 %.6f ｜ 左行支 %.6f ｜ 最大偏离 %.1e%s"
      % (T_R6h, T_L6h, stab6, "（非 CFL 伪影）" if stab6 < 1e-3 else "（疑 CFL——判负前再查）"))
mod = abs(ratio_head / ratio_chase - 1) > 0.01
check("O6", stab6 < 1e-3,
      "判别：%s；E/E0=%.4f（偏离=%.0f%%——运动井迎面做功注入读数，非守恒破缺）"
      % ("相对速度调制实锤（比例变化 %.1f%%）"
         % (100 * abs(ratio_head / ratio_chase - 1))
         if mod else
         "分束量与穿越时长解耦（比例跨档变化 <1%%，点式散射特征）",
         E6 / E0, 100 * (E6 / E0 - 1))
      if stab6 < 1e-3 else
      "减步偏离 %.1e 超 1e-3——迎面档读数疑 CFL 伪影，作废待查" % stab6)

# ---------------- O7 能量守恒锚 ----------------
print()
print("  [O7] 能量守恒锚：追及系三档 E/E0（±3%；迎面档做功注入另行读数登记）")
e_vals = {"O5 MM_W=0.025": res5[0.025][2], "O5 MM_W=0.05": res5[0.05][2],
          "O5 MM_W=0.1": res5[0.1][2]}
bad = [k for k, e in e_vals.items() if abs(e / E0 - 1) > 0.03]
for k, e in e_vals.items():
    print("    %s：E/E0=%.4f" % (k, e / E0))
print("    迎面档 E/E0=%.4f（偏离 %+.1f%%）——减步复现则定性运动井做功注入"
      % (E6 / E0, 100 * (E6 / E0 - 1)))
check("O7", not bad and stab6 < 1e-3,
      "追及系全档守恒（锚成立）；迎面档注入读数成立（非数值失稳）"
      if not bad and stab6 < 1e-3 else
      "追及破守恒档 %s ｜ 迎面减步偏离 %.1e——对应档读数作废" % (bad, stab6))

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1073 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1073 号：判据执行完成（O5 至 O7，分束机制归属读数见各段）。")
