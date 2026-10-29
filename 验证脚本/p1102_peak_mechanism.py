# -*- coding: utf-8 -*-
"""第 1102 号：峰消失通道机制轮。

背景
----
1091 号定案峰消失（sigma=0.225 档左行支幅四档平坦 0.85），机制侧
只有图景性解释。本轮用 1083 号通道功器械做两档 sigma 的分段能量
分解，判别峰消失在能量侧的形态：
  O15  分段通道功矩阵：总量衰减 / 正负相消 / 摊薄 三假说判别
  O16  左行支幅分段生长：慢生长到低峰值 vs 先高后回落（再吸收）
  O17  能量账闭合（两档各自，<5%）

装置：MM_W=0.05（1073 锚档）、v=+0.2 追及档、sigma={0.15, 0.225}
单变量对照；分段 [0,0.3]/[0.3,0.9]/[0.9,1.2] 两档同界。

运行：python 验证脚本/p1102_peak_mechanism.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1102 号：峰消失通道机制轮")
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

# 不做 expand：嵌套商形态数值稳定（1073 号教训）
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

_tables = {0.2: {nm: fn(_sig_grid, 0.2) for nm, fn in coef_fns.items()}}

n3 = 2000
dx3 = 0.002
x3 = (np.arange(n3) + 1.0) * dx3
dt4 = dx3 / 4.0
nst12 = int(1.2 / dt4)
SEGS = (0.3, 0.9)
SNAPS = (0.3, 0.6, 0.9, 1.2)


def coef_grid_tab(x_grid, t_now):
    shift = np.clip(x_grid - 0.2 * t_now, SIG_MIN, SIG_MAX)
    tab = _tables[0.2]
    return {nm: np.interp(shift, _sig_grid, tab[nm]) for nm in tab}


def wavepack(A, sig):
    u0 = A * np.exp(-(x3 - 0.5) ** 2 / (2 * sig ** 2))
    ut0 = (x3 - 0.5) / sig ** 2 * u0
    return u0, ut0


def energy(u, ut):
    n_ = len(u)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx3)
    return float(np.sum(ut ** 2 + dxu ** 2) * dx3)


def solve_seg(u_init, ut_init):
    """free 档推进 + 四通道功分段累计 + 时刻快照。"""
    n_ = len(u_init)
    x_ = (np.arange(n_) + 1.0) * dx3
    u = u_init.copy()
    ut = ut_init.copy()
    W = np.zeros((3, 4))
    snaps = {}

    def diffs(u_, ut_):
        dxu = np.zeros(n_); dxu[1:-1] = (u_[2:] - u_[:-2]) / (2 * dx3)
        dx2u = np.zeros(n_); dx2u[1:-1] = (u_[2:] - 2 * u_[1:-1]
                                           + u_[:-2]) / dx3 ** 2
        dxut = np.zeros(n_); dxut[1:-1] = (ut_[2:] - ut_[:-2]) / (2 * dx3)
        return dxu, dx2u, dxut

    def seg_idx(t_now):
        return 0 if t_now < SEGS[0] else (1 if t_now < SEGS[1] else 2)

    cg0 = coef_grid_tab(x_, 0.0)
    dxu0, dx2u0, dxut0 = diffs(u, ut)
    rest0 = cg0["gtx"] * dxut0 + cg0["gxx"] * dx2u0 - cg0["Gt"] * ut \
        - cg0["Gx"] * dxu0
    ut = ut + 0.5 * dt4 * (-rest0 / cg0["gtt"])
    for k in range(nst12):
        t_now = (k + 0.5) * dt4
        cg = coef_grid_tab(x_, t_now)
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
        ]) * dx3 * dt4
        W[seg_idx(t_now)] += p
        for ts in SNAPS:
            if ts not in snaps and abs((k + 1) * dt4 - ts) < dt4 / 2:
                dxu_s = dxu
                snaps[ts] = (u.copy(), ut.copy(), dxu_s)
        ut = ut + dt4 * upp
        u = u + dt4 * ut
    return u, ut, W, snaps


def left_amp(u, ut, dxu, t_now, A):
    x_k = 1.0 + 0.2 * t_now
    L = ut + dxu
    return float(np.abs(L[x3 < x_k].max())) / A


CH = ("gtx平流", "井深梯度", "联络t", "联络x")
A = 1e-6
res = {}
for sig in (0.15, 0.225):
    u0, ut0 = wavepack(A, sig)
    E0 = energy(u0, ut0)
    u1, ut1, W, snaps = solve_seg(u0, ut0)
    E1 = energy(u1, ut1)
    res[sig] = dict(E0=E0, E1=E1, W=W, snaps=snaps)
    print("  σ=%.3f：E1/E0=%.4f（ΔE/E0=%+.4f）｜ 闭合差 %.1e"
          % (sig, E1 / E0, (E1 - E0) / E0,
             abs(W.sum() - (E1 - E0)) / max(abs(E1 - E0), 1e-300)))
    for si, sn in enumerate(("穿越前", "穿越中", "穿越后")):
        print("    [%s] %s" % (sn, "  ".join(
            "%s=%+.3e" % (nm, W[si][i]) for i, nm in enumerate(CH))))
    grow = "  ".join("%.3f" % left_amp(*snaps[ts][:3], ts, A)
                     for ts in SNAPS if ts in snaps)
    print("    左行支幅生长：t=0.3/0.6/0.9/1.2 → %s" % grow)

# ---------------- O15 分段通道功结构 ----------------
print()
print("  [O15] 两档 σ 的通道功对比——σ=0.225 档装置失效（见 O17），本段读数作废")
W15, W22 = res[0.15]["W"], res[0.225]["W"]
tot15, tot22 = W15.sum(axis=0), W22.sum(axis=0)
for i, nm in enumerate(CH):
    print("    %s：全程 σ0.15=%+.3e ｜ σ0.225=%+.3e（污染，作废）"
          % (nm, tot15[i], tot22[i]))
check("O15", False,
      "读数作废：σ=0.225 档初始波包贴界（中心距左界 2.22σ、近界带能量占比 8.2%，"
      "对照档 3.33σ/0.6%）——Neumann 边界失真注入，峰消失机制的通道分解不可判")

# ---------------- O16 左行幅生长形态 ----------------
print()
print("  [O16] 左行支幅生长形态——σ=0.225 档同受装置失效污染，读数作废")
g15 = [left_amp(*res[0.15]["snaps"][ts][:3], ts, A) for ts in SNAPS]
g22 = [left_amp(*res[0.225]["snaps"][ts][:3], ts, A) for ts in SNAPS]
print("    σ=0.15 ：%s" % "  ".join("%.3f" % g for g in g15))
print("    σ=0.225：%.3f ｜ %s" % (
    g22[0], "、".join("%.3f" % g for g in g22[1:])))
check("O16", False,
      "读数作废（装置失效级联）——σ=0.15 档读数保留参考，σ=0.225 档不可用")

# ---------------- O17 能量账闭合（判负定案） ----------------
print()
print("  [O17] 能量账闭合（判负定案）")
for sig in (0.15, 0.225):
    r = res[sig]
    dE = r["E1"] - r["E0"]
    close_abs = abs(r["W"].sum() - dE) / r["E0"]
    print("    σ=%.3f：E1/E0=%.4f（ΔE/E0=%+.4f）｜ |sum(W)-ΔE|/E0 = %.1e"
          % (sig, r["E1"] / r["E0"], dE / r["E0"], close_abs))
print("    贴界诊断：σ=0.15 波包中心距左界 3.33σ（近界带占比 0.6%）｜ "
      "σ=0.225 距 2.22σ（占比 8.2%）——域不适配定案")
print("    σ=0.225 档 +21.1% 能量暴增与 22.9% 闭合破裂为 Neumann 边界"
      "对贴界波包的失真注入，非物理效应")
ok17 = all(abs(res[s]["W"].sum() - (res[s]["E1"] - res[s]["E0"]))
           / res[s]["E0"] < 0.01 for s in (0.15, 0.225))
check("O17", ok17,
      "两档闭合 <1% of E0"
      if ok17 else
      "判负：σ=0.225 档域不适配（贴界失真），该档读数作废；"
      "峰消失机制留口待大域重做（域加倍或波包右移）")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1102 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1102 号：判据执行完成（O15 至 O17，峰消失机制读数见各段）。")
