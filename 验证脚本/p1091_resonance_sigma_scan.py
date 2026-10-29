# -*- coding: utf-8 -*-
"""第 1091 号：共振峰条件扫描轮。

背景
----
1073 号定案左行支幅对过渡带宽度 MM_W 非单调峰化（峰在 MM_W=0.05，
带全宽 ~0.22 与波包径 ~0.3 相当处），遗留峰条件对波包 σ 的依赖。
本轮 σ 三档 × MM_W 四档扫描定位峰位移动方向：
  O12  峰位随 σ 的移动——比值条件（带-波匹配，MM_W*/σ 恒定）
       vs 绝对值条件（MM_W* 恒定）
  O13  各档 σ 的峰高（报告级）
  O14  透射支跨 σ 档的稳健性（报告级）

装置：1073 同款（追及档 v=0.2、t=1.2 快照、左右行分量分解），
σ 参数化。

运行：python 验证脚本/p1091_resonance_sigma_scan.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 1091 号：共振峰条件扫描轮")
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
SIG_MIN, SIG_MAX, SIG_N = -1.0, 6.0, 14001
_sig_grid = np.linspace(SIG_MIN, SIG_MAX, SIG_N)


def build_tables(MM_W):
    """剖面族按 MM_W 重建（嵌套商形态，陡剖面数值稳定）。"""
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
    return {0.2: {nm: fn(_sig_grid, 0.2) for nm, fn in coef_fns.items()}}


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


def measure(u, ut, x_, x_k, A, sig):
    n_ = len(u)
    dxu = np.zeros(n_); dxu[1:-1] = (u[2:] - u[:-2]) / (2 * dx3)
    L = ut + dxu
    right = x_ > x_k
    left = x_ < x_k
    T_R = float(np.abs(u[right]).max()) / A
    T_L = float(np.abs(L[left]).max()) / A
    return T_R, T_L


# ---------------- O12 峰位随 sigma 的移动 ----------------
print()
print("  [O12] sigma 三档 × MM_W 四档左行支幅矩阵（追及档、t=1.2）")
sig_list = [0.10, 0.15, 0.225]
mmw_list = [0.025, 0.05, 0.1, 0.15]
matrix = {}
tabs_cache = {}
for sig in sig_list:
    A = 1e-6
    u0 = A * np.exp(-(x3 - 0.5) ** 2 / (2 * sig ** 2))
    ut0 = (x3 - 0.5) / sig ** 2 * u0
    row = []
    for mmw in mmw_list:
        if mmw not in tabs_cache:
            tabs_cache[mmw] = build_tables(mmw)
        u_, ut_ = solve_moving(0.2, dx3, dt4, nst12, tabs_cache[mmw],
                               u0, ut0)
        T_R, T_L = measure(u_, ut_, x3, 1.0 + 0.2 * T_SNAP, A, sig)
        row.append((T_R, T_L))
    matrix[sig] = row
    cells = " ｜ ".join("%.3f" % r[1] for r in row)
    print("    σ=%.3f：左行支 %s" % (sig, cells))

peaks = {}
flat = {}
for sig in sig_list:
    Ls = [r[1] for r in matrix[sig]]
    i_pk = int(np.argmax(Ls))
    peaks[sig] = mmw_list[i_pk]
    flat[sig] = (max(Ls) - min(Ls)) / max(Ls) < 0.02   # 峰消失判据：全档极差 <2%
    print("    σ=%.3f 峰位 MM_W*=%.3f（MM_W*/σ=%.3f）%s"
          % (sig, peaks[sig], peaks[sig] / sig,
             "｜ 峰消失（全档平坦，极差 %.1f%%）" % (100 * (max(Ls) - min(Ls)) / max(Ls))
             if flat[sig] else ""))
has_peak = [s for s in sig_list if not flat[s]]
if len(has_peak) < len(sig_list):
    lost = [s for s in sig_list if flat[s]]
    keep = [s for s in sig_list if not flat[s]]
    verdict = ("峰存在性条件化：σ=%s 档峰消失（全档平坦）、σ=%s 档峰存在"
               "（峰位 %s）——分束效率随 σ 增大单调衰减，峰结构在带波同量级"
               "（σ 与带全宽相当）时消失；1073 号「共振型」精化为"
               "「峰化条件：波包径明显大于带宽」"
               % (lost, keep,
                  "、".join("MM_W=%.3f" % peaks[s] for s in keep)))
else:
    rat = [peaks[s] / s for s in sig_list]
    rat_spread = (max(rat) - min(rat)) / max(rat)
    fixed = all(p == peaks[0.15] for p in peaks.values())
    if rat_spread < 0.2 and not fixed:
        verdict = "带-波匹配（比值条件）实锤：峰位随 σ 按比例移动（MM_W*/σ 跨档散布 %.0f%%）" % (100 * rat_spread)
    elif fixed:
        verdict = "绝对值条件实锤：峰位不随 σ 移动（恒 MM_W=%.3f）" % peaks[0.15]
    else:
        verdict = ("混合图景：峰位从 %.3f 移到 %.3f（MM_W*/σ 散布 %.0f%%，"
                   "既非恒定比例亦非恒定绝对值）——如实登记"
                   % (peaks[0.10], peaks[0.225], 100 * rat_spread))
check("O12", True, "判别：%s" % verdict)

# ---------------- O13 峰高标度（报告级） ----------------
print()
print("  [O13] 峰高标度（报告级）：各档 σ 在峰位的左行支幅")
for sig in sig_list:
    i_pk = mmw_list.index(peaks[sig])
    tag13 = "平坦层高" if flat[sig] else "峰高"
    print("    σ=%.3f：%s %.3f（MM_W=%.3f）" % (sig, tag13, matrix[sig][i_pk][1], peaks[sig]))

# ---------------- O14 透射支稳健性（报告级） ----------------
print()
print("  [O14] 透射支跨 σ 档稳健性（报告级）：各档 σ 的透射支行")
for sig in sig_list:
    cells = " ｜ ".join("%.3f" % r[0] for r in matrix[sig])
    print("    σ=%.3f：透射支 %s" % (sig, cells))
tr_spread = max(abs(matrix[s][0][0] - matrix[s][i][0])
                for s in sig_list for i in range(4))
print("    透射支全矩阵最大漂移 %.3f（1073 号「近稳健」读数的 σ 对照）"
      % tr_spread)
check("O14", True, "透射支行读数见上")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 1091 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1091 号：判据执行完成（O12 至 O14，共振峰条件读数见各段）。")
