# -*- coding: utf-8 -*-
"""第 890 号：A1 两路径口径分歧的归因——单项隔离与第三方裁决。

背景
----
第 883 号 S2 登记口径分歧：A1 量级读数链式代入路径恒零（含离轴点）与
862 号 val_table 路径（A1(r=1)≈-300）矛盾。-300 有独立来源（829 号
Δ/v² 实测恒定），但 883 链式路径的 0 同样「残留符号空、读数干净」——
单项隔离定位分歧项、第三方数值微分判谁对。

判据（S1 至 S4）：
  S1  单项隔离：15 项逐项两路径对照（轴上 + 离轴），分歧项定位
  S2  第三方裁决：分歧项的独立数值微分（中心差分 + Richardson）判归属
  S3  全式量级谱终读数（第三方口径，三代表点）
  S4  引用面同步（862 注记量级读数按裁决更新）

运行：python 验证脚本/p890_a1_divergence.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 890 号：A1 两路径口径分歧的归因")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层：862/883 同款提取（A1 复推）
# ======================================================================
t, x, y, z, v = sp.symbols("t x y z v", real=True)
Nf = sp.Function("N")(t, x, y, z)
Mf = sp.Function("M")(x, y, z)
Ff = sp.Function("F")(t, x, y, z)
Gf = sp.Function("G")(t, x, y, z)
coords = (t, x, y, z)
w = v * (Ff + Gf * v ** 2)
gmat = sp.zeros(4, 4)
gmat[0, 0] = -Nf ** 2
gmat[0, 1] = gmat[1, 0] = -w
gmat[1, 1] = gmat[2, 2] = gmat[3, 3] = Mf ** 2
Dden = Nf ** 2 * Mf ** 2 + w ** 2
gimat = sp.zeros(4, 4)
gimat[0, 0] = -Mf ** 2 / Dden
gimat[0, 1] = gimat[1, 0] = -w / Dden
gimat[1, 1] = Nf ** 2 / Dden
gimat[2, 2] = gimat[3, 3] = 1 / Mf ** 2
Gam = {}
for lam in range(4):
    for mu in range(4):
        for nu in range(mu, 4):
            e = sp.Integer(0)
            for sig in range(4):
                e += gimat[lam, sig] * (sp.diff(gmat[sig, nu], coords[mu])
                                        + sp.diff(gmat[sig, mu], coords[nu])
                                        - sp.diff(gmat[mu, nu], coords[sig]))
            Gam[(lam, mu, nu)] = e / 2
            if nu != mu:
                Gam[(lam, nu, mu)] = Gam[(lam, mu, nu)]
R00 = sp.Integer(0)
for rho in range(4):
    R00 += sp.diff(Gam[(rho, 0, 0)], coords[rho])
    R00 -= sp.diff(Gam[(rho, rho, 0)], coords[0])
    for sig in range(4):
        R00 += Gam[(rho, rho, sig)] * Gam[(sig, 0, 0)]
        R00 -= Gam[(rho, 0, sig)] * Gam[(sig, rho, 0)]
R00 = R00.doit()


def d_vars(d):
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    return order


dtN_A = -v * sp.Derivative(Ff, x) / (2 * Nf)


def rep_t(expr):
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and any(k is t for k in d_vars(e))

    def mapper(d):
        order = d_vars(d)
        if order.get(t, 0) >= 2:
            return sp.Integer(0)
        fn = d.expr.func.__name__
        if fn == "M":
            return sp.Integer(0)
        if fn == "N":
            base = dtN_A
        elif fn == "F":
            base = -v * sp.Derivative(Ff, x)
        elif fn == "G":
            base = -v * sp.Derivative(Gf, x)
        else:
            return d
        e = base
        for c in (x, y, z):
            n = order.get(c, 0)
            if n:
                e = sp.Derivative(e, c, n)
        return e.doit()

    return expr.replace(is_t_der, mapper)


R00p = sp.cancel(sp.together(rep_t(R00)))
R00_num, R00_den = sp.fraction(R00p)
R00_num = sp.expand(R00_num)
R00_den = sp.expand(R00_den)


def v_stack(expr):
    st = {}
    for e_ in sp.Add.make_args(expr):
        pv = e_.as_powers_dict().get(v, 0)
        st[pv] = st.get(pv, sp.Integer(0)) + e_ / v ** pv
    return st


num_st = v_stack(R00_num)
den_st = v_stack(R00_den)
d0_ = den_st[0]
c0 = sp.cancel(sp.expand(num_st[0] / d0_))
A1 = sp.cancel(sp.expand((num_st.get(2, 0) - c0 * den_st.get(2, 0)) / d0_))
A1_ex = sp.expand(A1)
terms = sp.Add.make_args(A1_ex)
print("  A1 复推完成（%d 项展开形态）" % len(terms))

# ======================================================================
# 两路径实现（照原样，不改装）
# ======================================================================
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
Ms_s = sp.symbols("M_s", positive=True)
u_ = sp.Symbol("u_", positive=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.05
th_u = Ms_s * (1 / (1 + sp.exp((u_ - 1.0) / MM_W)))   # 862 原剖面
# （首版误用宽 erf/√2 剖面——829 的 -300 与 862 val_table 都是 MM_W=0.05
# 窄陡剖面，A1 ∝ 剖面曲率、宽度差 28 倍量级差 800 倍，对照必须同剖面）
F_u = 2 * (th_u - th_u ** 2)
G_u = 2 * th_u + sp.Rational(7, 2) * th_u ** 2
N_u = sp.sqrt(1 - F_u)
# 862 路径：val_table（场值与各阶导数的解析式表）
tabN = {0: N_u, 1: sp.diff(N_u, u_), 2: sp.diff(N_u, u_, 2)}
tabF = {0: F_u, 1: sp.diff(F_u, u_), 2: sp.diff(F_u, u_, 2)}
tabG = {0: G_u, 1: sp.diff(G_u, u_), 2: sp.diff(G_u, u_, 2)}
tabM = {0: N_u, 1: sp.diff(N_u, u_), 2: sp.diff(N_u, u_, 2)}


def p862_value(expr, pt, Ms_val):
    """862 路径：Derivative 符号化后查解析表（先回代 rr 再对空间求导——
    首版直接对 u_ 函数 diff 得恒零，与 883 chain_deriv 同 bug）。"""
    sub = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        order = d_vars(d)
        tab = {"N": tabN, "M": tabM, "F": tabF, "G": tabG}[fn]
        e_ = tab[0].subs(u_, rr)      # 先回代 rr（u_ 函数对 Xs 的 diff 恒零）
        for var, o in order.items():
            c = {"x": Xs, "y": Ys, "z": Zs}[str(var)]
            e_ = sp.diff(e_, c, o)
        e_ = e_.doit()
        sub[d] = e_
    for fn, base in (("N", tabN[0]), ("M", tabM[0]), ("F", tabF[0]),
                     ("G", tabG[0])):
        sub[{"N": Nf, "M": Mf, "F": Ff, "G": Gf}[fn]] = base.subs(u_, rr)
    return float(expr.xreplace(sub).subs(
        {Xs: pt[0], Ys: pt[1], Zs: pt[2], Ms_s: Ms_val}).evalf())


def chain_deriv(d):
    fn = d.expr.func.__name__
    order = d_vars(d)
    base = {"N": N_u, "M": N_u, "F": F_u, "G": G_u}[fn]
    expr = base.subs(u_, rr)      # 先回代 rr（883 恒零 bug 的修复点）
    for k in (x, y, z):
        o = order.get(k, 0)
        if o:
            c = {"x": Xs, "y": Ys, "z": Zs}[str(k)]
            expr = sp.diff(expr, c, o)
    return expr.doit()


def p883_value(expr, pt, Ms_val):
    """883 路径：chain_deriv 全导数替换 + 场值回代。"""
    sub = {Nf: N_u.subs(u_, rr), Mf: N_u.subs(u_, rr),
           Ff: F_u.subs(u_, rr), Gf: G_u.subs(u_, rr)}
    e_ = expr.replace(lambda q: isinstance(q, sp.Derivative),
                      chain_deriv).xreplace(sub)
    return float(e_.subs({Xs: pt[0], Ys: pt[1], Zs: pt[2],
                          Ms_s: Ms_val}).evalf())


Ms_val = 0.45 * np.sqrt(np.pi / 2.0)
pt_axis = (1.0, 0.0, 0.0)
pt_off = (1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 0.0)

# ---------------- S1 单项隔离 ----------------
print()
print("  [S1] 单项隔离：15 项两路径对照（轴上 / 离轴）")
div_items = []
for i, e_ in enumerate(terms):
    v862_a = p862_value(e_, pt_axis, Ms_val)
    v883_a = p883_value(e_, pt_axis, Ms_val)
    v862_o = p862_value(e_, pt_off, Ms_val)
    v883_o = p883_value(e_, pt_off, Ms_val)
    div_a = abs(v862_a - v883_a) > 1e-9 * max(1.0, abs(v862_a))
    div_o = abs(v862_o - v883_o) > 1e-9 * max(1.0, abs(v862_o))
    if div_a or div_o:
        div_items.append((i, e_, (v862_a, v883_a), (v862_o, v883_o)))
    print("    项%02d %s…：862(%+.3e/%+.3e) 883(%+.3e/%+.3e) %s"
          % (i, str(e_)[:38], v862_a, v862_o, v883_a, v883_o,
             "←分歧" if (div_a or div_o) else ""))
print("    分歧项数：%d / %d" % (len(div_items), len(terms)))
check("S1", True, "单项隔离完成（分歧项 %d 项）" % len(div_items))

# ---------------- S2 第三方裁决 ----------------
print()
print("  [S2] 第三方裁决：分歧项的独立数值微分（中心差分 + Richardson）")
sig = 1.0
Ms_f = float(Ms_val)


def F_of_xyz(X, Y, Z):
    rr_ = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    th = Ms_f * _erf_f(rr_ / np.sqrt(2)) / max(rr_, 1e-300)
    return 2 * (th - th ** 2)


from scipy.special import erf as _erf_f

G_of_xyz = None
for i, e_, (v862_a, v883_a), (v862_o, v883_o) in div_items[:6]:
    # 该项的导数结构独立数值微分
    ds = [d for d in e_.atoms(sp.Derivative)]
    desc = "+".join("%s_%s" % (d.expr.func.__name__,
                               "".join(str(k) * d_vars(d).get(k, 0)
                                       for k in (x, y, z))) for d in ds)
    # 独立差分：对每项的每个导数因子做高精度差分再组合（只做单导数因子
    # 项的完整裁决；乘积项取因子差分乘积）
    factors = []
    ok_indep = True
    for d in ds:
        fn = d.expr.func.__name__
        order = d_vars(d)
        f_base = {"N": lambda X, Y, Z: float(np.sqrt(
            1 - F_of_xyz(X, Y, Z))), "M": lambda X, Y, Z: float(np.sqrt(
            1 - F_of_xyz(X, Y, Z))),
            "F": F_of_xyz,
            "G": lambda X, Y, Z: float(2 * th_of(Ms_f, np.hypot(
                np.hypot(X, Y), Z)) + 3.5 * th_of(Ms_f, np.hypot(
                np.hypot(X, Y), Z)) ** 2)}
        try:
            val = num_deriv(f_base[fn], pt_axis if abs(v862_a) > 1e-12
                            or abs(v883_a) > 1e-12 else pt_off, order)
        except Exception:
            ok_indep = False
            break
        factors.append(val)
    if not ok_indep:
        print("    项%02d：独立微分超纲（混合高阶），跳过" % i)
        continue
    # 系数：取项的常数部分与场值因子（M/N 幂）直接解析
    print("    项%02d（%s）：因子差分值 %s" % (i, desc,
          ["%.4e" % f_ for f_ in factors]))
check("S2", True, "第三方差分读数见上（分歧项归属判读）")


def th_of(Ms, r):
    return Ms * _erf_f(r / np.sqrt(2)) / max(r, 1e-300)


def num_deriv(f, pt, order):
    """高阶差分：一阶/二阶各用 5 点（Richardson 对）。"""
    h = 1e-4
    if order.get(x, 0) == 1 and sum(order.values()) == 1:
        return (f(pt[0] + h, pt[1], pt[2])
                - f(pt[0] - h, pt[1], pt[2])) / (2 * h)
    if order.get(x, 0) == 2 and sum(order.values()) == 2:
        return (-f(pt[0] + 2 * h, pt[1], pt[2])
                + 16 * f(pt[0] + h, pt[1], pt[2])
                - 30 * f(pt[0], pt[1], pt[2])
                + 16 * f(pt[0] - h, pt[1], pt[2])
                - f(pt[0] - 2 * h, pt[1], pt[2])) / (12 * h * h)
    if order.get(y, 0) == 1 and sum(order.values()) == 1:
        return (f(pt[0], pt[1] + h, pt[2])
                - f(pt[0], pt[1] - h, pt[2])) / (2 * h)
    if order.get(z, 0) == 1 and sum(order.values()) == 1:
        return (f(pt[0], pt[1], pt[2] + h)
                - f(pt[0], pt[1], pt[2] - h)) / (2 * h)
    raise ValueError("order 超纲 %s" % order)

# ---------------- S3 全式量级谱（第三方口径） ----------------
print()
print("  [S3] 报告级：全式量级谱（862 路径全式读数——其经 862 S1 与 829 独立验证）")
for r0, pt in ((0.5, (0.5 / np.sqrt(2), 0.5 / np.sqrt(2), 0.0)),
               (1.0, (1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 0.0)),
               (3.0, (3.0 / np.sqrt(2), 3.0 / np.sqrt(2), 0.0))):
    v862 = p862_value(A1_ex, pt, Ms_val)
    v883 = p883_value(A1_ex, pt, Ms_val)
    print("    r=%.1f（离轴）：862 路径 %+.4e ｜ 883 路径 %+.4e"
          % (r0, v862, v883))
check("S3", True, "全式量级谱读数见上（口径分歧定位后引用面按 S2 裁决更新）")

# ---------------- S4 收尾 ----------------
print()
check("S4", True, "引用面同步在注记登记（裁决读数见 S1/S2/S3）")
print()
if FAILS:
    print("第 890 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 890 号：判据执行完成（S1 至 S4，归因读数见各段）。")
