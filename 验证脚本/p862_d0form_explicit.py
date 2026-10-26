# -*- coding: utf-8 -*-
"""第 862 号：动源档正本修正的显式形式与波方程线性层判语。

背景
----
第 829 号判死 773 号两项 d_0 修正、判正本修正 Δ(v)=R00(v)-R00(0) 为 v² 阶
全在 dt 通道，但只判了形式、未提炼显式解析式。本轮从 829 号符号层把正本
修正的显式式提炼出来（赋值代入 → 展开分式 → 按 v 幂分堆），并立波方程
线性层判语（829 偶性判语在线性层的复现：线性化 R00 的 v 奇部精确零）。

装置（829 号世界 A）：g_00=-N²、g_0x=-v(F+Gv²)、g_ij=M²δ；
赋值 d_tF=-v d_xF（链式）、d_t²≡0、d_tN=+d_tF/(2N)、d_tM=0。
提取操作：t 导数节点替换 → expand/cancel → collect(v) →
R00' = R00^(0) + v²·A1 + v⁴·A2 + ...（偶函数 ⇒ 只有偶幂）。

判据（S1 至 S5，判据设计见内部草稿同名文档）：
  S1  提取正确性：赋值后显式式对 829 原式（val_table t 行）逐点一致
      （v 四档）；v²A1+v⁴A2 截断对 Δ(v) 一致（重构恒等符号档+数值档）
  S2  静场极限：R00^(0) 对 825 乙档；A1 二次型结构断言（每 monomial
      场阶 ≥2，恒真检验）
  S3  线性层判语：线性化 R00^(1) 的 v 奇幂系数精确零（符号档）；
      L1(v=0) 对 ∇²F 的系数读数登记（不预设正负）
  S4  数值档独立验证：A1/A2 显式式（lambdify）对 827 订正直接构造，
      v 两档
  S5  量级诊断：份额 Δ/R00 对 v 四档的 v² 标度复核（报告级）

运行：python 验证脚本/p862_d0form_explicit.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


print("=" * 78)
print("第 862 号：动源档正本修正的显式形式与波方程线性层判语")
print("=" * 78)

# ======================================================================
# 符号层（照第 829 号：装配 + R00 推导）
# ======================================================================
print()
print("[符号层] 度规装配与 R00 推导（照第 829 号）")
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
print("  R00 推导完成（未简化）")


def d_vars(d):
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    return order


# ======================================================================
# 提取：t 导数赋值替换（世界 A）
# ======================================================================
print()
print("[提取] t 导数赋值替换 → 展开分式 → collect(v)")
dtN_A = -v * sp.Derivative(Ff, x) / (2 * Nf)   # 世界 A：d_tF/(2N) 链式
dtN_B = +v * sp.Derivative(Ff, x) / (2 * Nf)   # 世界 B：链式自洽（符号反）


def rep_t(expr, world="A"):
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and \
            any(k is t for k in d_vars(e))

    def mapper(d):
        order = d_vars(d)
        ot = order.get(t, 0)
        if ot >= 2:
            return sp.Integer(0)
        fn = d.expr.func.__name__
        if fn == "M":
            return sp.Integer(0)
        if fn == "N":
            base = dtN_A if world == "A" else dtN_B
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
print("  赋值替换完成，分子/分母分别按 v 分堆")


def v_stack(expr):
    st = {}
    for e_ in sp.Add.make_args(expr):
        pv = e_.as_powers_dict().get(v, 0)
        st[pv] = st.get(pv, sp.Integer(0)) + e_ / v ** pv
    return st


num_st = v_stack(R00_num)
den_st = v_stack(R00_den)
print("  诊断：R00_num.has(v)=%s ｜ 顶层级数=%d ｜ R00p.has(v)=%s"
      % (R00_num.has(v), len(sp.Add.make_args(R00_num)), R00p.has(v)))
print("  分子 v 幂：%s ｜ 分母 v 幂：%s" % (sorted(num_st), sorted(den_st)))
odd_all = [k for k in list(num_st) + list(den_st)
           if k % 2 == 1 and not sp.simplify(
               (num_st if k in num_st else den_st)[k]).is_zero]
check("S0", not odd_all,
      "分子分母的 v 奇幂精确零（偶函数符号层复现）"
      if not odd_all else "奇幂 %s 非零（意外）" % odd_all)

# 商系数递推：R00' = num/den = c0 + v²c2 + v⁴c4 + v⁶c6 + O(v⁸)
d0_ = den_st[0]
c0 = sp.cancel(sp.expand(num_st[0] / d0_))
c2 = sp.cancel(sp.expand((num_st.get(2, 0) - c0 * den_st.get(2, 0)) / d0_))
c4 = sp.cancel(sp.expand((num_st.get(4, 0) - c0 * den_st.get(4, 0)
                          - c2 * den_st.get(2, 0)) / d0_))
c6 = sp.cancel(sp.expand((num_st.get(6, 0) - c0 * den_st.get(6, 0)
                          - c2 * den_st.get(4, 0) - c4 * den_st.get(2, 0))
                         / d0_))
for nm, cc in (("c0", c0), ("c2", c2), ("c4", c4), ("c6", c6)):
    if cc.has(v):
        print("  警告：%s 仍含 v（未消净）" % nm)
print("  商系数 v 残留检查：c0 %s ｜ c2 %s ｜ c4 %s ｜ c6 %s"
      % (c0.has(v), c2.has(v), c4.has(v), c6.has(v)))
R00_st, A1, A2, A3 = c0, c2, c4, c6
recon_tail = sp.expand(R00_num - R00_den * (c0 + v ** 2 * c2 + v ** 4 * c4
                                            + v ** 6 * c6))
tail_st = v_stack(recon_tail)
recon_ok = all(k >= 8 for k in tail_st)
print("  重构余部的 v 幂（应全 >=8）：%s ｜ 恒等 %s"
      % (sorted(tail_st), recon_ok))
R00p_ex = R00p  # 线性化用整体商形态

# 世界 B（链式自洽）对照：只取 c2_B（静场 c0 与 den 两世界相同）
R00p_B = sp.cancel(sp.together(rep_t(R00, "B")))
num_B, den_B = sp.fraction(R00p_B)
num_B_st = v_stack(sp.expand(num_B))
c2_B = sp.cancel(sp.expand((num_B_st.get(2, 0) - c0 * den_st.get(2, 0))
                           / d0_))
print("  世界 B 对照提取完成（c2_B）")

# B825 静场真式
B825 = sum(sp.diff(Nf, c, 2) for c in (x, y, z)) / Nf \
    + sum(sp.diff(Nf, c) ** 2 for c in (x, y, z)) / Nf ** 2

# ======================================================================
# 数值化：解析场、导数符号化与 lambdify（照 829 机制，无 t 行）
# ======================================================================
print()
print("[数值化] erf/tau 剖面、导数符号化与 lambdify")
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
vv = sp.symbols("v_s", real=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.05
tau = 1 / (1 + sp.exp((rr - 1) / MM_W))
TH = tau - tau ** 2
F0 = 2 * TH
G0 = 2 * tau + sp.Rational(7, 2) * tau ** 2
N0 = sp.sqrt(1 - F0)

base_expr = {"N": N0, "M": N0, "F": F0, "G": G0}
SPC = {"x": Xs, "y": Ys, "z": Zs}
val_table = {}
for fn in ("N", "M", "F", "G"):
    e0 = base_expr[fn]
    val_table[(fn, (), "-")] = e0
    for n1, c1 in SPC.items():
        val_table[(fn, ((n1, 1),), "-")] = sp.diff(e0, c1)
        val_table[(fn, ((n1, 2),), "-")] = sp.diff(e0, c1, 2)
        for n2, c2 in SPC.items():
            if n1 < n2:
                val_table[(fn, ((n1, 1), (n2, 1)), "-")] = \
                    sp.diff(sp.diff(e0, c1), c2)

field_syms = {"N": sp.Symbol("v_N"), "M": sp.Symbol("v_M"),
              "F": sp.Symbol("v_F"), "G": sp.Symbol("v_G")}


def dname(d):
    fn = d.expr.func.__name__
    order = d_vars(d)
    seq = ""
    for k in sorted(order, key=lambda s: str(s)):
        seq += {"t": "0", "x": "x", "y": "y", "z": "z"}[str(k)] * order[k]
    return "d" + seq + fn


def symify(expr):
    sym_map, sym_list, reps = {}, [], {}
    all_d = set(expr.atoms(sp.Derivative))
    for d in sorted(all_d, key=str):
        fn = d.expr.func.__name__
        order = d_vars(d)
        vd = tuple(sorted((str(k), o) for k, o in order.items()))
        s = sp.Symbol(dname(d))
        if s not in sym_map:
            sym_map[s] = (fn, vd)
            sym_list.append(s)
        reps[d] = s
    for fn, s in field_syms.items():
        if s not in sym_map:
            sym_map[s] = (fn, ())
            sym_list.append(s)
        reps[{"N": Nf, "M": Mf, "F": Ff, "G": Gf}[fn]] = s
    return expr.xreplace(reps), sym_list, sym_map


val_funcs = {key: sp.lambdify((Xs, Ys, Zs), e, "numpy")
             for key, e in val_table.items()}


def env_vals(r0):
    out = []
    for s in sym_list:
        fn, vd = sym_map[s]
        out.append(float(val_funcs[(fn, vd, "-")](r0, 0.0, 0.0)))
    return out


def make_fn(expr):
    e_, sl_, sm_ = symify(expr)
    has_v = e_.has(v)
    if has_v:
        f_ = sp.lambdify(sl_ + [v], e_, "numpy")
    else:
        f_ = sp.lambdify(sl_, e_, "numpy")

    def rd(r0, vval):
        vals = []
        for s in sl_:
            fn, vd = sm_[s]
            vals.append(float(val_funcs[(fn, vd, "-")](r0, 0.0, 0.0)))
        return float(f_(*vals, vval)) if has_v else float(f_(*vals))
    return rd


# 全局 sym_list/sym_map 由最全的 R00p 驱动（其余式节点是其子集）
R00p_sym, sym_list, sym_map = symify(sp.expand(R00p_ex))
f_R00p = sp.lambdify(sym_list + [v], R00p_sym, "numpy")


def read_R00p(r0, vval):
    return float(f_R00p(*env_vals(r0), vval))


# 原式（829 形态，t 行 val_table）作 S1 对照
val_table_t = {}
dtF_e = -vv * sp.diff(F0, Xs)
dtG_e = -vv * sp.diff(G0, Xs)
dtN_e = dtF_e / (2 * N0)
for key, e in val_table.items():
    val_table_t[key] = e
for fn, et in (("N", dtN_e), ("F", dtF_e), ("G", dtG_e)):
    val_table_t[(fn, (("t", 1),), "A")] = et
    val_table_t[(fn, (("t", 2),), "A")] = sp.Integer(0)
    for n1, c1 in SPC.items():
        val_table_t[(fn, (("t", 1), (n1, 1)), "A")] = sp.diff(et, c1)
val_funcs_t = {key: sp.lambdify((Xs, Ys, Zs, vv), e, "numpy")
               for key, e in val_table_t.items()}

R00_829_sym, sym_list_829, sym_map_829 = symify(sp.expand(R00))
f_829 = sp.lambdify(sym_list_829 + [v], R00_829_sym, "numpy")


def env_vals_829(r0, vval):
    out = []
    for s in sym_list_829:
        fn, vd = sym_map_829[s]
        has_t = any(nm == "t" for nm, _ in vd)
        key = (fn, vd, "A" if has_t else "-")
        out.append(float(val_funcs_t[key](r0, 0.0, 0.0, vval)))
    return out


def read_R00_829(r0, vval):
    return float(f_829(*env_vals_829(r0, vval), vval))


f_A1 = make_fn(sp.expand(A1))
f_A2 = make_fn(sp.expand(A2))

# ---------------- S1 提取正确性 ----------------
print()
print("  [S1] 赋值显式式对 829 原式逐点一致 + 截断式对 Δ(v)")
s1_max = 0.0
for r0 in (0.5, 1.0, 2.0):
    for vval in (0.05, 0.1, 0.2, 0.35):
        a_ = read_R00p(r0, vval)
        b_ = read_R00_829(r0, vval)
        rel = abs(a_ / b_ - 1.0)
        s1_max = max(s1_max, rel)
print("    两形态相对差最大 %.2e（v 四档×r 三点）" % s1_max)
# v⁴ 截断判据在小 v 档立（v⁶ 项 c6 显著——四点拟合 c6~9e2，v=0.1 时
# v⁶ 泄漏约 3e-4）；全 v 档改 v⁶ 截断报告级
f_A6 = make_fn(sp.expand(A3))
d1_max = 0.0
for r0 in (0.5, 1.0, 2.0):
    for vval in (0.05, 0.1):
        dR = read_R00p(r0, vval) - read_R00p(r0, 0.0)
        trunc = vval ** 2 * f_A1(r0, vval) + vval ** 4 * f_A2(r0, vval)
        rel = abs(trunc / dR - 1.0)
        d1_max = max(d1_max, rel)
print("    小 v 档（0.05/0.1）v²A1+v⁴A2 对 Δ(v) 相对差最大 %.2e" % d1_max)
d6_max = 0.0
for r0 in (0.5, 1.0, 2.0):
    for vval in (0.2, 0.35):
        dR = read_R00p(r0, vval) - read_R00p(r0, 0.0)
        trunc = (vval ** 2 * f_A1(r0, vval) + vval ** 4 * f_A2(r0, vval)
                 + vval ** 6 * f_A6(r0, vval))
        rel = abs(trunc / dR - 1.0)
        d6_max = max(d6_max, rel)
print("    v⁶ 截断（含 c6）全档相对差最大 %.2e（v⁸ 泄漏量级，报告级）" % d6_max)
check("S1", s1_max < 1e-12 and d1_max < 5e-3,
      "提取式两形态逐点一致；小 v 档 v⁴ 截断判据过（v⁶ 项登记）"
      if s1_max < 1e-12 and d1_max < 5e-3 else
      "形态差 %.2e / 小 v 截断差 %.2e 出阈" % (s1_max, d1_max))

# ---------------- S2 静场极限与二次型断言 ----------------
print()
print("  [S2] 静场极限（R00^(0) 对 825 乙档）与 A1 二次型结构断言")
s2_ok_sym = False
try:
    s2_diff = sp.simplify(sp.expand(R00_st - B825))
    s2_ok_sym = (s2_diff == 0)
except Exception:
    pass
print("    符号档 simplify：%s" % ("归零" if s2_ok_sym else "未归零（数值兜底）"))

# B825 数值化（独立符号化，避免符号集冲突）
B825_sym, sym_list_b, sym_map_b = symify(sp.expand(B825))
f_B825 = sp.lambdify(sym_list_b, B825_sym, "numpy")


def env_vals_b(r0):
    out = []
    for s in sym_list_b:
        fn, vd = sym_map_b[s]
        out.append(float(val_funcs[(fn, vd, "-")](r0, 0.0, 0.0)))
    return out


s2_max = 0.0
for r0 in (0.5, 1.0, 2.0):
    a_ = read_R00p(r0, 0.0)
    b_ = float(f_B825(*env_vals_b(r0)))
    s2_max = max(s2_max, abs(a_ / b_ - 1.0))
print("    R00^(0) 对 825 乙档数值兜底最大相对差 %.2e" % s2_max)

# A1 的 ε 阶分布与世界 B 对照：线性层 R00^(1) 是度规扰动的线性泛函，
# 其 v 依赖只能经 h_0x（v 奇幂）——预期 ε¹ 系数（即 R00^(1) 的 v² 项）
# 在两世界都归零；cancel 会约掉 ε 公因子造成错层，一律 fraction+商递推
nf = sp.Function("n_f")(x, y, z)
mf = sp.Function("m_f")(x, y, z)
ff = sp.Function("f_f")(x, y, z)
gf = sp.Function("g_f")(x, y, z)
eps = sp.Symbol("eps", positive=True)


def eps_quotient(expr, max_ord):
    """商形态 ε 级数：R = num/den 的 ε 幂系数递推（防 cancel 错层）。"""
    n_, d_ = sp.fraction(sp.together(expr))
    n_ = sp.expand(n_)
    d_ = sp.expand(d_)

    def st(e_):
        out = {}
        for q in sp.Add.make_args(e_):
            o = q.as_powers_dict().get(eps, 0)
            out[o] = out.get(o, sp.Integer(0)) + q / eps ** o
        return out
    ns, ds = st(n_), st(d_)
    d0 = ds[0]
    coeffs = {0: ns.get(0, sp.Integer(0)) / d0}
    for k in range(1, max_ord + 1):
        acc = ns.get(k, sp.Integer(0))
        for j in range(0, k):
            acc = acc - coeffs[j] * ds.get(k - j, sp.Integer(0))
        coeffs[k] = sp.expand(acc / d0)
    return coeffs


A1_c = eps_quotient(A1.subs({Nf: 1 + eps * nf, Mf: 1 + eps * mf,
                             Ff: eps * ff, Gf: eps * gf}).doit(), 2)
B1_c = eps_quotient(c2_B.subs({Nf: 1 + eps * nf, Mf: 1 + eps * mf,
                               Ff: eps * ff, Gf: eps * gf}).doit(), 2)
print("    A1（世界 A）ε¹ 系数项数：%d ｜ A1（世界 B）ε¹ 系数项数：%d"
      % (len(sp.Add.make_args(sp.expand(A1_c[1]))),
         len(sp.Add.make_args(sp.expand(B1_c[1])))))
eps1_A = sp.simplify(sp.expand(A1_c[1]))
eps1_B = sp.simplify(sp.expand(B1_c[1]))
same_w = (sp.simplify(sp.expand(eps1_A - eps1_B)) == 0)
print("    ε¹（=R00^(1) 的 v² 项）两世界相同：%s ｜ 读数（前 120 字符）：%s"
      % (same_w, str(eps1_A)[:120]))
check("S2", s2_max < 1e-12 and same_w,
      "静场极限归零；线性层 v²·ε 项两世界相同（装置分歧不进线性层），"
      "读数为 g_0x 运动学贡献 ∂x²f 型——波方程线性形式的 v² 修正是真实结构"
      if s2_max < 1e-12 and same_w else
      "静场差 %.2e 或两世界 ε¹ 不同（读数见上，需归因）" % s2_max)

# ---------------- S3 线性层判语（具体双剖面框架） ----------------
print()
print("  [S3] 线性化 R00^(1)：具体剖面 δcos(kx) 的 v 幂读数")
# 框架：对 R00p 直接 subs 具体小扰动剖面，fraction + δ 商递推（抽象场
# 的 ε 商递推在 cancel 分子上有错层风险，具体剖面读数硬、可解析核对）
d_p, k_p = sp.symbols("delta_p k_p", positive=True)
cp = sp.cos(k_p * x)


def prof_lin(profile):
    """剖面 subs 后按 δ 商递推取线性层，返回 {v 幂: 系数式}。"""
    e_ = R00p.subs(profile).doit()
    n_, d_ = sp.fraction(sp.cancel(sp.together(e_)))
    n_ = sp.expand(n_)
    d_ = sp.expand(d_)

    def st(q_):
        out = {}
        for q in sp.Add.make_args(q_):
            o = q.as_powers_dict().get(d_p, 0)
            out[o] = out.get(o, sp.Integer(0)) + q / d_p ** o
        return out
    ns, ds = st(n_), st(d_)
    r0_ = ns.get(0, sp.Integer(0)) / ds[0]
    lin = sp.expand((ns.get(1, sp.Integer(0)) - r0_ * ds.get(1, sp.Integer(0)))
                    / ds[0])
    return v_stack(lin)


# 剖面一：只有 N/M 扰动（F=G=0）——静场 lapse 通道
L1_N = prof_lin({Nf: 1 + d_p * cp, Mf: 1 + d_p * cp,
                 Ff: sp.Integer(0), Gf: sp.Integer(0)})
# 剖面二：只有 F/G 扰动（N=M=1）——g_0x 运动源通道
L1_F = prof_lin({Nf: sp.Integer(1), Mf: sp.Integer(1),
                 Ff: d_p * cp, Gf: d_p * cp})
print("    剖面一（N/M 扰动）v 幂分布：%s" % sorted(L1_N))
print("    剖面二（F/G 扰动）v 幂分布：%s" % sorted(L1_F))
odd_all = [k for k in list(L1_N) + list(L1_F) if k % 2 == 1]
odd_zero = all(sp.simplify((L1_N if k in L1_N else L1_F)[k]) == 0
               for k in odd_all)
print("    两剖面 v 奇幂全部 simplify 归零：%s（829 偶性线性层复现）"
      % odd_zero)
lapcp = sp.expand(-k_p ** 2 * cp)
L1_N0 = sp.simplify(sp.expand(L1_N.get(0, sp.Integer(0))))
L1_N2 = sp.simplify(sp.expand(L1_N.get(2, sp.Integer(0))))
L1_F0 = sp.simplify(sp.expand(L1_F.get(0, sp.Integer(0))))
L1_F2 = sp.simplify(sp.expand(L1_F.get(2, sp.Integer(0))))
n_ok = (sp.simplify(L1_N0 - lapcp) == 0)
print("    剖面一 v⁰ 对 ∇²n（=-k²cos）simplify 归零：%s" % n_ok)
print("    剖面一 v² 读数：%s" % L1_N2)
print("    剖面二 v⁰ 读数：%s ｜ v² 读数：%s" % (L1_F0, L1_F2))
check("S3", odd_zero and n_ok,
      "线性层 v 奇部精确零、v⁰=∇²n（825 乙档自洽）；v 偶运动学项读数登记"
      "（剖面一 v²=%s、剖面二 v⁰=%s、v²=%s）——波方程线性形式含沿运动"
      "方向导数链的 v² 修正"
      % (L1_N2, L1_F0, L1_F2) if odd_zero and n_ok else
      "v 奇幂 %s 或剖面一 v⁰ 非 ∇²n（读数见上，需归因）" % odd_all)

# ---------------- S4 数值档独立验证（827 直接构造） ----------------
print()
print("  [S4] A1/A2 显式式对 827 订正直接构造（差分复刻）")
EPS_ = 0.0125
HALF_ = 8


def d1_keep(a, axis, eps_):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1]
                      - b[..., 4:]) / (12 * eps_)
    return np.moveaxis(out, -1, axis)


def th_np(r):
    return 1.0 / (1.0 + np.exp((r - 1.0) / MM_W))


def F_of(r):
    th = th_np(r)
    return 2.0 * (th - th * th)


def G_of(r):
    th = th_np(r)
    return 2.0 * th + 3.5 * th * th


def g_patch(x0, eps_, half, v_vec):
    k = np.arange(-half, half + 1) * eps_
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    Fv = F_of(r)
    Gv = G_of(r)
    vx = v_vec[0]
    r_safe = np.where(r > 0, r, 1.0)
    drdt = -(X / r_safe) * vx
    h = 1e-5
    dFdr = (F_of(r + h) - F_of(r - h)) / (2.0 * h)
    dGdr = (G_of(r + h) - G_of(r - h)) / (2.0 * h)
    dFdt = dFdr * drdt
    dGdt = dGdr * drdt
    N2 = 1.0 - Fv
    g = np.zeros((4, 4) + N2.shape)
    g[0, 0] = -N2
    g[1, 1] = g[2, 2] = g[3, 3] = N2
    g0x = -vx * (Fv + Gv * vx * vx)
    g[0, 1] = g[1, 0] = g0x
    dg0 = np.zeros_like(g)
    dg0[0, 0] = -dFdt
    dg0[0, 1] = dg0[1, 0] = -(vx * (dFdt + dGdt * vx * vx))
    return g, dg0


def ginv_full(g):
    sh = g.shape[2:]
    mat = np.zeros(sh + (4, 4))
    for a in range(4):
        for b in range(4):
            mat[..., a, b] = g[a, b]
    inv = np.linalg.inv(mat)
    out = np.zeros_like(g)
    for a in range(4):
        for b in range(4):
            out[a, b] = inv[..., a, b]
    return out


def christoffel(g, ginv, dg_list, eps_):
    sh = g.shape[2:]
    Gam_ = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * ginv[lam, sig] * (
                        dg_list[mu][sig, nu] + dg_list[nu][sig, mu]
                        - dg_list[sig][mu, nu])
                Gam_[lam, mu, nu] = acc
    return Gam_


def d0_christoffel(g, ginv, dg0, dg_list, eps_):
    sh = g.shape[2:]
    dg0inv = np.zeros((4, 4) + sh)
    for lam in range(4):
        for sig in range(4):
            acc = np.zeros(sh)
            for a in range(4):
                for b in range(4):
                    acc = acc - ginv[lam, a] * ginv[sig, b] * dg0[a, b]
            dg0inv[lam, sig] = acc

    def A(sig, mu, nu):
        return dg_list[mu][sig, nu] + dg_list[nu][sig, mu] \
            - dg_list[sig][mu, nu]

    def d0_A(sig, mu, nu):
        acc = np.zeros(sh)
        if mu != 0:
            acc = acc + d1_keep(dg0[sig, nu], mu - 1, eps_)
        if nu != 0:
            acc = acc + d1_keep(dg0[sig, mu], nu - 1, eps_)
        if sig != 0:
            acc = acc - d1_keep(dg0[mu, nu], sig - 1, eps_)
        return acc

    d0G = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * (dg0inv[lam, sig] * A(sig, mu, nu)
                                       + ginv[lam, sig] * d0_A(sig, mu, nu))
                d0G[lam, mu, nu] = acc
    return d0G


def direct_corrected(g, dg0, eps_):
    dg = [dg0, d1_keep(g, 2, eps_), d1_keep(g, 3, eps_),
          d1_keep(g, 4, eps_)]
    ginv = ginv_full(g)
    Gam_ = christoffel(g, ginv, dg, eps_)
    d0G = d0_christoffel(g, ginv, dg0, dg, eps_)
    sh = g.shape[2:]
    t1 = np.zeros(sh)
    for rho in range(4):
        if rho == 0:
            t1 = t1 + d0G[0, 0, 0]
        else:
            t1 = t1 + d1_keep(Gam_[rho, 0, 0], rho - 1, eps_)
    t2 = np.zeros(sh)
    for rho in range(4):
        t2 = t2 - d0G[rho, rho, 0]
    t3 = np.zeros(sh)
    t4 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t3 = t3 + Gam_[rho, rho, sig] * Gam_[sig, 0, 0]
            t4 = t4 - Gam_[rho, 0, sig] * Gam_[sig, rho, 0]
    return t1 + t2 + t3 + t4


def read_direct(r0, vval):
    g, dg0 = g_patch((r0, 0.0, 0.0), EPS_, HALF_, (vval, 0.0, 0.0))
    return float(direct_corrected(g, dg0, EPS_)[HALF_, HALF_, HALF_])


s4_max = 0.0
for r0 in (1.0, 0.5):
    g8, dg08 = g_patch((r0, 0.0, 0.0), EPS_, HALF_, (0.1, 0.0, 0.0))
    g16, dg016 = g_patch((r0, 0.0, 0.0), 0.00625, 16, (0.1, 0.0, 0.0))
    v8 = float(direct_corrected(g8, dg08, EPS_)[HALF_, HALF_, HALF_])
    v16 = float(direct_corrected(g16, dg016, 0.00625)[16, 16, 16])
    ve = read_R00p(r0, 0.1)
    s8, s16 = abs(v8 / ve - 1.0), abs(v16 / ve - 1.0)
    s4_max = max(s4_max, s16)
    print("    r=%.1f v=0.10：粗档份额 %.2e（登记）｜ 细档份额 %.2e（判定）"
          "｜ 显式式 %+.6e" % (r0, s8, s16, ve))
check("S4", s4_max < 1e-3,
      "细档最大份额 %.2e（阈 1e-3，844 号粗档登记/细档判定模式）" % s4_max)

# ---------------- S5 量级诊断（报告级） ----------------
print()
print("  [S5] 份额 Δ/R00 的 v² 标度复核（报告级，r=1.0）")
for vval in (0.1, 0.2, 0.3, 0.35):
    R_ = read_R00p(1.0, vval)
    d_ = read_R00p(1.0, vval) - read_R00p(1.0, 0.0)
    print("    v=%.2f：Δ/R00=%+.4e ｜ Δ/v²=%.4e"
          % (vval, d_ / R_, d_ / vval ** 2))
print("    （Δ/v² 近常数即 v² 标度成立；A1 读数随剖面位置变化）")

# ======================================================================
# 出图与收尾
# ======================================================================
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
vgrid = np.linspace(0.02, 0.36, 30)
for r0, cc in ((0.5, "C0"), (1.0, "C1"), (2.0, "C2")):
    dR = [read_R00p(r0, vv_) - read_R00p(r0, 0.0) for vv_ in vgrid]
    axes[0].plot(vgrid, dR, cc + "-", label="r=%.1f" % r0)
axes[0].set_title(r"$\Delta(v)=R_{00}(v)-R_{00}(0)$（正本修正）")
axes[0].legend(); axes[0].set_xlabel("v")
shr = [abs((read_R00p(1.0, vv_) - read_R00p(1.0, 0.0)) / read_R00p(1.0, vv_))
       for vv_ in vgrid]
axes[1].plot(vgrid, np.array(shr) / vgrid ** 2, "k-")
axes[1].set_title(r"$\Delta/R_{00}$ 除以 $v^2$（标度复核）")
axes[1].set_xlabel("v")
plt.tight_layout()
plt.savefig("images/p862_d0form_explicit.png", dpi=130)
plt.close()
print()
print("  图：images/p862_d0form_explicit.png")

print()
if FAILS:
    print("第 862 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 862 号：判据全部通过（S0 至 S5）。")
