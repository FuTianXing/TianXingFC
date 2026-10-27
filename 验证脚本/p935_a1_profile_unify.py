# -*- coding: utf-8 -*-
"""第 935 号：A1 提取链与 f_A1 四倍差的单项对照——剖面同一化判别。

背景
----
第 893 号 S4 转深：A1 提取链（-70.24，890/893 号 Ms=0.45*sqrt(pi/2)
振幅剖面）与 f_A1（-300，862 号振幅 1 sigmoid 剖面）差 4.27 倍。侦察
发现两脚本数值化机制同构（890 号 S1 已证 p862_value 与 chain_deriv
同剖面零分歧），而剖面振幅实测不同：862 号 tau 振幅 1（F 峰 0.5 于
r=1），890/893 号 Ms=0.564（F 峰 0.405）。A1(lam)=a*lam+b*lam^2 两点
自洽检查（a 约 103、b 约 -403）表明剖面错配即可解释 4 倍差。本判据
把剖面自由度隔离定位，并重审 893 号联立不闭合的剖面成分。

判据（S1 至 S4）：
  S1  剖面同一化：890 号 A1 符号式在振幅 1 剖面下对锚 -300（轴上 r=1，
      5% 窗；r=0.5/2.0 报告级）
  S2  机制复刻锚定：862 号 val_funcs 表查机制复刻，双剖面双路径对照
      （Ms=0.564 复现 -70.24、Ms=1.0 落 -300 邻域，两路径 1e-9 一致）
  S3  剖面族扫描：A1/A2 对 Ms 四档扫描（两端锚定）+ 15 项逐项双档
      比值谱（4 倍差的项级分布，报告级）
  S4  联立重审：振幅 1 剖面下 v 标度联立对符号层 Δ(v) 闭合（v 小档
      v^4 截断复现 862 号 S1 判据 5e-3、大档 v^6 截断 1e-2）+ 四档
      Δ(v)/v^2 对联立同框（893 号 S2 口径重审）

运行：python 验证脚本/p935_a1_profile_unify.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 935 号：A1 提取链与 f_A1 四倍差的单项对照（剖面同一化）")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层：890 号同款提取（A1/A2/A3 复推）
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
        return isinstance(e, sp.Derivative) and d_vars(e).get(t, 0) >= 1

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
A2 = sp.cancel(sp.expand((num_st.get(4, 0) - c0 * den_st.get(4, 0)
                          - A1 * den_st.get(2, 0)) / d0_))
A3 = sp.cancel(sp.expand((num_st.get(6, 0) - c0 * den_st.get(6, 0)
                          - A1 * den_st.get(4, 0) - A2 * den_st.get(2, 0))
                         / d0_))
for nm, cc in (("A1", A1), ("A2", A2), ("A3", A3)):
    assert not cc.has(v), "%s 商递推后仍含 v" % nm
A1_ex = sp.expand(A1)
A2_ex = sp.expand(A2)
A3_ex = sp.expand(A3)
terms = sp.Add.make_args(A1_ex)
print("  A1/A2/A3 复推完成（A1 展开形态 %d 项）" % len(terms))

# ======================================================================
# 剖面层：Ms 振幅参数化（890 号 sigmoid 剖面，Ms 可调）
# ======================================================================
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
Ms_s = sp.symbols("M_s", positive=True)
u_ = sp.Symbol("u_", positive=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.05
th_u = Ms_s * (1 / (1 + sp.exp((u_ - 1.0) / MM_W)))
F_u = 2 * (th_u - th_u ** 2)
G_u = 2 * th_u + sp.Rational(7, 2) * th_u ** 2
N_u = sp.sqrt(1 - F_u)
MS_890 = 0.45 * np.sqrt(np.pi / 2.0)     # 890/893 号提取链档（0.564）
MS_UNIT = 1.0                            # 862 号 f_A1 与 829 数值档

# ======================================================================
# 数值化路径一：p862_value（890 号表查式，导数符号式按 (fn,order) 缓存）
# ======================================================================
base0 = {"N": N_u, "M": N_u, "F": F_u, "G": G_u}
SPC = {"x": Xs, "y": Ys, "z": Zs}
_deriv_cache = {}


def deriv_expr(fn, order):
    key = (fn, tuple(sorted((str(k), o) for k, o in order.items())))
    if key not in _deriv_cache:
        e_ = base0[fn].subs(u_, rr)
        for var, o in order.items():
            e_ = sp.diff(e_, SPC[str(var)], o)
        _deriv_cache[key] = sp.expand(e_.doit())
    return _deriv_cache[key]


def p862_value(expr, pt, Ms_val):
    """890 号表查式：Derivative 节点回代显式剖面后逐阶 diff。"""
    sub = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        order = d_vars(d)
        sub[d] = deriv_expr(fn, order).subs(Ms_s, Ms_val)
    for fn in ("N", "M", "F", "G"):
        sub[{"N": Nf, "M": Mf, "F": Ff, "G": Gf}[fn]] = \
            base0[fn].subs(u_, rr).subs(Ms_s, Ms_val)
    return float(expr.xreplace(sub).subs(
        {Xs: pt[0], Ys: pt[1], Zs: pt[2]}).evalf())


# ======================================================================
# 数值化路径二：val_funcs 表查（862 号 symify/make_fn 机制复刻）
# ======================================================================
field_syms = {"N": sp.Symbol("v_N"), "M": sp.Symbol("v_M"),
              "F": sp.Symbol("v_F"), "G": sp.Symbol("v_G")}
val_table = {}
for fn in ("N", "M", "F", "G"):
    e0 = base0[fn].subs(u_, rr)   # 862 号同款：解析表先回代显式剖面
    val_table[(fn, (), "-")] = e0
    for n1, c1 in SPC.items():
        val_table[(fn, ((n1, 1),), "-")] = sp.diff(e0, c1)
        val_table[(fn, ((n1, 2),), "-")] = sp.diff(e0, c1, 2)
        for n2, c2_ in SPC.items():
            if n1 < n2:
                val_table[(fn, ((n1, 1), (n2, 1)), "-")] = \
                    sp.diff(sp.diff(e0, c1), c2_)
val_funcs = {key: sp.lambdify((Xs, Ys, Zs, Ms_s), e, "numpy")
             for key, e in val_table.items()}


def dname(d):
    fn = d.expr.func.__name__
    order = d_vars(d)
    seq = ""
    for k in sorted(order, key=lambda s: str(s)):
        seq += str(k) * order[k]
    return "d" + seq + fn


def symify(expr):
    sym_map, sym_list, reps = {}, [], {}
    for d in sorted(expr.atoms(sp.Derivative), key=str):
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


_sym_cache = {}


def valfuncs_value(expr, pt, Ms_val):
    """862 号 make_fn 机制：符号化 + 解析表查值 + lambdify 求值。"""
    key = expr
    if key not in _sym_cache:
        e_, sl_, sm_ = symify(expr)
        _sym_cache[key] = (sp.lambdify(sl_, e_, "numpy"), sl_, sm_)
    f_, sl_, sm_ = _sym_cache[key]
    vals = []
    for s in sl_:
        fn, vd = sm_[s]
        vals.append(float(val_funcs[(fn, vd, "-")](
            pt[0], pt[1], pt[2], Ms_val)))
    return float(f_(*vals))


pt_axis = (1.0, 0.0, 0.0)

# ---------------- S1 剖面同一化对照 ----------------
print()
print("  [S1] 剖面同一化：A1 符号式在振幅 1 剖面下对锚 -300")
anchor = -300.0
s1_axis = p862_value(A1_ex, pt_axis, MS_UNIT)
rel_axis = abs(s1_axis / anchor - 1.0)
print("    轴上 r=1：A1(M_s=1) = %+.4e（锚 -300，相对差 %.2e）"
      % (s1_axis, rel_axis))
for r0 in (0.5, 2.0):
    va = p862_value(A1_ex, (r0, 0.0, 0.0), MS_UNIT)
    print("    轴上 r=%.1f：A1(M_s=1) = %+.4e（报告级）" % (r0, va))
check("S1", rel_axis < 0.05,
      "振幅 1 剖面下提取链读数落锚（4 倍差系剖面错配，H1 成立）"
      if rel_axis < 0.05 else
      "振幅 1 剖面下仍 %+.3e，偏离锚 %.0f%%——H1 否，转 H2/H3"
      % (s1_axis, rel_axis * 100))

# ---------------- S2 机制复刻锚定 ----------------
print()
print("  [S2] 机制复刻：862 号 val_funcs 表查路径，双剖面双路径对照")
s2_ok = True
s2_detail = []
for Ms_val, ref, refname in ((MS_890, -70.24, "890 号读数 -70.24"),
                             (MS_UNIT, anchor, "锚 -300")):
    vA = p862_value(A1_ex, pt_axis, Ms_val)
    vB = valfuncs_value(A1_ex, pt_axis, Ms_val)
    rel_p = abs(vA / vB - 1.0)
    rel_r = abs(vA / ref - 1.0)
    s2_ok = s2_ok and rel_p < 1e-9 and rel_r < 0.05
    s2_detail.append("M_s=%.3f: p862 %+.4e / 表查 %+.4e（路径差 %.1e，"
                     "对%s 相对差 %.1e）" % (Ms_val, vA, vB, rel_p,
                                            refname, rel_r))
for line in s2_detail:
    print("    " + line)
check("S2", s2_ok,
      "双路径同剖面零分歧、双剖面复现两读数——4 倍差全归剖面自由度"
      if s2_ok else "路径间或对锚超窗（见上），实现层或剖面归因存疑")

# ---------------- S3 剖面族扫描 + 逐项双档谱 ----------------
print()
print("  [S3] 剖面族扫描：A1/A2 对 M_s 四档（两端锚定）")
ms_list = (0.3, MS_890, 0.7, MS_UNIT)
s3_ok = True
scan_rows = []
for Ms_val in ms_list:
    a1v = p862_value(A1_ex, pt_axis, Ms_val)
    a2v = p862_value(A2_ex, pt_axis, Ms_val)
    scan_rows.append((Ms_val, a1v, a2v))
    print("    M_s=%.4f：A1 = %+.4e ｜ A2 = %+.4e" % (Ms_val, a1v, a2v))
row_890 = [r for r in scan_rows if abs(r[0] - MS_890) < 1e-9][0]
row_unit = [r for r in scan_rows if r[0] == MS_UNIT][0]
s3_ok = (abs(row_890[1] / (-70.24) - 1.0) < 0.01
         and abs(row_unit[1] / anchor - 1.0) < 0.05)
print("    两端锚定：M_s=0.564 档对 -70.24 相对差 %.1e ｜ "
      "M_s=1 档对 -300 相对差 %.1e"
      % (abs(row_890[1] / (-70.24) - 1.0),
         abs(row_unit[1] / anchor - 1.0)))
check("S3", s3_ok, "扫描曲线两端落锚（中段为自由读数，曲线连续）"
      if s3_ok else "两端锚定超窗（见上）")

print()
print("  [S3b] 逐项双档谱：A1 的 %d 项在 M_s=0.564 与 M_s=1 的比值"
      % len(terms))
item_rows = []
for i, e_ in enumerate(terms):
    va = p862_value(e_, pt_axis, MS_890)
    vb = p862_value(e_, pt_axis, MS_UNIT)
    ratio = (vb / va) if abs(va) > 1e-300 else float("nan")
    item_rows.append((i, va, vb, ratio))
    print("    项%02d %s：M_s=0.564 %+.4e ｜ M_s=1 %+.4e ｜ 比 %s"
          % (i, str(e_)[:86], va, vb,
             ("%.3f" % ratio) if np.isfinite(ratio) else "—"))
tot_a = sum(r[1] for r in item_rows)
tot_b = sum(r[2] for r in item_rows)
print("    合计：M_s=0.564 %+.4e ｜ M_s=1 %+.4e（全式读数交叉 %.1e）"
      % (tot_a, tot_b, abs(tot_a + tot_b - row_890[1] - row_unit[1])))

# ---------------- S4 联立重审（振幅 1 剖面） ----------------
print()
print("  [S4] 联立重审：振幅 1 剖面下 v 标度联立对符号层 Δ(v)")
R00p_sym, sym_list_R, sym_map_R = symify(sp.expand(R00p))
f_R00p = sp.lambdify(sym_list_R + [v], R00p_sym, "numpy")


def read_R00p(r0, vval, Ms_val):
    vals = []
    for s in sym_list_R:
        fn, vd = sym_map_R[s]
        vals.append(float(val_funcs[(fn, vd, "-")](
            r0, 0.0, 0.0, Ms_val)))
    return float(f_R00p(*vals, vval))


s4_ok = True
s4_lines = []
for vval in (0.05, 0.1, 0.2, 0.35):
    dR = read_R00p(pt_axis[0], vval, MS_UNIT) - read_R00p(pt_axis[0], 0.0,
                                                          MS_UNIT)
    a1v = p862_value(A1_ex, pt_axis, MS_UNIT)
    a2v = p862_value(A2_ex, pt_axis, MS_UNIT)
    a3v = p862_value(A3_ex, pt_axis, MS_UNIT)
    joint = vval ** 2 * a1v + vval ** 4 * a2v + vval ** 6 * a3v
    trunc4 = vval ** 2 * a1v + vval ** 4 * a2v
    rel_joint = abs(joint / dR - 1.0)
    rel4 = abs(trunc4 / dR - 1.0)
    s4_lines.append("v=%.2f：Δ(v)/v² = %+.4e ｜ 联立/v² = %+.4e"
                    % (vval, dR / vval ** 2, joint / vval ** 2))
    s4_lines.append("      （v⁶ 截断对 Δ(v) 相对差 %.1e）｜ v⁴ 截断 %.1e"
                    % (rel_joint, rel4))
    # 862 号 S1 同款口径：小档判 v⁴ 截断，大档判 v⁶ 截断
    rel_gate = rel4 if vval <= 0.1 else rel_joint
    lim = 5e-3 if vval <= 0.1 else 1e-2
    s4_ok = s4_ok and rel_gate < lim
for line in s4_lines:
    print("    " + line)
print("    外部锚（报告级）：893 号同剖面差分 Δ/v² = -300.6、"
      "829 数值档 -302")
check("S4", s4_ok,
      "振幅 1 剖面下 v⁴/v⁶ 截断按 862 号 S1 口径闭合——893 号联立不闭合"
      "改判剖面错配成分" if s4_ok else
      "截断判据超窗（见上），符号层 Δ(v) 在振幅 1 剖面下不自洽")

# ---------------- 图：剖面族曲线与逐项分布（报告级采样） ----------------
print()
print("  [图] 剖面族曲线采样（13 档，报告级）")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ms_fine = np.linspace(0.15, 1.05, 13)
a1_fine = [p862_value(A1_ex, pt_axis, m) for m in ms_fine]
a2_fine = [p862_value(A2_ex, pt_axis, m) for m in ms_fine]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
ax1.plot(ms_fine, a1_fine, "o-", color="#1f77b4", lw=1.6, ms=4,
         label="A1(M_s)")
ax1.plot(ms_fine, a2_fine, "s--", color="#d62728", lw=1.4, ms=4,
         label="A2(M_s)")
ax1.axhline(0, color="gray", lw=0.6)
ax1.plot([MS_890], [-70.24], "*", color="k", ms=15, zorder=5)
ax1.annotate("890/893 号提取链读数\n-70.24（M_s=0.564）",
             xy=(MS_890, -70.24), xytext=(0.16, -168), fontsize=8.5,
             arrowprops=dict(arrowstyle="->", lw=0.8))
ax1.plot([MS_UNIT], [-300.0], "*", color="k", ms=15, zorder=5)
ax1.annotate("862 号 f_A1 与 829 数值档\n-300（M_s=1，振幅 1 剖面）",
             xy=(MS_UNIT, -300.0), xytext=(0.42, -286), fontsize=8.5,
             arrowprops=dict(arrowstyle="->", lw=0.8))
ax1.set_xlabel("剖面振幅 M_s（MM_W=0.05 sigmoid 同族）", fontsize=9.5)
ax1.set_ylabel("轴上 r=1 读数", fontsize=9.5)
ax1.set_title("A1、A2 对剖面振幅的扫描：\n两个「分歧」读数是同一曲线上的两点",
              fontsize=10)
ax1.legend(fontsize=8.5, loc="lower left")

idx = np.arange(len(item_rows))
val_a = [r[1] for r in item_rows]
val_b = [r[2] for r in item_rows]
ax2.bar(idx - 0.19, val_a, width=0.38, color="#1f77b4",
        label="M_s=0.564")
ax2.bar(idx + 0.19, val_b, width=0.38, color="#d62728", label="M_s=1")
ax2.axhline(0, color="gray", lw=0.6)
ax2.set_xlabel("A1 展开式 15 项序号", fontsize=9.5)
ax2.set_ylabel("项读数（轴上 r=1）", fontsize=9.5)
ax2.set_title("逐项双档对照：4 倍差住在项 00（F_xx 主项）\n与项 08（F²N_xx 类），梯度平方项在 M_s=1 归零",
              fontsize=10)
ax2.legend(fontsize=8.5)

fig.tight_layout()
fig.savefig("images/p935_a1_profile_unify.png", dpi=150)
print("    图已存 images/p935_a1_profile_unify.png")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 935 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 935 号：判据执行完成（S1 至 S4，归因读数见各段）。")
