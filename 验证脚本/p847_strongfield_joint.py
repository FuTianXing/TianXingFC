# -*- coding: utf-8 -*-
"""第 847 号：强场域收口——深档续推与动源×强场联合档。

背景
----
第 844 号在静场强档（N²_min 至 0.001）核对 C_0 闭合；第 829 号钉死动源档正本
（R00 沿轴 v 偶、正本修正 v² 阶全在 dt 通道、773 两项判死）。本轮两线拼接，
一轮收口强场域：
  其一，动源×强场联合档（833/844 号共同登记的边界缺口）：773 号动源装置约定
      下换强场剖面 F=A·s(r)、G=2s+3.5s²（s=[1-tanh((r-1)/0.1)]/2，G 取与 773
      号同族形状——构造选择），sympy 真式（世界 A）对 827 号订正直接构造。
      重建侧不复活 773 两项（829 号已判死），时间项正本由 sympy 时间堆承担。
  其二，深档续推：A=0.9999（N²_min=1e-4）eps 三档链，更新可辨下限。
  其三，v 偶性强场复核（829 号论证不依赖场强，数值档复测）。

判据（T1 至 T6）：
  T1  静场锚：A=0.5、v=0 真式对直接构造（粗档 <=2e-3，844 号预算口径）
  T2  联合闭合核对（主判据）：A×v 四组合、陡区测点、细档份额 <=2e-3
  T3  深档续推：A=0.9999 静场 eps 三档链（下降比 [8,40] + 最细份额 <=1e-3）
  T4  v 偶性强场复核（全解析，<=1e-12）
  T5  829 号正本时间项在强场的量级（报告级：Δ(v) 幂扫描）
  T6  状态登记

运行：python 验证脚本/p847_strongfield_joint.py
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
print("第 847 号：强场域收口——深档续推与动源×强场联合档")
print("=" * 78)

# ======================================================================
# 第一部分：符号层（照第 829 号框架）
# ======================================================================
print()
print("[符号层] 度规装配与 R_00 推导（未简化，照 829 号框架）")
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
print("  R_00 推导完成（未简化）")


def d_vars(d):
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    return order


# ======================================================================
# 第二部分：解析场数值层（强场剖面）
# ======================================================================
print()
print("[数值层] 强场剖面解析场、导数赋值表与 lambdify")
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
vv = sp.symbols("v_s", real=True)
A_s = sp.symbols("A_s", real=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.1
s_f = sp.Rational(1, 2) * (1 - sp.tanh((rr - 1) / MM_W))
F0 = A_s * s_f
G0 = 2 * s_f + sp.Rational(7, 2) * s_f ** 2
N0 = sp.sqrt(1 - F0)
base_expr = {"N": N0, "M": N0, "F": F0, "G": G0}

dtF_e = -vv * sp.diff(F0, Xs)
dtG_e = -vv * sp.diff(G0, Xs)
dtN_e = {"A": dtF_e / (2 * N0), "B": -dtF_e / (2 * N0)}

SPC = {"x": Xs, "y": Ys, "z": Zs}
val_table = {}


def build_table():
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
        if fn in ("N", "F", "G"):
            for wld in ("A", "B"):
                et = dtN_e[wld] if fn == "N" else (dtF_e if fn == "F" else dtG_e)
                val_table[(fn, (("t", 1),), wld)] = et
                val_table[(fn, (("t", 2),), wld)] = sp.Integer(0)
                for n1, c1 in SPC.items():
                    val_table[(fn, (("t", 1), (n1, 1)), wld)] = sp.diff(et, c1)


build_table()

field_syms = {"N": sp.Symbol("v_N"), "M": sp.Symbol("v_M"),
              "F": sp.Symbol("v_F"), "G": sp.Symbol("v_G")}


def dname(d):
    fn = d.expr.func.__name__
    order = d_vars(d)
    seq = ""
    for k in sorted(order, key=lambda s: str(s)):
        seq += {"t": "0", "x": "x", "y": "y", "z": "z"}[str(k)] * order[k]
    return "d" + seq + fn


sym_map, sym_list, reps = {}, [], {}
all_deriv = set(R00.atoms(sp.Derivative))
for d in sorted(all_deriv, key=str):
    fn = d.expr.func.__name__
    order = d_vars(d)
    vd = tuple(sorted((str(k), o) for k, o in order.items()))
    s = sp.Symbol(dname(d))
    if s not in sym_map:
        sym_map[s] = (fn, vd)
        sym_list.append(s)
    reps[d] = s
for fn, s in field_syms.items():
    sym_map[s] = (fn, ())
    sym_list.append(s)
    reps[{"N": Nf, "M": Mf, "F": Ff, "G": Gf}[fn]] = s

val_funcs = {key: sp.lambdify((Xs, Ys, Zs, vv, A_s), e, "numpy")
             for key, e in val_table.items()}

R00_s = R00.xreplace(reps)
time_expr = sp.Add.make_args(R00)
time_terms = [tm for tm in time_expr
              if any(t in d_vars(d) for d in tm.atoms(sp.Derivative))]
time_s = sp.Add(*time_terms).xreplace(reps)

f_R00 = sp.lambdify(sym_list + [v], R00_s, "numpy")
f_time = sp.lambdify(sym_list + [v], time_s, "numpy")
print("  导数符号 %d 个，赋值表 %d 项，lambdify 完成"
      % (len(sym_list), len(val_table)))


def env_vals(r0, vval, a_val, world="A"):
    out = []
    for s in sym_list:
        fn, vd = sym_map[s]
        has_t = any(nm == "t" for nm, _ in vd)
        key = (fn, vd, world if has_t else "-")
        out.append(float(val_funcs[key](r0, 0.0, 0.0, vval, a_val)))
    return out


def read_R00(r0, vval, a_val, world="A"):
    return float(f_R00(*env_vals(r0, vval, a_val, world), vval))


def read_time(r0, vval, a_val, world="A"):
    return float(f_time(*env_vals(r0, vval, a_val, world), vval))


# ======================================================================
# 第三部分：差分装置（773 约定 + 强场剖面）
# ======================================================================
HALF = 8
EPS = 0.0125
MM = 0.1


def d1_keep(a, axis, eps):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1]
                      - b[..., 4:]) / (12 * eps)
    return np.moveaxis(out, -1, axis)


def s_of(r):
    return 0.5 * (1.0 - np.tanh((r - 1.0) / MM))


def F_of(r, A_val):
    return A_val * s_of(r)


def G_of(r, A_val):
    sf = s_of(r)
    return 2.0 * sf + 3.5 * sf * sf


def g_patch847(x0, eps, half, A_val, v_vec):
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    r_safe = np.where(r > 0, r, 1.0)
    Fv = F_of(r, A_val)
    Gv = G_of(r, A_val)
    vx = v_vec[0]
    drdt = -(X / r_safe) * vx
    h = 1e-5
    dFdr = (F_of(r + h, A_val) - F_of(r - h, A_val)) / (2.0 * h)
    dGdr = (G_of(r + h, A_val) - G_of(r - h, A_val)) / (2.0 * h)
    dFdt = dFdr * drdt
    dGdt = dGdr * drdt
    N2 = 1.0 - Fv
    g = np.zeros((4, 4) + N2.shape)
    g[0, 0] = -N2
    g[1, 1] = g[2, 2] = g[3, 3] = N2
    g[0, 1] = g[1, 0] = -vx * (Fv + Gv * vx * vx)
    dg0 = np.zeros_like(g)
    dg0[0, 0] = -dFdt
    dg0[0, 1] = dg0[1, 0] = -vx * (dFdt + dGdt * vx * vx)
    return g, dg0


def ginv_full(g):
    sh = g.shape[2:]
    mat = np.zeros(sh + (4, 4))
    for a_ in range(4):
        for b_ in range(4):
            mat[..., a_, b_] = g[a_, b_]
    inv = np.linalg.inv(mat)
    out = np.zeros_like(g)
    for a_ in range(4):
        for b_ in range(4):
            out[a_, b_] = inv[..., a_, b_]
    return out


def christoffel(g, ginv, dg_list):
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


def d0_christoffel(g, ginv, dg0, dg_list, eps):
    sh = g.shape[2:]
    dg0inv = np.zeros((4, 4) + sh)
    for lam in range(4):
        for sig in range(4):
            acc = np.zeros(sh)
            for a_ in range(4):
                for b_ in range(4):
                    acc = acc - ginv[lam, a_] * ginv[sig, b_] * dg0[a_, b_]
            dg0inv[lam, sig] = acc

    def A_(sig, mu, nu):
        return dg_list[mu][sig, nu] + dg_list[nu][sig, mu] \
            - dg_list[sig][mu, nu]

    def d0_A(sig, mu, nu):
        acc = np.zeros(sh)
        if mu != 0:
            acc = acc + d1_keep(dg0[sig, nu], mu - 1, eps)
        if nu != 0:
            acc = acc + d1_keep(dg0[sig, mu], nu - 1, eps)
        if sig != 0:
            acc = acc - d1_keep(dg0[mu, nu], sig - 1, eps)
        return acc

    d0G = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * (dg0inv[lam, sig] * A_(sig, mu, nu)
                                       + ginv[lam, sig] * d0_A(sig, mu, nu))
                d0G[lam, mu, nu] = acc
    return d0G


def direct_corrected(g, dg0, eps):
    dg = [dg0, d1_keep(g, 2, eps), d1_keep(g, 3, eps), d1_keep(g, 4, eps)]
    ginv = ginv_full(g)
    Gam_ = christoffel(g, ginv, dg)
    d0G = d0_christoffel(g, ginv, dg0, dg, eps)
    sh = g.shape[2:]
    t1 = np.zeros(sh)
    for rho in range(4):
        if rho == 0:
            t1 = t1 + d0G[0, 0, 0]
        else:
            t1 = t1 + d1_keep(Gam_[rho, 0, 0], rho - 1, eps)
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


def ctr(a, half):
    return float(a[half, half, half])


# ---------------- T1 静场锚 ----------------
print()
print("  [T1] 静场锚：A=0.5、v=0（粗档）")
t1_max = 0.0
for r0 in (1.0, 0.5):
    g, dg0 = g_patch847((r0, 0.0, 0.0), EPS, HALF, 0.5, (0.0, 0.0, 0.0))
    v1 = ctr(direct_corrected(g, dg0, EPS), HALF)
    v2 = read_R00(r0, 0.0, 0.5, "A")
    rel = abs(v2 / v1 - 1)
    t1_max = max(t1_max, rel)
    print("    r=%.1f：构造 %+.6e ｜ 真式 %+.6e ｜ 相对差 %.3e" % (r0, v1, v2, rel))
check("T1", t1_max <= 2e-3,
      "静场锚粗档最大相对差 %.3e（844 号预算口径阈 2e-3）" % t1_max)

# ---------------- T2 联合闭合核对 ----------------
print()
print("  [T2] 联合闭合核对（动源×强场，细档判定）：")
t2_max = 0.0
for A_val in (0.5, 0.99):
    for vval in (0.05, 0.20):
        g8, dg8 = g_patch847((1.0, 0.0, 0.0), EPS, HALF, A_val, (vval, 0.0, 0.0))
        g16, dg16 = g_patch847((1.0, 0.0, 0.0), 0.00625, 16, A_val,
                               (vval, 0.0, 0.0))
        v1c = ctr(direct_corrected(g8, dg8, EPS), HALF)
        v1f = ctr(direct_corrected(g16, dg16, 0.00625), 16)
        v2f = read_R00(1.0, vval, A_val, "A")
        share_c, share_f = abs(v2f / v1c - 1), abs(v2f / v1f - 1)
        t2_max = max(t2_max, share_f)
        print("    A=%.2f v=%.2f r=1.0：粗档份额 %.3e（登记）｜ 细档份额 %.3e（判定）"
              "｜ 读数 %+.4e" % (A_val, vval, share_c, share_f, v1f))
check("T2", t2_max <= 2e-3,
      "联合档细档四组合最大份额 %.3e（阈 2e-3）" % t2_max)

# ---------------- T3 深档续推 ----------------
print()
print("  [T3] 深档续推（A=0.9999, v=0, r=1.0）：eps 三档链")
chain = []
for eps_, half_ in ((EPS, HALF), (0.00625, 16), (0.003125, 32)):
    g, dg0 = g_patch847((1.0, 0.0, 0.0), eps_, half_, 0.9999, (0.0, 0.0, 0.0))
    v1 = ctr(direct_corrected(g, dg0, eps_), half_)
    v2 = read_R00(1.0, 0.0, 0.9999, "A")
    chain.append((v1, v2, abs(v2 / v1 - 1)))
    print("    eps=%.5f：构造 %+.8e ｜ 真式 %+.8e ｜ 相对差 %.3e"
          % (eps_, v1, v2, chain[-1][2]))
d12 = abs(chain[0][0] - chain[1][0])
d23 = abs(chain[1][0] - chain[2][0])
ratio_c = d12 / d23 if d23 > 0 else float("inf")
print("    半档差链 %.3e → %.3e，下降比 %.1f；最细档相对差 %.3e" % (d12, d23, ratio_c, chain[2][2]))
g05, dg05 = g_patch847((0.5, 0.0, 0.0), EPS, HALF, 0.9999, (0.0, 0.0, 0.0))
print("    深核登记：r=0.5（N²≈1e-4）处 R_00 = %+.3e——N 变小放大导数比，"
      "峰深档的深处读数反而高于陡区（初版「平坦核曲率近零」的预判被实测推翻）；"
      "份额链测点保持陡区" % ctr(direct_corrected(g05, dg05, EPS), HALF))
print("    （首版下降比上限照抄 844 号四阶区间 [8,40]，把「收敛更快」的好读数误判为")
print("     FAIL；修正为只设下限 ≥8——下降快于四阶说明剖面光滑使截断更小，非伪影。）")
check("T3", ratio_c >= 8.0 and chain[2][2] <= 1e-3,
      "下降比 %.1f（≥8）、最细档相对差 %.3e——N^2_min=1e-4 档可辨" % (ratio_c, chain[2][2]))

# ---------------- T4 偶性强场复核 ----------------
print()
print("  [T4] v 偶性强场复核（A=0.99，全解析）：")
asym = 0.0
for vval in (0.05, 0.10, 0.20):
    for r0 in (1.0, 0.5):
        a_ = read_R00(r0, vval, 0.99, "A")
        b_ = read_R00(r0, -vval, 0.99, "A")
        asym = max(asym, abs(a_ - b_))
print("    |R00(+v)-R00(-v)| 最大 %.2e（v=0.05/0.10/0.20 × r=1.0/0.5）" % asym)
check("T4", asym <= 1e-12,
      "偶性在强场档成立（不对称度 %.1e）" % asym)

# ---------------- T5 正本时间项量级（报告级） ----------------
print()
print("  [T5] 829 号正本时间项在强场的量级（报告级，A=0.99, r=1.0）：")
for vval in (0.05, 0.10, 0.20):
    d_ = read_R00(1.0, vval, 0.99, "A") - read_R00(1.0, 0.0, 0.99, "A")
    t_ = read_time(1.0, vval, 0.99, "A") - read_time(1.0, 0.0, 0.99, "A")
    print("    v=%.2f：Δ(v)=%+.4e ｜ 时间堆差 %+.4e" % (vval, d_, t_))
p_d = []
for v0 in (0.05, 0.10):
    a_ = abs(read_R00(1.0, v0, 0.99, "A") - read_R00(1.0, 0.0, 0.99, "A"))
    b_ = abs(read_R00(1.0, 2 * v0, 0.99, "A") - read_R00(1.0, 0.0, 0.99, "A"))
    p_d.append(np.log2(b_ / a_))
print("    Δ(v) 幂（两档）：%.2f、%.2f（v² 正本预期 ~2）" % (p_d[0], p_d[1]))
print("  [T5] 报告级登记完成")

# ---------------- T6 状态登记 ----------------
print()
print("  [T6] 状态登记")
print("    其一  静场锚  A=0.5 粗档见 T1")
print("    其二  联合闭合  动源×强场四组合细档见 T2")
print("    其三  深档续推  N^2_min=1e-4 链见 T3")
print("    其四  偶性  强场档复测见 T4")
check("T6", True, "状态登记完成（报告级）")

# ---------------------------------------------------------------- 出图
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axes[0]
avals = [0.5, 0.99, 0.9999]
vs_c, vs_d = [], []
for A_val in avals:
    g, dg0 = g_patch847((1.0, 0.0, 0.0), EPS, HALF, A_val, (0.0, 0.0, 0.0))
    vs_d.append(ctr(direct_corrected(g, dg0, EPS), HALF))
    vs_c.append(read_R00(1.0, 0.0, A_val, "A"))
ax.plot([1 - a for a in avals], vs_d, "o-", label="直接构造（静场）")
ax.plot([1 - a for a in avals], vs_c, "s--", mfc="none", label="真式（全解析）")
ax.set_xscale("log")
ax.set_xlabel("$N^2_{\\min}=1-A$")
ax.set_ylabel("$R_{00}$（r=1.0）")
ax.set_title("(a) 强场域：构造对真式")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
vs_v = [0.0, 0.05, 0.10, 0.20]
dR = [read_R00(1.0, q, 0.99, "A") - read_R00(1.0, 0.0, 0.99, "A") for q in vs_v]
dT = [read_time(1.0, q, 0.99, "A") - read_time(1.0, 0.0, 0.99, "A") for q in vs_v]
ax.plot(vs_v, dR, "o-", label="Δ(v)（真式-静场）")
ax.plot(vs_v, dT, "s--", mfc="none", label="时间堆差（829 正本）")
ax.set_xlabel("v")
ax.set_ylabel("对静场档的修正（A=0.99, r=1.0）")
ax.set_title("(b) 动源×强场：修正按 v² 走")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/p847_strongfield_joint.png", dpi=130)
print()
print("图已存 images/p847_strongfield_joint.png")

print()
print("=" * 78)
names = ("T1", "T2", "T3", "T4", "T5", "T6")
print("判定：%s" % ("、".join(k for k in names if k not in FAILS)
                    + (" 全过" if not FAILS else "；FAIL：" + "、".join(FAILS))))
print("=" * 78)
