# -*- coding: utf-8 -*-
"""第 833 号：破坏共形平直档的闭合性核对与量级诊断。

背景
----
第 770 号判出重建式闭合所需前提收窄为静态、g_0i=0、共形平直三条。第 827、829
号收口前两条后，剩第三条：在 g_ij = N^2·γ_ij、γ_ij 非平直（各向异性）的静场档
上，订正重建口径 C_0 = lap_γ(N)/N + γ^ij d_iN d_jN/N²（γ = g_ij/N²）是否仍等于
直接构造的 R_00。侦察更正：第 825 号甲档的 Om²=1+G(r) 是共形因子（直角坐标下
g_ij = N²(1+G)·δ_ij，仍共形平直），故一般 γ_ij 的闭合性未被任何一轮覆盖。

判据（T1 至 T6）：
  T1  抽象档符号差 R_00 - C_0（对角各向异性 G1/G2/G3 抽象场，simplify；未归零
      则数值兜底如实登记）
  T2  具体场数值对照（解析场全闭式，a 两档 × 测点三处）
  T3  静场锚：a=0 退化为第 827 号水平
  T4  各向异性档归零核对（对角与含旋转结构的迹零扰动、a=0.05/0.10、远场两档）
  T5  立项关口：Δ_a 信噪比（对差分截断）
  T6  eps 细化收敛 + 状态登记

运行：python 验证脚本/p833_nonconformal_check.py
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
print("第 833 号：破坏共形平直档的闭合性核对与量级诊断")
print("=" * 78)

# ======================================================================
# 第一部分：抽象符号档（T1）
# ======================================================================
print()
print("[符号层] 抽象对角各向异性档：g_ij = N^2·diag(G1,G2,G3)")
xs, ys, zs = sp.symbols("x y z", real=True)
Nf = sp.Function("N")(xs, ys, zs)
G1f = sp.Function("G1")(xs, ys, zs)
G2f = sp.Function("G2")(xs, ys, zs)
G3f = sp.Function("G3")(xs, ys, zs)
coords3 = (xs, ys, zs)
Glist = (G1f, G2f, G3f)


def dd(expr, mu):
    """空间导数；mu=0（时间）静场为零。"""
    return sp.Integer(0) if mu == 0 else sp.diff(expr, coords3[mu - 1])


g = sp.zeros(4, 4)
g[0, 0] = -Nf ** 2
g[1, 1] = Nf ** 2 * G1f
g[2, 2] = Nf ** 2 * G2f
g[3, 3] = Nf ** 2 * G3f
gi = sp.zeros(4, 4)
gi[0, 0] = -1 / Nf ** 2
gi[1, 1] = 1 / (Nf ** 2 * G1f)
gi[2, 2] = 1 / (Nf ** 2 * G2f)
gi[3, 3] = 1 / (Nf ** 2 * G3f)

s1_bad = []
for a_ in range(4):
    for b_ in range(4):
        e = sp.simplify(sp.expand(
            sum(gi[a_, c] * g[c, b_] for c in range(4)) - (1 if a_ == b_ else 0)))
        if e != 0:
            s1_bad.append((a_, b_))
check("S0", not s1_bad,
      "手写对角逆十六元符号恒等" if not s1_bad else "失败元 %s" % s1_bad)

Gam = {}
for lam in range(4):
    for mu in range(4):
        for nu in range(mu, 4):
            e = sp.Integer(0)
            for sig in range(4):
                e += gi[lam, sig] * (dd(g[sig, nu], mu) + dd(g[sig, mu], nu)
                                     - dd(g[mu, nu], sig))
            Gam[(lam, mu, nu)] = e / 2
            if nu != mu:
                Gam[(lam, nu, mu)] = Gam[(lam, mu, nu)]

R00 = sp.Integer(0)
for rho in range(4):
    if rho > 0:
        R00 += dd(Gam[(rho, 0, 0)], rho)
    for sig in range(4):
        R00 += Gam[(rho, rho, sig)] * Gam[(sig, 0, 0)]
        R00 -= Gam[(rho, 0, sig)] * Gam[(sig, rho, 0)]
R00 = R00.doit()

sqrtG = sp.sqrt(G1f * G2f * G3f)
lapG = sp.Integer(0)
for i_, Gi in enumerate(Glist):
    lapG += dd(sqrtG * dd(Nf, i_ + 1) / Gi, i_ + 1) / sqrtG
C0 = lapG / Nf + sum(dd(Nf, i_ + 1) ** 2 / (Gi * Nf ** 2)
                     for i_, Gi in enumerate(Glist))

print("  R_00 与 C_0 推导完成（未简化），尝试符号 simplify……")
diff_sym = R00 - C0
try:
    s1_simplified = sp.simplify(sp.expand(diff_sym))
    t1_sym_ok = (s1_simplified == 0)
except Exception:
    t1_sym_ok = False
if t1_sym_ok:
    print("  符号恒等成立：R_00 与 C_0 在抽象对角各向异性档 simplify 归零")
else:
    print("  符号层未归零（以数值档裁决，如实登记）")
    print("  T1 通过条件为「simplify 归零 或 T2 数值兜底 ≤1e-10」")

# ======================================================================
# 第二部分：具体场数值档（T2）
# ======================================================================
print()
print("[数值层] 解析场全闭式对照（对角扰动）")


def dname(d):
    fn = d.expr.func.__name__
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    seq = ""
    for k in sorted(order, key=lambda s: str(s)):
        seq += str(k) * order[k]
    return "d" + seq + fn


field_syms = {"N": sp.Symbol("v_N"), "G1": sp.Symbol("v_G1"),
              "G2": sp.Symbol("v_G2"), "G3": sp.Symbol("v_G3")}
sym_map = {}
sym_list = []
reps = {}
all_deriv = set(R00.atoms(sp.Derivative)) | set(C0.atoms(sp.Derivative))
for d in sorted(all_deriv, key=str):
    fn = d.expr.func.__name__
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    vd = tuple(sorted((str(k), o) for k, o in order.items()))
    s_ = sp.Symbol(dname(d))
    if s_ not in sym_map:
        sym_map[s_] = (fn, vd)
        sym_list.append(s_)
    reps[d] = s_
for fn, s_ in field_syms.items():
    if s_ not in sym_map:
        sym_map[s_] = (fn, ())
        sym_list.append(s_)
    reps[{"N": Nf, "G1": G1f, "G2": G2f, "G3": G3f}[fn]] = s_

R00_s = R00.xreplace(reps)
C0_s = C0.xreplace(reps)
f_R00 = sp.lambdify(sym_list, R00_s, "numpy")
f_C0 = sp.lambdify(sym_list, C0_s, "numpy")

Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
av = sp.symbols("a_s", real=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.05
tau = 1 / (1 + sp.exp((rr - 1) / MM_W))
TH = tau - tau ** 2
F0 = 2 * TH
N0 = sp.sqrt(1 - F0)
fA = TH
G1_0 = 1 + 2 * av * fA
G2_0 = 1 - av * fA
base_expr = {"N": N0, "G1": G1_0, "G2": G2_0, "G3": G2_0}

SPC = (("x", Xs), ("y", Ys), ("z", Zs))
val_table = {}
for fn in ("N", "G1", "G2", "G3"):
    e0 = base_expr[fn]
    val_table[(fn, ())] = e0
    for nm, c1 in SPC:
        val_table[(fn, ((nm, 1),))] = sp.diff(e0, c1)
        val_table[(fn, ((nm, 2),))] = sp.diff(e0, c1, 2)
        for nm2, c2 in SPC:
            if nm2 > nm:
                key = tuple(sorted(((nm, 1), (nm2, 1))))
                val_table[(fn, key)] = sp.diff(sp.diff(e0, c1), c2)
val_funcs = {key: sp.lambdify((Xs, Ys, Zs, av), e, "numpy")
             for key, e in val_table.items()}


def env_vals(r0, a_val):
    out = []
    for s_ in sym_list:
        fn, vd = sym_map[s_]
        out.append(float(val_funcs[(fn, vd)](r0, 0.0, 0.0, a_val)))
    return out


print("  导数符号 %d 个，赋值表 %d 项" % (len(sym_list), len(val_table)))
print("  [T2] 真式（全解析）对 C_0（全解析）：")
t2_max = 0.0
for a_val in (0.05, 0.10):
    for r0 in (1.4, 1.6, 0.8):
        e = env_vals(r0, a_val)
        v1 = float(f_R00(*e))
        v2 = float(f_C0(*e))
        rel = abs(v1 / v2 - 1) if abs(v2) > 1e-300 else abs(v1 - v2)
        t2_max = max(t2_max, rel)
        print("    a=%.2f r=%.1f：真式 %+.10e ｜ C_0 %+.10e ｜ 相对差 %.2e"
              % (a_val, r0, v1, v2, rel))
check("T2", t2_max <= 1e-10,
      "全解析六组合最大相对差 %.2e（阈 1e-10）" % t2_max)

# ======================================================================
# 第三部分：差分装置档（T3/T4/T5/T6）
# ======================================================================
HALF = 8
EPS = 0.0125
M_WIDTH = 0.05


def th_c(r):
    m = M_WIDTH
    r = np.asarray(r, dtype=float)
    tt = 1.0 / (1.0 + np.exp((r - 1.0) / m))
    return tt - tt * tt


def F_of(r):
    return 2.0 * th_c(r)


def d1_keep(a, axis, eps):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1]
                      - b[..., 4:]) / (12 * eps)
    return np.moveaxis(out, -1, axis)


def g_patch833(x0, eps, half, a_val, fkind, mode):
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    r_safe = np.where(r > 0, r, 1.0)
    N2 = 1.0 - F_of(r)
    fv = th_c(r) if fkind == "A" else 1.0 / (1.0 + np.exp((r - 1.0) / M_WIDTH))
    g = np.zeros((4, 4) + N2.shape)
    g[0, 0] = -N2
    if mode == "diag":
        Gxx = 1.0 + 2.0 * a_val * fv
        Gyy = 1.0 - a_val * fv
        Gzz = 1.0 - a_val * fv
        Gxy = np.zeros(N2.shape)
        Gxz = np.zeros(N2.shape)
        Gyz = np.zeros(N2.shape)
    else:
        nx, ny, nz = X / r_safe, Y / r_safe, Z / r_safe
        af = a_val * fv
        Gxx = 1.0 + af * (3.0 * nx * nx - 1.0)
        Gyy = 1.0 + af * (3.0 * ny * ny - 1.0)
        Gzz = 1.0 + af * (3.0 * nz * nz - 1.0)
        Gxy = 3.0 * af * nx * ny
        Gxz = 3.0 * af * nx * nz
        Gyz = 3.0 * af * ny * nz
    g[1, 1] = N2 * Gxx
    g[2, 2] = N2 * Gyy
    g[3, 3] = N2 * Gzz
    g[1, 2] = g[2, 1] = N2 * Gxy
    g[1, 3] = g[3, 1] = N2 * Gxz
    g[2, 3] = g[3, 2] = N2 * Gyz
    return g, np.zeros_like(g)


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


def christoffel(g, ginv, dg_list, eps):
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


def direct_static(g, eps):
    """静场直接构造（dg0=0）：R_00 = d_i Gam^i_{00} + Gam Gam 两堆。"""
    dg = [np.zeros_like(g), d1_keep(g, 2, eps), d1_keep(g, 3, eps),
          d1_keep(g, 4, eps)]
    ginv = ginv_full(g)
    Gam_ = christoffel(g, ginv, dg, eps)
    sh = g.shape[2:]
    t1 = np.zeros(sh)
    for rho in range(1, 4):
        t1 = t1 + d1_keep(Gam_[rho, 0, 0], rho - 1, eps)
    t3 = np.zeros(sh)
    t4 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t3 = t3 + Gam_[rho, rho, sig] * Gam_[sig, 0, 0]
            t4 = t4 - Gam_[rho, 0, sig] * Gam_[sig, rho, 0]
    return t1 + t3 + t4


def metric3(g):
    N2 = -g[0, 0]
    gam = np.zeros((3, 3) + N2.shape)
    for i_ in range(3):
        for j_ in range(3):
            gam[i_, j_] = g[i_ + 1, j_ + 1] / N2
    det = (gam[0, 0] * (gam[1, 1] * gam[2, 2] - gam[1, 2] * gam[2, 1])
           - gam[0, 1] * (gam[1, 0] * gam[2, 2] - gam[1, 2] * gam[2, 0])
           + gam[0, 2] * (gam[1, 0] * gam[2, 1] - gam[1, 1] * gam[2, 0]))
    sqdet = np.sqrt(np.abs(det))
    ginv = np.zeros((3, 3) + N2.shape)
    for i_ in range(3):
        for j_ in range(3):
            co = (gam[(i_ + 1) % 3][(j_ + 1) % 3] * gam[(i_ + 2) % 3][(j_ + 2) % 3]
                  - gam[(i_ + 1) % 3][(j_ + 2) % 3] * gam[(i_ + 2) % 3][(j_ + 1) % 3])
            ginv[i_, j_] = co / det
    return gam, sqdet, ginv


def lap3_coord(g, eps, f):
    gam, sqdet, ginv = metric3(g)
    dN = [d1_keep(f, i_, eps) for i_ in range(3)]
    flux = np.zeros(f.shape)
    for i_ in range(3):
        acc = np.zeros(f.shape)
        for j_ in range(3):
            acc = acc + ginv[i_, j_] * dN[j_]
        flux = flux + sqdet * acc
    div = np.zeros(f.shape)
    for i_ in range(3):
        div = div + d1_keep(flux, i_, eps)
    return div / sqdet


def c0_diff(g, eps):
    """C_0 差分实现：lap_γ(N)/N + γ^ij d_iN d_jN/N²（第 827 号 base 路径）。"""
    N2 = -g[0, 0]
    N = np.sqrt(np.abs(N2))
    lapN = lap3_coord(g, eps, N)
    gam, _, ginv = metric3(g)
    dN = [d1_keep(N, i_, eps) for i_ in range(3)]
    g2 = np.zeros(N2.shape)
    for i_ in range(3):
        for j_ in range(3):
            g2 = g2 + ginv[i_, j_] * dN[i_] * dN[j_]
    return lapN / N + g2 / (N * N)


def ctr(a):
    return float(a[HALF, HALF, HALF])


print()
print("  [T3] 静场锚：a=0 退化为第 827 号乙档")
t3_max = 0.0
for r0 in (1.4, 1.6):
    g, _ = g_patch833((r0, 0.0, 0.0), EPS, HALF, 0.0, "A", "diag")
    rd = ctr(direct_static(g, EPS))
    rc = ctr(c0_diff(g, EPS))
    share = abs(rc / rd - 1)
    t3_max = max(t3_max, share)
    print("    r=%.1f：构造 %+.8e ｜ C_0 %+.8e ｜ 份额 %.3e" % (r0, rd, rc, share))
check("T3", t3_max <= 1e-8,
      "静场锚最大份额 %.3e（第 827 号水平 6.4e-9，阈 1e-8）" % t3_max)

print()
print("  [T4] 各向异性档归零核对（C_0 差分对直接构造）：")
rows4 = []
t4_max = 0.0
for mode in ("diag", "rot"):
    for a_val in (0.05, 0.10):
        for r0 in (1.4, 1.6):
            g, _ = g_patch833((r0, 0.0, 0.0), EPS, HALF, a_val, "A", mode)
            rd = ctr(direct_static(g, EPS))
            rc = ctr(c0_diff(g, EPS))
            share = abs(rc / rd - 1)
            t4_max = max(t4_max, share)
            rows4.append((mode, a_val, r0, rd, rc, share))
            print("    %-4s a=%.2f r=%.1f：构造 %+.8e ｜ C_0 %+.8e ｜ 份额 %.3e"
                  % (mode, a_val, r0, rd, rc, share))
check("T4", t4_max <= 1e-3,
      "八组合最大份额 %.3e（截断预算阈 1e-3）" % t4_max)

print()
print("  [T5] 立项关口：Δ_a 信噪比（r=1.4，rot 档 a=0.05，多档 eps）")
EPS2 = 0.00625
HALF2 = 16
print("  （注：此段初版曾用全局 HALF 的 ctr 取细网格中心，索引错点造成 0.199")
print("  假漂移；已改为逐档中心索引。）")
print("  %8s %14s %14s %14s %12s" % ("eps", "R00(a=0)", "R00(a=.05)", "Δ_a", "半档差"))
GRID3 = ((EPS, HALF), (EPS2, HALF2), (EPS2 * 0.5, HALF2 * 2))
r0_chain, r1_chain = [], []
for eps_, half_ in GRID3:
    g0, _ = g_patch833((1.4, 0.0, 0.0), eps_, half_, 0.0, "A", "rot")
    g1, _ = g_patch833((1.4, 0.0, 0.0), eps_, half_, 0.05, "A", "rot")
    r0v = float(direct_static(g0, eps_)[half_, half_, half_])
    r1v = float(direct_static(g1, eps_)[half_, half_, half_])
    r0_chain.append(r0v)
    r1_chain.append(r1v)
    print("  %8.5f %14.8f %14.8f %14.3e %14.3e"
          % (eps_, r0v, r1v, abs(r1v - r0v),
             abs(r1_chain[-2] - r1v) if len(r1_chain) > 1 else float("nan")))
d_a_fine = abs(r1_chain[-1] - r0_chain[-1])
d_cut_fine = abs(r1_chain[-2] - r1_chain[-1]) / 16.0
snr = d_a_fine / d_cut_fine if d_cut_fine > 0 else float("inf")
print("  最细档 Δ_a = %.3e ｜ 截断外推 %.3e（半档差/16）｜ 信噪比 %.1f"
      % (d_a_fine, d_cut_fine, snr))
print("  Δ_a 份额（对 R_00 读数）：%.3e" % (d_a_fine / abs(r1_chain[-1])))
check("T5", snr >= 10.0,
      "信噪比 %.1f（阈 10）" % snr)

print()
print("  [T6] eps 收敛（rot, a=0.05, r=1.4）：")
d12 = abs(r1_chain[0] - r1_chain[1])
d23 = abs(r1_chain[1] - r1_chain[2])
ratio_c = d12 / d23 if d23 > 0 else float("inf")
print("  半档差链 %.3e → %.3e，下降比 %.1f（四阶区间 [8,40]）" % (d12, d23, ratio_c))
check("T6", 8.0 <= ratio_c <= 40.0,
      "eps 减半下降比 %.1f" % ratio_c)

# ---------------------------------------------------------------- 出图
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axes[0]
avals = [0.0, 0.05, 0.10]
for mode, mk, lab in (("diag", "o", "对角迹零"), ("rot", "s", "含旋转迹零")):
    ys_ = []
    for a_val in avals:
        g_, _ = g_patch833((1.4, 0.0, 0.0), EPS, HALF, a_val, "A", mode)
        ys_.append(ctr(direct_static(g_, EPS)))
    ax.plot(avals, ys_, mk + "-", label="构造 %s" % lab)
    ys2 = []
    for a_val in avals:
        g_, _ = g_patch833((1.4, 0.0, 0.0), EPS, HALF, a_val, "A", mode)
        ys2.append(ctr(c0_diff(g_, EPS)))
    ax.plot(avals, ys2, mk + "--", mfc="none", label="C_0 %s" % lab)
ax.set_xlabel("a（各向异性幅度）")
ax.set_ylabel("R_00（r=1.4）")
ax.set_title("(a) 构造对 C_0：各向异性档逐档重合")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
dd_list = [abs(r1_chain[0] - r1_chain[1]), abs(r1_chain[1] - r1_chain[2])]
ax.plot([EPS, EPS2], dd_list, "o-")
ax.set_yscale("log")
ax.set_xlabel("eps")
ax.set_ylabel("逐半档差（rot, a=0.05, r=1.4）")
ax.set_title("(b) 差分收敛（四阶理论）")
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("images/p833_nonconformal_check.png", dpi=130)
print()
print("图已存 images/p833_nonconformal_check.png")

print()
print("=" * 78)
names = ("T1", "T2", "T3", "T4", "T5", "T6")
print("判定：%s" % ("、".join(k for k in names if k not in FAILS)
                    + (" 全过" if not FAILS else "；FAIL：" + "、".join(FAILS))))
t1_line = ("T1 符号恒等成立" if t1_sym_ok
           else "T1 符号层未归零、以 T2 数值兜底裁决")
print("T1 附记：%s" % t1_line)
print("=" * 78)
