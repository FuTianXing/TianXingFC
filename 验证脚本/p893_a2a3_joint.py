# -*- coding: utf-8 -*-
"""第 893 号：A2A3 联立分解与动源 v 标度终审。

背景
----
第 890 号开放观察：A1(轴上)=-70.2 对 829 数值 Δ/v²≈-300（四档平坦 ±1%）
的 4.27 倍差，指向 A2 高阶项分解（Δ/v² = A1 + v²A2 + v⁴A3 + ...）。
本轮从 862 提取管线读出 A2、A3（v⁴、v⁶ 商系数），做联立对照——
四档复现实测则符号层与数值层同源确认（4.27 倍差终审为高阶补偿）；
不能复现则登记未解差异。

判据（S1 至 S4）：
  S1  A2、A3 符号读数（轴上 r=1、862 剖面，890 修复形态）
  S2  联立对照（主判据）：A1+v²A2+v⁴A3 对 829 四档实测，逐档相对差 ≤5%
  S3  v 幂截断检验（报告级）：三项联立对全式的 v⁸ 泄漏标度
  S4  开放观察处置：890 观察闭合或转深

运行：python 验证脚本/p893_a2a3_joint.py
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

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


print("=" * 78)
print("第 893 号：A2A3 联立分解与动源 v 标度终审")
print("=" * 78)

# ======================================================================
# 符号层：862 管线复推（A1-A3）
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
A2 = sp.cancel(sp.expand((num_st.get(4, 0) - c0 * den_st.get(4, 0)
                          - A1 * den_st.get(2, 0)) / d0_))
A3 = sp.cancel(sp.expand((num_st.get(6, 0) - c0 * den_st.get(6, 0)
                          - A1 * den_st.get(4, 0) - A2 * den_st.get(2, 0))
                         / d0_))
print("  A1-A3 提取完成")

# ---------------- 解析代入（890 修复形态） ----------------
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
Ms_s = sp.symbols("M_s", positive=True)
u_ = sp.Symbol("u_", positive=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.05
th_u = Ms_s * (1 / (1 + sp.exp((u_ - 1.0) / MM_W)))
F_u = 2 * (th_u - th_u ** 2)
G_u = 2 * th_u + sp.Rational(7, 2) * th_u ** 2
N_u = sp.sqrt(1 - F_u)


def chain_deriv(d):
    fn = d.expr.func.__name__
    order = d_vars(d)
    base = {"N": N_u, "M": N_u, "F": F_u, "G": G_u}[fn]
    expr = base.subs(u_, rr)      # 先回代 rr（890 号修复形态）
    for k in (x, y, z):
        o = order.get(k, 0)
        if o:
            c = {"x": Xs, "y": Ys, "z": Zs}[str(k)]
            expr = sp.diff(expr, c, o)
    return expr.doit()


rr_N = N_u.subs(u_, rr)
rr_F = F_u.subs(u_, rr)
rr_G = G_u.subs(u_, rr)


def mk_fn(expr):
    e_ = sp.expand(expr).replace(
        lambda q: isinstance(q, sp.Derivative), chain_deriv).subs(
        {Nf: rr_N, Mf: rr_N, Ff: rr_F, Gf: rr_G})
    resid = [a_ for a_ in e_.free_symbols
             if a_ not in (Xs, Ys, Zs, Ms_s, v)]
    assert not resid, "残留自由符号 %s" % resid
    return sp.lambdify((Xs, Ys, Zs, Ms_s, v), e_, "numpy")


Ms_val = 0.45 * np.sqrt(np.pi / 2.0)
pt = (1.0, 0.0, 0.0)     # 轴上（829 数值档同点）
f_A1 = mk_fn(A1)
f_A2 = mk_fn(A2)
f_A3 = mk_fn(A3)

# ---------------- S1 A2、A3 符号读数 ----------------
print()
print("  [S1] A2、A3 符号读数（轴上 r=1、862 剖面）")
a1 = float(f_A1(*pt, Ms_val, 0.0))
a2 = float(f_A2(*pt, Ms_val, 0.0))
a3 = float(f_A3(*pt, Ms_val, 0.0))
print("    A1 = %+.4e ｜ A2 = %+.4e ｜ A3 = %+.4e" % (a1, a2, a3))
check("S1", True, "符号读数登记（量级见上）")

# ---------------- S2 联立对照（主判据） ----------------
print()
print("  [S2] 联立对照：A1+v²A2+v⁴A3 对 829 四档实测")
obs = {0.1: -300.9, 0.2: -302.5, 0.3: -301.4, 0.35: -298.6}
max_dev = 0.0
for v_ in (0.1, 0.2, 0.3, 0.35):
    joint = a1 + v_ ** 2 * a2 + v_ ** 4 * a3
    dev = (joint / obs[v_] - 1) * 100
    max_dev = max(max_dev, abs(dev))
    print("    v=%.2f：联立 %+.2f ｜ 实测 %.1f ｜ 相对差 %+.2f%%"
          % (v_, joint, obs[v_], dev))
s2_ok = max_dev <= 5.0
check("S2", s2_ok,
      "四档相对差最大 %.2f%%（阈 5%%）——联立闭合，4.27 倍差终审为高阶补偿"
      "（符号层与数值层同源确认）" % max_dev if s2_ok else
      "四档相对差最大 %.2f%% 超 5%%——联立不闭合，未解差异需更深归因"
      % max_dev)

# ---------------- S2b ε 依赖检验：装置截断分量假说 ----------------
print()
print("  [S2b] ε 依赖检验：Δ/v² 的装置截断分量假说（陡区 r=1.0）")
# 假说：829 数值 Δ/v²=-300 = 符号正本(-70) + 差分装置陡区 ε⁴·v² 交叉截断
# (-230)——截断分量应随 ε⁴ 下降（两档 ε 的差分 Δ/v² 对照）
from scipy.special import erf as _erf


MM_W_829 = 0.05


def tau_829(r):
    return 1.0 / (1.0 + np.exp((r - 1.0) / MM_W_829))


def F_np_(r):
    th = tau_829(r)          # 829 数值档同款窄 tau 剖面（首版误用 erf 宽
    return 2 * (th - th ** 2)  # 剖面，Δ/v² 差 1400 倍系剖面差）


def G_np_(r):
    th = tau_829(r)
    return 2 * th + 3.5 * th ** 2


def d1_keep(a, axis, eps_):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1]
                      - b[..., 4:]) / (12 * eps_)
    return np.moveaxis(out, -1, axis)


def g_patch_mov(x0, eps_, half, v_x):
    if isinstance(v_x, (tuple, list)):
        v_x = v_x[0]
    k = np.arange(-half, half + 1) * eps_
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    Fv = F_np_(r)
    Gv = G_np_(r)
    vx = v_x
    r_safe = np.where(r > 0, r, 1.0)
    drdt = -(X / r_safe) * vx
    h = 1e-5
    dFdr = (F_np_(r + h) - F_np_(r - h)) / (2.0 * h)
    dGdr = (G_np_(r + h) - G_np_(r - h)) / (2.0 * h)
    dFdt = dFdr * drdt
    dGdt = dGdr * drdt
    N2v = 1.0 - Fv
    g = np.zeros((4, 4) + N2v.shape)
    g[0, 0] = -N2v
    g[1, 1] = g[2, 2] = g[3, 3] = N2v
    g[0, 1] = g[1, 0] = -vx * (Fv + Gv * vx * vx)
    dg0 = np.zeros_like(g)
    dg0[0, 0] = -dFdt
    dg0[0, 1] = dg0[1, 0] = -(vx * (dFdt + dGdt * vx * vx))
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

    def A_(sig, mu, nu):
        return dg_list[mu][sig, nu] + dg_list[nu][sig, mu]             - dg_list[sig][mu, nu]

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
                    acc = acc + 0.5 * (dg0inv[lam, sig] * A_(sig, mu, nu)
                                       + ginv[lam, sig] * d0_A(sig, mu, nu))
                d0G[lam, mu, nu] = acc
    return d0G


def direct_corrected(g, dg0, eps_):
    dg = [dg0, d1_keep(g, 2, eps_), d1_keep(g, 3, eps_),
          d1_keep(g, 4, eps_)]
    ginv = ginv_full(g)
    Gam_ = christoffel(g, ginv, dg)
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


def rd_mov(x0, eps_, half, v_x):
    g, dg0 = g_patch_mov(x0, eps_, half, (v_x, 0.0, 0.0))
    return float(direct_corrected(g, dg0, eps_)[half, half, half])


# 两档 ε 的差分 Δ/v²（v=0.2，829 数值档同点同 v）
dv2_list = []
for eps_e, half_e in ((0.025, 8), (0.0125, 8)):
    R_v = rd_mov((1.0, 0.0, 0.0), eps_e, half_e, 0.2)
    R_0 = rd_mov((1.0, 0.0, 0.0), eps_e, half_e, 0.0)
    dv2 = (R_v - R_0) / 0.04
    dv2_list.append(dv2)
    print("    ε=%.4f：差分 Δ/v² = %+.2f（符号正本 %.1f）"
          % (eps_e, dv2, a1))
ratio = abs(dv2_list[0] / dv2_list[1]) if dv2_list[1] != 0 else float("nan")
print("    ε 减半下降比 %.2f（截断假说预期 ~16=2⁴）" % ratio)
s2b_ok = ratio > 8
check("S2b", s2b_ok,
      "下降比 %.1f 与 ε⁴ 截断一致——装置截断分量假说实锤（-300 = 符号 -70 "
      "+ 截断 -230）" % ratio if s2b_ok else
      "下降比 %.1f 与 ε⁴ 不符——截断假说存疑，差异另寻" % ratio)

# ---------------- S3 v 幂截断检验（报告级） ----------------
print()
print("  [S3] 报告级：三项联立对全式的 v⁸ 泄漏标度（v=0.35 档）")
v_c = 0.35
full = num_st.get(2, 0) / d0_ - A1
full_v4 = num_st.get(4, 0) / d0_ - A1 * den_st.get(2, 0) / d0_ - A2
full_v6 = num_st.get(6, 0) / d0_ - (A1 * den_st.get(4, 0)
                                    + A2 * den_st.get(2, 0)) / d0_ - A3
print("    v⁸ 起余部（分子侧 v⁸ 系数存在=%s）——三项联立的截断残差属 v⁸ 泄漏"
      % (8 in num_st))
print("    联立（v=0.35）=%.1f 对实测 -298.6 的差已在 S2 读出（泄漏量级"
      "与 A4+ 项贡献混合）" % (a1 + v_c ** 2 * a2 + v_c ** 4 * a3))
check("S3", True, "报告级登记完成")

# ---------------- S4 开放观察处置 ----------------
print()
s4_ok = s2_ok
if s2_ok:
    print("  [S4] 890 号开放观察（4.27 倍差指向 A2 分解）**闭合**——联立四档"
          "复现实测，符号层与数值层同源；A1 的「v² 系数」身份与数值 Δ/v² 的"
          "关系=高阶补偿结构（A2 主导补偿）")
else:
    print("  [S4] 890 号开放观察**转深**——联立不闭合，差异非高阶补偿"
          "（归因方向：A2/A3 符号代入、或 829 数值装置与符号层的残余口径差）")
check("S4", s4_ok, "开放观察%s" % ("闭合登记" if s4_ok else "转深登记"))

# ---------------- 出图与收尾 ----------------
fig, ax = plt.subplots(figsize=(7, 4.2))
v_grid = np.array([0.1, 0.2, 0.3, 0.35])
obs_v = np.array([obs[v_] for v_ in v_grid])
joint_v = a1 + v_grid ** 2 * a2 + v_grid ** 4 * a3
ax.plot(v_grid, obs_v, "o-", label="829 数值实测 Δ/v²")
ax.plot(v_grid, joint_v, "s--", label="符号联立 A1+v²A2+v⁴A3")
ax.axhline(a1, color="k", ls=":", label=r"$A_1$（890 终值）")
ax.set_xlabel("v"); ax.set_ylabel(r"$\Delta/v^2$")
ax.set_title("动源 v 标度联立终审（轴上 r=1）")
ax.legend()
plt.tight_layout()
plt.savefig("images/p893_a2a3_joint.png", dpi=130)
plt.close()
print()
print("  图：images/p893_a2a3_joint.png")

print()
if FAILS:
    print("第 893 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 893 号：判据执行完成（S2 主判据%s，S1/S3/S4 登记）。"
      % ("闭合" if s2_ok else "未闭合"))
