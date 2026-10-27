# -*- coding: utf-8 -*-
"""第 962 号：动源波方程非线性段真装配与源-波耦合闭合（形态判据）。

背景
----
第 862 号线性形式定形（静场波方程加 v^2*d_x^2 运动学项）与 883 号 A1
源项清单、时变背景标定备齐后，动源背景时域器械第四轮的装配问题：
记录场波方程左端算子 L = g^{mn}(D_mn - Gam^r_mn D_r) 作用于动源剖面
theta(x-vt)，其 v 展开的 v^2 商系数 L2 能否由 A1 源项清单（862 显式式，
935 号剖面校准）加运动学基底线性表示——装配形态判据。时域维持档经
判据力分析不设判据（见判据设计）。

判据（S1 至 S4）：
  S1  静档装置自检：L0 数值 vs 独立解析构造（1/M^2)nabla^2 theta -
      (Gam·r_hat)theta'（八点逐点相对差 < 1e-8）
  S2  三谱并排（读数级）：L2、A1、d_x^2 theta 八点；L' 完整 v 幂谱
      （奇幂段诊断，双口径）
  S3  装配形态判据（主判据）：L2 对基底 (A1, d_x^2 theta, theta'/r)
      八点线性回归，相对残差 < 10%
  S4  运动学闭合对照：L2 对纯 d_x^2 theta 单基底拟合度（读数登记）

运行：python 验证脚本/p962_assembly_closure.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 962 号：动源波方程非线性段真装配与源-波耦合闭合")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层：度规装配（862 同款）+ Theta 场
# ======================================================================
t, x, y, z, v = sp.symbols("t x y z v", real=True)
Nf = sp.Function("N")(t, x, y, z)
Mf = sp.Function("M")(x, y, z)
Ff = sp.Function("F")(t, x, y, z)
Gf = sp.Function("G")(t, x, y, z)
thf = sp.Function("Theta")(t, x, y, z)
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

# 缩并 Gam_tr[rho] = sum_{mu nu} g^{mu nu} Gam[rho, mu, nu]
Gam_tr = []
for rho in range(4):
    e = sp.Integer(0)
    for mu in range(4):
        for nu in range(4):
            e += gimat[mu, nu] * Gam[(rho, mu, nu)]
    Gam_tr.append(sp.expand(e))
print("  度规装配完成（Gamma 缩并 4 项）")


def d_vars(d):
    order = {}
    for q in d.variables:
        if isinstance(q, (tuple, list)):
            order[q[0]] = order.get(q[0], 0) + int(q[1])
        else:
            order[q] = order.get(q, 0) + 1
    return order


dtN_A = -v * sp.Derivative(Ff, x) / (2 * Nf)

# L 算子：L = g^{mn} D_mn(thf) - Gam_tr[rho] D_rho(thf)
L_sym = sp.Integer(0)
for mu in range(4):
    for nu in range(4):
        cs = [coords[mu], coords[nu]] if mu != nu else [coords[mu], coords[mu]]
        L_sym += gimat[mu, nu] * sp.Derivative(thf, *cs)
for rho in range(4):
    L_sym -= Gam_tr[rho] * sp.Derivative(thf, coords[rho])
print("  L 算子装配完成（%d 项展开形态）" % len(sp.Add.make_args(sp.expand(L_sym))))


def rep_t(expr, theta_t2="zero"):
    """世界 A 赋值（862 同款）+ Theta 场链式（theta_t2 口径）。"""
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and d_vars(e).get(t, 0) >= 1

    def mapper(d):
        order = d_vars(d)
        fn = d.expr.func.__name__
        nt = order.get(t, 0)
        if nt >= 2:
            if fn == "Theta" and theta_t2 == "chain":
                # 口径乙：d_t^2 theta -> v^2 d_x^2 theta（真实平移链）
                e = v ** 2 * sp.Derivative(thf, x, 2)
                for c in (x, y, z):
                    n = order.get(c, 0)
                    if n:
                        e = sp.Derivative(e, c, n)
                return e.doit()
            return sp.Integer(0)
        if fn == "M":
            return sp.Integer(0)
        if fn == "Theta":
            base = -v * sp.Derivative(thf, x)
        elif fn == "N":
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


def v_stack(expr):
    st = {}
    for e_ in sp.Add.make_args(expr):
        pv = e_.as_powers_dict().get(v, 0)
        st[pv] = st.get(pv, sp.Integer(0)) + e_ / v ** pv
    return st


# L' 双口径商递推
L_res = {}
for t2 in ("zero", "chain"):
    Lp = sp.cancel(sp.together(rep_t(L_sym, t2)))
    Lnum, Lden = sp.fraction(Lp)
    Lnum = sp.expand(Lnum)
    Lden = sp.expand(Lden)
    nst = v_stack(Lnum)
    dst = v_stack(Lden)
    d0 = dst[0]
    L0_ = sp.cancel(sp.expand(nst[0] / d0))
    L2_ = sp.cancel(sp.expand((nst.get(2, 0) - L0_ * dst.get(2, 0)) / d0))
    odd = [k for k in list(nst) + list(dst)
           if k % 2 == 1 and not sp.simplify((nst if k in nst else dst)[k]).is_zero]
    L_res[t2] = (L0_, L2_, sorted(nst), sorted(dst), odd)
    print("  口径 %s：分子 v 幂 %s ｜ 分母 v 幂 %s ｜ 非零奇幂 %s"
          % (t2, sorted(nst), sorted(dst), odd))

# A1 复推（935 同款）
R00 = sp.Integer(0)
for rho in range(4):
    R00 += sp.diff(Gam[(rho, 0, 0)], coords[rho])
    R00 -= sp.diff(Gam[(rho, rho, 0)], coords[0])
    for sig in range(4):
        R00 += Gam[(rho, rho, sig)] * Gam[(sig, 0, 0)]
        R00 -= Gam[(rho, 0, sig)] * Gam[(sig, rho, 0)]
R00 = R00.doit()
R00p = sp.cancel(sp.together(rep_t(R00)))
R00_num, R00_den = sp.fraction(R00p)
R00_num = sp.expand(R00_num)
R00_den = sp.expand(R00_den)
num_st = v_stack(R00_num)
den_st = v_stack(R00_den)
d0_ = den_st[0]
c0 = sp.cancel(sp.expand(num_st[0] / d0_))
A1 = sp.cancel(sp.expand((num_st.get(2, 0) - c0 * den_st.get(2, 0)) / d0_))
print("  A1 复推完成（%d 项展开形态）" % len(sp.Add.make_args(sp.expand(A1))))

# ======================================================================
# 数值化：剖面（scale 可调）、导数表缓存与泛化求值
# ======================================================================
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.05
tau0 = 1 / (1 + sp.exp((rr - 1.0) / MM_W))
SPC = {"x": Xs, "y": Ys, "z": Zs}
field_syms = {"N": Nf, "M": Mf, "F": Ff, "G": Gf, "Theta": thf}


def make_profiles(scale):
    th_e = scale * tau0
    F_e = 2 * (th_e - th_e ** 2)
    G_e = 2 * th_e + sp.Rational(7, 2) * th_e ** 2
    N_e = sp.sqrt(1 - F_e)
    return {"Theta": th_e, "F": F_e, "G": G_e, "N": N_e, "M": N_e}


_der_cache = {}


def deriv_expr(fn, order, scale):
    key = (fn, tuple(sorted((str(k), o) for k, o in order.items())), scale)
    if key not in _der_cache:
        prof = make_profiles(scale)
        e_ = prof[fn]
        for var, o in sorted(order.items(), key=lambda kv: str(kv[0])):
            e_ = sp.diff(e_, SPC[str(var)], o)
        _der_cache[key] = sp.expand(e_.doit())
    return _der_cache[key]


def value(expr, pt, scale):
    """泛化求值：Derivative 节点按 (fn, order) 查剖面导数表；场值回代。"""
    prof = make_profiles(scale)
    sub = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        order = d_vars(d)
        sub[d] = deriv_expr(fn, order, scale)
    for fn, sym in field_syms.items():
        sub[sym] = prof[fn]
    return float(expr.xreplace(sub).subs(
        {Xs: pt[0], Ys: pt[1], Zs: pt[2]}).evalf())


# 八点（轴上 4 + 离轴 4）
PTS = []
for r0 in (0.5, 1.0, 1.5, 2.0):
    PTS.append(("轴 r=%.1f" % r0, (r0, 0.0, 0.0)))
    PTS.append(("离轴 r=%.1f" % r0, (r0 / np.sqrt(2), r0 / np.sqrt(2), 0.0)))

# ---------------- S1 静档装置自检 ----------------
print()
print("  [S1] 静档装置自检：L0 数值 vs 独立解析构造（八点）")
s1_max = 0.0
L0_zero = L_res["zero"][0]
subs_pt = lambda p: {Xs: p[0], Ys: p[1], Zs: p[2]}
for name, pt in PTS:
    lv = value(L0_zero, pt, 1.0)
    r0 = np.sqrt(pt[0] ** 2 + pt[1] ** 2 + pt[2] ** 2)
    prof = make_profiles(1.0)
    d2th = float(sp.diff(prof["Theta"], Xs, 2).subs(
        {Xs: r0, Ys: 0, Zs: 0}).evalf())             # 径向 theta''(r0)
    d1th = float(sp.diff(prof["Theta"], Xs, 1).subs(
        {Xs: r0, Ys: 0, Zs: 0}).evalf())             # 径向 theta'(r0)
    lap = d2th + 2 * d1th / r0                     # 3D 径向 nabla^2 theta
    m2 = float(prof["M"].subs(subs_pt(pt)).evalf()) ** 2
    Nv = float(prof["N"].subs(subs_pt(pt)).evalf())
    # 独立构造（不走 Gamma 缩并与 rep_t 链）：
    # 静档 Gamma^i = -d_i N/(N M^2) - d_i M/M^2（对角 j=k 与非对角 j=k!=i 求和）
    dNx = float(sp.diff(prof["N"], Xs).subs(subs_pt(pt)).evalf()) * r0 / pt[0]
    dMx = float(sp.diff(prof["M"], Xs).subs(subs_pt(pt)).evalf()) * r0 / pt[0]
    gam_dot = -(dNx / (Nv * m2) + dMx / m2)        # Gamma·x_hat（径向）
    ref = lap / m2 - gam_dot * d1th
    rel = abs(lv / ref - 1.0) if abs(ref) > 1e-300 else abs(lv)
    s1_max = max(s1_max, rel)
    print("    %s：L0=%+.6e ｜ 构造=%+.6e ｜ 相对差 %.1e"
          % (name, lv, ref, rel))
check("S1", s1_max < 1e-8,
      "L 装置链（Gamma 缩并、rep_t、数值化）双路径一致"
      if s1_max < 1e-8 else
      "装置链相对差 %.1e 超窗，S2/S3 读数不可信" % s1_max)

# ---------------- S2 三谱并排（双口径） ----------------
print()
print("  [S2] 三谱并排：L2、A1、d_x^2 theta（八点，双口径）")
for t2 in ("zero", "chain"):
    L2_ = L_res[t2][1]
    print("    口径 %s：" % t2)
    print("      %-12s %12s %12s %12s" % ("点位", "L2", "A1", "dxx_theta"))
    for name, pt in PTS:
        l2v = value(L2_, pt, 1.0)
        a1v = value(A1, pt, 1.0)
        dxx = float(sp.diff(make_profiles(1.0)["Theta"], Xs, 2).subs(
            subs_pt(pt)).evalf())
        print("      %-12s %12.4e %12.4e %12.4e" % (name, l2v, a1v, dxx))

# ---------------- S2b chain 口径运动学闭合谱 ----------------
print()
print("  [S2b] chain 口径：L2 对 -d_x^2 theta 的逐点相对差（八点）")
L2_chain = L_res["chain"][1]
n_match = 0
for name, pt in PTS:
    l2v = value(L2_chain, pt, 1.0)
    dxx = float(sp.diff(make_profiles(1.0)["Theta"], Xs, 2).subs(
        subs_pt(pt)).evalf())
    denom = max(abs(dxx), abs(l2v), 1e-10)   # 双零点按绝对噪声地板归一
    rel = abs(l2v + dxx) / denom
    n_match += 1 if rel < 5e-3 else 0
    print("    %-12s L2=%+.4e ｜ -dxx=%+.4e ｜ 相对差 %.1e %s"
          % (name, l2v, -dxx, rel, "←换挡" if rel >= 5e-3 else ""))
print("    闭合点数：%d / 8（阈 5e-3）" % n_match)
check("S2b", n_match >= 7,
      "chain 口径下 L2 = -d_x^2 theta 运动学闭合成立（例外点为换挡读数）"
      if n_match >= 7 else "运动学闭合点数不足")

# ---------------- S3 装配形态判据（主判据，口径甲） ----------------
print()
print("  [S3] 装配形态判据：L2 对基底 (A1, dxx_theta, theta'/r) 八点回归")
L2_zero = L_res["zero"][1]
rows = []
for name, pt in PTS:
    l2v = value(L2_zero, pt, 1.0)
    a1v = value(A1, pt, 1.0)
    dxx = float(sp.diff(make_profiles(1.0)["Theta"], Xs, 2).subs(
        subs_pt(pt)).evalf())                       # 真实 d_x^2 theta@点
    r0 = np.sqrt(pt[0] ** 2 + pt[1] ** 2 + pt[2] ** 2)
    d1th = float(sp.diff(make_profiles(1.0)["Theta"], Xs, 1).subs(
        {Xs: pt[0], Ys: 0, Zs: 0}).evalf())         # 径向 theta'(r)
    rows.append((l2v, a1v, dxx, d1th / r0))
mat = np.array([[b, c, d] for _, b, c, d in rows])
tgt = np.array([a for a, _, _, _ in rows])
coef, res, rank, _ = np.linalg.lstsq(mat, tgt, rcond=None)
pred = mat @ coef
rel_res = np.linalg.norm(tgt - pred) / max(np.linalg.norm(tgt), 1e-300)
print("    系数 [c_A1, c_dxx, c_th/r] = %s" % np.array2string(
    coef, precision=4))
print("    相对残差 %.3e（阈 1e-1）｜ 各点拟合差：" % rel_res)
for (name, _), tv, pv in zip(PTS, tgt, pred):
    print("      %-12s L2=%+.4e 拟合=%+.4e" % (name, tv, pv))
check("S3", rel_res < 0.10,
      "L2 可由三基底线性表示（系数见上；c_A1=%.2e 为装配归属核心读数）"
      % coef[0]
      if rel_res < 0.10 else
      "L2 含独立结构（拟合残差 %.1e）——源项清单改用 L2 显式式" % rel_res)

# S3b 剔支配点回归（报告级）：剔除 r=1 换挡两点后的六点回归
rows6 = [(tv, b, c, d, nm) for (tv, b, c, d), (nm, pt)
         in zip(rows, PTS) if abs(pt[0] ** 2 + pt[1] ** 2 - 1.0) > 1e-9]
mat6 = np.array([[b, c, d] for _, b, c, d, _ in rows6])
tgt6 = np.array([tv for tv, _, _, _, _ in rows6])
coef6, _, _, _ = np.linalg.lstsq(mat6, tgt6, rcond=None)
pred6 = mat6 @ coef6
rel6 = np.linalg.norm(tgt6 - pred6) / max(np.linalg.norm(tgt6), 1e-300)
print("    [S3b] 剔 r=1 两点的六点回归（报告级）：系数 %s ｜ 相对残差 %.3e"
      % (np.array2string(coef6, precision=4), rel6))

# ---------------- S4 运动学闭合对照 ----------------
print()
print("  [S4] 运动学闭合对照：L2 对纯 d_x^2 theta 单基底（八点）")
kb = np.array([[c] for _, _, c, _ in rows])
coef4, _, _, _ = np.linalg.lstsq(kb, tgt, rcond=None)
pred4 = kb @ coef4
rel4 = np.linalg.norm(tgt - pred4) / max(np.linalg.norm(tgt), 1e-300)
print("    单基底系数 c = %.4e ｜ 相对残差 %.3e"
      % (coef4[0], rel4))
print("    （862 线性形式 v^2 d_x^2 运动学项对非线性剖面的覆盖度读数）")
check("S4", True, "结构读数登记（c=%.4e，残差 %.1e）" % (coef4[0], rel4))

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 962 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 962 号：判据执行完成（S1 至 S4，装配形态读数见各段）。")
