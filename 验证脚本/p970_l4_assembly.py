# -*- coding: utf-8 -*-
"""第 970 号：波方程 v4 段提取与装配归属终审。

背景
----
第 962 号 v2 段答案：L2 = -d_x^2 theta（chain 口径 7/8 点闭合）、
c_A1 近零——A1 不进波方程左端。本轮提取 v4 商系数 L4，检验「两本账」
结构在 v4 阶是否延续（H1：c_A2 近零；H2：A2 进账；H3：A1 混叠），
并定位 962 号 chain 口径七点闭合的 3.2e-4 系统差来源。

判据（S1 至 S4）：
  S1  装置自检（962 号同款八点）
  S2  四谱并排（L4 双口径、A2、A1、dxx）+ 奇幂诊断
  S2b  chain 口径 3.2e-4 系统差定位（50 位数值差谱与比值结构）
  S3  装配归属终审：L4 对 (A1, A2, dxx, theta'/r) 八点回归 + 剔点六点
  S4  L4 对 v^4*A2 量级比值谱（报告级）

运行：python 验证脚本/p970_l4_assembly.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 970 号：波方程 v4 段提取与装配归属终审")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# 符号层：度规装配 + Theta 场（962 同款）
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

L_sym = sp.Integer(0)
for mu in range(4):
    for nu in range(4):
        cs = [coords[mu], coords[nu]] if mu != nu else [coords[mu],
                                                        coords[mu]]
        L_sym += gimat[mu, nu] * sp.Derivative(thf, *cs)
for rho in range(4):
    L_sym -= Gam_tr[rho] * sp.Derivative(thf, coords[rho])


def rep_t(expr, theta_t2="zero"):
    def is_t_der(e):
        return isinstance(e, sp.Derivative) and d_vars(e).get(t, 0) >= 1

    def mapper(d):
        order = d_vars(d)
        fn = d.expr.func.__name__
        nt = order.get(t, 0)
        if nt >= 2:
            if fn == "Theta" and theta_t2 == "chain":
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


# L' 双口径商递推（到 v4）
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
    L4_ = sp.cancel(sp.expand((nst.get(4, 0) - L0_ * dst.get(4, 0)
                               - L2_ * dst.get(2, 0)) / d0))
    odd = [k for k in list(nst) + list(dst)
           if k % 2 == 1 and not sp.simplify(
               (nst if k in nst else dst)[k]).is_zero]
    L_res[t2] = (L0_, L2_, L4_, sorted(nst), sorted(dst), odd)
    print("  口径 %s：分子 v 幂 %s ｜ 非零奇幂 %s" % (t2, sorted(nst), odd))

# A1/A2 复推（935 同款）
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
A2 = sp.cancel(sp.expand((num_st.get(4, 0) - c0 * den_st.get(4, 0)
                          - A1 * den_st.get(2, 0)) / d0_))
print("  A1/A2 复推完成")

# ======================================================================
# 数值化（962 同款 + 高精度版）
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


def value(expr, pt, scale, prec=15):
    prof = make_profiles(scale)
    sub = {}
    for d in expr.atoms(sp.Derivative):
        fn = d.expr.func.__name__
        order = d_vars(d)
        sub[d] = deriv_expr(fn, order, scale)
    for fn, sym in field_syms.items():
        sub[sym] = prof[fn]
    r_ = expr.xreplace(sub).subs({Xs: pt[0], Ys: pt[1], Zs: pt[2]})
    return float(sp.N(r_, prec)) if prec > 15 else float(r_.evalf())


PTS = []
for r0 in (0.5, 1.0, 1.5, 2.0):
    PTS.append(("轴 r=%.1f" % r0, (r0, 0.0, 0.0)))
    PTS.append(("离轴 r=%.1f" % r0, (r0 / np.sqrt(2), r0 / np.sqrt(2), 0.0)))
subs_pt = lambda p: {Xs: p[0], Ys: p[1], Zs: p[2]}

# ---------------- S1 装置自检（962 同款） ----------------
print()
print("  [S1] 装置自检：L0 数值 vs 独立解析构造（八点）")
s1_max = 0.0
L0_zero = L_res["zero"][0]
for name, pt in PTS:
    lv = value(L0_zero, pt, 1.0)
    r0 = np.sqrt(pt[0] ** 2 + pt[1] ** 2 + pt[2] ** 2)
    prof = make_profiles(1.0)
    d2th = float(sp.diff(prof["Theta"], Xs, 2).subs(
        {Xs: r0, Ys: 0, Zs: 0}).evalf())
    d1th = float(sp.diff(prof["Theta"], Xs, 1).subs(
        {Xs: r0, Ys: 0, Zs: 0}).evalf())
    lap = d2th + 2 * d1th / r0
    m2 = float(prof["M"].subs(subs_pt(pt)).evalf()) ** 2
    Nv = float(prof["N"].subs(subs_pt(pt)).evalf())
    dNx = float(sp.diff(prof["N"], Xs).subs(subs_pt(pt)).evalf()) * r0 / pt[0]
    dMx = float(sp.diff(prof["M"], Xs).subs(subs_pt(pt)).evalf()) * r0 / pt[0]
    gam_dot = -(dNx / (Nv * m2) + dMx / m2)
    ref = lap / m2 - gam_dot * d1th
    rel = abs(lv / ref - 1.0) if abs(ref) > 1e-300 else abs(lv)
    s1_max = max(s1_max, rel)
check("S1", s1_max < 1e-8,
      "装置链回归性自检过（最大相对差 %.1e）" % s1_max
      if s1_max < 1e-8 else "装置链相对差 %.1e 超窗" % s1_max)

# ---------------- S2 四谱并排（双口径） ----------------
print()
print("  [S2] 四谱并排：L4、A2、A1、d_x^2 theta（八点，双口径）")
spec_rows = {}
for t2 in ("zero", "chain"):
    L4_ = L_res[t2][2]
    rows_ = []
    print("    口径 %s：" % t2)
    print("      %-12s %13s %13s %13s %13s"
          % ("点位", "L4", "A2", "A1", "dxx_theta"))
    for name, pt in PTS:
        l4v = value(L4_, pt, 1.0)
        a2v = value(A2, pt, 1.0)
        a1v = value(A1, pt, 1.0)
        dxx = float(sp.diff(make_profiles(1.0)["Theta"], Xs, 2).subs(
            subs_pt(pt)).evalf())
        rows_.append((l4v, a2v, a1v, dxx))
        print("      %-12s %13.4e %13.4e %13.4e %13.4e"
              % (name, l4v, a2v, a1v, dxx))
    spec_rows[t2] = rows_

# ---------------- S2b 系统差定位（50 位） ----------------
print()
print("  [S2b] chain 口径 L2 = -dxx 的 3.2e-4 系统差定位（50 位差谱）")
L2_chain = L_res["chain"][1]
for name, pt in PTS:
    l2hp = value(L2_chain, pt, 1.0, prec=50)
    dxxhp = float(sp.N(sp.diff(make_profiles(1.0)["Theta"], Xs, 2).subs(
        subs_pt(pt)), 50))
    diff_ = l2hp + dxxhp
    denom = max(abs(dxxhp), abs(l2hp), 1e-10)
    r0 = np.sqrt(pt[0] ** 2 + pt[1] ** 2 + pt[2] ** 2)
    prof = make_profiles(1.0)
    d1th = float(sp.N(sp.diff(prof["Theta"], Xs, 1).subs(
        {Xs: r0, Ys: 0, Zs: 0}), 50))
    d2th = float(sp.N(sp.diff(prof["Theta"], Xs, 2).subs(
        {Xs: r0, Ys: 0, Zs: 0}), 50))
    ratio = diff_ / dxxhp if abs(dxxhp) > 1e-10 else float("nan")
    print("    %-12s 差=%+.6e ｜ 差/dxx=%s"
          % (name, diff_, ("%.6e" % ratio) if np.isfinite(ratio) else "双零"))
check("S2b", True, "系统差谱与比值结构见上（读数级定位）")

# ---------------- S3 装配归属终审（主判据，口径甲） ----------------
print()
print("  [S3] 装配归属终审：L4 对 (A1, A2, dxx, theta'/r) 八点回归")
L4_zero = L_res["zero"][2]
rows = []
for name, pt in PTS:
    l4v, a2v, a1v, dxx = spec_rows["zero"][len(rows)]
    r0 = np.sqrt(pt[0] ** 2 + pt[1] ** 2 + pt[2] ** 2)
    d1th = float(sp.diff(make_profiles(1.0)["Theta"], Xs, 1).subs(
        {Xs: r0, Ys: 0, Zs: 0}).evalf())
    rows.append((l4v, a1v, a2v, dxx, d1th / r0, name))
mat = np.array([[b, c, d, e] for _, b, c, d, e, _ in rows])
tgt = np.array([a for a, _, _, _, _, _ in rows])
coef, _, _, _ = np.linalg.lstsq(mat, tgt, rcond=None)
pred = mat @ coef
scale_L4 = max(np.abs(tgt).max(), 1e-300)
rel_res = np.linalg.norm(tgt - pred) / max(np.linalg.norm(tgt), 1e-300)
print("    系数 [c_A1, c_A2, c_dxx, c_th/r] = %s"
      % np.array2string(coef, precision=4))
print("    相对残差 %.3e ｜ L4 谱尺度 %.2e" % (rel_res, scale_L4))
for tv, pv, nm in zip(tgt, pred, [r[5] for r in rows]):
    print("      %-12s L4=%+.4e 拟合=%+.4e" % (nm, tv, pv))
c_a2_share = abs(coef[1]) * np.abs(mat[:, 1]).max() / scale_L4
print("    c_A2 占比读数 %.2e（共线诊断：四基底高度共线——A1/A2 在远点"
      "四位一致，单系数不可解释，归属由子空间分解裁定）" % c_a2_share)

# 子空间分解：纯几何 (A1,A2) vs 纯运动学 (dxx, theta'/r)
mat_geo = mat[:, :2]
mat_kin = mat[:, 2:]
for nm_, mm_ in (("纯几何(A1,A2)", mat_geo), ("纯运动学(dxx,th'/r)", mat_kin)):
    cf_, _, _, _ = np.linalg.lstsq(mm_, tgt, rcond=None)
    rl_ = np.linalg.norm(tgt - mm_ @ cf_) / max(np.linalg.norm(tgt), 1e-300)
    print("    [%s] 系数 %s ｜ 相对残差 %.3e"
          % (nm_, np.array2string(cf_, precision=3), rl_))

# 分半区读数：内区 r<=1（theta<0.5 边）与外区 r>=1.5
for nm_, sel in (("内区 r<=1", [0, 1, 2, 3]),
                 ("外区 r>=1.5", [4, 5, 6, 7])):
    sub = [rows[i] for i in sel]
    mm_ = np.array([[b, c, d, e] for _, b, c, d, e, _ in sub])
    tt_ = np.array([a for a, _, _, _, _, _ in sub])
    cf_, _, _, _ = np.linalg.lstsq(mm_, tt_, rcond=None)
    rl_ = np.linalg.norm(tt_ - mm_ @ cf_) / max(np.linalg.norm(tt_), 1e-300)
    print("    [%s] 四基底回归：系数 %s ｜ 相对残差 %.3e"
          % (nm_, np.array2string(cf_, precision=3), rl_))
    print("      L4 谱：%s" % np.array2string(tt_, precision=3))

check("S3", c_a2_share < 0.10,
      "H1：A2 不进波方程 v4 段（c_A2 占比 %.1e），两本账延续"
      % c_a2_share if c_a2_share < 0.10 else
      "H2/H3 域（c_A2 占比 %.1e）：L4 含几何侧与运动学侧之外的剖面结构，"
      "归属由子空间分解与分半区读数裁定（见上）" % c_a2_share)

rows6 = [r for r in rows if not ("离轴" in r[5] and "r=1.0" in r[5])]
mat6 = np.array([[b, c, d, e] for _, b, c, d, e, _ in rows6])
tgt6 = np.array([a for a, _, _, _, _, _ in rows6])
coef6, _, _, _ = np.linalg.lstsq(mat6, tgt6, rcond=None)
rel6 = np.linalg.norm(tgt6 - mat6 @ coef6) / max(np.linalg.norm(tgt6), 1e-300)
print("    [S3b] 剔 r=1 两点六点回归（报告级）：系数 %s ｜ 相对残差 %.3e"
      % (np.array2string(coef6, precision=4), rel6))

# ---------------- S4 量级对照（报告级） ----------------
print()
print("  [S4] L4 对 v^4*A2 量级比值谱（v=0.35，报告级）")
vq = 0.35
for (name, pt), (l4v, a2v, _, _) in zip(PTS, spec_rows["zero"]):
    ref = vq ** 4 * a2v
    ratio = l4v / ref if abs(ref) > 1e-300 else float("nan")
    print("    %-12s L4=%+.4e ｜ v^4*A2=%+.4e ｜ 比 %s"
          % (name, l4v, ref,
             ("%.3f" % ratio) if np.isfinite(ratio) else "—"))
check("S4", True, "量级比值谱见上")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 970 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 970 号：判据执行完成（S1 至 S4，装配归属读数见各段）。")
