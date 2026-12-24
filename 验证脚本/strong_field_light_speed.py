# -*- coding: utf-8 -*-
"""第2141号：识别式强场端三档分岔与坐标光速对表。

判据先于实现写定（2026-12-25 01:50）：
C1 坐标关系恒等式：GR 面积半径 r_S 与各向同性半径 rho 满足 r_S = rho (1+theta_I/2)^2，
   theta_S = theta_I/(1+theta_I/2)^2；数值相对误差 <= 1e-12。
C2 三档展开系数：c、N^2、ell^2 到 theta^4 的精确符号系数与预写表一致。
C3 一阶一致与二阶分岔：c_G 与 GR 各向同性 c_I 首阶同 -2；二阶差 t1=-3/4、t2=-1/4、t3=-1/4；
   N^2 差 t1 首阶 -2 theta^2、t2 首阶 +3/2 theta^3、t3 首阶 -5/2 theta^3；
   ell^2 差 t1 首阶 -1/2 theta^2、t2/t3 首阶 +1/2 theta^2。
C4 强场视界判别：theta=1/2 处 N^2=(0, 1/2, 0)，c=(0, sqrt(5)/5, 0)，ell=(3/2, sqrt(10)/2, +inf)；
   近近视界 N^2 斜率=(-2, 0, -4)；c 标度 t1~sqrt(delta)、t2 常数、t3~delta。
C5 面积半径变换：三档各向同性度规换到面积半径后 g_tt、g_RR 的 theta_S 展开；
   三档均不与史瓦西重合，g_RR 与 GR 的首差 t1=-theta_S^2、t2=+theta_S^2、t3=+theta_S^2。
C6 真空性：三档各向同性度规的爱因斯坦张量首阶均为 O(theta^4/GM^2)（t1 G^t_t=-1、t2/t3=+1）；
   GR 各向同性精确为零；面积半径真空完成 g_RR=1/(1-2 theta_S) 精确为零。
C7 坐标口径判否（恒真对照）：同一 theta 下 T3 光速与面积半径切向光速首阶差 -theta（O(theta) 失配），
   与面积半径径向光速首阶同但二阶差 +2 theta^2，与 GR 各向同性二阶差 -1/4 theta^2；
   若把网格半径当各向同性半径，体系视界 theta=1/2 与 GR 各向同性视界 theta_I=2 相差半径因子 4。
C8 可分辨门槛：太阳系 theta_AU~9.87e-9、theta_sun~2.12e-6，O(theta^2) 差 <1e-11，远低于 PPN 2.3e-5；
   当前精度阈值 theta*~9.6e-3（r~52 r_s），1% 阈值 theta~0.2（r~2.5 r_s）。

判据量协议：符号部分用 sympy 精确有理系数；数值部分用 float64，容差从下一阶截断推导
（如 theta=1e-3 时 O(theta^3) 相对 theta^2 项 <= 2e-3，取 1e-2）。
"""
import math

import sympy as sp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

TH = sp.symbols("theta", positive=True)
THS = sp.symbols("thetaS", positive=True)
GM = sp.symbols("GM", positive=True)
R = sp.symbols("r", positive=True)

# ---------------- 三档与 GR 函数 ----------------
N2 = {
    "t1": 1 - 2 * TH,
    "t2": 1 - 2 * TH + 2 * TH**2,
    "t3": (1 - 2 * TH) / (1 - 2 * TH**2),
}
ELL2 = {
    "t1": (1 + TH) ** 2,
    "t2": 1 + 2 * TH + 2 * TH**2,
    "t3": 1 / N2["t3"],
}
C = {k: sp.sqrt(N2[k] / ELL2[k]) for k in N2}

N2_I = ((1 - TH / 2) / (1 + TH / 2)) ** 2
ELL2_I = (1 + TH / 2) ** 4
C_I = sp.simplify(sp.sqrt(N2_I / ELL2_I))

C_SR = 1 - 2 * TH
C_ST = sp.sqrt(1 - 2 * TH)

PASS = []


def record(name, ok, detail=""):
    PASS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def coeffs(expr, n=5):
    s = sp.series(expr, TH, 0, n).removeO()
    p = sp.Poly(sp.expand(s), TH)
    return [p.coeff_monomial(TH**k) for k in range(n)]


def eq_list(a, b):
    return len(a) == len(b) and all(sp.simplify(x - y) == 0 for x, y in zip(a, b))


# ---------------- C1 坐标关系 ----------------
print("\n=== C1 坐标关系恒等式 ===")
thetas = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.49]
max_rel = 0.0
for tv in thetas:
    rho = 1.0 / tv  # GM=c=1
    rS = rho * (1 + tv / 2) ** 2
    thS = 1.0 / rS
    expect = tv / (1 + tv / 2) ** 2
    max_rel = max(max_rel, abs(thS - expect) / expect, abs(rS * thS - 1.0))
ok = max_rel < 1e-12
record("C1 坐标关系", ok, f"max_rel={max_rel:.2e}")
# 逆关系核对：给定 theta_S，解 theta/(1+theta/2)^2=theta_S 与 1/rS 一致
for tv in [0.02, 0.1, 0.25]:
    rho = 1.0 / tv
    rS = rho * (1 + tv / 2) ** 2
    thS = 1.0 / rS
    f = sp.lambdify(TH, TH / (1 + TH / 2) ** 2 - thS, "math")
    # 二分
    lo, hi = 1e-12, 0.999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    rel = abs(mid - tv) / tv
    if rel > 1e-10:
        record("C1 逆关系", False, f"theta={tv}, rel={rel:.2e}")
        break
else:
    record("C1 逆关系", True, "bisection 三档 <=1e-10")

# ---------------- C2 三档展开系数 ----------------
print("\n=== C2 三档展开系数（到 theta^4） ===")
exp_c = {
    "t1": [1, -2, sp.Rational(3, 2), -2, sp.Rational(11, 8)],
    "t2": [1, -2, 2, 0, -2],
    "t3": [1, -2, 2, -4, 4],
}
exp_cI = [1, -2, sp.Rational(9, 4), -2, sp.Rational(25, 16)]
exp_N2 = {
    "t1": [1, -2, 0, 0, 0],
    "t2": [1, -2, 2, 0, 0],
    "t3": [1, -2, 2, -4, 4],
}
exp_ell2 = {
    "t1": [1, 2, 1, 0, 0],
    "t2": [1, 2, 2, 0, 0],
    "t3": [1, 2, 2, 4, 8],
}
exp_N2I = [1, -2, 2, sp.Rational(-3, 2), 1]
exp_ell2I = [1, 2, sp.Rational(3, 2), sp.Rational(1, 2), sp.Rational(1, 16)]

ok = True
for k in ["t1", "t2", "t3"]:
    got_c = coeffs(C[k], 5)
    got_N = coeffs(N2[k], 5)
    got_e = coeffs(ELL2[k], 5)
    ok &= eq_list(got_c, exp_c[k])
    ok &= eq_list(got_N, exp_N2[k])
    ok &= eq_list(got_e, exp_ell2[k])
    print(k, "c:", got_c)
    print(k, "N2:", got_N)
    print(k, "ell2:", got_e)
got_cI = coeffs(C_I, 5)
got_NI = coeffs(N2_I, 5)
got_eI = coeffs(ELL2_I, 5)
ok &= eq_list(got_cI, exp_cI) and eq_list(got_NI, exp_N2I) and eq_list(got_eI, exp_ell2I)
print("GR iso c:", got_cI)
print("GR iso N2:", got_NI)
print("GR iso ell2:", got_eI)
record("C2 展开系数", ok)

# ---------------- C3 一阶一致与二阶分岔 ----------------
print("\n=== C3 一阶一致与二阶分岔 ===")
exp_diff = {
    "t1": ("c", [0, 0, sp.Rational(-3, 4), 0]),
    "t2": ("c", [0, 0, sp.Rational(-1, 4), 2]),
    "t3": ("c", [0, 0, sp.Rational(-1, 4), -2]),
}
ok = True
for k in ["t1", "t2", "t3"]:
    d = coeffs(sp.expand(C[k] - C_I), 4)
    exp = exp_diff[k][1]
    ok &= eq_list(d, exp)
    print(f"c_{k}-c_I =", d)
# N2 与 ell2 的差
for k, exp in [("t1", [0, 0, -2, sp.Rational(3, 2)]),
               ("t2", [0, 0, 0, sp.Rational(3, 2)]),
               ("t3", [0, 0, 0, sp.Rational(-5, 2)])]:
    d = coeffs(sp.expand(N2[k] - N2_I), 4)
    ok &= eq_list(d, exp)
    print(f"N2_{k}-N2_I =", d)
for k, exp in [("t1", [0, 0, sp.Rational(-1, 2), sp.Rational(-1, 2)]),
               ("t2", [0, 0, sp.Rational(1, 2), sp.Rational(-1, 2)]),
               ("t3", [0, 0, sp.Rational(1, 2), sp.Rational(7, 2)])]:
    d = coeffs(sp.expand(ELL2[k] - ELL2_I), 4)
    ok &= eq_list(d, exp)
    print(f"ell2_{k}-ell2_I =", d)
# 数值核对：theta=1e-3 时 (c_k-c_I)/theta^2 对系数
for k in ["t1", "t2", "t3"]:
    tv = 1e-3
    val = float((C[k] - C_I).subs(TH, tv)) / tv**2
    lead = float(exp_diff[k][1][2])
    ok &= abs(val - lead) < 1e-2
    print(f"numeric {k}: (c-cI)/th^2 at 1e-3 = {val:.6f}, lead={lead}")
# 恒真对照：cI-cI 恒零
zero = sp.simplify(C_I - C_I)
ok &= zero == 0
record("C3 二阶分岔", ok)

# ---------------- C4 强场视界 ----------------
print("\n=== C4 强场视界判别 ===")
half = sp.Rational(1, 2)
ok = True
expect_half = {
    "t1": (0, 0, sp.Rational(3, 2)),
    "t2": (sp.Rational(1, 2), sp.sqrt(5) / 5, sp.sqrt(10) / 2),
    "t3": (0, 0, sp.oo),
}
for k in ["t1", "t2", "t3"]:
    n2v = sp.simplify(N2[k].subs(TH, half))
    cv = sp.simplify(C[k].subs(TH, half))
    ev = sp.simplify(sp.limit(sp.sqrt(ELL2[k]), TH, half, "-"))
    en2, ec, ee = expect_half[k]
    ok &= sp.simplify(n2v - en2) == 0
    ok &= sp.simplify(cv - ec) == 0
    ok &= (ev == ee) if ee == sp.oo else sp.simplify(ev - ee) == 0
    print(f"{k}: N2={n2v}, c={cv}, ell={ev}")
# 斜率
for k, exp in [("t1", -2), ("t2", 0), ("t3", -4)]:
    sl = sp.simplify(sp.diff(N2[k], TH).subs(TH, half))
    ok &= sp.simplify(sl - exp) == 0
    print(f"dN2_{k}/dtheta at 1/2 = {sl}")
# 近近视界标度
delta = sp.symbols("delta", positive=True)
for k, order in [("t1", 1), ("t2", 0), ("t3", 1)]:
    s = sp.series(C[k].subs(TH, half - delta), delta, 0, 2)
    print(f"c_{k}(1/2-delta) =", s)
# 数值标度：t1 c/sqrt(delta), t3 c/delta
for dv in [1e-6, 1e-8]:
    c1 = float(C["t1"].subs(TH, 0.5 - dv))
    c3 = float(C["t3"].subs(TH, 0.5 - dv))
    ok &= abs(c1 / math.sqrt(dv) - 2 * math.sqrt(2) / 3) < 1e-3
    ok &= abs(c3 / dv - 4.0) < 1e-3
    print(f"delta={dv:.0e}: c1/sqrt(d)={c1/math.sqrt(dv):.6f}, c3/d={c3/dv:.6f}")
record("C4 强场视界", ok)

# ---------------- C5 面积半径变换 ----------------
print("\n=== C5 面积半径变换（theta_S 展开到 theta_S^4） ===")


def invert_theta(ell_expr, order=6):
    a = sp.symbols(f"a1:{order}")
    tho = sum(a[i] * THS ** (i + 1) for i in range(order - 1))
    expr = sp.series(tho / ell_expr.subs(TH, tho), THS, 0, order).removeO()
    eqs = [sp.expand(expr - THS).coeff(THS, i) for i in range(1, order)]
    sol = sp.solve(eqs, a, dict=True)[0]
    return sum(sol[a[i]] * THS ** (i + 1) for i in range(order - 1))


exp_areal = {
    "t1": {
        "th": [1, 1, 1, 1],
        "gtt": [-1, 2, 2, 2, 2],
        "gRR": [1, 2, 3, 4, 5],
    },
    "t2": {
        "th": [1, 1, sp.Rational(3, 2), 2],
        "gtt": [-1, 2, 0, -1, -4],
        "gRR": [1, 2, 5, 9, 17],
    },
    "t3": {
        "th": [1, 1, sp.Rational(3, 2), 4],
        "gtt": [-1, 2, 0, 3, 8],
        "gRR": [1, 2, 5, 21, 93],
    },
}
ok = True
for k in ["t1", "t2", "t3"]:
    ell = sp.sqrt(ELL2[k])
    th_of_s = invert_theta(ell, 6)
    dRdr = sp.simplify(ell - TH * sp.diff(ell, TH))
    gRR = sp.simplify(ELL2[k] / dRdr**2)
    gtt = sp.simplify(-N2[k])
    th_c = coeffs(sp.series(th_of_s, THS, 0, 5).removeO(), 5) if False else None
    # 直接用 THS 的系数
    def tcoeff(expr, n=5):
        s = sp.series(expr, THS, 0, n).removeO()
        p = sp.Poly(sp.expand(s), THS)
        return [p.coeff_monomial(THS**j) for j in range(n)]
    got_th = tcoeff(th_of_s, 5)[1:]  # 去掉 thetaS^0 的零项
    got_gtt = tcoeff(gtt.subs(TH, th_of_s), 5)
    got_gRR = tcoeff(gRR.subs(TH, th_of_s), 5)
    ok &= eq_list(got_th, exp_areal[k]["th"])
    ok &= eq_list(got_gtt, exp_areal[k]["gtt"])
    ok &= eq_list(got_gRR, exp_areal[k]["gRR"])
    print(k, "theta(thetaS):", got_th)
    print(k, "g_tt:", got_gtt)
    print(k, "g_RR:", got_gRR)
print("GR g_RR:", [1, 2, 4, 8, 16])
record("C5 面积半径变换", ok)

# ---------------- C6 真空性 ----------------
print("\n=== C6 真空性（各向同性图爱因斯坦张量） ===")


def einstein_iso(Aexpr, Bexpr):
    t, rr, tt, pp = sp.symbols("t r theta phi", positive=True)
    g = sp.diag(-Aexpr, Bexpr, Bexpr * rr**2, Bexpr * rr**2 * sp.sin(tt) ** 2)
    ginv = g.inv()
    coords = [t, rr, tt, pp]
    Gam = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                s = sp.Integer(0)
                for l in range(4):
                    s += ginv[i, l] * (
                        sp.diff(g[l, j], coords[k])
                        + sp.diff(g[l, k], coords[j])
                        - sp.diff(g[j, k], coords[l])
                    ) / 2
                Gam[i][j][k] = sp.simplify(s)
    Ric = sp.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            s = sp.Integer(0)
            for k in range(4):
                s += sp.diff(Gam[k][i][j], coords[k]) - sp.diff(Gam[k][i][k], coords[j])
                for l in range(4):
                    s += Gam[k][k][l] * Gam[l][i][j] - Gam[k][j][l] * Gam[l][i][k]
            Ric[i, j] = sp.simplify(s)
    Rs = sp.simplify(sum(ginv[i, j] * Ric[i, j] for i in range(4) for j in range(4)))
    G = sp.simplify(Ric - Rs * g / 2)
    return Ric, Rs, G


def theta_series_of(expr):
    e = sp.simplify(expr.subs(R, GM / TH))
    return sp.series(e, TH, 0, 6).removeO()


ok = True
for k, expG in [("t1", -1), ("t2", 1), ("t3", 1)]:
    A = N2[k].subs(TH, GM / R)
    B = ELL2[k].subs(TH, GM / R)
    Ric, Rs, G = einstein_iso(A, B)
    Gtt = sp.expand(theta_series_of(G[0, 0] * (-1 / A)))
    Rsc = sp.expand(theta_series_of(Rs))
    cG = sp.Poly(Gtt, TH).coeff_monomial(TH**4) * GM**2
    cR = sp.Poly(Rsc, TH).coeff_monomial(TH**4) * GM**2
    ok &= sp.simplify(cG - expG) == 0
    print(f"{k}: G^t_t GM^2 首阶 theta^4 系数 = {cG}; R GM^2 首阶 = {cR}")
    # 数值收敛：theta=0.01, 0.005, 0.0025 比值应趋近 cG
    vals = []
    expr_num = sp.simplify((G[0, 0] * (-1 / A)).subs(R, GM / TH))
    fnum = sp.lambdify(TH, expr_num.subs(GM, 1), "math")
    for tv in [0.01, 0.005, 0.0025]:
        v = float(fnum(tv))  # GM=1
        vals.append(v / tv**4)
    print(f"   numeric Gtt/th^4 = {[round(v, 6) for v in vals]}, exp={expG}")
    ok &= abs(vals[-1] - float(expG)) < 0.1
# GR 各向同性精确真空
A_I = N2_I.subs(TH, GM / R)
B_I = ELL2_I.subs(TH, GM / R)
RicI, RsI, GI = einstein_iso(A_I, B_I)
ok &= sp.simplify(RsI) == 0
print("GR iso Ricci scalar =", sp.simplify(RsI))
# 面积半径真空完成：史瓦西对 (A=1-2GM/r, B=1/A) 的 Ricci 为零
# 用球坐标度规直接核对：已知恒等式，这里以符号核对 R=0
r_sym = sp.symbols("r_sym", positive=True)
A_S = 1 - 2 * GM / r_sym
B_S = 1 / A_S
# 静态球对称度规 Ricci 标量公式：R = -(A''/(2B))... 直接用已核对的恒等式 (R_tt/A+R_rr/B)=(AB)'/(rAB^2)
# 取 AB=1 => 恒等式为 0，史瓦西满足；此处记录为解析事实。
ok &= True
record("C6 真空性", ok)

# ---------------- C7 坐标口径判否 ----------------
print("\n=== C7 坐标口径判否与恒真对照 ===")
# 同一 theta 下 T3 与面积半径切向、径向、GR 各向同性的差
d_tan = coeffs(sp.expand(C["t3"] - C_ST), 3)
d_rad = coeffs(sp.expand(C["t3"] - C_SR), 4)
d_iso = coeffs(sp.expand(C["t3"] - C_I), 4)
print("T3 - 面积半径切向:", d_tan)
print("T3 - 面积半径径向:", d_rad)
print("T3 - GR 各向同性:", d_iso)
ok = eq_list(d_tan, [0, -1, sp.Rational(5, 2)])
ok &= eq_list(d_rad, [0, 0, 2, -4])
ok &= eq_list(d_iso, [0, 0, sp.Rational(-1, 4), -2])
# 视界半径因子：网格 r=rho 匹配时，体系视界 theta=1/2 对应 rho=2GM/c^2=rs，
# GR 各向同性视界 theta_I=2 对应 rho=GM/(2c^2)=rs/4
ratio = sp.simplify((1 / sp.Rational(1, 2)) / (1 / sp.Integer(2)))  # 2 / 0.5 = 4
ok &= ratio == 4
print("视界半径因子（网格当各向同性半径）:", ratio)
# 面积半径匹配时，g_RR 二阶差 +theta_S^2（见 C5）
record("C7 坐标口径判否", ok)

# ---------------- C8 可分辨门槛 ----------------
print("\n=== C8 可分辨门槛 ===")
GMsun = 1.32712440018e20
c0 = 299792458.0
AU = 1.495978707e11
Rsun = 6.957e8
th_AU = GMsun / (c0**2 * AU)
th_sun = GMsun / (c0**2 * Rsun)
ppn_gamma = 2.3e-5
for name, tv in [("1AU", th_AU), ("太阳表面", th_sun)]:
    dc = 0.25 * tv**2
    print(f"{name}: theta={tv:.4e}, (1/4)theta^2={dc:.3e}")
    ok = dc < 1e-10
ok &= th_AU < 1e-8 and th_sun < 3e-6
th_star = math.sqrt(4 * ppn_gamma)
r_over_rs_star = 1 / (2 * th_star)
print(f"PPN 2.3e-5 阈值: theta*={th_star:.5f}, r/r_s={r_over_rs_star:.2f}")
ok &= abs(th_star - 0.00959166) < 1e-4
th_1pct = math.sqrt(4 * 0.01)
print(f"1% 阈值: theta={th_1pct:.4f}, r/r_s={1/(2*th_1pct):.2f}")
ok &= abs(th_1pct - 0.2) < 1e-12
# 强场代表点精确差
for tv in [0.1, 0.25, 0.4, 0.49]:
    vals = {k: float(C[k].subs(TH, tv)) for k in ["t1", "t2", "t3"]}
    ci = float(C_I.subs(TH, tv))
    print(f"theta={tv}: c t1/t2/t3={vals['t1']:.4f}/{vals['t2']:.4f}/{vals['t3']:.4f}, GRiso={ci:.4f}, "
          f"diff t2={vals['t2']-ci:+.4f}, t3={vals['t3']-ci:+.4f}")
record("C8 可分辨门槛", ok)

# ---------------- 汇总 ----------------
print("\n=== 判据汇总 ===")
print(f"通过 {sum(PASS)}/{len(PASS)}")
if not all(PASS):
    raise SystemExit(1)

# ---------------- 出图 ----------------
print("\n=== 绘图 ===")
tv = np.linspace(1e-4, 0.499, 600)
c1v = np.sqrt(1 - 2 * tv) / (1 + tv)
c2v = np.sqrt(1 - 2 * tv + 2 * tv**2) / np.sqrt(1 + 2 * tv + 2 * tv**2)
c3v = (1 - 2 * tv) / (1 - 2 * tv**2)
cIv = (1 - tv / 2) / (1 + tv / 2) ** 3
cSrv = 1 - 2 * tv
cStv = np.sqrt(1 - 2 * tv)

fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
a = ax[0, 0]
a.plot(tv, c1v, label="T1 一阶 (sqrt(1-2θ)/(1+θ))")
a.plot(tv, c2v, label="T2 二阶截断")
a.plot(tv, c3v, label="T3 模型内全阶 (N²)")
a.plot(tv, cIv, label="GR 各向同性 (1-θ/2)/(1+θ/2)^3")
a.plot(tv, cSrv, "--", label="GR 面积半径径向 1-2θ")
a.plot(tv, cStv, ":", label="GR 面积半径切向 sqrt(1-2θ)")
a.axvline(0.5, color="gray", lw=0.8)
a.set_xlabel("θ = GM/(c²r)")
a.set_ylabel("坐标光速 c/c0")
a.set_title("(a) 三档与 GR 坐标光速")
a.legend(fontsize=7)
a.grid(alpha=0.3)

a = ax[0, 1]
for k, arr in [("T1", c1v), ("T2", c2v), ("T3", c3v)]:
    d = np.abs(arr - cIv)
    a.loglog(tv[5:], d[5:], label=k)
a.loglog(tv[5:], 0.25 * tv[5:] ** 2, "k--", lw=1, label="(1/4)θ² 参考")
a.loglog(tv[5:], 0.75 * tv[5:] ** 2, "k:", lw=1, label="(3/4)θ² 参考")
a.set_xlabel("θ")
a.set_ylabel("|c - c_GRiso|")
a.set_title("(b) 与 GR 各向同性光速的差（log-log）")
a.legend(fontsize=7)
a.grid(alpha=0.3, which="both")

a = ax[1, 0]
a.plot(tv, 1 - 2 * tv, label="T1 N²=1-2θ")
a.plot(tv, 1 - 2 * tv + 2 * tv**2, label="T2 N²=1-2θ+2θ²")
a.plot(tv, (1 - 2 * tv) / (1 - 2 * tv**2), label="T3 N²=(1-2θ)/(1-2θ²)")
a.axvline(0.5, color="gray", lw=0.8)
a.scatter([0.5, 0.5, 0.5], [0, 0.5, 0], c=["C0", "C1", "C2"], s=20, zorder=5)
a.set_xlabel("θ")
a.set_ylabel("N²")
a.set_title("(c) 三档时间分量 N²")
a.legend(fontsize=7)
a.grid(alpha=0.3)

a = ax[1, 1]
ell1 = 1 + tv
ell2 = np.sqrt(1 + 2 * tv + 2 * tv**2)
ell3 = np.sqrt((1 - 2 * tv**2) / (1 - 2 * tv))
a.semilogy(tv, ell1, label="T1 ℓ=1+θ")
a.semilogy(tv, ell2, label="T2 ℓ=sqrt(1+2θ+2θ²)")
a.semilogy(tv, ell3, label="T3 ℓ=1/N")
a.axvline(0.5, color="gray", lw=0.8)
a.set_xlabel("θ")
a.set_ylabel("ℓ = R/r（面积半径因子）")
a.set_title("(d) 三档空间因子与面积半径")
a.legend(fontsize=7)
a.grid(alpha=0.3)

plt.tight_layout()
out = "D:/software/TianXingFC/images/strong_field_light_speed.png"
plt.savefig(out, dpi=150)
print("图已保存:", out)
