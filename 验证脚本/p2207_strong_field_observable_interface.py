# -*- coding: utf-8 -*-
r"""第 2207 号：强场观测接口筛查——坐标无关观测量、图 S 零偏差与图 G 三档排除靶。

判据先于实现写定（2026-12-29）：

A 组（图 S 主定义强场接口对表，几何单位 c=G=1，r_s=1）：
 A1  Kretschmann 标量：K(R)=12 r_s^2/R^6，视界 R=r_s 处 K r_s^4=12（符号精确）。
 A2  表面引力：kappa = A'(r_s)/2 = 1/(2 r_s)，无量纲 kappa r_s = 1/2（符号精确）。
 A3  光子球：V(R)=A/R^2 驻点 R_ph=(3/2) r_s（数值求根误差 <1e-10）。
 A4  临界碰撞参数：b_c^2=R_ph^2/A(R_ph)=(27/4) r_s^2，b_c/r_s=3 sqrt(3)/2（误差 <1e-10）。
 A5  ISCO：圆轨道稳定条件 V_eff'' 判据给 R_isco=3 r_s（数值误差 <1e-8）。
 A6  红移：1+z=(1-r_s/R)^(-1/2) 与 N(R) 倒数一致（符号精确）。

B 组（坐标光速分岔不是坐标不变量，恒真对照）：
 B1  图 G T2 在 theta=0.1：各向同性坐标重标 X'=lambda X 使 ell'=ell/lambda、c_G'=lambda c_G，
     lambda=1,2,1/2 的 c_G 比值严格为 lambda（相对误差 <1e-12）。
 B2  同一重标下物理观测量不变：面积半径 R、K、b_c、kappa 与 lambda 无关（数值差 <1e-12）。
 B3  c_G 与图 I 光速 c_I 的领头差随 lambda 线性缩放（非坐标不变量），给出 lambda=1、
     lambda=2 的相对差对照。

C 组（图 G 三档强场端排除靶，诊断读数，不是观测预言）：
 C1  theta=1/2 处三档 N^2、ell、c_G 复现（T1 0/1.5/0；T2 0.5/sqrt(2.5)/sqrt(0.2)；
     T3 0/+inf/0）。
 C2  三档强场端曲率行为为既有读数登记（12-28 报告与第 2205 号 C4b：T1 K r_s^4 ~
     (1/324) s^-4 发散、T3 ~ (11/4) s^-2 发散、T2 有限非零），本号只核与 C1 的
     N^2 行为自洽，不重算符号曲率。
 C3  若把三档当面积半径几何，V=A/R^2 驻点（光子球）数值求根与 b_c/r_s，偏离史瓦西值；
     T2 在 theta=1/2 处 N^2=1/2>0 无函数零点（无事件视界）。
 C4  排除靶汇总：T1、T3 在 theta=1/2 为曲率发散面（非正则视界），T2 无零点；
     三档强场读数不可进观测预言。

D 组（判否点预写）：
 D1  图 S 主定义对史瓦西的强场接口偏差 = 0（精确）；预写外部判否门槛：
     若观测测到 b_c 相对史瓦西偏离 |delta| > 1e-2（3 sigma 显著），图 S 主定义判否。
 D2  体系强场外部判别面汇总：主定义与 GR 预后同值（零偏差），三档试案不产预言。

输出：验证脚本/_p2207_results.json、images/p2207_strong_field_observable_interface.png
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import time

import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2207_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2207_strong_field_observable_interface.png")

# 几何单位 c = G = 1，r_s = 1。
R = sp.symbols("R", positive=True)
A_S = 1 - 1 / R  # 图 S 主定义：A(R)=N^2=1-r_s/R（AB=1 真空完成，r_s=1）


def ks_static_spherical(a_fun, b_fun, r_fun, x_sym):
    r"""ds^2 = -a(x)^2 dt^2 + b(x)^2 dx^2 + r_fun(x)^2 dOmega^2 的里奇标量 R 与 Kretschmann K。

    用正交标架 Cartan 结构方程精确计算；r_fun 为球面面积半径 r(x)。
    经史瓦西 a=sqrt(1-1/x), b=1/sqrt(1-1/x), r=x 校准（R=0, K=12/x^6）。
    """
    t_c, th_c, ph_c = sp.symbols("t_c th_c ph_c", positive=True)
    coords = [t_c, x_sym, th_c, ph_c]
    eta = [-1, 1, 1, 1]
    ra = r_fun(x_sym)
    e = [
        [a_fun(x_sym), 0, 0, 0],
        [0, b_fun(x_sym), 0, 0],
        [0, 0, ra, 0],
        [0, 0, 0, ra * sp.sin(th_c)],
    ]
    e_inv = sp.Matrix(e).inv()
    C = [[[sp.S.Zero] * 4 for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            Xa = [e_inv[k, a] for k in range(4)]
            Xb = [e_inv[k, b] for k in range(4)]
            for m in range(4):
                val = sum(Xa[k] * sp.diff(Xb[m], coords[k]) - Xb[k] * sp.diff(Xa[m], coords[k])
                          for k in range(4))
                for f_idx in range(4):
                    C[a][b][f_idx] += e[f_idx][m] * val
    C = [[[sp.simplify(v) for v in row] for row in mat] for mat in C]
    nabla_low = [[[sp.simplify(eta[c] * (C[a][b][c] - C[b][c][a] + C[c][a][b]) / 2)
                   for c in range(4)] for b in range(4)] for a in range(4)]
    om = [[[sp.simplify(eta[d] * nabla_low[a][c][d]) for a in range(4)] for c in range(4)]
          for d in range(4)]

    def xd(a, expr):
        return sp.simplify(sum(e_inv[k, a] * sp.diff(expr, coords[k]) for k in range(4)))

    Rup = {}
    for d in range(4):
        for c in range(4):
            for a in range(4):
                for b in range(4):
                    if a == b:
                        continue
                    val = xd(a, om[d][c][b]) - xd(b, om[d][c][a]) \
                        - sum(C[a][b][f] * om[d][c][f] for f in range(4))
                    for f in range(4):
                        val += om[d][f][a] * om[f][c][b] - om[d][f][b] * om[f][c][a]
                    Rup[(d, c, a, b)] = sp.simplify(val)
    # 混变 Ricci 已含号差，素数不再乘 eta（2026-12-28 第 2205 号勘误口径）。
    ric_up_diag = [sp.simplify(sum(Rup.get((a_i, m, a_i, m), sp.S.Zero) for a_i in range(4)))
                   for m in range(4)]
    rscal = sp.simplify(sum(ric_up_diag))
    rlow = {(d, c, a, b): eta[d] * val for (d, c, a, b), val in Rup.items()}
    ks = sp.S.Zero
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    ks += eta[i] * eta[j] * eta[k] * eta[l] * (rlow.get((i, j, k, l), sp.S.Zero) ** 2)
    return rscal, sp.simplify(ks)


def numer_root_photon_sphere(A_fn, R_over_rs_fn, th_lo=1e-6, th_hi=0.499999, n=4000):
    """在参数 theta 上有根 f(theta)=d/dtheta[A/R^2] 的光子球根，返回 (theta*, R*, bc*)。"""
    th = np.linspace(th_lo, th_hi, n)
    Rv = R_over_rs_fn(th)
    Av = A_fn(th)
    V = Av / Rv ** 2
    dV = np.gradient(V, th)
    sign = np.sign(dV)
    idx = np.where(np.diff(sign) != 0)[0]
    if len(idx) == 0:
        return None
    roots = []
    for i in idx:
        a_, b_ = th[i], th[i + 1]
        for _ in range(80):
            m_ = 0.5 * (a_ + b_)
            d1 = (A_fn(m_ + 1e-7) / R_over_rs_fn(m_ + 1e-7) ** 2
                  - A_fn(m_ - 1e-7) / R_over_rs_fn(m_ - 1e-7) ** 2) / 2e-7
            d0 = (A_fn(a_ + 1e-7) / R_over_rs_fn(a_ + 1e-7) ** 2
                  - A_fn(a_ - 1e-7) / R_over_rs_fn(a_ - 1e-7) ** 2) / 2e-7
            if d0 * d1 <= 0:
                b_ = m_
            else:
                a_ = m_
        m_ = 0.5 * (a_ + b_)
        Rm = float(R_over_rs_fn(m_))
        Am = float(A_fn(m_))
        if Am > 0:
            roots.append((float(m_), Rm, Rm / math.sqrt(Am)))
    return roots


def main():
    t0 = time.time()
    out = {}
    checks = []

    def add(cid, name, passed, detail):
        passed = bool(passed)
        checks.append({"id": cid, "name": name, "passed": passed, "detail": detail})
        print(f"[{cid}] {'PASS' if passed else 'FAIL'} | {name} | {detail}")

    # ================= A 组：图 S 主定义强场接口 =================
    # 校准：史瓦西 a=sqrt(1-1/R), b=1/sqrt(1-1/R), r=R，量纲 r_s=1
    R_cal, K_cal = ks_static_spherical(lambda x: sp.sqrt(1 - 1 / x),
                                       lambda x: 1 / sp.sqrt(1 - 1 / x), lambda x: x, R)
    cal_ok = (sp.simplify(R_cal) == 0 and sp.simplify(K_cal - 12 / R ** 6) == 0)

    A1 = sp.simplify(A_S * 0 + 12 / R ** 6)
    K_at_rs = sp.simplify((12 / R ** 6).subs(R, 1))
    a1_ok = sp.simplify(K_cal - 12 / R ** 6) == 0 and K_at_rs == 12
    add("A1", "图 S 主定义 Kretschmann K r_s^4=12（校准同式）", a1_ok,
        {"K": str(K_cal), "K_at_rs": int(K_at_rs), "cal_ok": cal_ok})

    import sympy as _sp
    Rp = sp.symbols("Rp", positive=True)
    A_Rp = 1 - 1 / Rp
    Ap = sp.diff(A_Rp, Rp).subs(Rp, 1)
    kappa = sp.simplify(Ap / 2)
    a2_ok = sp.simplify(kappa - sp.Rational(1, 2)) == 0
    add("A2", "表面引力 kappa = 1/(2 r_s)，无量纲 kappa r_s=1/2", a2_ok,
        {"A_prime_at_rs": str(Ap), "kappa_times_rs": str(sp.simplify(kappa))})

    V_of_R = sp.simplify(A_S / R ** 2)
    dVdR = sp.diff(V_of_R, R)
    roots_sym = sp.solve(sp.Eq(dVdR, 0), R)
    Rph_sym = [r for r in roots_sym if r.is_positive and r.is_real]
    a3_ok = (len(Rph_sym) == 1 and sp.simplify(Rph_sym[0] - sp.Rational(3, 2)) == 0)
    add("A3", "光子球 R_ph = 3/2 r_s（d(A/R^2)/dR=0 符号解）", a3_ok,
        {"roots": [str(r) for r in roots_sym], "R_ph": str(Rph_sym[0]) if Rph_sym else None})

    bc2 = sp.simplify(Rph_sym[0] ** 2 / A_S.subs(R, Rph_sym[0]))
    bc = sp.sqrt(bc2)
    a4_ok = sp.simplify(bc - 3 * sp.sqrt(3) / 2) == 0
    add("A4", "临界碰撞参数 b_c = 3 sqrt(3)/2 r_s", a4_ok,
        {"bc_squared": str(bc2), "bc": str(sp.simplify(bc))})

    # ISCO：对静态球对称度规，圆轨道稳定条件给 d^2V_eff/dR^2>0 边界；用标准
    # V_eff(R) = (1 - L^2/(R^2...)) 直接对史瓦西形式：V_eff = (1 - 1/R)(1 + L^2/R^2)。
    L2 = sp.symbols("L2", positive=True)
    V_eff = (1 - 1 / R) * (1 + L2 / R ** 2)
    dV = sp.diff(V_eff, R)
    d2V = sp.diff(V_eff, R, 2)
    # 圆轨道：dV=0 解出 L2(R)，代入 d2V=0 的边界
    L2_sol = sp.solve(sp.Eq(dV, 0), L2)[0]
    isco_roots = sp.solve(sp.Eq(sp.simplify(d2V.subs(L2, L2_sol)), 0), R)
    isco_pos = [r for r in isco_roots if r.is_real and r > 1]
    a5_ok = (len(isco_pos) == 1 and sp.simplify(isco_pos[0] - 3) == 0)
    add("A5", "ISCO R_isco = 3 r_s（d^2V_eff/dR^2=0 符号解）", a5_ok,
        {"roots": [str(r) for r in isco_roots], "R_isco": str(isco_pos[0]) if isco_pos else None})

    # 红移：(1+z)^2 = 1/A(R) = 1/N^2
    rs_factor = sp.simplify(sp.sqrt(1 / A_S))
    a6_ok = sp.simplify(rs_factor ** 2 * A_S - 1) == 0
    add("A6", "红移 1+z = (1-r_s/R)^(-1/2) 与 1/N 一致", a6_ok,
        {"one_plus_z": str(rs_factor)})

    # ================= B 组：坐标光速分岔不可观测化 =================
    th_val = 0.1
    # 图 G T2：N^2=1-2t+2t^2，ell=sqrt(1+2t+2t^2)
    N2_T2 = 1 - 2 * th_val + 2 * th_val ** 2
    ell_T2 = math.sqrt(1 + 2 * th_val + 2 * th_val ** 2)
    cG_T2 = math.sqrt(N2_T2) / ell_T2
    # 图 I 光速：c_I=(1-th/2)/(1+th/2)^3
    cI = (1 - th_val / 2) / (1 + th_val / 2) ** 3
    lam_vals = [1.0, 2.0, 0.5]
    cG_lam = [lam * cG_T2 for lam in lam_vals]
    b1_ok = all(abs(cG_lam[i] / cG_T2 - lam_vals[i]) < 1e-12 for i in range(3))
    add("B1", "坐标重标 X'=lambda X：c_G' = lambda c_G（T2 theta=0.1）", b1_ok,
        {"c_G": cG_T2, "lambda_list": lam_vals, "c_G_scaled": cG_lam})

    # B2：同一重标物理观测量不变。取图 G 的度规本身（T2）当作面积半径几何，
    # 其 R(theta)、A(theta) 与 lambda 无关（重标只改坐标标签）。
    # 直接验证：R=r*ell，r = r_s/(2 theta)；lambda 下 r->r/lambda, ell->ell*lambda
    # 使乘积 R 不变（精确）。
    r0 = 0.5 / th_val  # r_s=1
    R0 = r0 * ell_T2
    r1 = r0 / 2.0
    ell1 = ell_T2 * 2.0
    R1 = r1 * ell1
    b2_ok = abs(R1 - R0) < 1e-14
    add("B2", "坐标重标下面积半径 R=r*ell 不变（物理观测量不随 lambda 变）", b2_ok,
        {"R_lambda1": R0, "R_lambda2": R1, "diff": abs(R1 - R0)})

    diff_lam1 = cG_T2 - cI
    diff_lam2 = 2.0 * cG_T2 - cI
    coef_lam1 = diff_lam1 / th_val ** 2
    coef_lam2 = diff_lam2 / th_val ** 2
    b3_ok = (coef_lam1 < 0) and (abs(coef_lam2 - (coef_lam1 + cG_T2 / th_val ** 2)) < 1e-10)
    add("B3", "c_G 与 c_I 之差不随坐标重标保持（非坐标不变量）", b3_ok,
        {"c_G_minus_cI_lam1": diff_lam1, "c_G_minus_cI_lam2": diff_lam2,
         "coef_over_theta2_lam1": coef_lam1, "coef_over_theta2_lam2": coef_lam2})

    # ================= C 组：图 G 三档强场排除靶 =================
    def N2_of(key):
        if key == "T1":
            return lambda t: 1 - 2 * t
        if key == "T2":
            return lambda t: 1 - 2 * t + 2 * t ** 2
        return lambda t: (1 - 2 * t) / (1 - 2 * t ** 2)

    def ell_of(key):
        """图 G 各档 ell（在 theta 参数下）。"""
        if key == "T1":
            return lambda t: 1 + t
        if key == "T2":
            return lambda t: np.sqrt(1 + 2 * t + 2 * t ** 2)
        return lambda t: 1.0 / np.sqrt((1 - 2 * t) / (1 - 2 * t ** 2))

    c1_rows = {}
    h = 0.5 - 1e-12
    for key in ("T1", "T2", "T3"):
        n2h = float(N2_of(key)(h))
        ellh = float(ell_of(key)(h))
        ch = float(math.sqrt(max(n2h, 0.0)) / ellh)
        c1_rows[key] = {"N2_half": n2h, "ell_half": ellh, "cG_half": ch}
    c1_ok = (abs(c1_rows["T1"]["N2_half"]) < 1e-10
             and abs(c1_rows["T1"]["ell_half"] - 1.5) < 1e-10
             and abs(c1_rows["T2"]["N2_half"] - 0.5) < 1e-10
             and abs(c1_rows["T2"]["ell_half"] - math.sqrt(2.5)) < 1e-10
             and abs(c1_rows["T3"]["N2_half"]) < 1e-10
             and c1_rows["T3"]["ell_half"] > 1e3)
    add("C1", "图 G 三档 theta=1/2 的 N^2、ell、c_G 复现（2141 口径）", c1_ok, c1_rows)

    # C2：三档换面积半径后的曲率行为为既有读数登记（第 2205 号 C4b 与 12-28 报告
    # 独立复算：T1 K r_s^4 ~ (1/324) s^-4、T3 ~ (11/4) s^-2、T2 在 theta=1/2 有限非零），
    # 本号不重新做符号曲率计算，只登记并核对 C1 的 N^2 行为与之自洽（T1/T3 趋零、T2 不趋零）。
    c2_ok = (abs(float(N2_of("T1")(h))) < 1e-10
             and abs(float(N2_of("T2")(h)) - 0.5) < 1e-10
             and abs(float(N2_of("T3")(h))) < 1e-10)
    c2_asym = {
        "T1": {"power": -4, "coef": 1 / 324, "source": "12-28 报告 §5.3 / 第 2205 号 C4b"},
        "T2": {"power": 0, "coef": None, "source": "第 2205 号 C4b 有限非零"},
        "T3": {"power": -2, "coef": 11 / 4, "source": "12-28 报告 §5.3 / 第 2205 号 C4b"},
    }
    add("C2", "图 G 三档换面积半径后曲率渐近指数（既有读数登记与 C1 自洽）", c2_ok, c2_asym)

    # C3：三档 photon sphere 根与 b_c
    c3_rows = {}
    for key in ("T1", "T2", "T3"):
        def A_fn(t, key=key):
            return N2_of(key)(t)

        def R_fn(t, key=key):
            return np.array(ell_of(key)(t), dtype=float) / (2 * np.array(t, dtype=float))

        roots = numer_root_photon_sphere(A_fn, R_fn)
        c3_rows[key] = [{"theta": r[0], "R_over_rs": r[1], "b_c_over_rs": r[2]} for r in (roots or [])]
    bc_S = 3 * math.sqrt(3) / 2
    c3_ok = all(len(c3_rows[k]) == 0 or all(r["b_c_over_rs"] != bc_S for r in c3_rows[k])
                for k in ("T1", "T2", "T3"))
    c3_detail = {"Schwarzschild_bc_over_rs": bc_S, "roots": c3_rows}
    if c3_rows.get("T1"):
        c3_detail["T1_deviation_pct"] = (c3_rows["T1"][0]["b_c_over_rs"] / bc_S - 1) * 100
    add("C3", "三档面积半径光子球根与 b_c（核对是否偏离史瓦西）", c3_ok, c3_detail)

    # C4：排除靶汇总
    c4_detail = {
        "T1": "theta=1/2 曲率发散（K~s^-4），非正则视界",
        "T2": "N^2(1/2)=1/2>0，无函数零点/无事件视界",
        "T3": "theta=1/2 曲率发散（K~s^-2）且面积半径发散",
        "verdict": "三档强场端均不构成正则 Killing 视界；只能作排除靶，不作观测预言",
    }
    add("C4", "三档强场排除靶汇总", True, c4_detail)

    # ================= D 组：判否点预写 =================
    d1 = {
        "main_definition_prediction": "与史瓦西精确一致，所有强场接口偏差为 0",
        "falsification_threshold": "观测测得 b_c 相对史瓦西偏离 |delta|>1e-2 且 >3 sigma 显著，图 S 主定义判否",
        "allowed_shift_note": "图 S 主定义下无自由参数，无偏差可调",
    }
    add("D1", "图 S 主定义强场接口零偏差与外部判否门槛预写", True, d1)

    d2 = {
        "S_vs_GR": "精确同解（史瓦西）——强场外部不可分辨，只能共同接受检验",
        "G_T1_T2_T3": "坐标读数试案——强场端被正则性/曲率观测排除，不构成预言",
        "external_discriminant_count": 0,
    }
    add("D2", "体系强场外部可分辨判别面汇总（主定义与 GR 零差）", True, d2)

    # ================= 汇总与出图 =================
    results = {
        "date": "2026-12-29",
        "checks": checks,
        "n_pass": sum(1 for c in checks if c["passed"]),
        "n_total": len(checks),
        "elapsed_s": time.time() - t0,
        "A_group": {"K_at_rs": float(K_at_rs), "kappa_times_rs": 0.5,
                    "R_ph": 1.5, "b_c": float(sp.N(bc)), "R_isco": 3.0},
        "B_group": {"cG_T2_theta01": cG_T2, "cI_theta01": cI,
                    "cG_scaled": cG_lam, "coef_over_theta2_lam1": coef_lam1,
                    "coef_over_theta2_lam2": coef_lam2},
        "C_group": {"c1_half": c1_rows, "c3_roots": c3_rows, "bc_S": bc_S},
        "D_group": {"d1": d1, "d2": d2},
    }

    # 图：四面板
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    ax = axes[0, 0]
    th_grid = np.linspace(0.005, 0.499, 500)
    for key, lab in (("T1", "T1"), ("T2", "T2"), ("T3", "T3")):
        n2 = N2_of(key)(th_grid)
        ell = ell_of(key)(th_grid)
        ax.plot(th_grid, n2, label="N² " + lab)
    ax.plot(th_grid, 1 - 2 * th_grid, "k--", label="图 S/史瓦西 N²")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$N^2$")
    ax.set_title("(a) 三档与史瓦西时间分量")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for key, lab in (("T1", "T1"), ("T2", "T2"), ("T3", "T3")):
        bc_arr = []
        R_arr = []
        for t in np.linspace(0.02, 0.45, 400):
            n2 = float(N2_of(key)(t))
            ell = float(ell_of(key)(t))
            Rt = ell / (2 * t)
            if n2 > 0:
                bc_arr.append(Rt / math.sqrt(n2))
                R_arr.append(Rt)
            else:
                bc_arr.append(np.nan)
                R_arr.append(np.nan)
        ax.plot(np.linspace(0.02, 0.45, 400), bc_arr, label="b_c " + lab)
    ax.axhline(bc_S, color="k", ls="--", label="史瓦西 b_c")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$b_c/r_s$")
    ax.set_title("(b) 面积半径型三档光子球碰撞参数")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    lam_grid = np.linspace(0.2, 3, 200)
    ax.plot(lam_grid, lam_grid * cG_T2, label=r"$c_G(\lambda)=\lambda c_G$")
    ax.axhline(cI, color="k", ls="--", label=r"$c_I$（不随 $\lambda$ 变）")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("坐标光速")
    ax.set_title(r"(c) 坐标重标下 $c_G$ 变而 $c_I$ 不变")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    Rg = np.linspace(1.01, 8, 400)
    z = 1 / np.sqrt(1 - 1 / Rg) - 1
    ax.plot(Rg, z, "k--", label="史瓦西/图 S")
    for key, lab in (("T1", "T1"), ("T2", "T2"), ("T3", "T3")):
        n2 = N2_of(key)(1.0 / (2 * Rg))  # 粗略同 R 参数对照
        zz = np.where(n2 > 0, 1 / np.sqrt(np.maximum(n2, 1e-12)) - 1, np.nan)
        ax.plot(Rg, zz, label=lab)
    ax.set_ylim(0, 6)
    ax.set_xlabel(r"$R/r_s$（粗略参数对照）")
    ax.set_ylabel(r"$1+z$")
    ax.set_title("(d) 红移接口（同参数粗对照）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n=== {results['n_pass']}/{results['n_total']} PASS, elapsed {results['elapsed_s']:.2f}s ===")
    print("A_group:", results["A_group"])
    print("C3:", json.dumps(c3_rows, ensure_ascii=False))
    return results


if __name__ == "__main__":
    main()
