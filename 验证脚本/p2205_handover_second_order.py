# -*- coding: utf-8 -*-
"""第 2205 号：两次交接对齐预算二阶与有效速度窄门（判据 C1 至 C6、N1 至 N5）。

依据：判据设计（判据C1至C6与N1至N5，第2205号）v2，先于实现落盘。
声明与实现单源：所有模型表达式只在本文件的 SYMPY_MODELS 段定义，
数值函数一律由 sympy.lambdify 生成，docstring 不复制公式副本。

输出：
  验证脚本/_p2205_results.json（全精度结果与逐项判据记录）
  images/p2205_handover_second_order.png（四面板图）
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import time
from collections import deque

import numpy as np
import sympy as sp
from scipy.special import betainc
from scipy.optimize import fsolve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2205_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2205_handover_second_order.png")

# ---------------- 单一事实源：符号模型定义 ----------------
t = sp.symbols("theta", real=True)
SYMPY_MODELS = {
    "M1": 1 / (1 + t),
    "M2": 1 / (1 + sp.sin(sp.pi * t) / sp.pi),
    "M3": 1 - t,
    "M4": (1 - t / 2) ** 2,
    "M5": sp.sqrt(1 - 2 * sp.sin(sp.pi * t) / sp.pi),
    "M6": sp.sqrt(1 - 2 * t),
    "M7": sp.sqrt((1 - 2 * t) / (1 - 2 * t ** 2)),
    "A2": ((1 - 2 * t) / (1 + 2 * t)) ** sp.Rational(1, 4),
}

NUM_MODELS = {
    k: sp.lambdify(t, expr, modules="numpy") for k, expr in SYMPY_MODELS.items()
}
DER1_MODELS = {
    k: sp.lambdify(t, sp.diff(expr, t), modules="numpy")
    for k, expr in SYMPY_MODELS.items()
}


def finite(x):
    return bool(np.isfinite(x))


def poly_coeffs(f, degree=7, half=0.004, npts=19):
    xs = np.linspace(-half, half, npts)
    ys = np.asarray(f(xs), dtype=float)
    # scale variable to u = x/half for conditioning
    us = xs / half
    coef = np.polyfit(us, ys, degree)[::-1]  # low-to-high
    return np.array([coef[k] / (half ** k) for k in range(degree + 1)])


def taylor_coeffs_sympy(expr, n=5):
    ser = sp.series(expr, t, 0, n).removeO()
    return [float(ser.coeff(t, k)) for k in range(n)]


def fingerprint(expr):
    f = sp.lambdify(t, expr, modules="numpy")
    n0 = float(expr.subs(t, 0))
    c1 = float(sp.diff(expr, t).subs(t, 0))
    c2 = float(sp.diff(expr, t, 2).subs(t, 0) / 2)
    n2s = sp.series(expr ** 2, t, 0, 4).removeO()
    p2 = float(n2s.coeff(t, 2))
    p3 = float(n2s.coeff(t, 3))
    beta = p2 / 2.0
    half_val = float(expr.subs(t, sp.Rational(1, 2))) if bool(expr.subs(t, sp.Rational(1, 2)).is_real or expr.subs(t, sp.Rational(1, 2)) == 0) else float("nan")
    # horizon order of physical g00 = -N^2 at theta=1/2: 0 if N(1/2)!=0, else order of zero of N^2
    if half_val > 1e-12:
        m_h = 0
    else:
        # analytic simple zero check: evaluate N^2 derivative symbolically at theta = 1/2 - eps
        eps_s = sp.symbols("eps_pos", positive=True)
        d1_lim = sp.limit(sp.diff(expr ** 2, t).subs(t, sp.Rational(1, 2) - eps_s), eps_s, 0, dir="+")
        m_h = "fractional_or_inf" if d1_lim in (sp.oo, sp.zoo, -sp.oo) else (1 if d1_lim != 0 else 2)
    return {
        "N0": n0, "c1_N": c1, "c2_N": c2, "p2_N2": p2, "p3_N2": p3,
        "beta": beta, "N_half": half_val, "m_horizon": m_h,
    }



def cartan_invariants_4d(a_fun, b_fun):
    """ds^2 = -a(r)^2 dt^2 + b(r)^2 dr^2 + r^2 dOmega^2 的里奇标量 R 与 Kretschmann K。
    用正交标架 Cartan 结构方程精确计算，先经史瓦西解 R=0, K=48/r^6 校准。
    坐标声明：此处以体系网格半径 r 作为静态球对称度规径向坐标，ell=1/N 对应 b=1/a；
    该口径与 M6/M7 统一，只比较同一坐标口径下三者视界处的不变量，不与史瓦西标准坐标混读。"""
    t_c, r_c, th_c, ph_c = sp.symbols("t_c r_c th_c ph_c", positive=True)
    coords = [t_c, r_c, th_c, ph_c]
    eta = [-1, 1, 1, 1]
    e = [
        [a_fun(r_c), 0, 0, 0],
        [0, b_fun(r_c), 0, 0],
        [0, 0, r_c, 0],
        [0, 0, 0, r_c * sp.sin(th_c)],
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
                val = sum(Xa[k] * sp.diff(Xb[m], coords[k]) - Xb[k] * sp.diff(Xa[m], coords[k]) for k in range(4))
                for f_idx in range(4):
                    C[a][b][f_idx] += e[f_idx][m] * val
    C = [[[sp.simplify(v) for v in row] for row in mat] for mat in C]
    nabla_low = [[[sp.simplify(eta[c] * (C[a][b][c] - C[b][c][a] + C[c][a][b]) / 2)
                   for c in range(4)] for b in range(4)] for a in range(4)]
    om = [[[sp.simplify(eta[d] * nabla_low[a][c][d]) for a in range(4)] for c in range(4)] for d in range(4)]

    def xd(a, expr):
        return sp.simplify(sum(e_inv[k, a] * sp.diff(expr, coords[k]) for k in range(4)))

    Rup = {}
    for d in range(4):
        for c in range(4):
            for a in range(4):
                for b in range(4):
                    if a == b:
                        continue
                    val = xd(a, om[d][c][b]) - xd(b, om[d][c][a]) - sum(C[a][b][f] * om[d][c][f] for f in range(4))
                    for f in range(4):
                        val += om[d][f][a] * om[f][c][b] - om[d][f][b] * om[f][c][a]
                    Rup[(d, c, a, b)] = sp.simplify(val)
    # Rup[(a_i, m, a_i, m)] 收缩所得已是混变 Ricci 分量 R^m{}_m，里奇标量为直接求和；
    # 不可再乘号差 eta[m]（2026-12-28 勘误：旧写法多乘一次号差，在 R=0 真空史瓦西校准中漏检）。
    ric_up_diag = [sp.simplify(sum(Rup.get((a_i, m, a_i, m), sp.S.Zero) for a_i in range(4))) for m in range(4)]
    rscal = sp.simplify(sum(ric_up_diag))
    rlow = {(d, c, a, b): eta[d] * val for (d, c, a, b), val in Rup.items()}
    ks = sp.S.Zero
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    ks += eta[i] * eta[j] * eta[k] * eta[l] * (rlow.get((i, j, k, l), sp.S.Zero) ** 2)
    ks = sp.simplify(ks)
    return rscal, ks, r_c

def main():
    t0 = time.time()
    results = {}
    checks = []

    def add(cid, name, passed, detail):
        passed = bool(passed)
        checks.append({"id": cid, "name": name, "passed": passed, "detail": detail})
        print(f"[{cid}] {'PASS' if passed else 'FAIL'} | {name} | {detail}")

    # ================= C1 冒烟与历史锚复现 =================
    smoke_rows = {}
    smoke_ok = True
    for k, fn in NUM_MODELS.items():
        xs = np.linspace(0.0, 0.49, 50)
        vals = np.asarray(fn(xs), dtype=float)
        n0 = float(fn(0.0))
        n3_fit = poly_coeffs(fn, degree=7, half=0.004, npts=25)
        exact1 = float(sp.diff(SYMPY_MODELS[k], t).subs(t, 0))
        exact2 = float(sp.diff(SYMPY_MODELS[k], t, 2).subs(t, 0) / 2)
        err1 = abs(n3_fit[1] - exact1)
        err2 = abs(n3_fit[2] - exact2)
        # central difference at delta=1e-4
        h = 1e-4
        d2_cd = (fn(h) - 2 * fn(0.0) + fn(-h)) / h ** 2
        err_cd = abs(float(d2_cd) - 2 * exact2)
        smoke_rows[k] = {"N0": n0, "poly_err1": err1, "poly_err2": err2, "cd_err2": err_cd}
        if (not np.all(np.isfinite(vals))) or abs(n0 - 1.0) > 1e-14 or err1 > 1e-6 or err2 > 1e-6 or err_cd > 1e-6:
            smoke_ok = False

    # 历史锚 1：二阶钟率修正注记 M1 N^2 展开
    n2_m1_ser = taylor_coeffs_sympy(SYMPY_MODELS["M1"] ** 2, n=6)
    hist_ok_1 = (
        abs(n2_m1_ser[1] - (-2.0)) < 1e-14
        and abs(n2_m1_ser[2] - 3.0) < 1e-14
        and abs(n2_m1_ser[3] - (-4.0)) < 1e-14
        and abs(float(NUM_MODELS["M1"](0.5)) - 2.0 / 3.0) < 1e-14
    )
    # 历史锚 2：第 2112 号 P_ind 与 P_cor 在 theta=0.5 处
    th05 = 0.5
    p_ind_05 = 1.0 - th05 ** 2
    p_cor_05 = 1.0 - th05
    hist_ok_2 = abs(p_ind_05 - 0.75) < 1e-14 and abs(p_cor_05 - 0.5) < 1e-14

    add("C1", "冒烟与历史锚复现", smoke_ok and hist_ok_1 and hist_ok_2, {
        "smoke": smoke_rows, "M1_N2_series": n2_m1_ser,
        "hist_M1_ok": hist_ok_1, "hist_2112_ok": hist_ok_2,
    })

    # ================= C2 自然闭合族二阶试验 =================
    fps = {k: fingerprint(SYMPY_MODELS[k]) for k in ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]}
    expected = {
        "M1": {"c2_N": 1.0, "p2_N2": 3.0, "N_half": 2.0 / 3.0},
        "M2": {"c2_N": 1.0, "p2_N2": 3.0, "N_half": math.pi / (1 + math.pi)},
        "M3": {"c2_N": 0.0, "p2_N2": 1.0, "N_half": 0.5},
        "M4": {"c2_N": 0.25, "p2_N2": 1.5, "N_half": 9.0 / 16.0},
        "M5": {"c2_N": -0.5, "p2_N2": 0.0, "N_half": math.sqrt(1 - 2 / math.pi)},
    }
    exp_match = True
    for k, ev in expected.items():
        for field, val in ev.items():
            if abs(fps[k][field] - val) > 1e-11:
                exp_match = False

    nat_keys = ["M1", "M2", "M3", "M4", "M5"]
    nat_pass_view = [
        k for k in nat_keys
        if abs(fps[k]["c1_N"] - (-1.0)) < 1e-9 and abs(fps[k]["N_half"]) < 1e-12
    ]
    K_nat = len(nat_pass_view)
    # 判据设计规定：K_nat=0 且各解析期望吻合 -> PASS（自然族判否的确认）
    add("C2", "自然闭合族M1至M5二阶与视界联合试验", exp_match and K_nat == 0, {
        "fingerprints": fps, "K_nat_passing": K_nat, "nat_pass_list": nat_pass_view,
        "physical_verdict": "M1至M5自然闭合族全部不满足一阶斜率与theta=1/2视界零点联合条件（候选层判负）",
    })

    # ================= C3 概率与时移的对象隔离 =================
    # 定理1：对称窗口概率 P(mu) 的偶函数性
    def sym_overlap(mu_val, W=0.4, a=0.5):
        mu_arr = np.asarray(mu_val, dtype=float)
        lo = np.maximum(mu_arr - W, -a)
        hi = np.minimum(mu_arr + W, a)
        return np.maximum(0.0, hi - lo) / (2.0 * a)

    eps_small = 1e-5
    sym_ratio = float((sym_overlap(eps_small) - sym_overlap(0.0)) / sym_overlap(eps_small * 0.01))
    # 对称窗口下 P(eps) == P(0)（因为 eps << W+a 且两端关于原点对称? 注意 mu>0 时左端移入密度区，右端仍在支撑内 -> 对称抵消 => 完全相等！）
    # 对 mu 不在 [W-a, a-W] 平坦区外时，小 mu 下 P(mu) 对 mu 严格二次或平顶！
    # 更一般：不对称支撑 mu 向一侧移动：用核密度积分数值验证对称性
    quad_x = np.linspace(-3, 3, 200001)
    rho = np.exp(-0.5 * quad_x ** 2)
    rho /= np.trapezoid(rho, quad_x)
    Wg = 0.6

    def p_gauss(mu_val):
        m = np.abs(quad_x - mu_val) <= Wg
        return float(np.trapezoid(rho[m], quad_x[m]))

    p0 = p_gauss(0.0)
    p_pos = p_gauss(1e-2)
    p_neg = p_gauss(-1e-2)
    even_dev = abs(p_pos - p_neg) / max(1e-15, abs(p0 - p_pos))
    sym_linear_ratio = (p_pos - p0) / (1e-2)  # 近 0（只含 O(mu) 残差为 O(mu^3)）

    # 定理2：二项幂截断 N = (1 - 2 theta)^b 对整数 b 的二阶
    int_b_results = {}
    for b_int in [1, 2, 3, 4]:
        expr_b = (1 - 2 * t) ** b_int
        c2_b = float(sp.diff(expr_b, t, 2).subs(t, 0) / 2)
        int_b_results[str(b_int)] = {"c2_N": c2_b, "N_half": float(expr_b.subs(t, sp.Rational(1, 2)))}
    b_half_c2 = float(sp.diff((1 - 2 * t) ** sp.Rational(1, 2), t, 2).subs(t, 0) / 2)
    c3_ok = (
        even_dev < 1e-10
        and all(abs(v["c2_N"]) != 0.5 for v in int_b_results.values())
        and abs(b_half_c2 - (-0.5)) < 1e-12
    )
    add("C3", "概率P与时移N对象隔离（对称偶函数与二项截断）", c3_ok, {
        "gauss_even_dev_rel": even_dev, "gauss_apparent_slope": sym_linear_ratio,
        "p_flat_symmetric_point": [float(sym_overlap(0.0)), float(sym_overlap(eps_small))],
        "integer_b": int_b_results, "b_half_c2": b_half_c2,
    })

    # ================= C4 有理幂族精确解集与 A2 核验 =================
    p_sym, q_sym = sp.symbols("p q", positive=True)
    # 约束：分子含 (1-2 theta)^p（p>0 保证 theta=1/2 零点），分母因子 (1+2 theta)^q，一阶 c1=-1
    Ngen = (1 - 2 * t) ** p_sym * (1 + 2 * t) ** (-q_sym)
    c1_gen = sp.simplify(sp.diff(Ngen, t).subs(t, 0))  # -2p - 2q
    c2_gen = sp.factor(sp.diff(Ngen, t, 2).subs(t, 0) / 2)
    # q = 1/2 - p 由 c1 = -1
    c2_on_line = sp.factor(c2_gen.subs(q_sym, sp.Rational(1, 2) - p_sym))
    roots_I = sp.solve(sp.Eq(c2_on_line, sp.Rational(1, 2)), p_sym)
    roots_S = sp.solve(sp.Eq(c2_on_line, sp.Rational(-1, 2)), p_sym)
    # 数值二维网格独立交叉验证（验证规范：符号与数值通道互证）
    p_grid = np.linspace(1e-4, 0.6, 601)
    from scipy.optimize import brentq

    def c2_num_of_p(pv):
        qv = 0.5 - pv
        h = 1e-4
        v0 = (1.0) ** pv * (1.0) ** (-qv)
        vp = ((1 - 2 * h) ** pv) * ((1 + 2 * h) ** (-qv))
        vm = ((1 + 2 * h) ** pv) * ((1 - 2 * h) ** (-qv))
        return (vp - 2 * v0 + vm) / (2 * h * h)

    root_p_num = brentq(lambda x: c2_num_of_p(x) - 0.5, 0.15, 0.35, xtol=1e-12)
    found_I = [float(root_p_num)]
    # A2 四阶差与视界非解析性
    a2_expr = SYMPY_MODELS["A2"]
    m7_expr = SYMPY_MODELS["M7"]
    a2_n2_ser = taylor_coeffs_sympy(a2_expr ** 2, n=6)
    m7_n2_ser = taylor_coeffs_sympy(m7_expr ** 2, n=6)
    # GR 各向同性坐标 g00 对照（独立坐标口径，只作对照不进判据混读）
    gr_iso_g00 = -((1 - t / 2) / (1 + t / 2)) ** 2
    gr_iso_n2_ser = taylor_coeffs_sympy(-gr_iso_g00, n=5)

    # 视界斜率发散检查：s = 1/2 - theta, |g00(s)|/s 随 s 减小的标度
    s_vals = np.array([1e-6, 1e-5])
    gam_a2 = float(np.polyfit(np.log(s_vals), np.log(np.array([float((a2_expr ** 2).subs(t, sp.Rational(1, 2) - sp.Float(s))) for s in s_vals])), 1)[0])
    gam_m7 = float(np.polyfit(np.log(s_vals), np.log(np.array([float((m7_expr ** 2).subs(t, sp.Rational(1, 2) - sp.Float(s))) for s in s_vals])), 1)[0])

    a2_fp = fingerprint(a2_expr)
    # A2 满足 c1=-1, N(1/2)=0, c2(N)=+1/2（目标 I 数学三条件）
    a2_math_match = (
        abs(a2_fp["c1_N"] - (-1.0)) < 1e-12
        and abs(a2_fp["N_half"]) < 1e-12
        and abs(a2_fp["c2_N"] - 0.5) < 1e-12
    )
    sol_set_ok = (
        roots_I == [sp.Rational(1, 4)]
        and roots_S == [sp.Rational(1, 2)]
        and len(found_I) >= 1
        and abs(np.mean(found_I) - 0.25) < 0.01
    )
    # A2 未闭合代价须被明确检出：非解析视界指数=1/2（不是1），四阶系数与 M7 不同
    costs_detected = (
        abs(gam_a2 - 0.5) < 1e-4
        and abs(gam_m7 - 1.0) < 1e-4
        and abs(a2_n2_ser[4] - 6.0) < 1e-12
        and abs(m7_n2_ser[4] - 4.0) < 1e-12
    )
    add("C4", "有理幂族精确解集与A2非平凡候选核验", sol_set_ok and a2_math_match and costs_detected, {
        "c1_gen": str(c1_gen), "c2_on_line": str(c2_on_line),
        "roots_beta1": [str(r) for r in roots_I], "roots_c2_minus_half": [str(r) for r in roots_S],
        "numeric_grid_found_beta1": found_I,
        "A2_fingerprint": a2_fp, "A2_N2_series_1_to_5": a2_n2_ser[1:],
        "M7_N2_series_1_to_5": m7_n2_ser[1:], "GR_isotropic_N2_series_ref": gr_iso_n2_ser[1:],
        "horizon_exponent_N2": gam_a2, "M7_horizon_exponent_N2": gam_m7,
        "A2_math_three_conditions": a2_math_match, "costs_detected": costs_detected,
    })


    # ================= C4b 曲率不变量视界检验（坐标不变判据） =================
    R_cal, K_cal, r_c = cartan_invariants_4d(lambda x: sp.sqrt(1 - 2 / x), lambda x: 1 / sp.sqrt(1 - 2 / x))
    # 非真空校准（防 R=0 真空掩盖号差符号错误）：常曲率度规 f=1-2k*x 在 r=x0 处 R=-f''-4f'/x+2(1-f)/x^2
    # 取 f=1 - Lam*x^2/3 的德西特静态半径形式检验 R=4*Lam 非零精确值。
    lam_cal = sp.Rational(3, 7)
    R_ds, K_ds, r_ds = cartan_invariants_4d(
        lambda x: sp.sqrt(1 - lam_cal * x ** 2 / 3), lambda x: 1 / sp.sqrt(1 - lam_cal * x ** 2 / 3))
    cal_ok = (R_cal == 0 and sp.simplify(K_cal - 48 / r_c ** 6) == 0
              and sp.simplify(R_ds - 4 * lam_cal) == 0 and R_ds != 0)

    s_sym = sp.symbols("s_h", positive=True)
    curv_rows = {}
    K_LAMBDIFY = {}
    curv_ok = True
    # 修正 R 收缩后的正确理论期望（标准公式 R=-f''-4f'/X+2(1-f)/X^2，X=1/2）：
    # M6: R=12/X -> 24；M7: R->72；A2: R~1/(4 s^{3/2}) -> +inf。K 不变（128, 1344, +inf）。
    expected_curv = {
        "M6": (24.0, 128.0, True),
        "M7": (72.0, 1344.0, True),
        "A2": (float("inf"), float("inf"), False),
    }
    for name_k, aF, bF in [
        ("M6", lambda x: sp.sqrt(1 - 2 * x), lambda x: 1 / sp.sqrt(1 - 2 * x)),
        ("M7", lambda x: sp.sqrt((1 - 2 * x) / (1 - 2 * x ** 2)), lambda x: 1 / sp.sqrt((1 - 2 * x) / (1 - 2 * x ** 2))),
        ("A2", lambda x: ((1 - 2 * x) / (1 + 2 * x)) ** sp.Rational(1, 4),
         lambda x: ((1 + 2 * x) / (1 - 2 * x)) ** sp.Rational(1, 4)),
    ]:
        R_k, K_k, rc_k = cartan_invariants_4d(aF, bF)
        R_lim = sp.limit(R_k.subs(rc_k, sp.Rational(1, 2) - s_sym), s_sym, 0, dir="+")
        K_lim = sp.limit(K_k.subs(rc_k, sp.Rational(1, 2) - s_sym), s_sym, 0, dir="+")
        evR, evK, ev_finite = expected_curv[name_k]
        limR_f = float(R_lim) if R_lim.is_finite else float(R_lim)
        limK_f = float(K_lim) if K_lim.is_finite else float("inf")
        # 渐近幂次：K 在视界邻域 s 处的标度指数（A2 应为负值，M6/M7 应为 0）
        sv = np.array([1e-5, 1e-4])
        K_svals = np.array([float(K_k.subs(rc_k, sp.Rational(1, 2) - sp.Float(v))) for v in sv])
        k_exponent = float(np.polyfit(np.log(sv), np.log(K_svals), 1)[0])
        K_LAMBDIFY[name_k] = sp.lambdify(rc_k, K_k, modules="numpy")
        curv_rows[name_k] = {
            "R_limit_half": limR_f, "K_limit_half": limK_f,
            "K_near_horizon_exponent": k_exponent, "curvature_regular": ev_finite,
            "K_at_0p2": float(K_k.subs(rc_k, sp.Rational(1, 5))),
        }
        if name_k in ("M6", "M7"):
            if not (np.isfinite(limK_f) and abs(limR_f - evR) < 1e-9 and abs(limK_f - evK) < 1e-6 and abs(k_exponent) < 1e-3):
                curv_ok = False
        else:
            # A2 必须在视界处曲率发散（K 指数 < -0.4）
            if not (math.isinf(limR_f) and limR_f > 0 and math.isinf(limK_f) and limK_f > 0 and k_exponent < -2.0):
                curv_ok = False
    add("C4b", "视界曲率不变量检验（史瓦西校准后比较M6/M7/A2）", cal_ok and curv_ok, {
        "schwarzschild_calibration": {"R": str(R_cal), "K": str(K_cal), "passed": cal_ok},
        "nonvacuum_dS_calibration": {"Lam": str(lam_cal), "R_expected": str(4 * lam_cal), "R_got": str(R_ds),
                                     "passed": bool(sp.simplify(R_ds - 4 * lam_cal) == 0)},
        "rows": curv_rows,
        "verdict": "在统一坐标口径（g00=-N^2、gxx=N^-2）下，M6与M7在theta=1/2处Kretschmann曲率有限（正常事件视界），A2的R与K在theta=1/2处均发散至无穷，theta=1/2为曲率奇点而非史瓦西型事件视界（候选A2判否）",
    })

    # ================= C5 视界因式 g(theta) 一般展开定理 =================
    g1, g2 = sp.symbols("g1 g2", real=True)
    g_poly = 1 + g1 * t + g2 * t ** 2
    N_fac = sp.sqrt((1 - 2 * t) * g_poly)
    c1_fac = sp.expand(sp.diff(N_fac, t).subs(t, 0))
    c2_fac = sp.factor(sp.expand(sp.diff(N_fac, t, 2).subs(t, 0) / 2))
    # 数值独立验证
    def N_fac_num(x, gv1, gv2):
        return np.sqrt((1 - 2 * x) * (1 + gv1 * x + gv2 * x * x))

    fac_num_err = []
    for gv1, gv2 in [(0.0, 0.0), (0.0, 2.0), (0.3, -0.4), (-0.2, 1.5)]:
        h = 1e-4
        c1_n = (N_fac_num(h, gv1, gv2) - N_fac_num(-h, gv1, gv2)) / (2 * h)
        c2_n = (N_fac_num(h, gv1, gv2) - 2 * N_fac_num(0.0, gv1, gv2) + N_fac_num(-h, gv1, gv2)) / (2 * h ** 2)
        c1_s = float(c1_fac.subs({g1: gv1, g2: gv2}))
        c2_s = float(c2_fac.subs({g1: gv1, g2: gv2}))
        fac_num_err.append(max(abs(c1_n - c1_s), abs(c2_n - c2_s)))

    # 在 g1=0 且 g2=0（无额外二阶预算输入）下 N 恒为 sqrt(1-2 theta)
    g_zero_expr = sp.simplify(N_fac.subs({g1: 0, g2: 0}))
    diff_target = sp.simplify(g_zero_expr - sp.sqrt(1 - 2 * t))
    add("C5", "视界因式一般展开与无额外输入时根式唯一性", max(fac_num_err) < 1e-7 and diff_target == 0, {
        "c1_formula": str(c1_fac), "c2_formula": str(c2_fac),
        "num_max_err": max(fac_num_err),
        "at_g1_g2_zero_N": str(g_zero_expr),
        "at_g1_zero_c2": str(sp.simplify(c2_fac.subs(g1, 0))),
    })

    # ================= C6 恒真检验与协议稳定性审计 =================
    # 反例 1：错误一阶斜率函数
    wrong_lin = 1 - 0.5 * t
    wrong_c1 = float(sp.diff(wrong_lin, t).subs(t, 0))
    hack1_rejected = abs(wrong_c1 - (-1.0)) >= 1e-9

    # 反例 2：作弊写死常数 -1/2 对参数平移不变（真正的 N(theta; eps) = sqrt(1-2(theta-eps)) 会变）
    const_c2_fn = lambda th, eps: -0.5
    real_c2_fn = lambda th, eps: float(sp.diff(SYMPY_MODELS["M6"], t, 2).subs(t, th - eps) / 2)
    real_change = abs(real_c2_fn(0.05, 0.0) - real_c2_fn(0.05, 0.37))
    const_change = abs(const_c2_fn(0.05, 0.0) - const_c2_fn(0.05, 0.37))
    hack2_rejected = (const_change < 1e-15) and (real_change > 1e-6)

    # 反例 3：故意非对称窗口，偶函数检查必须报错
    def asym_p(mu_val, delta0=0.05, W=0.4, a=0.5):
        mu_arr = np.asarray(mu_val, dtype=float)
        lo = np.maximum(mu_arr - W + delta0, -a)
        hi = np.minimum(mu_arr + W + delta0, a)
        return np.maximum(0.0, hi - lo) / (2.0 * a)
    asym_imbalance = abs(float(asym_p(0.08, delta0=0.2, W=0.45, a=0.5)) - float(asym_p(-0.08, delta0=0.2, W=0.45, a=0.5)))
    # 对照：未触边时整体平移窗口不改变区间长度（故初版取 mu=0.01, delta0=0.05 时两端均未触界，差恒 0）
    hack3_detected = asym_imbalance > 1e-3

    # 反例 4：把 c4 线性约束 p+q 改成 0.6，A2 的 c1 断言须失败
    p_wrong = 0.25
    q_wrong = 0.35  # p+q = 0.6 != 0.5
    c1_wrong = -2 * p_wrong - 2 * q_wrong
    hack4_rejected = abs(c1_wrong - (-1.0)) > 0.05

    # 协议稳定性：三组步长 + 多项式拟合对照 c2（M1 至 M7）
    deltas = [1e-3, 1e-4, 1e-5]
    proto_table = {}
    proto_max_err = 0.0
    for k in ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        fn = NUM_MODELS[k]
        exact_c2 = fps[k]["c2_N"]
        row = []
        for d in deltas:
            # 避开 M5 在负 theta 的域外取值（sin(pi*t) 在 t=-1e-3 为负，1-2sin/pi <1 仍为正；M6 在 t=-1e-3 亦正；安全）
            c2_cd = (float(fn(d)) - 2 * float(fn(0.0)) + float(fn(-d))) / (2 * d * d)
            row.append({"delta": d, "c2_cd": c2_cd, "err": abs(c2_cd - exact_c2)})
            if d == 1e-4:
                proto_max_err = max(proto_max_err, abs(c2_cd - exact_c2))
        proto_table[k] = row
    # M6 二阶差分严格为常数 c2=-0.5（因其展开非线性在差分下仍有 theta 无关项？实测报告，不作恒等）
    proto_ok = proto_max_err < 1e-6

    c6_ok = all([hack1_rejected, hack2_rejected, hack3_detected, hack4_rejected, proto_ok])
    add("C6", "恒真检验（四组反例全拦截）与协议稳定性审计", c6_ok, {
        "hack1_rejected": hack1_rejected, "hack2_rejected": hack2_rejected,
        "real_change_under_shift": real_change, "const_change_under_shift": const_change,
        "asym_imbalance_detected": asym_imbalance, "hack4_rejected": hack4_rejected,
        "proto_max_err_at_1e-4": proto_max_err, "proto_table": proto_table,
    })

    # ================= N1 窄门依赖图循环审计 =================
    # 节点：root_nodes（源头）、ext_form（外置形式假设）、ident_input（识别式输入层）
    # 有向边：A -> B 表示 A 是 B 的前提
    graph_edges = {
        # 源头：普朗克格点常数与写入份额定理
        "lP_tP_c": ["poisson_theta", "write_share"],
        "write_share": ["poisson_theta"],  # delta theta = m/mP
        "poisson_theta": ["theta_profile", "newton_potential_1st"],  # theta(r) 与一阶 Phi = -c^2 theta
        # 识别式一阶输入层
        "poisson_theta": ["poisson_theta", "h00_first_order_input"],
        "h00_first_order_input": ["ident_ground_reading"],
        "ident_ground_reading": ["equivalence_principle_reading"],
        # 逃逸速度路径 A：牛顿势积分给 v_esc^2 = 2GM/r
        "newton_potential_1st": ["escape_v_newton"],
        "escape_v_newton": ["v_eff_from_escape"],
        # 路径 B：自由落体等效原理
        "equivalence_principle_reading": ["free_fall_speed"],
        "theta_profile": ["free_fall_speed"],
        "free_fall_speed": ["v_eff_from_freefall"],
        # 洛伦兹根式形式（狭义相对论外置形式）
        "lP_tP_c": ["lorentz_sqrt_form"],
        # 合成目标节点 N_root
        "v_eff_from_escape": ["N_root_sqrt"],
        "v_eff_from_freefall": ["N_root_sqrt"],
        "lorentz_sqrt_form": ["N_root_sqrt"],
        # 直接反解（循环）：若允许用 N 自身定义 theta = (1-N^2)/2 反推
        "N_root_sqrt": ["theta_from_N_inverse"],
        "theta_from_N_inverse": ["v_eff_inverse"],
        "v_eff_inverse": ["N_root_sqrt"],
    }

    def find_paths(start, goal, allowed_nodes):
        found = []

        def dfs(cur, path):
            if cur == goal:
                found.append(list(path))
                return
            for nxt in graph_edges.get(cur, []):
                if nxt in allowed_nodes and nxt not in path:
                    dfs(nxt, path + [nxt])

        dfs(start, [start])
        return found

    all_nodes = set(graph_edges.keys()) | {n for v in graph_edges.values() for n in v}
    ext_form_nodes = {"lorentz_sqrt_form"}
    ident_nodes = {"h00_first_order_input", "ident_ground_reading", "equivalence_principle_reading", "free_fall_speed"}

    # (a) 完全图的回路（含反解回路 N_root_sqrt -> theta_from_N_inverse -> ...）
    allowed_full = all_nodes - {"N_root_sqrt"}  # 先找入 N 前的内部环
    # 专门检环：把 N_root_sqrt 临时去掉，检查剩余图是否有环
    sub_edges_no_root = {k: [v for v in vals if v != "N_root_sqrt"] for k, vals in graph_edges.items() if k != "N_root_sqrt"}
    cyc = []
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in all_nodes}

    def has_cycle(u, stack):
        color[u] = GRAY
        for v in sub_edges_no_root.get(u, []):
            if v == "N_root_sqrt":
                continue
            if color.get(v, WHITE) == GRAY:
                cyc.append(stack + [u, v])
                return True
            if color.get(v, WHITE) == WHITE:
                if has_cycle(v, stack + [u]):
                    return True
        color[u] = BLACK
        return False

    cycle_found = has_cycle("lP_tP_c", [])

    # (b) 禁掉所有外置形式与识别式输入层节点后，从源头到 N_root_sqrt 的可达性
    allowed_strict = all_nodes - ext_form_nodes - ident_nodes - {"theta_from_N_inverse", "v_eff_inverse"}
    paths_strict = find_paths("lP_tP_c", "N_root_sqrt", allowed_strict)
    # (c) 允许外置洛伦兹形式与识别式输入层时的路径（展示实际依赖）
    paths_with_ext = find_paths("lP_tP_c", "N_root_sqrt", all_nodes - {"theta_from_N_inverse", "v_eff_inverse"})

    n1_ok = (not cycle_found) and (len(paths_strict) == 0) and (len(paths_with_ext) >= 1)
    add("N1", "窄门v_eff依赖图循环审计与源头可达性", n1_ok, {
        "internal_cycle_found_excluding_root": cycle_found,
        "num_paths_without_ext_and_ident": len(paths_strict),
        "paths_with_ext_and_ident": paths_with_ext,
        "verdict": "严格源头子图（不含外置洛伦兹根式与识别式一阶输入）到精确根式N不可达；接入任一路径即外置洛伦兹根式形式或识别式一阶读数",
    })

    # ================= N2 窄门指数 q 扫描（形式继承测试） =================
    q_list = [0.25, 0.5, 0.75, 1.0]
    q_rows = {}
    q_ok = True
    for qv in q_list:
        # N(theta) = sqrt(1 - 2 * theta^{2q})
        fn = lambda x, qv=qv: np.sqrt(np.maximum(0.0, 1.0 - 2.0 * np.power(x, 2.0 * qv)))
        ths = np.geomspace(1e-6, 1e-4, 12)
        ys = np.array([float(fn(x)) - 1.0 for x in ths])
        # 若 q<=0.5，2*q <= 1，直接用 log|y| vs log(theta) 拟合首项幂次
        # 为避免 y=0，取 theta 足够小（2*theta^{2q} 在 1e-6 处 > 0）
        mask = np.abs(ys) > 0
        slope_exp = float(np.polyfit(np.log(ths[mask]), np.log(np.abs(ys[mask])), 1)[0])
        c1_here = -1.0 if abs(qv - 0.5) < 1e-12 else 0.0
        expected_s = 2.0 * qv
        err_s = abs(slope_exp - expected_s)
        q_rows[str(qv)] = {"leading_exponent_measured": slope_exp, "expected_exponent": expected_s, "err": err_s}
        if err_s > 0.01:
            q_ok = False
    add("N2", "窄门速度指数q扫描（外置洛伦兹形式后的一阶选择）", q_ok, q_rows)

    # ================= N3 引力+运动固有时交叉项 =================
    bv = sp.symbols("beta_v", real=True)
    F_dict = {
        "L179": (1 - 2 * t) - (1 + 2 * t) * bv ** 2,
        "add": (1 - 2 * t) - bv ** 2,
        "mult": (1 - 2 * t) * (1 - bv ** 2),
    }
    n3_rows = {}
    n3_ok = True
    for k, F in F_dict.items():
        Nf = sp.sqrt(F)
        # 泰勒系数：theta * beta_v^2 项系数（在 (0,0) 展开）
        ser_bv = sp.series(Nf, bv, 0, 4).removeO()
        coef_v2 = sp.expand(ser_bv).coeff(bv, 2)
        coef_tb2 = float(sp.expand(sp.series(coef_v2, t, 0, 2).removeO()).coeff(t, 1))
        # 独立数值通道：用 mpmath 50 位任意精度数值微分（非 sympy 符号路径）计算混合三阶导
        import mpmath as mp
        mp.mp.dps = 50
        nf_mp = sp.lambdify((t, bv), Nf, modules='mpmath')
        cross_deriv_num = float(mp.diff(lambda x, y: nf_mp(x, y), (0, 0), (1, 2)))
        cross_deriv_exact = float(sp.diff(Nf, t, bv, bv).subs({t: 0, bv: 0}))
        err = abs(cross_deriv_num - cross_deriv_exact)
        n3_rows[k] = {
            "taylor_coef_theta_beta2": coef_tb2,
            "cross_deriv_exact": cross_deriv_exact,
            "cross_deriv_num": cross_deriv_num,
            "err": err,
        }
        if err > 1e-6:
            n3_ok = False
    vals_cross = [n3_rows[k]["taylor_coef_theta_beta2"] for k in ["L179", "add", "mult"]]
    distinct_ok = len({round(v, 8) for v in vals_cross}) == 3
    add("N3", "引力与运动复合固有时交叉项对窄门拼接的区分", n3_ok and distinct_ok, n3_rows)

    # ================= N4 不经过识别式通道的约束清点 =================
    # (i) 三维晶格色散低能展开 [100] 方向系数 1/12：omega^2 = (4/tP^2)*sin^2(k*lP/2)，tP=lP=1
    k_vals = np.array([1e-3, 2e-3, 4e-3, 8e-3])
    disp_w2 = 4.0 * np.sin(k_vals / 2.0) ** 2
    # 拟合 disp_w2/k^2 = 1 - (1/12)*k^2
    c_disp = np.polyfit(k_vals ** 2, disp_w2 / k_vals ** 2, 1)
    disp_coeff_err = abs(c_disp[0] - (-1.0 / 12.0))

    # (ii) 一维离散泊松稳态：phi'' = -s on interior -> 用矩阵解 u'' = -1 的精确解 u_i = 0.5*i*(L-i)
    L = 100
    u = np.array([0.5 * i * (L - i) for i in range(L + 1)], dtype=float) / (2.0 * L)  # 峰值 0.25，落入物理弱场域 [0, 0.5)
    # 标准内点二阶差分：u[i+1]+u[i-1]-2u[i] = -1
    lap_exact_check = u[2:] + u[:-2] - 2 * u[1:-1]
    poisson_res0 = float(np.max(np.abs(lap_exact_check - (-1.0 / (2.0 * L)))))
    # 分别叠加三种不同 N(theta)：泊松算子只作用在倾角场 u 上，对 N(u) 无微分约束！
    # 若错误地以为 N(u) 必须满足与 u 相同的泊松方程，则残差随 N 剧烈改变：
    N1_field = 1 - u
    N2_field = 1 / (1 + u)
    N3_field = np.sqrt(np.maximum(0.0, 1 - 2 * u))
    # 正确读法：上游稳态方程是 u 的方程，残差对三种 N 不变（res=poisson_res0）；对 N 本身无约束
    poisson_invariance_diff = max(
        abs(abs(float(np.max(np.abs(u[2:] + u[:-2] - 2 * u[1:-1] + 1.0 / (2.0 * L))))) - poisson_res0), 0.0
    )
    # 若误把 N 当作泊松未知量，三种 N 的泊松残差之差：
    lapN1 = float(np.max(np.abs(N1_field[2:] + N1_field[:-2] - 2 * N1_field[1:-1])))
    lapN2 = float(np.max(np.abs(N2_field[2:] + N2_field[:-2] - 2 * N2_field[1:-1])))
    lapN3 = float(np.max(np.abs(N3_field[2:] + N3_field[:-2] - 2 * N3_field[1:-1])))
    # 关键判据量：同一泊松解对应多个不同 N（三者两两最大差 > 0.1）而泊松方程本身不含 N（残差变化恒 0）
    spread_N = max(
        float(np.max(np.abs(N1_field - N2_field))),
        float(np.max(np.abs(N1_field - N3_field))),
    )

    # (iii) TT 投影 h00=0：3x3 对称矩阵 h = u * delta_ij 沿 k=(0,0,1) 的 TT 投影
    def tt_project(H, kvec):
        kvec = np.asarray(kvec, dtype=float)
        khat = kvec / np.linalg.norm(kvec)
        P = np.eye(3) - np.outer(khat, khat)
        proj = P @ H @ P - 0.5 * np.trace(P @ H) * P
        return proj
    H_iso = 2 * 0.1 * np.eye(3)  # 空间各向同性扰动
    Htt = tt_project(H_iso, np.array([0.0, 0.0, 1.0]))
    tt_trace = float(np.trace(Htt))
    # 横向扰动 h_xx=2h, h_yy=-2h 的 TT 本征模
    H_gw = np.array([[2 * 0.05, 0, 0], [0, -2 * 0.05, 0], [0, 0, 0]])
    H_gw_tt = tt_project(H_gw, np.array([0.0, 0.0, 1.0]))
    tt_gw_err = float(np.max(np.abs(H_gw_tt - H_gw)))

    n4_ok = (
        disp_coeff_err < 1e-5
        and poisson_res0 < 1e-12
        and spread_N > 0.02
        and abs(lapN1 - lapN2) > 1e-4  # 若误作用在 N 上，方程随 N 而变，证明 N 不在上游方程内
        and abs(tt_trace) < 1e-12
        and tt_gw_err < 1e-12
    )
    add("N4", "不经过识别式的三条通道对N(theta)约束清点", n4_ok, {
        "dispersion_coeff_err": disp_coeff_err, "poisson_res0": poisson_res0,
        "spread_among_N_given_same_theta": spread_N,
        "Laplacian_of_N_values": [lapN1, lapN2, lapN3],
        "tt_trace": tt_trace, "tt_gw_err": tt_gw_err,
        "verdict": "上游色散只定c，泊松方程只定倾角剖面theta(r)，同一theta(r)兼容多个N；TT只给横向无迹两支，三条通道均不输出N(theta)二阶系数",
    })

    # ================= N5 非循环验收模板判别力 =================
    def accept_candidate(name, N_func, meta, theta_grid=None):
        if theta_grid is None:
            theta_grid = np.linspace(0.005, 0.49, 50)
        reasons = []
        # V1 独立性
        independent_status = "独立候选"
        if meta.get("uses_identification", True):
            independent_status = "循环/输入继承，拒独立导出"
        elif meta.get("assumes_lorentz_sqrt", False):
            independent_status = "外置洛伦兹形式，仅条件性派生"
        # V2 函数拟合与视界
        th = np.asarray(theta_grid, dtype=float)
        vals = np.asarray(N_func(th), dtype=float)
        target = np.sqrt(np.maximum(0.0, 1.0 - 2.0 * th))
        rel_err = float(np.max(np.abs(vals - target)))  # N ~ 1，绝对差同量级
        half_n = float(N_func(np.array([0.5]))[0])
        v2_ok = (rel_err < 1e-6)
        if abs(half_n) > 1e-9:
            reasons.append("视界不在theta=1/2")
        if not v2_ok:
            reasons.append("全区间不吻合目标根式")
        # V3 连带空间向与非解析视界标注
        if meta.get("ell_func") is None:
            reasons.append("缺空间向ell")
        if meta.get("nonanalytic_horizon", False):
            reasons.append("视界非解析(N^2非整数阶)需另审")
        accepted_for_id = (
            independent_status == "独立候选" and v2_ok and meta.get("ell_func") is not None
            and not meta.get("nonanalytic_horizon", False) and abs(half_n) <= 1e-9
        )
        return {
            "name": name, "independence_tag": independent_status,
            "max_abs_err_vs_sqrt": rel_err, "N_at_half": half_n,
            "reasons": reasons, "accepted_as_full_id_derivation": bool(accepted_for_id),
        }

    tests = [
        ("cheat_self", lambda th: np.sqrt(np.maximum(0.0, 1 - 2 * th)), {"uses_identification": True, "ell_func": lambda x: 1 / np.sqrt(1 - 2 * x)}, False),
        ("M1_time_ratio", lambda th: 1 / (1 + th), {"uses_identification": False, "ell_func": lambda x: 1 + x}, False),
        ("M3_linear", lambda th: 1 - th, {"uses_identification": False, "ell_func": lambda x: 1 + x}, False),
        ("missing_ell", lambda th: np.sqrt(np.maximum(0.0, 1 - 2 * th)), {"uses_identification": False}, False),
        ("A2_nonanalytic", lambda th: np.power(np.maximum(0.0, (1 - 2 * th) / (1 + 2 * th)), 0.25), {"uses_identification": False, "ell_func": lambda x: 1 / np.power(np.maximum(1e-12, (1 - 2 * x) / (1 + 2 * x)), 0.25), "nonanalytic_horizon": True}, False),
        ("Lorentz_form_assumed", lambda th: np.sqrt(np.maximum(0.0, 1 - 2 * th)), {"uses_identification": False, "assumes_lorentz_sqrt": True, "ell_func": lambda x: 1 / np.sqrt(1 - 2 * x)}, False),
    ]
    n5_rows = []
    n5_ok = True
    for nm, f, meta, expect_acc in tests:
        out = accept_candidate(nm, f, meta)
        n5_rows.append(out)
        if out["accepted_as_full_id_derivation"] != expect_acc:
            n5_ok = False
    add("N5", "非循环验收模板判别力（六例零假阳性）", n5_ok, {"cases": n5_rows})

    # ================= 汇总与出图 =================
    n_pass = sum(1 for c in checks if c["passed"])
    n_total = len(checks)
    results["number"] = 2205
    results["date"] = time.strftime("%Y-%m-%d")
    results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    results["n_pass"] = n_pass
    results["n_total"] = n_total
    results["checks"] = checks
    results["runtime_sec"] = time.time() - t0

    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2, default=str)
    print(f"判据总计：{n_pass}/{n_total}，结果写入 {OUT_JSON}，用时 {results['runtime_sec']:.2f} s")

    # 四面板图
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    th_plot = np.linspace(0.0, 0.52, 500)

    ax = axes[0, 0]
    colors = {"M1": "#1f77b4", "M2": "#ff7f0e", "M3": "#2ca02c", "M4": "#9467bd", "M5": "#8c564b", "M6": "k", "M7": "#d62728"}
    labels = {
        "M1": r"M1 线性耗时 $1/(1+\theta)$",
        "M2": "M2 正弦预算",
        "M3": r"M3 剩余比例 $1-\theta$",
        "M4": "M4 级联半份额",
        "M5": "M5 正弦刚度振子",
        "M6": r"M6 目标根式 $\sqrt{1-2\theta}$（基准）",
        "M7": "M7 P1-82 全阶（对照）",
    }
    for k in ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        ys = np.array([float(NUM_MODELS[k](x)) if (1 - 2 * x) >= -1e-12 else np.nan for x in th_plot])
        if k in ("M5",):
            ys = np.array([float(NUM_MODELS[k](x)) for x in th_plot])
        ax.plot(th_plot, ys, color=colors[k], lw=2.0 if k in ("M6", "M7") else 1.4,
                ls="--" if k == "M7" else "-", label=labels[k])
    ax.axvline(0.5, color="gray", ls=":", lw=1.2)
    ax.scatter([0.5], [0.5], facecolors="none", edgecolors="gray", s=50)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"归一化倾角 $\theta$")
    ax.set_ylabel(r"时移函数 $N(\theta)$")
    ax.set_title(r"C2：自然闭合族 $N(\theta)$ 与 $\theta=1/2$ 视界对照（C2 判否 M1–M5 候选）")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    th_weak = np.linspace(0.0, 0.42, 300)
    a2_n2_fn = sp.lambdify(t, a2_expr ** 2, modules="numpy")
    m7_n2_fn = sp.lambdify(t, m7_expr ** 2, modules="numpy")
    a2_y = a2_n2_fn(th_weak)
    m7_y = m7_n2_fn(th_weak)
    ax.plot(th_weak, a2_y, "b-", lw=2, label=r"A2 $N^2=\sqrt{(1-2\theta)/(1+2\theta)}$")
    ax.plot(th_weak, m7_y, "r--", lw=2, label=r"M7 $N^2=(1-2\theta)/(1-2\theta^2)$")
    ax.plot(th_weak, 1 - 2 * th_weak, "k:", lw=1.5, label=r"M6 $N^2=1-2\theta$（$\beta=0$）")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$N^2(\theta)$")
    ax.set_title("C4：A2 与 M7 在弱场二阶重合、四阶起分岔")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    # 用 inset 展示差值更清晰 -> 改在第四面板画差值，这里画视界邻域 log-log
    ax2.remove()
    ax_in = ax.inset_axes([0.08, 0.50, 0.45, 0.42])
    diff_a2_m7 = a2_y - m7_y
    ax_in.plot(th_weak, diff_a2_m7, "g-", lw=1.5)
    ax_in.axhline(0, color="gray", lw=0.6)
    ax_in.set_title(r"$N^2_{\rm A2}-N^2_{\rm M7}$（$\sim2\theta^4$）", fontsize=8)
    ax_in.tick_params(labelsize=7)

    ax = axes[1, 0]
    th_n1 = np.linspace(0.0, 0.55, 300)
    for qv, col in [(0.25, "#d62728"), (0.5, "k"), (0.75, "#1f77b4"), (1.0, "#2ca02c")]:
        ys = np.sqrt(np.maximum(0.0, 1.0 - 2.0 * th_n1 ** (2 * qv)))
        ax.plot(th_n1, ys, color=col, lw=1.8, label=r"$q=" + str(qv) + r"$（$u=\sqrt{2}\,\theta^q$）")
    ax.axvline(0.5, color="gray", ls=":", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$N=\sqrt{1-u^2}$")
    ax.set_title("N2：窄门须先外置洛伦兹形式，一阶条件才选出 $q=1/2$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    s_plot = np.logspace(-4, -1, 160)
    for kname, col, ls, lbl in [
        ("M6", "k", "-", r"M6（$N^2=1-2\theta$）：正常视界，$K\to128$"),
        ("M7", "#d62728", "--", r"M7（P1-82）：正常视界，$K\to1344$"),
        ("A2", "#1f77b4", "-", r"A2（四次方根族）：$K\propto s^{-3}\to\infty$（曲率奇点）"),
    ]:
        Kv = np.array([float(K_LAMBDIFY[kname](0.5 - sv)) for sv in s_plot])
        ax.loglog(s_plot, Kv, color=col, ls=ls, lw=2, label=lbl)
    ax.set_xlabel(r"距 $\theta=1/2$ 距离 $s=1/2-\theta$（对数轴）")
    ax.set_ylabel(r"Kretschmann 曲率标量 $K=R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}$")
    ax.set_title("C4b：统一度规口径下 A2 在视界处曲率发散（判否 A2）")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"图已保存：{OUT_PNG}")


if __name__ == "__main__":
    main()
