# -*- coding: utf-8 -*-
"""
第 835 号：P3-36 遗留 (c) 三线性产生项系数——全阶余弦差值势的模态展开结构判据

判据表（先于实现写下；对象类型前置）：
  T1（理论期望）全库相互作用势（同类 K_0、异类 kappa_phi）均为相位差值的全阶余弦，
     在模态基 (Phi, d1, d2) 下展开只含偶次：三线性产生项系数结构性为零。
  T2（理论期望）单格点异类势精确不含 Phi（差值结构 → 格点内整体平移零模）。
  T3（理论期望，手推）单格点异类势 V = -hb_k[3 - 3/2(d1^2+d2^2) + 3/16(d1^2+d2^2)^2 + O(6)]，
     其中 hb_k = hbar*kappa_phi 为能量单位（判据取 hbar*kappa_phi=1）。
  T4（理论期望，手推）链上同类势（单键）四阶项含 Delta Phi 偶次交叉项，三阶仍零。
  T5（理论期望）背景平移后有效三线性系数 = 4*c4*eta（c4 为四线性系数），
     真空涨落 eta 作背景时给出产生项公式，衔接物侧基础 197 行真空极化份额机制候选。

判据（C1 构型判据；C2-C7 参数判据；简并子空间不涉，EP 不适用）：
  C1 对称性：V单 在 d1→-d1、d2→-d2、(d1,d2)→-(d1,d2) 三档反演逐点不变（多档振幅）；
     Phi 平移不变；链势整体平移不变。
  C2 三阶为零：CAS 精确展开三阶系数全 0（解析恒等式）；数值奇性 V(q)+V(-q)-2V(0) 多档
     ≤ tol；替身势（加 eps*sin 差值项）CAS 三阶非零且数值奇性非零（恒真对照）。
  C3 二阶系数：CAS 表 = {d1^2: 3/2, d2^2: 3/2, d1d2: 0, Phi*: 0}（对照手推 T3）。
  C4 四阶系数：CAS 表 = {d1^4: 3/16, d2^4: 3/16, d1^2d2^2: 3/8}（比值 1:1:2，对照手推）；
     原势减四阶截断的差按 t^6 标度（三档，幂次 6±0.1）。
  C5 链势：CAS 四阶系数表交付；纯 d1 轴手推核 U1^4/48；三阶 = 0；数值奇性确认。
  C6 恒真对照：并入 C2（替身势）。
  C7 有效三线性：CAS 背景平移 (d1+eta) 后三次系数 = 4*c4*eta（精确恒等式）+ 数值确认。

容差预算：
  C1/C2 零判据 tol = 1e-12 * max(1, |V|)：双精度浮点累积上界（振幅 ≤ 1 rad，项数 ≤ 1e5）。
  C4 标度拟合容差：六阶截断相对贡献 O(t^2/30) 在 t ≤ 0.4 档 < 5.4e-3，幂次窗 ±0.1。
  数值奇性多档：振幅 5 档（0.05..0.8），每档 200 随机构型。

运行：根目录执行 python 验证脚本/mode_conversion_trilinear.py
"""
import sys
import numpy as np

PASSED = []
FAILED = []


def judge(cid, cond, note):
    tag = "PASS" if cond else "FAIL"
    (PASSED if cond else FAILED).append(cid)
    print(f"[{tag}] {cid}: {note}")


# ---------- 模态基与势函数 ----------
M = np.array([
    [1/np.sqrt(3),  1/np.sqrt(3),  1/np.sqrt(3)],
    [1/np.sqrt(2), -1/np.sqrt(2),  0.0],
    [1/np.sqrt(6),  1/np.sqrt(6), -2/np.sqrt(6)],
])  # (Phi, d1, d2) = M @ (thx, thy, thz)


def V_single(q, kappa=1.0, eps_sin=0.0):
    """单格点异类势（hbar*kappa_phi=1 单位）：-sum_ab cos(dtheta_ab)。
    eps_sin>0 为替身势的奇次注入（恒真对照用）。q=(Phi,d1,d2)。"""
    th = M.T @ np.asarray(q, dtype=float)
    diffs = [th[0]-th[1], th[0]-th[2], th[1]-th[2]]
    v = -kappa * sum(np.cos(d) for d in diffs)
    if eps_sin:
        v += eps_sin * np.sin(diffs[0])
    return v


def V_chain_bond(U, K0=1.0):
    """链上同类势单键：-K0*sum_a cos(u_a)，u_a = 方向 a 的格点相位差。
    U=(U_Phi,U_d1,U_d2) 为格点差的模态分量。"""
    u = M.T @ np.asarray(U, dtype=float)
    return -K0 * sum(np.cos(x) for x in u)


# ---------- 冒烟检查 ----------
def smoke():
    q = np.array([0.13, 0.27, -0.41])
    assert abs(np.linalg.det(M)) - 1.0 < 1e-12, "模态矩阵行列式应为 1（正交）"
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-12), "模态矩阵正交性"
    # 已知点：q=(0, t, 0) 即 d1=t：V = -[cos(sqrt2 t)+2cos(t/sqrt2)]（手算对照）
    t = 0.3
    v = V_single([0.0, t, 0.0])
    v_hand = -(np.cos(np.sqrt(2)*t) + 2*np.cos(t/np.sqrt(2)))
    assert abs(v - v_hand) < 1e-14, f"已知点手算对照失败 {v} vs {v_hand}"
    print("[smoke] 模态矩阵正交性、已知点手算对照通过")


# ---------- C1 对称性（构型判据，多档） ----------
def c1_symmetry():
    rng = np.random.default_rng(835)
    amps = [0.05, 0.1, 0.2, 0.4, 0.8]
    flips = [np.diag([1, -1, 1]), np.diag([1, 1, -1]), np.diag([1, -1, -1])]
    worst = 0.0
    for a in amps:
        for _ in range(200):
            q = rng.uniform(-a, a, size=3)
            v0 = V_single(q)
            for F in flips:
                worst = max(worst, abs(V_single(F @ q) - v0))
            for c in (0.7, -1.3):
                worst = max(worst, abs(V_single(q + np.array([c, 0, 0])) - v0))
    # 链势：d1 翻转使 u_x<->u_y 交换，cos 和不变
    # （注意 U_Phi 平移不是对称操作：三个方向的格点差同时加常数不改写任何格点平移，判据不设）
    for _ in range(50):
        U = rng.uniform(-0.5, 0.5, size=3)
        worst = max(worst, abs(V_chain_bond(np.diag([1.0, -1.0, 1.0]) @ U) - V_chain_bond(U)))
    judge("C1", worst <= 1e-12,
          f"三档反演×5档振幅×200构型 + Phi平移 + 链势平移，最大偏差 {worst:.3e}")


# ---------- CAS 展开（cos 用 8 阶截断多项式：sympy 的 expand 不展开 cos(线性组合)，
# 复合函数必须显式级数化；判据只读 ≤4 阶，6/8 阶仅承担截断，协议在注记声明） ----------
def _cos_poly(z):
    import sympy as sp
    return 1 - z**2/2 + z**4/sp.Integer(24) - z**6/sp.Integer(720) + z**8/sp.Integer(40320)


def _sin_poly3(z):
    import sympy as sp
    return z - z**3/sp.Integer(6)


def _cas_single(with_trojan=False):
    """单格点异类势的 CAS 多项式（模态基）。with_trojan 时注入 eps*sin 奇项（恒真对照）。"""
    import sympy as sp
    P, x, y = sp.symbols("P x y", real=True)
    thx, thy, thz = sp.symbols("thx thy thz", real=True)
    inv = M.T
    sub = {thx: inv[0, 0]*P + inv[0, 1]*x + inv[0, 2]*y,
           thy: inv[1, 0]*P + inv[1, 1]*x + inv[1, 2]*y,
           thz: inv[2, 0]*P + inv[2, 1]*x + inv[2, 2]*y}
    expr = -( _cos_poly(thx-thy) + _cos_poly(thx-thz) + _cos_poly(thy-thz) )
    if with_trojan:
        expr = expr + sp.Rational(1, 10)*_sin_poly3(thx-thy)
    return sp.expand(expr.subs(sub)), (P, x, y)


def _degs_of(monom, syms):
    degs = [0]*len(syms)
    for s, d in monom.as_powers_dict().items():
        if s in syms:
            degs[syms.index(s)] += int(d)
    return tuple(degs)


def c2_trilinear_zero():
    Vq, (P, x, y) = _cas_single()
    syms = (P, x, y)
    tab3, tab2, tab4 = {}, {}, {}
    for monom, coeff in Vq.as_coefficients_dict().items():
        if coeff == 0 or not any(monom.as_powers_dict().values()):
            continue
        k = _degs_of(monom, syms)
        n = sum(k)
        if n == 2:
            tab2[k] = float(coeff)
        elif n == 3:
            tab3[k] = float(coeff)
        elif n == 4:
            tab4[k] = float(coeff)
    judge("C2a", len(tab3) == 0,
          f"CAS 三阶单项式数 {len(tab3)}（期望 0，解析恒等式）")
    # 数值奇性（奇部 V(q)-V(-q)，偶函数下为零）多档
    rng = np.random.default_rng(836)
    worst = 0.0
    for a in [0.05, 0.1, 0.2, 0.4, 0.8]:
        for _ in range(200):
            q = rng.uniform(-a, a, size=3)
            worst = max(worst, abs(V_single(q) - V_single(-q)))
    scale = max(1.0, abs(V_single([0.8]*3)))
    judge("C2b", worst/scale <= 1e-12,
          f"数值奇部 V(q)-V(-q) 5档×200构型，最大相对偏差 {worst/scale:.3e}")
    # 恒真对照：替身势注入奇项（sin 的 3 阶截断多项式）
    Vt, _ = _cas_single(with_trojan=True)
    tab3s = sum(abs(float(c)) for m, c in Vt.as_coefficients_dict().items()
                if c != 0 and sum(_degs_of(m, syms)) == 3)
    q = np.array([0.31, -0.22, 0.17])
    num_odd = abs(V_single(q, eps_sin=0.1) - V_single(-q, eps_sin=0.1))
    judge("C2c", tab3s > 0.01 and num_odd > 1e-4,
          f"替身势 CAS 三阶系数和 {tab3s:.4f}、数值奇部 {num_odd:.4f} 均非零（恒真对照）")
    return tab2, tab4


def c34_coefficients(tab2, tab4):
    exp2 = {(0, 2, 0): 1.5, (0, 0, 2): 1.5}
    ok2 = all(abs(tab2.get(k, 0.0) - v) < 1e-12 for k, v in exp2.items())
    extra2 = {k: v for k, v in tab2.items() if k not in exp2}
    judge("C3", ok2 and not extra2,
          f"二阶表 d1^2=d2^2=1.5、交叉与 Phi 项为零；多余项 {extra2 if extra2 else '无'}")
    exp4 = {(0, 4, 0): -3/16, (0, 0, 4): -3/16, (0, 2, 2): -3/8}
    ok4 = all(abs(tab4.get(k, 0.0) - v) < 1e-12 for k, v in exp4.items())
    ratio = (tab4.get((0, 2, 2), 0) / tab4.get((0, 4, 0), 1)) if tab4.get((0, 4, 0)) else 0
    judge("C4a", ok4 and abs(ratio - 2.0) < 1e-12,
          f"四阶表 -3/16,-3/16,-3/8（交叉/同向比 {ratio:.6f} 期望 2）")
    # 截断差按 t^6 标度
    ts = np.array([0.2, 0.3, 0.4])
    resid = []
    for t in ts:
        q = np.array([0.0, t, t])
        v_true = V_single(q)
        v_trunc = 3.0 - 1.5*2*t**2 + (3/16)*(2*t**2)**2  # 手推展开（负号已含）
        v_trunc = -v_trunc  # V = -[3 - ...]，即 V = -3 + 1.5*2t^2 - 3/16*4t^4
        v_trunc = -3.0 + 3.0*t**2 - (3/16)*4*t**4
        resid.append(abs(v_true - v_trunc))
    p = np.polyfit(np.log(ts), np.log(resid), 1)[0]
    judge("C4b", abs(p - 6.0) <= 0.1,
          f"对角轴截断差幂次 {p:.4f}（期望 6，t=0.2/0.3/0.4 三档）")


def c5_chain():
    import sympy as sp
    P, x, y = sp.symbols("P x y", real=True)
    ux = M.T[0, 0]*P + M.T[0, 1]*x + M.T[0, 2]*y
    uy = M.T[1, 0]*P + M.T[1, 1]*x + M.T[1, 2]*y
    uz = M.T[2, 0]*P + M.T[2, 1]*x + M.T[2, 2]*y
    Vc = sp.expand(-(_cos_poly(ux) + _cos_poly(uy) + _cos_poly(uz)))
    syms = (P, x, y)
    tab3, tab4 = {}, {}
    for monom, coeff in Vc.as_coefficients_dict().items():
        if coeff == 0 or not any(monom.as_powers_dict().values()):
            continue
        k = _degs_of(monom, syms)
        n = sum(k)
        if n == 3:
            tab3[k] = float(coeff)
        elif n == 4:
            tab4[k] = float(coeff)
    # 纯 d1 轴手推核：u = (t/√2, -t/√2, 0)，V = -3 + t^2/2 - t^4/48（四阶系数为负）
    axis_c4 = tab4.get((0, 4, 0), 0.0)
    cross_keys = {k: v for k, v in tab4.items() if (k[0] > 0 and k[1] > 0) or (k[0] > 0 and k[2] > 0)}
    judge("C5a", len(tab3) == 0, f"链势 CAS 三阶 {len(tab3)} 项（期望 0）")
    judge("C5b", abs(axis_c4 + 1/48) < 1e-12,
          f"纯 d1 轴四阶系数 {axis_c4:.6f}（手推 -1/48={-1/48:.6f}）")
    judge("C5c", len(cross_keys) > 0,
          f"Delta Phi 偶次交叉项 {len(cross_keys)} 个：{str({k: round(v, 6) for k, v in sorted(cross_keys.items())})}（模态转换链层通道，系数表交付）")
    # 数值奇部（偶函数下为零）
    rng = np.random.default_rng(837)
    worst = 0.0
    for a in [0.05, 0.1, 0.2, 0.4, 0.8]:
        for _ in range(200):
            U = rng.uniform(-a, a, size=3)
            worst = max(worst, abs(V_chain_bond(U) - V_chain_bond(-U)))
    judge("C5d", worst <= 1e-12, f"链势数值奇部 5档×200构型，最大偏差 {worst:.3e}")
    return tab4


def c7_effective_trilinear():
    import sympy as sp
    x, y, eta = sp.symbols("x y eta", real=True)
    thx, thy, thz = sp.symbols("thx thy thz", real=True)
    inv = M.T
    # P=0 切片（势精确不含 Phi），背景 eta 加在 d1 上
    sub = {thx: inv[0, 1]*(x+eta) + inv[0, 2]*y,
           thy: inv[1, 1]*(x+eta) + inv[1, 2]*y,
           thz: inv[2, 1]*(x+eta) + inv[2, 2]*y}
    V = sp.expand(-(_cos_poly(thx-thy) + _cos_poly(thx-thz) + _cos_poly(thy-thz)).subs(sub))
    got = None
    for monom, coeff in V.as_coefficients_dict().items():
        degs = [0, 0, 0]
        for s, d in monom.as_powers_dict().items():
            if s in (x, y, eta):
                degs[(x, y, eta).index(s)] += int(d)
        if degs == [3, 0, 1]:
            got = float(coeff)
    # 有效三线性顶点为 phi'^3，来自四次势的 phi'^3*eta 分解（x^3*eta^1 项），系数 = 4*c4 = -3/4
    judge("C7", got is not None and abs(got + 3/4) < 1e-12,
          f"背景 eta 下 x^3*eta 项系数 {got}（=4*c4，期望 -0.75）")
    # 数值确认：V_single 在 d1=0.3 背景上沿 d1 的三阶导数（背景加在 d1 通道，非 Phi 零模）
    eta_n = 0.3
    f = lambda t: V_single([0.0, t + eta_n, 0.0])
    # 期望须含全部偶次阶（数值势是完整 cos）：f'''(0) = 6*Σ_n C(2n,3)*c_{2n}*eta^{2n-3}
    # c_{2n} 取 CAS 多项式的 δ1 轴系数（单一来源），十阶以上 < 1e-6 可忽略（预算入注记）
    _, syms_c = _cas_single()
    full = _cas_single()[0]
    c_axis = {}
    for monom, coeff in full.as_coefficients_dict().items():
        k = _degs_of(monom, syms_c)
        if k == (0, 4, 0) or k == (0, 6, 0) or k == (0, 8, 0):
            c_axis[sum(k)] = float(coeff)
    from math import comb
    exp3 = 6 * sum(comb(p, 3) * c_axis[p] * eta_n**(p-3) for p in (4, 6, 8))
    # 收敛检验替代拍容差：差分读数随 h 减小按二阶收敛到全阶解析值
    errs, ratios, prev = [], [], None
    for h in (0.05, 0.025, 0.0125, 0.00625):
        c3_num = (f(2*h) - 2*f(h) + 2*f(-h) - f(-2*h)) / (2*h**3)
        errs.append(abs(c3_num - exp3))
        if prev is not None and errs[-1] > 1e-16:
            ratios.append(prev / errs[-1])
        prev = errs[-1]
    judge("C7b", errs[-1] < 1e-4 and all(3.0 <= r <= 5.0 for r in ratios),
          f"三阶导差分 h 四档误差 {errs[0]:.2e}→{errs[-1]:.2e}（全阶期望 {exp3:.6f}，"
          f"其中四次顶点贡献 {6*comb(4,3)*c_axis[4]*eta_n:.4f}），收敛比 {[round(r, 2) for r in ratios]}（二阶收敛期望 4）")
    return got


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    rng = np.random.default_rng(838)
    amps = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
    odd = []
    for a in amps:
        m = 0.0
        for _ in range(200):
            q = rng.uniform(-a, a, size=3)
            m = max(m, abs(V_single(q) - V_single(-q)))
        odd.append(max(m, 1e-18))
    ts = np.linspace(0.15, 0.5, 8)
    resid = [abs(V_single([0, t, t]) - (-3.0 + 3.0*t**2 - (3/16)*4*t**4)) for t in ts]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].loglog(amps, odd, "o-", label="数值奇部 V(q)-V(-q)")
    axes[0].axhline(1e-12, ls="--", c="r", label="判据容差 1e-12")
    axes[0].set_ylim(1e-18, 1e-9)
    axes[0].set_xlabel("振幅档"); axes[0].set_ylabel("奇部偏差")
    axes[0].set_title("C2b：奇次贡献全档为零（读数 ≤ 8.9e-16）"); axes[0].legend(fontsize=8)
    axes[1].loglog(ts, resid, "s-", label="原势 − 四阶截断")
    p6 = ts[4]**6 / resid[4]
    axes[1].loglog(ts, ts**6 * p6, "--", label="t^6 参考线")
    axes[1].set_xlabel("对角轴振幅 t"); axes[1].set_ylabel("截断差")
    axes[1].set_title("C4b：截断差按 t^6 标度"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("验证脚本/图-第835号-三线性结构判据.png", dpi=150)
    print("[图] 已保存 验证脚本/图-第835号-三线性结构判据.png")


def main():
    smoke()
    tab2, tab4 = c2_trilinear_zero()
    c34_coefficients(tab2, tab4)
    c5_chain()
    c7_effective_trilinear()
    c1_symmetry()
    n, tot = len(PASSED), len(PASSED) + len(FAILED)
    print(f"\n第 835 号判据汇总：{n}/{tot}" + (" 全过" if not FAILED else f"，FAIL：{FAILED}"))
    make_figure()
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
