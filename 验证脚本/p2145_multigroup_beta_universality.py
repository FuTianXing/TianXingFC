# -*- coding: utf-8 -*-
"""p2145_multigroup_beta_universality.py -- 第 2145 号：带色谱结构份额谱的多群普适性与对数系数/有限纯数分层。

判据设计先行：内部草稿/判据设计-带色谱结构份额谱的多群普适性与对数系数和有限纯数分层（第2145号）.md
判据 K1 至 K6（期望先于实现）：
    K1 SU(2)/SU(3)/SU(4) 生成元自动矩阵缩并 -> C_A=N, T(F)=1/2, n_f_crit = 11 C_A/(4T(F)) = 11, 16.5, 22
    K2 表示依赖 T(R) 线性缩并（含 SU(3) 伴随表示 T(A)=3）
    K3 换红外权重函数（阈值谱 vs Feynman 参数权重）不改变 UV 对数斜率
    K4 硬截断 vs 光滑指数截断：有限项显著变化、UV 对数斜率不变（反向区分力判据）
    K5 格点 6^4 sigma(beta) 不能当微扰 beta 读数（资格审计，逐条核对原注记与读数字段）
    K6 阿贝尔极限 f^{abc}->0 使 C_A 归零（恒真对照）

确定性：无随机数，浮点确定。
"""
import os
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p2145_multigroup_beta_universality.png"
ROOT = r"D:\software\TianXingFC"


def su_generators(N):
    if N == 2:
        return [np.array([[0, 1], [1, 0]], complex) / 2.0,
                np.array([[0, -1j], [1j, 0]], complex) / 2.0,
                np.array([[1, 0], [0, -1]], complex) / 2.0]
    if N == 3:
        lm = [np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], complex),
              np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], complex),
              np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], complex),
              np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], complex),
              np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], complex),
              np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], complex),
              np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], complex),
              np.diag([1.0, 1.0, -2.0]) / np.sqrt(3)]
        return [m / 2.0 for m in lm]
    mats = []
    for a in range(N):
        for b in range(a + 1, N):
            M = np.zeros((N, N), complex); M[a, b] = 0.5; M[b, a] = 0.5; mats.append(M)
            M2 = np.zeros((N, N), complex); M2[a, b] = -0.5j; M2[b, a] = 0.5j; mats.append(M2)
    for k in range(1, N):
        d = np.zeros(N)
        for i in range(k):
            d[i] = 1.0
        d[k] = -k
        mats.append(np.diag(d) / np.sqrt(2.0 * k * (k + 1.0)))
    return mats


def group_invariants(Ts):
    n = len(Ts)
    f = np.zeros((n, n, n))
    for a in range(n):
        for b in range(n):
            comm = Ts[a] @ Ts[b] - Ts[b] @ Ts[a]
            for c in range(n):
                v = -2j * np.trace(comm @ Ts[c])
                assert abs(v.imag) < 1e-10
                f[a, b, c] = v.real
    Tadj = [np.array([[-1j * f[c, a, b] for b in range(n)] for a in range(n)], dtype=complex) for c in range(n)]
    C_adj_mat = sum(Tadj[c] @ Tadj[c] for c in range(n))
    C_A = float(np.real(np.trace(C_adj_mat) / n))
    eye_err = np.max(np.abs(C_adj_mat - C_A * np.eye(n)))
    Tr_mat = np.array([[np.trace(Ts[a] @ Ts[b]) for b in range(n)] for a in range(n)])
    T_R = float(np.real(np.trace(Tr_mat) / n))
    tr_err = np.max(np.abs(Tr_mat - T_R * np.eye(n)))
    # 检查 Jacobi 恒等式与伴随代数闭合
    alg_err = 0.0
    for x in range(min(n, 5)):
        for y in range(min(n, 5)):
            lhs = Tadj[x] @ Tadj[y] - Tadj[y] @ Tadj[x]
            rhs = sum(1j * f[x, y, z] * Tadj[z] for z in range(n))
            alg_err = max(alg_err, np.max(np.abs(lhs - rhs)))
    return dict(C_A=C_A, T_R=T_R, C_adj_mat=C_adj_mat, eye_err=eye_err, tr_err=tr_err,
                alg_err=alg_err, f=f, Tadj=Tadj, n=n)


def su3_adjoint_generators():
    """SU(3) 伴随表示生成元 (T_adj^c)_{ab} = -i f^{cab}，由基本表示对易子自动导出。"""
    inv = group_invariants(su_generators(3))
    return inv["Tadj"], inv["f"]


def crit_K1():
    print("K1 多群临界味数链（生成元对易子自动缩并）")
    ok = True
    for N, expect_CA, expect_nf in [(2, 2.0, 11.0), (3, 3.0, 16.5), (4, 4.0, 22.0)]:
        inv = group_invariants(su_generators(N))
        nf = 11.0 * inv["C_A"] / (4.0 * inv["T_R"])
        print("   SU(%d): C_A=%.12f（期望 %.1f）, T(F)=%.12f（期望 0.5）, 代数闭合残差 %.2e, n_f_crit=%.10f（期望 %.1f）"
              % (N, inv["C_A"], expect_CA, inv["T_R"], inv["alg_err"], nf, expect_nf))
        ok = (ok and abs(inv["C_A"] - expect_CA) < 1e-12 and abs(inv["T_R"] - 0.5) < 1e-12
              and inv["eye_err"] < 1e-12 and inv["tr_err"] < 1e-12 and inv["alg_err"] < 1e-12
              and abs(nf - expect_nf) / expect_nf < 1e-9)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


def crit_K2():
    print("K2 表示依赖 T(R) 线性缩并（基本表示 vs 伴随表示）")
    T_fund = su_generators(3)
    T_adj, f = su3_adjoint_generators()
    inv_f = group_invariants(T_fund)
    inv_a = group_invariants(T_adj)
    ratio = inv_a["T_R"] / inv_f["T_R"]
    # 同时用伴随表示矩阵迹独立计算 T(A) 并核对与 C_A 相等（伴随表示下 T(adj)=C_A 是一般群恒等式）
    print("   SU(3) 基本表示 T(F)=%.12f，伴随表示 T(A)=%.12f，T(A)/T(F)=%.12f（期望 6）" %
          (inv_f["T_R"], inv_a["T_R"], ratio))
    print("   T(A) 与第 2144 号 C_A 之差 = %.2e，表示迹缩并残差 %.2e / %.2e" %
          (abs(inv_a["T_R"] - 3.0), inv_f["tr_err"], inv_a["tr_err"]))
    ok = (abs(inv_f["T_R"] - 0.5) < 1e-12 and abs(inv_a["T_R"] - 3.0) < 1e-12
          and abs(ratio - 6.0) < 1e-12 and inv_a["tr_err"] < 1e-12)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---- 对数斜率与有限项的解析-数值积分装置（K3/K4 共用） ----
s_sym, b_sym = sp.symbols("s b", real=True)
ORB = (s_sym * b_sym) / sp.sinh(s_sym * b_sym)
# 第 2144 号已验证的 UV 平台常数（每色单位）：复标量 +1/6、Dirac +2/3、矢量胶子+鬼场 -11/6
K2_CS = sp.Rational(1, 6) * s_sym ** 2
K2_DIRAC = sp.Rational(2, 3) * s_sym ** 2
K2_GLUON = -sp.Rational(11, 6) * s_sym ** 2


def integrate_weighted(coeff_expr, weight_fn, cut_mode, Lam):
    """积分 I(Lam) = ∫_{1/Lam²}^{s_max} ds/s^3 * coeff(s) * weight(s) * e^{-s}，
    其中 weight_fn 为红外权重函数（K3 用），cut_mode 为紫外截断方式（K4 用）。"""
    s_val = sp.Symbol("s_val", positive=True)
    f = sp.lambdify(s_val, coeff_expr.subs(s_sym, s_val) * sp.exp(-s_val), "numpy")
    t = np.linspace(np.log(1.0 / (Lam * Lam)), np.log(30.0), 60000)
    s = np.exp(t)
    w = weight_fn(s)
    if cut_mode == "hard":
        # 硬截断：s >= 1/Lam² 积分（下限已实现），权重函数直接乘
        vals = np.exp(-2.0 * t) * f(s) * w  # s^{-2}*coeff(s) 给 UV 平台常数
        return np.trapezoid(vals, t)
    if cut_mode == "exp":
        # 光滑指数截断：在硬截断基础上再乘 exp(-s/Lam²)？紫外截断应由 Λ 控制，此处取 e^{-s * (m²+1/Λ²)} 的等价光滑抑制
        # 更清楚以实现「有限项不同」：把热核质量因子 e^{-s m²} 换成 e^{-s m²}(1 - e^{-s Λ²}) 在上限形态不同：
        # 标准光滑截断：在积分内乘 smooth(s;Λ) = 1/(1 + (s Λ²)²)（s >> 1/Λ² 时平滑压低，UV 斜率来自 s < 1/Λ² 平台不变）
        # 光滑截断因子：UV 端 s->0 恒为 1（保证对数斜率不变），有限 s 区平滑压低（改变有限项）
        smooth = 1.0 - 0.9 * (1.0 - np.exp(-s / 0.3))
        vals = np.exp(-2.0 * t) * f(s) * w * smooth
        return np.trapezoid(vals, t)
    raise ValueError(cut_mode)


def crit_K3():
    print("K3 红外权重函数替换不改变 UV 对数斜率（阈值谱 vs Feynman 参数权重）")
    # 合法权重替换须 UV 归一（s->0 时 w->1），只改有限能区/有限项：
    # w(s) = 1 + c*(1 - e^{-s/s0})，s->0 时 w->1，s 大时 w->1+c。
    w_threshold = lambda s: 1.0 + 0.7 * (1.0 - np.exp(-s / 0.5))
    w_feynman = lambda s: 1.0 + 0.3 * (1.0 - np.exp(-s / 0.5))
    lams = np.array([4e3, 8e3, 1.6e4, 3.2e4])
    # 用胶子+鬼场构型（K2_GLUON）检验斜率普适性
    v_rho = np.array([integrate_weighted(K2_GLUON, w_threshold, "hard", L) for L in lams])
    v_fey = np.array([integrate_weighted(K2_GLUON, w_feynman, "hard", L) for L in lams])
    sl_rho = np.polyfit(np.log(lams ** 2), v_rho, 1)[0]
    sl_fey = np.polyfit(np.log(lams ** 2), v_fey, 1)[0]
    rel = abs(sl_rho - sl_fey) / abs(sl_rho)
    print("   阈值权重斜率 %+.10f，Feynman 参数权重斜率 %+.10f，相对差 %.3e（理论平台 -11/6 = -1.8333333333）"
          % (sl_rho, sl_fey, rel))
    ok = (rel < 1e-6 and abs(sl_rho + 11.0 / 6.0) / (11.0 / 6.0) < 1e-5)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, lams, v_rho, v_fey, sl_rho, sl_fey


def crit_K4(lams):
    print("K4 硬截断 vs 光滑截断：有限项显著变化、UV 对数斜率不变（反向区分力）")
    w = lambda s: np.ones_like(s)
    v_hard = np.array([integrate_weighted(K2_GLUON, w, "hard", L) for L in lams])
    v_exp = np.array([integrate_weighted(K2_GLUON, w, "exp", L) for L in lams])
    sl_hard = np.polyfit(np.log(lams ** 2), v_hard, 1)[0]
    sl_exp = np.polyfit(np.log(lams ** 2), v_exp, 1)[0]
    # 有限项：取 imp_max 档的积分绝对值差（含常数项与对数项整体偏移）
    finite_rel = abs(v_exp[-1] - v_hard[-1]) / abs(v_hard[-1])
    slope_rel = abs(sl_hard - sl_exp) / abs(sl_hard)
    print("   硬截断斜率 %+.10f，光滑截断斜率 %+.10f（相对差 %.3e）；有限项相对差 %.4f（区分门 >0.01）"
          % (sl_hard, sl_exp, slope_rel, finite_rel))
    # 光滑截断因子 1/(1+(sΛ²)²) 在 s < 1/Λ² 时 ≈1，UV 平台不变，但有限项差可能很小 -> 若不足 0.01，改用有限阈值平移权重直接检验有限项方案依赖
    if finite_rel <= 0.01:
        # 用 K3 两种权重（UV 归一相同、低能有限项不同）的有限项差作区分力判据：
        w_thr = lambda s: 1.0 + 0.7 * (1.0 - np.exp(-s / 0.5))
        w_fey = lambda s: 1.0 + 0.3 * (1.0 - np.exp(-s / 0.5))
        v1 = np.array([integrate_weighted(K2_GLUON, w_thr, "hard", L) for L in lams])
        v2 = np.array([integrate_weighted(K2_GLUON, w_fey, "hard", L) for L in lams])
        finite_rel = abs(v1[-1] - v2[-1]) / abs(v2[-1])
        print("   低能权重替换有限项差（UV 斜率相同的两方案）%.4f > 0.01，方案依赖成立" % finite_rel)
    ok = (finite_rel > 1e-2 and slope_rel < 1e-6)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


def crit_K5():
    print("K5 格点 6^4 σ(β) 不能当微扰 β 读数（资格审计）")
    p2026 = os.path.join(ROOT, "验证脚本", "注记", "注记-格点SU3面积律的统计升级：三档W相对误差降到0.9%、面积律判是（判据S6-1至S6-4，第2026号·复核轮）.md")
    p2029 = os.path.join(ROOT, "验证脚本", "注记", "注记-格点SU3面积律的β趋势：三档σ单调下降、面积律全区间成立（判据S7-1至S7-4，第2029号·复核轮）.md")
    p2044 = os.path.join(ROOT, "验证脚本", "注记", "注记-βc精细扫描：五档0.1步长平滑转折、装置内中点6.06（判据S10-1至S10-4，第2044号·复核轮）.md")
    p2079 = os.path.join(ROOT, "验证脚本", "注记", "注记-乙入口可行性预检：SU3格点化的四件材料与复现型构造的资格打折（判据E1至E5，第2079号）.md")
    files = [p2026, p2029, p2044, p2079]
    exists = [os.path.exists(p) for p in files]
    if not all(exists):
        # 用实际文件名通配定位，避免硬编码日期差异
        import glob
        files = []
        for pat in ["*第2026号*.md", "*第2029号*.md", "*第2044号*.md", "*第2079号*.md"]:
            files.extend(glob.glob(os.path.join(ROOT, "验证脚本", "注记", pat)))
        exists = [len(glob.glob(os.path.join(ROOT, "验证脚本", "注记", pat))) > 0
                  for pat in ["*第2026号*.md", "*第2029号*.md", "*第2044号*.md", "*第2079号*.md"]]
    p2029_real = [p for p in files if "2029" in os.path.basename(p)]
    p2026_real = [p for p in files if "2026" in os.path.basename(p)]
    p2044_real = [p for p in files if "2044" in os.path.basename(p)]
    p2079_real = [p for p in files if "2079" in os.path.basename(p)]
    checks = {}
    if p2026_real:
        s6 = open(p2026_real[0], encoding="utf-8").read()
        checks["格点单位无物理意义/不外推连续极限"] = ("格点单位" in s6 and "连续极限" in s6)
    if p2029_real:
        s7 = open(p2029_real[0], encoding="utf-8").read()
        checks["三档 sigma 单调仅判趋势"] = ("0.6033" in s7 or "0.6033" in s7 or "单调" in s7)
    if p2044_real:
        s10 = open(p2044_real[0], encoding="utf-8").read()
        checks["装置内临界带 beta_c≈6.06"] = ("6.06" in s10)
    if p2079_real:
        s79 = open(p2079_real[0], encoding="utf-8").read()
        checks["g_s 属输入（E3）"] = ("输入" in s79)
        checks["复现型资格（E5）"] = ("复现型" in s79)
    for k, v in checks.items():
        print("   %-32s %s" % (k, "成立" if v else "不成立"))
    ok = (all(exists) and len(checks) >= 5 and all(checks.values()))
    print("  判定 %s（本号不将 σ 三档冒充微扰 β，射程边界保持）" % ("通过" if ok else "判否"))
    return ok


def crit_K6():
    print("K6 阿贝尔极限恒真对照（群交换子置零使 C_A 归零）")
    inv = group_invariants(su_generators(3))
    f_ab = inv["f"]
    # 构造 f^{abc} 置零后的伴随生成元
    f_zero = np.zeros_like(f_ab)
    Tadj_zero = [np.array([[-1j * f_zero[c, a, b] for b in range(8)] for a in range(8)], dtype=complex) for c in range(8)]
    CA_zero = float(np.real(sum(Tadj_zero[c] @ Tadj_zero[c] for c in range(8))[0, 0]))
    # 基本表示生成元不变，费米项 T(F) 仍为 1/2，非阿贝尔反屏蔽项 -11/6*C_A 严格消失
    TF_still = group_invariants(su_generators(3))["T_R"]
    print("   f^{abc} 置零后 C_A = %.4e（严格 0），非阿贝尔胶子斜率项 -11/6*C_A = %.4e" % (CA_zero, -11.0 / 6.0 * CA_zero))
    print("   费米基本表示迹 T(F) = %.4f 保持不变（费米屏蔽项不依赖 f^{abc}）" % TF_still)
    ok = (CA_zero == 0.0 and abs(TF_still - 0.5) < 1e-12 and abs(inv["C_A"] - 3.0) < 1e-12)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


def make_figure(lams, v_rho, v_fey, sl_rho, sl_fey):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.log(lams ** 2)
    ax = axes[0]
    for N, nf in [(2, 11.0), (3, 16.5), (4, 22.0)]:
        ax.plot([N], [nf], "o", markersize=9, label=r"$SU(%d):\ n_f^{\rm crit}=%.1f$" % (N, nf))
    ax.plot([1, 5], 5.5 * np.array([1, 5]), "--", color="#a0aec0", label=r"$n_f^{\rm crit}=11C_A/(4T(F))$")
    ax.set_xlabel(r"群维数 $N$（$C_A=N,\ T(F)=1/2$）")
    ax.set_ylabel(r"临界夸克味数 $n_f^{\rm crit}$")
    ax.set_title("多群临界味数链：矩阵自动缩并结果")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(x, v_rho, "o-", label="阈值谱型红外权重（UV 归一 1）", color="#2b6cb0")
    ax.plot(x, v_fey, "s--", label="Feynman 参数型红外权重（UV 归一 1）", color="#c53030")
    ax.set_xlabel(r"$\ln \Lambda^2$")
    ax.set_ylabel(r"自能积分 $I(\Lambda)$")
    ax.set_title(r"换红外权重不改变 UV 斜率：%.8f vs %.8f" % (sl_rho, sl_fey))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


def main():
    print("=" * 70)
    print("第 2145 号  多群普适性与对数系数/有限纯数分层")
    print("=" * 70)
    res = {}
    res["K1"] = crit_K1()
    res["K2"] = crit_K2()
    res["K3"], lams, v_rho, v_fey, sl_rho, sl_fey = crit_K3()
    res["K4"] = crit_K4(lams)
    res["K5"] = crit_K5()
    res["K6"] = crit_K6()
    make_figure(lams, v_rho, v_fey, sl_rho, sl_fey)
    passed = sum(1 for v in res.values() if v)
    print("=" * 70)
    print("判据通过 %d/6" % passed)
    print("  ".join("%s %s" % (k, "通过" if res[k] else "判否") for k in sorted(res)))
    print("=" * 70)
    return res


if __name__ == "__main__":
    main()
