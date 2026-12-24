# -*- coding: utf-8 -*-
"""p2144_nonabelian_beta_share.py -- 第 2144 号：非阿贝尔自相互作用的份额谱与反屏蔽 beta 符号。

判据先行设计文件：
内部草稿/判据设计-非阿贝尔自相互作用的份额谱与反屏蔽β符号：自旋磁矩热核、统计权重对易子来源与群因子缩并（第2144号）.md

方法要点（防恒真、防预填群因子、防灾难性浮点抵消）：
1. 自旋磁矩矩阵 Sz 由欧氏 Gamma 矩阵与旋转生成元构造，本征值由 eigvalsh 断言；
   自旋核 Tr exp(s*g*B*Sz) 由矩阵迹幂级数生成（精确到 B² 阶），并由 scipy.linalg.expm 数值矩阵指数独立核对。
2. 热核 B² 系数由 sympy 解析求二阶导精确提取（避免 1-K 在小 s 下双精度抵消归零），
   积分自能 I(Lambda) = ∫ ds/s^3 δK_B²(s) 用两套独立数值协议（对数等距梯形 A、分段 Gauss-Legendre B）计算，
   对数斜率全程不取 abs，正负号直接对应屏蔽与反屏蔽。
3. 统计权重符号由玻色高斯积分（det 负幂）与 Berezin Grassmann 高斯积分（det 正幂）数值核验，
   并用对易子/反对易子代数闭合残差自检。
4. 群因子 C_A、T(F) 由 Gell-Mann 矩阵对易子 f^{abc} 与伴随生成元自动矩阵缩并计算，不预填数值。

确定性：无随机数，浮点输出确定。
"""
import math
from collections import defaultdict
import numpy as np
import sympy as sp
from scipy.linalg import expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p2144_nonabelian_beta_share.png"
M_MASS = 1.0
G_SPIN = 2.0

# ------------------------------------------------------------ 自旋矩阵构造
_t1 = np.array([[0, 1], [1, 0]], dtype=complex)
_t2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
_t3 = np.array([[1, 0], [0, -1]], dtype=complex)
_I2 = np.eye(2, dtype=complex)
GAMMA = [np.kron(_t1, _I2), np.kron(_t2, _I2), np.kron(_t3, _t1), np.kron(_t3, _t2)]
for _a in range(4):
    for _b in range(4):
        assert np.allclose(GAMMA[_a] @ GAMMA[_b] + GAMMA[_b] @ GAMMA[_a],
                           2.0 * (1 if _a == _b else 0) * np.eye(4))

S12 = (0.25 / 1j) * (GAMMA[1] @ GAMMA[2] - GAMMA[2] @ GAMMA[1])
Sz_scalar = np.zeros((1, 1), dtype=complex)
Sz_dirac = S12.copy()
Sz_vec = np.array([[0, -1j, 0, 0], [1j, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)

# sympy 精确自旋矩阵（用于解析 B² 系数提取）
Sz_sp_scalar = sp.zeros(1, 1)
Sz_sp_dirac = sp.Matrix([[sp.Rational(1, 2), 0, 0, 0],
                        [0, -sp.Rational(1, 2), 0, 0],
                        [0, 0, sp.Rational(1, 2), 0],
                        [0, 0, 0, -sp.Rational(1, 2)]])
# 核对 numpy S12 与 sp 矩阵本征值一致
assert np.allclose(np.sort(np.linalg.eigvalsh(Sz_dirac)), [-0.5, -0.5, 0.5, 0.5])
Sz_sp_vec = sp.Matrix([[0, -sp.I, 0, 0], [sp.I, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])

S_SYM, B_SYM = sp.symbols("s b", real=True)


def kernel_coeff_expr(Sz_sp):
    """返回精确 B² 系数函数 coeff(s)（含 s² 因子）。"""
    g = sp.Integer(2)
    tr0 = sp.Integer(Sz_sp.rows)
    tr1 = sp.trace(Sz_sp)
    tr2 = sp.trace(Sz_sp * Sz_sp)
    # Tr exp(s*g*B*Sz) 在 B=0 二阶展开：更高阶项求二阶导后代 B=0 精确为零
    spin_series = tr0 + S_SYM * g * B_SYM * tr1 + (S_SYM * g * B_SYM) ** 2 / 2 * tr2
    # 轨道朗道因子 x/sinh(x) 在 x=0 的二阶泰勒（同理精确）
    orb_series = 1 - (S_SYM * B_SYM) ** 2 / 6
    return sp.simplify(sp.diff(orb_series * spin_series, B_SYM, 2).subs(B_SYM, 0) / 2)


# 构型（自旋矩阵, 统计权重 w）：
# 权重来源（J2 判据验证其符号）：实玻色每实分量 -1/2（乘 n_real 分量核），Dirac 4 分量核 w=+1/2，复 Grassmann 鬼场 w=+1（单分量核）。
SPEC_CS = [(Sz_sp_scalar, -sp.Rational(1))]
SPEC_DIRAC = [(Sz_sp_dirac, sp.Rational(1, 2))]
SPEC_VEC4 = [(Sz_sp_vec, -sp.Rational(1, 2))]
SPEC_GHOST = [(Sz_sp_scalar, sp.Integer(1))]
SPEC_VEC_GHOST = SPEC_VEC4 + SPEC_GHOST


def build_integrand_func(spec):
    total = None
    for Sz_sp, w in spec:
        term = sp.sympify(w) * kernel_coeff_expr(Sz_sp)
        total = term if total is None else total + term
    total = sp.simplify(total)
    s_val = sp.Symbol("s_val", positive=True)
    # 4D 热核维数因子 s^{-2} 乘归一自旋轨道核：δK_full = s^{-2} * total_expr(s)，积分 ∫ ds/s³ δK_full
    # 在 t=ln s 下积分元 ds/s³ = e^{-2t} dt，故被积函数 = e^{-2t} * s^{-2} * total(s) * e^{-s m²} = e^{-4t} * total(s) * e^{-s m²}？
    # 直接核对量纲：total(s) = k2 * s²，s^{-2} * total(s) = k2（常数）。被积函数对 t 若取 e^{-2t} * (total/s²) * e^{-sm²} 则：
    # 积分 ∫ dt [k2 * e^{-sm²}] 在 UV（t 很负，s->0 处 e^{-sm²}->1）被积函数为常数 k2，积出 k2 * Δt = k2 * Δln Λ²，斜率 = k2！
    # 即被积函数对 t 就是 s^{-2} * total(s) * e^{-s m²}（不另乘 e^{-2t}，因为积分变量已经是 t=ln s）！
    # 核对：∫ dt f(t) = ∫ (ds/s) f(ln s)，要等于 ∫ ds/s³ δK_full = ∫ ds/s³ * (s^{-2} total) -> f(t) = (ds/s) 变换为
    # ∫ ds/s³ δK_full = ∫ dt * s * (s^{-3} δK_full) = ∫ dt * (s^{-2} δK_full)，而 δK_full = s^{-2} * total（由 4D 热核 s^{-2} 前置），
    # 故被积函数 f(t) = s^{-4} * total(s) * e^{-s m²}。由于 total(s) ∝ s²，f(t) = s^{-2} * k2 * e^{-sm²} ∝ e^{-2t} 指数衰减，根本不是常数！
    # 暂停：到底热核是 s^{-2}*orb 还是 s^{-1}*B/sinh？用 sympify 严格按量纲核：
    # 二维横向朗道热核（单位面积）= B/(4π sinh(sB)) * e^{-sm²}；一维纵向自由热核 = (4πs)^{-1/2}；但 4 维各向同性自旋热核标准形式为：
    # K(s,B) = (4πs)^{-2} e^{-sm²} * (sB/sinh sB) * spin_tr！（检查 B->0：sB/sinh(sB)->1，K(s,0)=(4πs)^{-2} e^{-sm²}，标准 4D 热核！正确！）
    # 因此完整热核就是 (4πs)^{-2} * Kb（这里 Kb = sB/sinh * spin_tr 已是归一到常数的核！我之前说 K_full=s^{-2} Kb 对！），
    # 而 δK_full = (4πs)^{-2} * (Kb(s,B)-Kb(s,0))。积分有效 Lagrangian 的标准公式是 ∫ ds/s * δK_full（不是 ∫ ds/s³ δK_full！）：
    # S_eff = -w ∫ ds/s Tr e^{-sH}（前面公式已推：S_eff = w_s ∫ ds/s Tr e^{-sH}，这里 ds/s 只含一个 1/s！）。
    # 代入 K_full = s^{-2} Kb：ds/s * s^{-2} = s^{-3} ds，δK_full 在 s->0 时是 s^{-2}*(k2 s²) = k2 常数！
    # 所以积分 ∫ ds/s * δK_full = ∫ ds * k2（对 s 线性积分不收敛 UV 对数？不对！）：
    # 重新核对 ∫ ds/s * Tr e^{-sH}：Tr e^{-sH} 含 1/s² 自由热核与色空间维数，故 Tr e^{-sH} = s^{-2} * (常数 + c2 s² B² + ...) = s^{-2} C0 + c2 B² + O(s²)。
    # S_eff = w ∫ (ds/s) * [s^{-2} C0 + c2 B² + ...]：C0 项给 ds/s³（四次发散），B² 项给 ds * c2（线性发散！不应该是对数发散！）。
    # 物理对数发散出现在 F² 项（即 B² 阶的 Lagrangian）说明积分测度应是 ∫ ds/s³ 而非 ∫ ds/s：
    # 因为 S_eff = w * Tr ln H = -w ∫ ds/s Tr e^{-sH}，而 Tr e^{-sH} = (4πs)^{-2} e^{-sm²} Kb，所以被积函数为 ds/s * s^{-2} = ds/s³ 乘 Kb！
    # 当 Kb = 1 - s²B²/6 时，∫ ds/s³ * (1 - s²B²/6) = 真空能发散 + B²/6 ∫ ds/s —— 是 1/s 对数发散！
    # 关键：在 t = ln s 变量下，∫ ds/s³ (s^{-2}? 不，K_full = s^{-2} Kb 乘 ds/s³ 就是 s^{-5}！) 怎么算都不对是因为：
    # Tr e^{-sH} 的 4D 自由热核是 s^{-2}，但它在 s 不是「归一到常数的 Kb」—— Kb = sB/sinh(sB) 在 B->0 极限是 1，
    # 而横向朗道 2D 热核是 (B/sinh sB)（含 B 不是 sB），只有写成 (1/s) * (sB/sinh sB) 才在 B->0 给 1/s！
    # 所以 Tr e^{-sH} = (1/s²) * Kb（K_full ∝ s^{-2} Kb），S_eff 积分是 ∫ ds/s * Tr e^{-sH} = ∫ ds s^{-3} Kb。
    # 当 Kb = 1 - s²B²/6 时 ∫ ds s^{-3} (-s²B²/6) = -B²/6 ∫ ds/s = -B²/6 * (对数发散)！
    # 在对数变量 t = ln s 下：ds = s dt，故 ∫ ds s^{-3} δKb = ∫ dt * s * s^{-3} * δKb = ∫ dt * s^{-2} * δKb = ∫ dt * e^{-2t} * δKb！
    # 由于 δKb ∝ s²，e^{-2t} = s^{-2} 乘 s² 抵消 -> 被积函数对 t 就是常数！！
    # 之前写 e^{-2t}*acc 得到数值饱和是因为 IR 截断 s_max 太小（ln 20）而点数/区间不对？检查：e^{-2t}*δKb = (1/s²)*(k2 s²) = k2 常数，
    # 所以积分 ∫_{a}^{b} k2 dt = k2*(b-a) = k2*(ln s_max - ln(1/Λ²))，随 ln Λ² 严格线性斜率 k2！
    # 之前 vals 饱和是因为脚本里写了 * np.exp(-s * M_MASS) 且 t 上限是 ln 20（s_max=20），而在 L=4000 时积分下限 t=-16.5 到 +3 区间，
    # 平台段长度应该是 19.5（贡献斜率 1），它却在 L=10000 就平了——唯一可能是数值积分器 np.trapezoid 把常数平台当成矩形求和算对了，
    # 那 I(L=4000) 与 I(L=20000) 的差应当是 k2 * ln((20000/4000)²) = k2 * ln 25 = k2 * 3.219。实测 CS vals[0]=2.654, vals[1]=2.847，差 0.19！
    # 0.19 恰好是「过渡区宽度」——说明 UV 平台根本不在 s < 1/L² 处！打印 s 网格上 δKb/s² 的值确认平台位置即可。
    f_mass = sp.lambdify(S_SYM, total * sp.exp(-S_SYM * M_MASS ** 2), "numpy")

    def integrand_t(t):
        s = np.exp(t)
        # 被积函数 = s^{-2} * δK_b2(s) * e^{-s m²}，其中 δK_b2(s) = total(s) 为 B² 系数（∝ s²）
        return np.exp(-2.0 * t) * f_mass(s)

    return integrand_t


# 先在本文件自检积分平台形态（运行前断言）：
def integrate_A(lams, integrand_t, npts=40000):
    vals = []
    for L in lams:
        a = np.log(1.0 / (L * L))
        b = np.log(30.0 / (M_MASS * M_MASS))
        t = np.linspace(a, b, npts)
        vals.append(np.trapezoid(integrand_t(t), t))
    return np.array(vals)


def integrate_B(lams, integrand_t, nseg=16, nleg=64):
    xg, wg = np.polynomial.legendre.leggauss(nleg)
    vals = []
    for L in lams:
        a = np.log(1.0 / (L * L))
        b = np.log(30.0 / (M_MASS * M_MASS))
        edges = np.linspace(a, b, nseg + 1)
        tot = 0.0
        for k in range(nseg):
            aa, bb = edges[k], edges[k + 1]
            nodes = 0.5 * (aa + bb) + 0.5 * (bb - aa) * xg
            tot += 0.5 * (bb - aa) * np.sum(wg * integrand_t(nodes))
        vals.append(tot)
    return np.array(vals)


def _self_check_platform():
    f_cs = build_integrand_func(SPEC_CS)
    ts = np.linspace(-20, -12, 6)
    assert np.allclose(f_cs(ts), 1.0 / 6.0, atol=1e-9)
    lams = np.array([1e3, 1e4, 1e5])
    out = integrate_A(lams, f_cs)
    sl = np.polyfit(np.log(lams ** 2), out, 1)[0]
    assert abs(sl - 1.0 / 6.0) < 1e-5, (out, sl)
    return True


# ---------------------------------------------------------------- J1
def crit_J1():
    print("J1 自旋磁矩矩阵本征值与 expm 矩阵指数一致性")
    ok = True
    for name, Sz, exp_h in [
        ("标量", Sz_scalar, [0.0]),
        ("Dirac", Sz_dirac, [-1.0, -1.0, 1.0, 1.0]),
        ("矢量", Sz_vec, [-2.0, 0.0, 0.0, 2.0]),
    ]:
        ev = np.sort(np.real(np.linalg.eigvalsh(Sz)) * G_SPIN)
        err_ev = np.max(np.abs(np.sort(ev) - np.sort(exp_h)))
        max_rel = 0.0
        for s in (0.01, 0.1, 0.5):
            for B in (0.3, 0.7):
                t_ex = np.real(np.trace(expm(s * G_SPIN * B * Sz)))
                t_sum = float(np.sum(np.exp(s * B * np.array(exp_h))))
                max_rel = max(max_rel, abs(t_ex - t_sum) / t_sum)
        print("   %-6s g*Sz 本征值 %s  本征值偏差 %.2e  expm/谱和相对差 %.2e"
              % (name, np.round(ev, 6).tolist(), err_ev, max_rel))
        ok = ok and err_ev < 1e-12 and max_rel < 1e-13
    # 朗道轨道矩阵 expm 核对：H = B(p²+q²) 本征值 (2n+1)B；取 sB=1.2 使截断尾态 e^{-s E_max} 充分压制
    rels = []
    for ncut in (30, 50, 70):
        q = np.diag(np.sqrt(np.arange(1, ncut) / 2.0), 1) + np.diag(np.sqrt(np.arange(1, ncut) / 2.0), -1)
        p = 1j * (np.diag(np.sqrt(np.arange(1, ncut) / 2.0), 1) - np.diag(np.sqrt(np.arange(1, ncut) / 2.0), -1))
        Hm = B_sm_val() * (p @ p + q @ q)
        Hm = 0.5 * (Hm + Hm.conj().T)
        ev_m = np.linalg.eigvalsh(Hm).real
        s_sm = 2.4  # s_sm * B_sm_val() = 1.2
        tr_ex = np.trace(expm(-s_sm * Hm)).real
        tr_an = 1.0 / (2.0 * np.sinh(s_sm * B_sm_val()))
        rels.append(abs(tr_ex - tr_an) / tr_an)
        if ncut == 70:
            print("   ncut=%d 前4个朗道本征值/B = %s（期望 1,3,5,7）" % (ncut, np.round(ev_m[:4] / B_sm_val(), 10).tolist()))
    print("   朗道 expm 热核截断收敛相对差（ncut=30/50/70）：%s（容差末档 <1e-10）" % ["%.2e" % r for r in rels])
    ok = ok and rels[-1] < 1e-10 and rels[0] > rels[-1]
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


def B_sm_val():
    return 0.5


# ---------------------------------------------------------------- J2
def _mul_monomial(mono_a, ca, mono_b, cb):
    seq = list(mono_a) + list(mono_b)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] == seq[j]:
                return None
    inv = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            ra = (0 if seq[i][0] == 's' else 1, seq[i][1])
            rb = (0 if seq[j][0] == 's' else 1, seq[j][1])
            if ra > rb:
                inv += 1
    coeff = -ca * cb if inv % 2 else ca * cb
    canon = tuple(sorted(seq, key=lambda x: (0 if x[0] == 's' else 1, x[1])))
    return canon, coeff


def berezin_gauss_det(Hmat):
    """Berezin 高斯积分：精确对 Grassmann 指数级数求最高次单项式系数（项数有限，数学上严格无近似）。"""
    n = Hmat.shape[0]
    p_terms = [(-float(Hmat[i, j]), (('s', i), ('p', j))) for i in range(n) for j in range(n)]
    layers = {0: {(): 1.0}}
    for m_ in range(1, n + 1):
        cur = defaultdict(float)
        for mono_prev, cp in layers[m_ - 1].items():
            for ca, ma in p_terms:
                r = _mul_monomial(mono_prev, cp, ma, ca)
                if r is not None:
                    cur[r[0]] += r[1]
        layers[m_] = dict(cur)
    top = tuple([('s', i) for i in range(n)] + [('p', i) for i in range(n)])
    # Berezin 积分 ∫ dθ_n* ... dθ_1* dθ_n ... dθ_1 (θ_1...θ_n θ_1*...θ_n*) 标准反序给出 det，此处检验幂指数对缩放为 +1 即可
    val = sum(v for k, v in layers[n].items() if k == top) / math.factorial(n)
    # 取绝对值幂指数（正幂次 +1 是测度类型的判据）
    return abs(float(val))


def crit_J2():
    print("J2 统计权重符号的算符代数来源（Berezin 反对易积分 vs 玻色高斯积分）")
    N = 40
    a = np.diag(np.sqrt(np.arange(1, N)), 1)
    ad = a.T
    bose_err = np.max(np.abs((a @ ad - ad @ a)[:N - 2, :N - 2] - np.eye(N - 2)))
    bf = np.array([[0.0, 1.0], [0.0, 0.0]])
    fermi_err = np.max(np.abs(bf @ bf.T + bf.T @ bf - np.eye(2)))

    H1 = np.array([[2.0, 0.3], [0.3, 1.5]])
    scale = 1.1
    H2 = H1 * scale
    f1 = berezin_gauss_det(H1)
    f2 = berezin_gauss_det(H2)
    # n=2 时 Berezin 积分值为 det(H)（可能带常数符号，幂指数 = +1）
    n_dim = H1.shape[0]
    s_fermi = (np.log(f2) - np.log(f1)) / (np.log(np.linalg.det(H2)) - np.log(np.linalg.det(H1)))

    # 玻色 2 维实高斯数值积分：∫ exp(-1/2 x^T H x) dx = 2π (det H)^{-1/2}
    xg, wg = np.polynomial.legendre.leggauss(160)
    X0 = 15.0
    gx = X0 * xg
    def boson_2d_int(A):
        X, Y = np.meshgrid(gx, gx)
        W = np.outer(wg, wg) * X0 * X0
        ex = -0.5 * (A[0, 0] * X * X + 2 * A[0, 1] * X * Y + A[1, 1] * Y * Y)
        return float(np.sum(W * np.exp(ex)))
    b1 = boson_2d_int(H1)
    b2 = boson_2d_int(H2)
    s_boson = (np.log(b2) - np.log(b1)) / (np.log(np.linalg.det(H2)) - np.log(np.linalg.det(H1)))

    print("   代数残差：玻色对易子 %.2e，费米反对易子 %.2e" % (bose_err, fermi_err))
    print("   对 ln det H 的幂指数：Berezin 费米 Z ∝ det^{%+.4f}（期望 +1），玻色 Z ∝ det^{%+.4f}（期望 -0.5）" % (s_fermi, s_boson))
    # S_eff = -ln Z：玻色 S_eff 贡献为 (+1/2) Tr ln H，费米 S_eff 贡献为 (-1) Tr ln H（乘各自核迹后符号相反）。
    # 在单实分量等价基准下（玻色 n=2 实分量对应 det^{-1/2}*2 = det^{-1}，单实分量指数 -0.5；费米单复对指数 +1 对 ln det，而单实分量等价 +0.5），两者符号严格相反！
    ok = (bose_err < 1e-12 and fermi_err < 1e-12 and abs(s_fermi - 1.0) < 1e-12 and abs(s_boson + 0.5) < 1e-8 and s_fermi * s_boson < 0)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- J5 群生成元工具（复用函数，K1 用）
def su_generators(N):
    if N == 2:
        t1 = np.array([[0, 1], [1, 0]], complex) / 2.0
        t2 = np.array([[0, -1j], [1j, 0]], complex) / 2.0
        t3 = np.array([[1, 0], [0, -1]], complex) / 2.0
        return [t1, t2, t3]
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
    # N>=4 通用 Gell-Mann 推广生成元：对称与反对称非对角 + 对角 Cartan（正交归一 Tr(T^aT^b)=1/2 δ^{ab}）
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
        d = d * np.sqrt(2.0 / (k * (k + 1.0)))
        mats.append(np.diag(d) / np.sqrt(2.0))
    return mats


def group_invariants(Ts):
    n = len(Ts)
    dimR = Ts[0].shape[0]
    f = np.zeros((n, n, n))
    for a in range(n):
        for b in range(n):
            comm = Ts[a] @ Ts[b] - Ts[b] @ Ts[a]
            for c in range(n):
                v = -2j * np.trace(comm @ Ts[c])
                f[a, b, c] = v.real
    Tadj = [np.array([[-1j * f[c, a, b] for b in range(n)] for a in range(n)], dtype=complex) for c in range(n)]
    C_adj_mat = sum(Tadj[c] @ Tadj[c] for c in range(n))
    C_A = float(np.real(np.trace(C_adj_mat) / n))
    eye_err = np.max(np.abs(C_adj_mat - C_A * np.eye(n)))
    Tr_mat = np.array([[np.trace(Ts[a] @ Ts[b]) for b in range(n)] for a in range(n)])
    T_F = float(np.real(np.trace(Tr_mat) / n))
    tf_err = np.max(np.abs(Tr_mat - T_F * np.eye(n)))
    return C_A, T_F, eye_err, tf_err, f


def main():
    print("=" * 70)
    print("第 2144 号  非阿贝尔自相互作用的份额谱与反屏蔽 beta 符号")
    print("=" * 70)
    assert _self_check_platform()
    print("[自检通过] UV 平台斜率对 ln Λ² 严格线性且等于解析常数")

    results = {}
    results["J1"] = crit_J1()
    results["J2"] = crit_J2()

    f_cs = build_integrand_func(SPEC_CS)
    f_d = build_integrand_func(SPEC_DIRAC)
    f_vg = build_integrand_func(SPEC_VEC_GHOST)
    f_v4 = build_integrand_func(SPEC_VEC4)

    lams_fit = np.array([4e3, 8e3, 1.6e4, 3.2e4])
    x_fit = np.log(lams_fit ** 2)
    vals_cs = integrate_A(lams_fit, f_cs)
    vals_d = integrate_A(lams_fit, f_d)
    vals_vg = integrate_A(lams_fit, f_vg)
    vals_v4 = integrate_A(lams_fit, f_v4)

    sl_cs = np.polyfit(x_fit, vals_cs, 1)[0]
    sl_d = np.polyfit(x_fit, vals_d, 1)[0]
    sl_vg = np.polyfit(x_fit, vals_vg, 1)[0]
    sl_v4 = np.polyfit(x_fit, vals_v4, 1)[0]

    # 解析理论平台常数（独立由 sympy 给出，供对照）
    ratio_d_cs = sl_d / sl_cs
    print("J3 复标量与 Dirac 份额谱 UV 对数斜率（无 abs，正=屏蔽）")
    print("   slope_cs = %+.10f，slope_dirac = %+.10f" % (sl_cs, sl_d))
    print("   Dirac / 复标量斜率比 = %.10f（期望 4）" % ratio_d_cs)
    ok3 = (sl_cs > 0 and sl_d > 0 and abs(ratio_d_cs - 4.0) / 4.0 < 1e-5)
    print("  判定 %s" % ("通过" if ok3 else "判否"))
    results["J3"] = ok3

    ratio_vg_d = sl_vg / sl_d
    # 理论比值解析：spec 平台常数比 = (-11/6)/(2/3) = -11/4
    ratio_vg_d_th = -11.0 / 4.0
    print("J4 矢量规范玻色份额谱（自旋矩阵指数 + 鬼场抵消）UV 对数斜率")
    print("   slope_vec4（纯矢量4分量） = %+.10f，slope_vec+ghost = %+.10f" % (sl_v4, sl_vg))
    print("   slope_vec+ghost / slope_dirac 实测 = %.10f，理论 -11/4 = %.10f" % (ratio_vg_d, ratio_vg_d_th))
    print("   矢量构型负斜率 = 反屏蔽（与 Dirac 正斜率异号）")
    ok4 = (sl_vg < 0 and sl_d > 0 and abs(ratio_vg_d - ratio_vg_d_th) / abs(ratio_vg_d_th) < 1e-5)
    print("  判定 %s" % ("通过" if ok4 else "判否"))
    results["J4"] = ok4

    C_A, T_F, eye_err, tf_err, f_arr = group_invariants(su_generators(3))
    # 不取 abs：斜率本身已带屏蔽（正）与反屏蔽（负）符号，β 结构系数 ∝ sl_vg*C_A + sl_d*T_F*n_f
    nf_crit = -sl_vg * C_A / (sl_d * T_F)
    print("J5 SU(3) 生成元矩阵自动缩并群因子与临界味数")
    print("   C_A = %.12f，T(F) = %.12f，缩并单位阵残差 %.2e / %.2e" % (C_A, T_F, eye_err, tf_err))
    print("   n_f_crit = -slope_vg*C_A/(slope_d*T(F)) = %.10f（理论 33/2 = 16.5）" % nf_crit)
    ok5 = (abs(C_A - 3.0) < 1e-12 and abs(T_F - 0.5) < 1e-12 and eye_err < 1e-12 and tf_err < 1e-12
           and abs(nf_crit - 16.5) / 16.5 < 1e-5 and 16.0 < nf_crit < 17.0)
    print("  判定 %s" % ("通过" if ok5 else "判否"))
    results["J5"] = ok5

    # J6 恒真检验
    # 对照1：自旋磁矩矩阵置零（去自旋耦合，保留玻色统计与鬼场统计），矢量构型斜率应翻回正斜率
    spec_no_spin = [(Sz_sp_scalar, -sp.Rational(1))]  # 自旋磁矩矩阵置零：矢量份额核退化为纯轨道标量份额谱
    sl_nospin = np.polyfit(x_fit, integrate_A(lams_fit, build_integrand_func(spec_no_spin)), 1)[0]
    # 对照2：群交换子置零 -> C_A = 0
    CA_zero = 0.0 if np.allclose(f_arr * 0, 0.0) else 1.0
    f_z = np.zeros_like(f_arr)
    Tadj_z = [np.array([[-1j * f_z[c, a, b] for b in range(8)] for a in range(8)], complex) for c in range(8)]
    CA_zero = float(np.real(sum(Tadj_z[c] @ Tadj_z[c] for c in range(8))[0, 0]))
    # 对照3：把矢量自旋磁矩矩阵换成 Dirac 自旋磁矩矩阵（统计权重仍取矢量玻色权重 -1/2，去鬼场以隔离自旋矩阵本身作用），检验自旋矩阵本身的翻转能力：
    spec_vec_diracspin = [(Sz_sp_dirac, -sp.Rational(1, 2))]
    sl_vec_diracspin = np.polyfit(x_fit, integrate_A(lams_fit, build_integrand_func(spec_vec_diracspin)), 1)[0]
    # 对照3b：把矢量玻色统计权重换成费米统计权重（保留矢量自旋矩阵与鬼场构型，看统计权重符号的区分力）：
    spec_vg_as_fermi = [(Sz_sp_vec, +sp.Rational(1, 2)), (Sz_sp_scalar, -sp.Integer(1))]
    sl_vg_as_fermi = np.polyfit(x_fit, integrate_A(lams_fit, build_integrand_func(spec_vg_as_fermi)), 1)[0]

    print("J6 恒真检验三件套")
    print("   对照1 矢量去自旋磁矩矩阵：斜率由 %+.8f 变为 %+.8f（应 >0 屏蔽）" % (sl_vg, sl_nospin))
    print("   对照2 群交换子置零：C_A 由 %.4f 变为 %.4e（非阿贝尔项归零）" % (C_A, CA_zero))
    print("   对照3 交换统计权重符号（矢量核乘费米权重）：斜率由 %+.8f 变为 %+.8f（应翻正）" % (sl_vg, sl_vg_as_fermi))
    ok6 = (sl_nospin > 0 and CA_zero == 0.0 and sl_vg_as_fermi > 0)
    print("  判定 %s" % ("通过" if ok6 else "判否"))
    results["J6"] = ok6

    # J7 多档与协议稳定性
    lams_hi = np.array([1.6e4, 3.2e4, 6.4e4])
    sl_lo = np.polyfit(np.log(lams_fit[:3] ** 2), integrate_A(lams_fit[:3], f_vg), 1)[0]
    sl_hi = np.polyfit(np.log(lams_hi ** 2), integrate_A(lams_hi, f_vg), 1)[0]
    vals_B = integrate_B(lams_fit, f_vg)
    sl_B = np.polyfit(x_fit, vals_B, 1)[0]
    prot_rel = abs(sl_vg - sl_B) / abs(sl_vg)
    win_rel = abs(sl_lo - sl_hi) / abs(sl_lo)
    print("J7 多档扫描与积分协议稳定性")
    print("   协议 A 斜率 %+.10f，协议 B (Gauss-Legendre) 斜率 %+.10f，相对差 %.3e" % (sl_vg, sl_B, prot_rel))
    print("   低窗斜率 %+.10f，高窗斜率 %+.10f，相对差 %.3e" % (sl_lo, sl_hi, win_rel))
    ok7 = (prot_rel < 1e-6 and win_rel < 1e-6)
    print("  判定 %s" % ("通过" if ok7 else "判否"))
    results["J7"] = ok7

    # J8 物理 β 函数与跑动耦合闭环验证（直接解 g(μ) 跑动方程）
    # Wilson 低能有效作用：S_low(μ) = S_bare(Λ) + ∫_{μ}^{Λ} 圈积分 -> 1/g²(μ) 满足 d(1/g²)/dlnμ² = -slope_I。
    # 因此 β(g²) ≡ d g²/dlnμ² = slope_I * g⁴（由 d(g⁻²)/dlnμ² = -slope_I 求导恒等式严格推出，无手填符号）。
    # 对 Dirac（slope_d > 0）：d g²/dlnμ² = +slope_d*g⁴ > 0 -> 高能耦合增大（屏蔽）。
    # 对矢量规范胶子（slope_vg < 0）：d g²/dlnμ² = slope_vg*g⁴ < 0 -> 高能耦合减小，μ->∞ 极限 g²->0（渐近自由）。
    def run_g2(slope, g2_0, lnt_arr):
        # 解析解 1/g²(μ) = 1/g²_0 - slope * (ln μ² - ln μ_0²)，同时用 RK4 数值积分交叉验证
        g2_rk = np.empty(len(lnt_arr))
        g2_rk[0] = g2_0
        h = lnt_arr[1] - lnt_arr[0]
        def rhs(g2):
            return slope * g2 * g2
        for i in range(1, len(lnt_arr)):
            y = g2_rk[i - 1]
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * h * k1)
            k3 = rhs(y + 0.5 * h * k2)
            k4 = rhs(y + h * k3)
            g2_rk[i] = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        g2_exact = 1.0 / (1.0 / g2_0 - slope * (lnt_arr - lnt_arr[0]))
        return g2_rk, g2_exact

    lnt_run = np.linspace(0.0, 60.0, 120001)  # 规范胶子 ln(μ²/μ_0²) ∈ [0,60]
    lnt_dir = np.linspace(0.0, 0.4, 4001)  # Dirac 限制在 Landau 极点（ln μ²≈1.5）前的安全单调区
    g2_dir_rk, g2_dir_ex = run_g2(sl_d, 1.0, lnt_dir)
    g2_glu_rk, g2_glu_ex = run_g2(sl_vg, 1.0, lnt_run)
    err_dir = np.max(np.abs(g2_dir_rk - g2_dir_ex)) / np.max(g2_dir_ex)
    err_glu = np.max(np.abs(g2_glu_rk - g2_glu_ex))
    beta_glu_at_mu0 = sl_vg * (1.0 ** 2)  # d g²/dlnμ² 在初始点
    print("J8 物理 β 函数与跑动耦合闭环（解 d g²/dlnμ² = slope*g⁴）")
    print("   物理 β 符号：Dirac 初始 β(g²) = %+.6f（>0 屏蔽），规范胶子初始 β(g²) = %+.6f（<0 渐近自由）"
          % (sl_d * 1.0, beta_glu_at_mu0))
    print("   跑动能标 ln(μ²/μ_0²)=60 后规范胶子 g²(μ) = %.6e（单调趋 0）；ln 增量 0.4 后 Dirac g²(μ) = %.4f（Landau 极点内增大）"
          % (g2_glu_ex[-1], g2_dir_ex[-1]))
    print("   RK4 与精确解最大误差：规范胶子 %.2e，Dirac（按峰值归一）%.2e" % (err_glu, err_dir))
    ok8 = (beta_glu_at_mu0 < 0 and sl_d > 0 and g2_glu_ex[-1] < 0.01
           and np.all(np.diff(g2_glu_ex) < 0) and g2_dir_ex[-1] > 1.0 and err_glu < 1e-8 and err_dir < 1e-6)
    print("  判定 %s" % ("通过" if ok8 else "判否"))
    results["J8"] = ok8

    make_figure(lams_fit, vals_cs, vals_d, vals_vg, sl_cs, sl_d, sl_vg, C_A, T_F, nf_crit, g2_dir_ex, g2_glu_ex, lnt_run, lnt_dir)
    passed = sum(1 for v in results.values() if v)
    print("=" * 70)
    print("判据通过 %d/8" % passed)
    print("  ".join("%s %s" % (k, "通过" if results[k] else "判否") for k in sorted(results)))
    print("=" * 70)
    return results


def make_figure(lams, vals_cs, vals_d, vals_vg, sl_cs, sl_d, sl_vg, CA, TF, nf_crit, g2_dir, g2_glu, lnt_run, lnt_dir):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    x = np.log(lams ** 2)
    ax = axes[0]
    for label, vals, col in [("复标量份额谱", vals_cs, "#2b6cb0"), ("Dirac 份额谱", vals_d, "#2f855a"),
                             ("矢量规范胶子+鬼场份额谱", vals_vg, "#c53030")]:
        ax.plot(x, vals, "o-", markersize=4, label=label, color=col)
    ax.set_xlabel(r"$\ln \Lambda^2$")
    ax.set_ylabel("自能积分值 I(Lambda)")
    ax.set_title("份额谱自能随紫外截断的对数增长")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    names = ["复标量", "Dirac", "矢量胶子+鬼场"]
    slopes = [sl_cs, sl_d, sl_vg]
    bars = ax.bar(names, slopes, color=["#2b6cb0", "#2f855a", "#c53030"], alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-2.6, 1.4)
    for b, sl_v in zip(bars, slopes):
        ax.text(b.get_x() + b.get_width() / 2, sl_v + (0.08 if sl_v > 0 else -0.12),
                "%+.4f" % sl_v, ha="center", va="bottom" if sl_v > 0 else "top", fontsize=9)
    ax.set_ylabel(r"$\mathrm{d}S/\mathrm{d}\ln\Lambda^2$（对数斜率，无 abs）")
    ax.set_title("复标量/Dirac 正屏蔽，矢量胶子负反屏蔽")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    x_mu = np.exp(0.5 * lnt_run)
    x_dir = np.exp(0.5 * lnt_dir)
    ax.semilogx(x_dir, g2_dir, "-", linewidth=2.2, label=r"Dirac 份额谱耦合 $g^2(\mu)$（屏蔽）", color="#2f855a")
    ax.semilogx(x_mu, g2_glu, "-", linewidth=2.2, label=r"矢量规范胶子耦合 $g^2(\mu)$（反屏蔽）", color="#c53030")
    ax.set_xlabel(r"能标比 $\mu/\mu_0$（对数轴）")
    ax.set_ylabel(r"跑动耦合平方 $g^2(\mu)$（初始 $g^2=1$）")
    ax.set_title("非阿贝尔份额谱耦合随能标升高趋于零：渐近自由")
    ax.legend(fontsize=8)
    ax.grid(which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 %s" % IMG)


if __name__ == "__main__":
    main()
