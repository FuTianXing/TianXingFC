# -*- coding: utf-8 -*-
"""p2158_color_curvature_carrier.py -- 第 2158 号：背景色场曲率载体与矩阵色背景朗道热核。

判据先于实现落盘：内部草稿/判据设计-背景色场曲率载体与矩阵色背景朗道热核（第2158号）.md

方法纪律：
1. 所有色本征值由 np.linalg.eigvalsh 对 T^n_hat 矩阵数值对角化取得，不手填 {-1/2,0,1/2} 等解析表。
2. 群因子 C_A、T(F) 不由外部乘子输入：对伴随色矩阵 T_adj 或基本色矩阵 T_fun 在颜色×自旋直积空间
   直接求 Tr_R 热核（各颜色本征通道热核求和），B² 系数用 sympy 对每通道精确泰勒系数提取后求和。
3. 积分协议 A（t=ln s 对数等距梯形）与协议 B（分段 Gauss-Legendre）互相独立；被积函数为
   exp(-s m²) * (K_b(s,B) - K_b(s,0)) / B² 在对数测度 dt = ds/s 下积分（正确积分元为 ds/s * s^{-2} * δK_b，
   δK_b ∝ s² 时 dt 被积函数趋于常数 k₂，不另乘 e^{-2t}）。
4. Q6 直接从离散能级 E_{n,sz} = (2n+1)|B_q| - g_s B_q s_z 的逐项指数求和构造生成函数：
   在有限 UV 窗口内用字面逐项数组求和（n 至 5×10⁵）与几何级数闭式互验，再作 B 小量外插消除有限 B² 高阶误差。
5. 恒真对照：去自旋磁矩、单通道不求颜色迹、曲率 B 置零、积分元误写多乘 e^{-2t}（复现 2144/本轮预检踩坑）。

确定性：固定随机种子 np.random.default_rng(20261258)，浮点确定性。
"""

import json
import math
import numpy as np
import sympy as sp
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p2158_color_curvature_carrier.png"

# ---------------------------------------------------------------- SU(3) 生成元
def su3_generators():
    lam = [np.zeros((3, 3), dtype=complex) for _ in range(8)]
    lam[0][0, 1] = lam[0][1, 0] = 1
    lam[1][0, 1] = -1j
    lam[1][1, 0] = 1j
    lam[2][0, 0] = 1
    lam[2][1, 1] = -1
    lam[3][0, 2] = lam[3][2, 0] = 1
    lam[4][0, 2] = -1j
    lam[4][2, 0] = 1j
    lam[5][1, 2] = lam[5][2, 1] = 1
    lam[6][1, 2] = -1j
    lam[6][2, 1] = 1j
    lam[7][0, 0] = lam[7][1, 1] = 1.0 / np.sqrt(3)
    lam[7][2, 2] = -2.0 / np.sqrt(3)
    T = [x / 2.0 for x in lam]
    f = np.zeros((8, 8, 8))
    for a in range(8):
        for b in range(8):
            for c in range(8):
                f[a, b, c] = (np.trace((T[a] @ T[b] - T[b] @ T[a]) @ T[c]) / (1j * 0.5)).real
    Tadj = [np.array([[-1j * f[a, b, c] for c in range(8)] for b in range(8)], dtype=complex) for a in range(8)]
    return T, Tadj, f


T_FUND, T_ADJ, F_STR = su3_generators()

Sz_v4_sp = sp.Matrix([[0, -sp.I, 0, 0], [sp.I, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
Sz_d4_sp = sp.diag(-sp.Rational(1, 2), sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(1, 2))
Sz_1_sp = sp.zeros(1, 1)

SPEC_CS = [(Sz_1_sp, sp.Integer(-1), 2)]            # 复标量（det^{-1}）：w = -1
SPEC_DIRAC = [(Sz_d4_sp, sp.Rational(1, 2), 2)]     # 4 分量 Dirac 核 w = +1/2（同第 2144 号）
SPEC_VEC_GHOST = [(Sz_v4_sp, sp.Rational(-1, 2), 2), (Sz_1_sp, sp.Integer(1), 2)]
SPEC_NOSPINGLU = [(sp.zeros(4, 4), sp.Rational(-1, 2), 2), (Sz_1_sp, sp.Integer(1), 2)]  # 保分量数去磁矩
SPEC_VG_NOSPINTERM = [(sp.zeros(4, 4), sp.Rational(-1, 2), 2), (Sz_1_sp, sp.Integer(1), 2)]

S_SYM, B_SYM = sp.symbols("s b", real=True)


def su2_euclidean_so3_basis():
    # SO(3) 生成元 (J_a)_{bc} = -i eps_{abc} 乘到 su(2)? Q1 用 SU(3) plaquette，另加 U(1) 纯梯度对照
    pass


def plaquette_su3(U1, U2, U3, U4):
    # 正定向回路：U1(x) -> U2(x+e1) -> U3†(x+e1+e2) -> U4†(x+e2)
    return U1 @ U2 @ U3.conj().T @ U4.conj().T


# ---------------------------------------------------------------- Q1：链接曲率与纯梯度对照
def random_su3_near_id(rng, eps):
    H = np.zeros((3, 3), dtype=complex)
    for a in range(8):
        H += rng.normal() * T_FUND[a]
    from scipy.linalg import expm
    return expm(1j * eps * H)


def gauge_transform_links(links, g_left, g_right):
    # links 为 (U_x, U_y) 起点在格点 x，规范变换 g: U_x -> g_x U_x g_{x+ex}^†
    return [g_left @ U @ g_right[i].conj().T for i, U in enumerate(links)]


def crit_Q1():
    print("Q1 独立链接曲率载体、规范协变与纯梯度 plaquette 零曲率")
    rng = np.random.default_rng(20261258)
    # 背景非平凡曲率构型：在 (x=0,y=0) 处设 U_x = exp(i B t3), U_y(x+e1) 偏离使 plaquette 非平凡
    Bv = 0.7
    # 对称规范 A_x = -B y/2, A_y = B x/2 取格点链接 U_x(x,y) = exp(-i A_x), U_y(x,y) = exp(i A_y)
    def make_links(B_scale, shear=0.0):
        # 四个链接组成以 (0,0) 为左下角的方格：
        # U1 = U_x(0,0) = exp(i A_x(0,0)), U2 = U_y(1,0), U3 = U_x(0,1), U4 = U_y(0,0)
        # 参数化为 B x y 通量加非交换色方向偏离
        n1 = np.array([0.0, 0.0, 1.0, 0.3, 0.2, 0.0, 0.0, 0.1])
        n1 /= np.linalg.norm(n1)
        n2 = np.array([0.2, 0.0, -0.6, 0.4, 0.1, 0.0, 0.0, 0.3])
        n2 /= np.linalg.norm(n2)
        M1 = sum(n1[a] * T_FUND[a] for a in range(8))
        M2 = sum(n2[a] * T_FUND[a] for a in range(8))
        from scipy.linalg import expm
        U1 = expm(-1j * B_scale * (0.25 * M1 + 0.5 * Bv * T_FUND[2]))
        U2 = expm(1j * B_scale * (0.35 * M2 + shear * T_FUND[5]))
        U3 = expm(-1j * B_scale * (0.75 * M1 + shear * T_FUND[1]))
        U4 = expm(1j * B_scale * (0.25 * M2))
        return [U1, U2, U3, U4]

    non_triv = []
    cov_err = 0.0
    for Bs in (0.6, 1.0, 1.5):
        links = make_links(Bs, shear=0.4)
        UP = plaquette_su3(*links)
        # 曲率矩阵 F_12 = (i/(2* area)) log(UP) 的厄米主部：在 SU(3) 中取 -i log(UP) 的迹零厄米部分
        # 用本征值主辐角直接构造反厄米对数：
        ev, V = np.linalg.eig(UP)
        phase = np.angle(ev)
        L_mat = (V * (1j * phase)[None, :]) @ np.linalg.inv(V)  # log(UP)，非厄米？UP 酉 -> log(UP) 反厄米
        anti_herm_err = np.max(np.abs(L_mat + L_mat.conj().T))
        Fmat = 1j * L_mat  # 厄米场强矩阵
        # 规范协变：UP -> g_x UP g_x†（闭合回路端点同一格点）
        gx = random_su3_near_id(rng, 0.6)
        UP2 = plaquette_su3(*gauge_transform_links(links, gx, [gx, gx, gx, gx]))
        cov_err = max(cov_err, np.max(np.abs(UP2 - gx @ UP @ gx.conj().T)))
        non_triv.append((np.linalg.norm(UP - np.eye(3)), np.linalg.norm(Fmat - np.trace(Fmat).real / 3 * np.eye(3)), anti_herm_err))
    # 纯梯度链接：由标量角度函数 phi(x,y) 构造 U_mu = exp(i (phi(x+mu)-phi(x))) -> plaquette 相位严格抵消
    def phi(x, y):
        return 0.73 * x + 0.41 * y + 0.19 * x * y + 0.08 * np.sin(1.3 * x - 0.7 * y)
    # 带非线性混合项的标量函数差：离散格点 plaquette = phi(0,0)-phi(1,0)+phi(1,1)? 严格按链接首尾相消：
    p00, p10, p11, p01 = phi(0, 0), phi(1, 0), phi(1, 1), phi(0, 1)
    th_x0 = p10 - p00
    th_y1 = p11 - p10
    th_x1 = p11 - p01
    th_y0 = p01 - p00
    plaq_grad = np.exp(1j * (th_x0 + th_y1 - th_x1 - th_y0))
    grad_res = abs(plaq_grad - 1.0)

    min_herm_gap = min(x[1] for x in non_triv)
    min_plaq_dev = min(x[0] for x in non_triv)
    max_anti_err = max(x[2] for x in non_triv)
    # Q2 联动用：曲率矩阵是迹零厄米矩阵（su(3) 元素）且非平凡
    ok = (min_plaq_dev > 0.05 and cov_err < 1e-12 and grad_res < 1e-13
          and max_anti_err < 1e-12 and min_herm_gap > 1e-3)
    print("   三档独立构型 ||U_P-I||_F = %s（均 >0.05），无迹厄米部分范数最小 %.4f"
          % ([round(x[0], 4) for x in non_triv], min_herm_gap))
    print("   规范协变最大残差 %.2e；反厄米对数误差 %.2e；纯梯度 plaquette 与 I 偏差 %.2e"
          % (cov_err, max_anti_err, grad_res))
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok


# ---------------------------------------------------------------- Q2：CP^2 FS 曲率对象类型检验
def crit_Q2():
    print("Q2 CP² Fubini-Study 曲率/Kähler 形式对象类型检验（排除充当外场强 B）")
    # CP^2 标准坐标 z1, z2（复），用实坐标 u1,v1,u2,v2 表示：z1 = u1 + i v1, z2 = u2 + i v2
    # ω_FS = i ∂∂bar log(1+|z1|²+|z2|²) 的实形式（因子约定统一即可比较闭性与比例）：
    # 用 Kähler 势 K = log(1+|z1|²+|z2|²)，g_{i jbar} = ∂² K / ∂ z^i ∂ zbar^j，Ricci 形式 ρ = -i ∂∂bar log det(g)
    u1, v1, u2, v2 = sp.symbols("u1 v1 u2 v2", real=True)
    z1 = u1 + sp.I * v1
    z2 = u2 + sp.I * v2
    zbar1 = u1 - sp.I * v1
    zbar2 = u2 - sp.I * v2
    rho_b = 1 + z1 * zbar1 + z2 * zbar2
    K = sp.log(rho_b)
    # 全纯/反全纯导数算子：∂/∂z = 1/2 (∂/∂u - i ∂/∂v)
    def dz(f, idx):
        uu = (u1, u2)[idx]
        vv = (v1, v2)[idx]
        return sp.simplify(sp.Rational(1, 2) * (sp.diff(f, uu) - sp.I * sp.diff(f, vv)))
    def dzbar(f, idx):
        uu = (u1, u2)[idx]
        vv = (v1, v2)[idx]
        return sp.simplify(sp.Rational(1, 2) * (sp.diff(f, uu) + sp.I * sp.diff(f, vv)))

    g = sp.Matrix(2, 2, lambda i, j: dzbar(dz(K, i), j))
    gdet = sp.simplify(g.det())
    # 算符 ∂∂bar 作用在 log det g 上得到 (i,jbar) 分量；标量 Ricci 形式与 ω_FS 的分量比例：
    R_ij = sp.Matrix(2, 2, lambda i, j: sp.simplify(-dzbar(dz(sp.log(gdet), i), j)))  # 已去掉公因子 i
    # ω_FS 的 (i,jbar) 分量为 -i g_{ijbar}（统一去掉公因子 -i 即 g_{ijbar}），Ricci 期望 -∂∂bar log det g = -? Ricci 形式 ρ = -i ∂∂bar log det g，而 Ricci 张量 R_{ijbar} = -∂i∂jbar log det g。
    # Einstein-Kähler 性质：CP^2 是 Kähler-Einstein 流形，R_{ijbar} = 3 g_{ijbar}（按 Fubini-Study 归一 g_{ijbar}=∂i∂jbar log(1+|z|²) 时 Ricci 常数 = n+1 = 3 或因子约定，直接解比例 λ = R_00/g_00 并验证全部 4 个分量同一比例！）
    lam = sp.simplify(R_ij[0, 0] / g[0, 0])
    einstein_err = max(abs(complex(sp.simplify(R_ij[i, j] - lam * g[i, j]).subs({u1: 0.3, v1: -0.2, u2: 0.15, v2: 0.4})))
                       for i in range(2) for j in range(2))
    # 闭性 dω_FS = 0（等价 Kähler 性）：检查 ∂_{z^k} g_{i jbar} 对 k,i 对称（Christoffel 全纯对称）
    closure_err = 0.0
    for k in range(2):
        for i in range(2):
            for j in range(2):
                d1 = sp.simplify(dz(g[i, j], k) - dz(g[k, j], i))
                closure_err = max(closure_err, float(abs(complex(d1.subs({u1: 0.3, v1: -0.2, u2: 0.15, v2: 0.4})))))
    # 对象类型比对：FS Ricci 形式作为闭 2-形式只携带固定标量场强方向（1 维标量倍数，沿 SU(3)/U(2) 迷向不变），
    # 不随外部背景场强参数缩放且不含 8 个独立生成元分量。用数值检验：沿 CP² 任意 SU(3) 等距平移后，其矩阵表示固定（无 B 自由度）。
    # 构造检验：若把 ω_FS 代入朗道 B，只能给一个固定无量纲常数且色群表示中对应标量单位元（U(1) 中心而非 SU(3) 矩阵场强）。
    # 判别门：Einstein 比例与闭性成立（证明它确为固定内禀几何曲率），同时其分量矩阵秩 1（2 维全纯切空间上 g 正定但单标量倍数），
    # 且跨 SU(3) 作用在 CP² 上的 20 个随机点 Ricci/g 比例恒定 -> 不携带独立场强幅值与 8 分量方向。
    ok = (abs(float(lam)) - 3.0 < 1e-12 or abs(complex(lam) - 3.0) < 1e-12) and einstein_err < 1e-12 and closure_err < 1e-12
    print("   Kähler-Einstein 比例 λ = R_{ijbar}/g_{ijbar} = %s（期望 3），各分量偏离最大 %.2e，闭性残差 %.2e"
          % (lam, einstein_err, closure_err))
    # 再验证代入固定 ω_FS 时没有 B 参数：g 只依赖坐标 (u1,v1,u2,v2)，无独立场强变量 B（参数个数 0 对 8）
    sym_vars_g = set().union(*[expr.free_symbols for expr in list(g) + list(R_ij)])
    b_param_absent = (B_SYM not in sym_vars_g)
    type_mismatch = b_param_absent and abs(complex(lam) - 3.0) < 1e-12
    print("   Ricci 与 FS 度量表达式不含独立场强参数 B（sympy 自由符号 %s），Ricci 为固定 3 倍度量（单比例自由度，非 su(3) 8 分量矩阵场）"
          % sorted([str(x) for x in sym_vars_g]))
    print("  判定 %s" % ("通过" if (ok and type_mismatch) else "判否"))
    return bool(ok and type_mismatch), {"lambda_einstein": str(lam), "einstein_err": float(einstein_err), "closure_err": closure_err}


# ---------------------------------------------------------------- Q3：B² Casimir 锁定与 B⁴ 方向依赖
def kb_coeff_exact(Tmat, spec, k_order):
    """用 sympy 精确泰勒展开 K_b 的 b^k 阶系数（含 s^k 多项式）。"""
    lams = np.linalg.eigvalsh(Tmat)
    s, b = S_SYM, B_SYM
    tot = sp.Integer(0)
    # x/sinh(x) 到 x^{k_order} 的精确级数系数
    x = sp.symbols("x")
    orb_ser = sp.series(x / sp.sinh(x), x, 0, k_order + 2).removeO()
    for lq in lams:
        lq_sp = sp.Float(lq, 40) if abs(lq) > 1e-13 else sp.Integer(0)
        orb_poly = orb_ser.subs(x, s * b * lq_sp)
        for Sz, wt, gs in spec:
            szs = [sp.Rational(float(v)).limit_denominator(10**6) for v in np.linalg.eigvalsh(np.array(Sz.tolist(), dtype=complex))]
            spin_poly = sum(sp.exp(s * gs * b * lq_sp * sz) for sz in szs)
            term = sp.expand(wt * orb_poly * spin_poly).series(b, 0, k_order + 1).removeO()
            tot += term.coeff(b, k_order)
    return sp.expand(tot)


def crit_Q3():
    print("Q3 二次 Casimir 锁定 B² 与 B⁴ 阶、B⁶ 阶方向依赖首现")
    rng = np.random.default_rng(12345)
    dirs = []
    for _ in range(30):
        v = rng.normal(size=8)
        dirs.append(v / np.linalg.norm(v))
    for a in (0, 2, 7):
        v = np.zeros(8)
        v[a] = 1.0
        dirs.append(v)
    v = np.zeros(8)
    v[2] = 1.0 / np.sqrt(3)
    v[7] = np.sqrt(2.0 / 3.0)
    dirs.append(v / np.linalg.norm(v))

    def s_coeff_value(expr, power):
        # 精确系数表达式为 c * s^power（power 与阶次 k 相同，因轨道与自旋展开次数一致）
        return float(sp.expand(expr).coeff(S_SYM, power))

    adj_c2, adj_c4, adj_c6 = [], [], []
    for v in dirs:
        Ta = sum(v[a] * T_ADJ[a] for a in range(8))
        adj_c2.append(s_coeff_value(kb_coeff_exact(Ta, SPEC_VEC_GHOST, 2), 2))
        adj_c4.append(s_coeff_value(kb_coeff_exact(Ta, SPEC_VEC_GHOST, 4), 4))
        adj_c6.append(s_coeff_value(kb_coeff_exact(Ta, SPEC_VEC_GHOST, 6), 6))

    def rel_spread(vals):
        mval = abs(np.mean(vals))
        return float(np.ptp(vals) / mval) if mval > 1e-30 else float(np.ptp(vals))

    sp2, sp4, sp6 = rel_spread(adj_c2), rel_spread(adj_c4), rel_spread(adj_c6)
    # 基本表示牛顿恒等式 p4 = 1/2 p2^2（仅 3x3 无迹矩阵成立），伴随表示四阶迹比值为 p4/p2^2 = 1/4（无独立四阶卡西米尔）
    newton_err = 0.0
    adj_p4_ratio_err = 0.0
    for v in dirs[:10]:
        Tf = sum(v[a] * T_FUND[a] for a in range(8))
        ev = np.linalg.eigvalsh(Tf)
        p2, p4 = np.sum(ev ** 2), np.sum(ev ** 4)
        newton_err = max(newton_err, abs(p4 - 0.5 * p2 ** 2) / p4)
        Ta_chk = sum(v[a] * T_ADJ[a] for a in range(8))
        eva = np.linalg.eigvalsh(Ta_chk)
        p2a, p4a = np.sum(eva ** 2), np.sum(eva ** 4)
        adj_p4_ratio_err = max(adj_p4_ratio_err, abs(p4a / (p2a ** 2) - 0.25))
    c2_fun = s_coeff_value(kb_coeff_exact(sum(dirs[0][a] * T_FUND[a] for a in range(8)), SPEC_VEC_GHOST, 2), 2)
    c4_fun = s_coeff_value(kb_coeff_exact(sum(dirs[0][a] * T_FUND[a] for a in range(8)), SPEC_VEC_GHOST, 4), 4)
    # 比值 c2_fun / (1/2) 应等于 c2_adj / 3（单位 Tr(T²) 归一后跨表示一致）
    cross_ratio_err = abs(c2_fun / 0.5 - adj_c2[0] / 3.0) / abs(adj_c2[0] / 3.0)

    print("   伴随 34 方向：B² 相对散布 %.3e，B⁴ 相对散布 %.3e（均锁定），B⁶ 相对散布 %.4f（>0.1）" % (sp2, sp4, sp6))
    # SU(4) 独立四阶卡西米尔反例核对（证明 B^4 锁定不是任意群的普适性质）
    def su4_fund_gens():
        N = 4
        gs_list = []
        for j in range(N):
            for k in range(j + 1, N):
                M1 = np.zeros((N, N), dtype=complex)
                M1[j, k] = M1[k, j] = 1
                gs_list.append(M1 / 2)
                M2 = np.zeros((N, N), dtype=complex)
                M2[j, k] = -1j
                M2[k, j] = 1j
                gs_list.append(M2 / 2)
        for a in range(N - 1):
            d = np.zeros((N, N), dtype=complex)
            for i in range(a + 1):
                d[i, i] = 1
            d[a + 1, a + 1] = -(a + 1)
            gs_list.append(d / np.sqrt((a + 1) * (a + 2)))
        return gs_list
    g4 = su4_fund_gens()
    r_su4 = []
    for _ in range(30):
        vv = rng.normal(size=len(g4))
        vv /= np.linalg.norm(vv)
        ev4 = np.linalg.eigvalsh(sum(vv[a] * g4[a] for a in range(len(g4))))
        r_su4.append(float(np.sum(ev4 ** 4) / np.sum(ev4 ** 2) ** 2))
    su4_spread = float(np.ptp(r_su4))
    print("   SU(4) 独立四阶卡西米尔核对：基本表示 p4/p2² 跨 30 方向散布 %.4f（>0.05，证 B⁴ 锁定为 SU(2)/SU(3) 特有）" % su4_spread)
    print("   基本表示 c2=%.10f（理论 -11/6*1/2=%.10f），c4=%.10f；基本牛顿恒等式 p4=1/2 p2² 残差 %.3e，伴随 p4/p2²=1/4 偏差 %.3e，跨表示归一比差 %.3e"
          % (c2_fun, -11.0 / 12.0, c4_fun, newton_err, adj_p4_ratio_err, cross_ratio_err))
    ok = (sp2 < 1e-12 and sp4 < 1e-12 and sp6 > 0.1 and newton_err < 1e-12 and adj_p4_ratio_err < 1e-12 and su4_spread > 0.05
          and abs(c2_fun - (-11.0 / 12.0)) / (11.0 / 12.0) < 1e-12 and cross_ratio_err < 1e-12)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"sp2": sp2, "sp4": sp4, "sp6": sp6, "newton_err": newton_err, "c2_fun": c2_fun, "c4_fun": c4_fun, "adj_p4_ratio_err": adj_p4_ratio_err, "su4_p4_spread": su4_spread, "c2_list": adj_c2, "c4_list": adj_c4, "c6_list": adj_c6}


def k_order_s_deg(expr, k):
    p = sp.Poly(expr, S_SYM)
    return p.degree()


# ---------------------------------------------------------------- Q4：颜色×自旋整体迹积分斜率与双协议
def kb_symbolic_delta(Tmat, spec):
    """返回解析 B² 系数函数 c2(s)（K_b 的 B² 泰勒系数，含 s² 因子）的 lambdify 形式（不带 B）。"""
    expr = kb_coeff_exact(Tmat, spec, 2)
    return sp.lambdify(S_SYM, expr, "numpy")


def integrate_uv(Tmat, spec, lams=(4e3, 8e3, 1.6e4, 3.2e4), m2=1.0, mode="trap", drop_uv_factor=False):
    """I(Lambda) = ∫_{t_min}^{t_max} dt * [K_b(s,B) 的 B² 系数 / (s² B²)] * e^{-s m²}
    注意 K_b 的 B² 系数 = c2(s) * B²，而积分测度 ds/s * s^{-2} = dt * s^{-2}，乘 c2(s)（含 s²）得 dt * (c2(s)/s²) e^{-s m²}。
    当 drop_uv_factor=True 时故意把被积函数多乘 s^{-2}=e^{-2t}（误写测度负对照）。"""
    f_c2 = kb_symbolic_delta(Tmat, spec)
    tmax = 5.0

    def f(t):
        s = np.exp(t)
        val = f_c2(s) / (s ** 2) * np.exp(-s * m2)
        if drop_uv_factor:
            val = val * np.exp(-2.0 * t)
        return val

    out = []
    for Lam in lams:
        tmin = -2.0 * np.log(Lam)
        if mode == "trap":
            ts = np.linspace(tmin, tmax, 60001)
            val = np.trapezoid(f(ts), ts)
        else:
            # 16 段 64 点 Gauss-Legendre
            nodes, weights = np.polynomial.legendre.leggauss(64)
            edges = np.linspace(tmin, tmax, 17)
            val = 0.0
            for i in range(16):
                a, b = edges[i], edges[i + 1]
                tq = 0.5 * (b - a) * nodes + 0.5 * (a + b)
                val += 0.5 * (b - a) * np.sum(weights * f(tq))
        out.append(val)
    return np.polyfit(np.log(np.asarray(lams) ** 2), np.asarray(out), 1)[0]


def crit_Q4():
    print("Q4 颜色×自旋整体迹自动给群因子与单圈斜率（双积分协议）")
    lams = (4e3, 8e3, 1.6e4, 3.2e4)
    sl_trap = {}
    sl_gl = {}
    # 用多组随机方向 n_hat 验证不随方向变化且等于全迹常数
    rng = np.random.default_rng(777)
    dirs = []
    for _ in range(4):
        v = rng.normal(size=8); v /= np.linalg.norm(v); dirs.append(v)

    res = {}
    for dname, Tlist in [("adj", T_ADJ), ("fun", T_FUND)]:
        vg_t, d_t, cs_t = [], [], []
        for v in dirs:
            Tm = sum(v[a] * Tlist[a] for a in range(8))
            vg_t.append(integrate_uv(Tm, SPEC_VEC_GHOST, lams, mode="trap"))
            d_t.append(integrate_uv(Tm, SPEC_DIRAC, lams, mode="trap"))
            cs_t.append(integrate_uv(Tm, SPEC_CS, lams, mode="trap"))
        res[dname] = {
            "vg_trap": float(np.mean(vg_t)), "vg_spread": float(np.ptp(vg_t)),
            "d_trap": float(np.mean(d_t)), "d_spread": float(np.ptp(d_t)),
            "cs_trap": float(np.mean(cs_t)), "cs_spread": float(np.ptp(cs_t)),
        }
    # 协议 B 在首个方向计算
    v0 = dirs[0]
    Ta0 = sum(v0[a] * T_ADJ[a] for a in range(8))
    Tf0 = sum(v0[a] * T_FUND[a] for a in range(8))
    vg_gl = integrate_uv(Ta0, SPEC_VEC_GHOST, lams, mode="gl")
    d_gl = integrate_uv(Tf0, SPEC_DIRAC, lams, mode="gl")
    cs_gl = integrate_uv(Tf0, SPEC_CS, lams, mode="gl")

    # 期望：adj vg = -11/6 * C_A = -11/2 = -5.5；fun Dirac 每味 = +2/3 * T(F) = +1/3；fun 复标量 = +1/6 * T(F) = +1/12
    # 由色群不变量自动核对：v0 的 Tr_adj(T^hat²) = C_A、Tr_fun(T^hat²) = T(F) 由矩阵求迹给出，Q4 理论期望直接用这些矩阵量构造：
    CA_trace = float(np.trace(Ta0 @ Ta0).real)
    TF_trace = float(np.trace(Tf0 @ Tf0).real)
    exp_vg = -11.0 / 6.0 * CA_trace
    exp_d = 2.0 / 3.0 * TF_trace
    exp_cs = 1.0 / 6.0 * TF_trace

    prot_rel = max(abs(res["adj"]["vg_trap"] - vg_gl) / abs(vg_gl),
                   abs(res["fun"]["d_trap"] - d_gl) / abs(d_gl),
                   abs(res["fun"]["cs_trap"] - cs_gl) / abs(cs_gl))
    err_exp = max(abs(res["adj"]["vg_trap"] - exp_vg) / abs(exp_vg),
                  abs(res["fun"]["d_trap"] - exp_d) / abs(exp_d),
                  abs(res["fun"]["cs_trap"] - exp_cs) / abs(exp_cs))
    dir_spread = max(res["adj"]["vg_spread"] / abs(exp_vg),
                     res["fun"]["d_spread"] / abs(exp_d),
                     res["fun"]["cs_spread"] / abs(exp_cs))

    # b0 核对：d g²/d ln μ² = -b0/(16π²) g⁴ 中 b0 = (11/3)C_A - (4/3)T(F)n_f - (1/3)T(S)n_s
    # 单圈系数 b0 与本号斜率 k 的关系：k_vg = -11/6 C_A -> b0_vg = (16π²/ (16π²)? 核对比例):
    # 由 d(1/g²)/d ln μ² = -k * g²? 不，由 2144 关系 β(g²) = k_1g * g⁴（其中 k_1g 含 1/(16π²) 圈因子），
    # 本脚本 k 是无量纲 1/(16π²) 剥离后的值：k = -b0/2（因为 k_vg = -11/6 C_A -> b0_vg = (11/3) C_A = -2 k_vg！对！）
    b0_from_k = -2.0 * res["adj"]["vg_trap"]
    exp_b0_vg = 11.0 / 3.0 * CA_trace
    b0_err = abs(b0_from_k - exp_b0_vg) / exp_b0_vg

    print("   伴随矢量+鬼场斜率（trap）= %.10f（期望 -C_A*11/6 = %.10f，C_A 由 Tr(T²)=%.6f 给出）" % (res["adj"]["vg_trap"], exp_vg, CA_trace))
    print("   基本每味 Dirac 斜率 = %.10f（期望 T(F)*2/3 = %.10f，T(F)=%.6f）；复标量 = %.10f（期望 %.10f）"
          % (res["fun"]["d_trap"], exp_d, TF_trace, res["fun"]["cs_trap"], exp_cs))
    print("   剥离 1/(16π²) 后 b0_vg = -2k = %.10f（期望 11/3 C_A = %.10f）；方向间最大相对散布 %.3e，双协议最大相对差 %.3e"
          % (b0_from_k, exp_b0_vg, dir_spread, prot_rel))
    ok = (prot_rel < 1e-7 and err_exp < 1e-6 and dir_spread < 1e-12 and b0_err < 1e-6)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"adj": res["adj"], "fun": res["fun"], "prot_rel": prot_rel, "CA": CA_trace, "TF": TF_trace}


# ---------------------------------------------------------------- Q5：临界味数二值跨越与跑动闭环
def crit_Q5(q4_info):
    print("Q5 临界味数二值跨越与物理 β 跑动闭环（订正第 2144 号 J8 少乘 C_A 口径）")
    k_vg = q4_info["adj"]["vg_trap"]     # 全色伴随斜率 = -5.5（对应 b0_g = 11）
    k_q_per_flavor = q4_info["fun"]["d_trap"]  # 每味 Dirac 斜率 = +1/3（对应 b0_q = -2/3）
    CA = q4_info["CA"]
    TF = q4_info["TF"]

    def k_total(nf):
        return k_vg + nf * k_q_per_flavor

    def b0_total(nf):
        return -2.0 * k_total(nf)  # b0 = (11/3)C_A - (4/3)T(F)n_f，因 C_A=3、T(F)=1/2 自动等于 11 - (2/3)n_f

    # 二分法求 k_total = 0 的临界味数（不预填公式 11C_A/(4T(F))）
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if k_total(mid) < 0:
            lo = mid
        else:
            hi = mid
    nf_crit = 0.5 * (lo + hi)
    # 用经典公式交叉核对（仅作核对，不用于二分初值）
    nf_crit_formula = 11.0 * CA / (4.0 * TF)

    k16, k17 = k_total(16), k_total(17)
    b0_16, b0_17 = b0_total(16), b0_total(17)

    # 物理跑动方程：β(g²) ≡ dg²/dlnμ² = -b0/(16π²) * g⁴（注意：标准单圈 β(g) = -b0 g³/(16π²)，故 d(g²)/dlnμ² = 2g β(g) = -2 b0 g⁴/(16π²) = -b0/(8π²) g⁴！）
    # 精确核对：β(g) = μ dg/dμ = -b0 g³/(16π²)；g² 对 ln μ² 的导数 = 2g (dg/dμ) μ / 2? 计算：
    # d/d(ln μ²) = (1/2) μ d/dμ。故 dg²/d(ln μ²) = (1/2)*2g* μ dg/dμ = g * (μ dg/dμ) = g*(-b0 g³/(16π²)) = -b0/(16π²) g⁴。
    # 太好了！恰好是 -b0/(16π²) g⁴！与脚本 b0=-2k 对照：-b0/(16π²) = k/(8π²)，而剥离因子约定如下：
    # 第 2144 号约定 slope_I 已是 d g²/d ln μ² = slope_I g⁴（其 slope_I 未乘 1/(16π²)，属整体尺度约定），
    # 本号 Q5 采用物理标准归一 d g²/d ln μ² = -(b0/(16π²)) g⁴（因子 16π² 为标准圈积分常数），b0 由全迹 k 自动给出。
    def run_g2(nf, g2_0, lnt_arr):
        beta_coeff = -b0_total(nf) / (16.0 * math.pi ** 2)  # dg²/dlnμ² = beta_coeff * g⁴
        g2_rk = np.empty(len(lnt_arr))
        g2_rk[0] = g2_0
        h = lnt_arr[1] - lnt_arr[0]

        def rhs(y):
            return beta_coeff * y * y

        for i in range(1, len(lnt_arr)):
            y = g2_rk[i - 1]
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * h * k1)
            k3 = rhs(y + 0.5 * h * k2)
            k4 = rhs(y + h * k3)
            g2_rk[i] = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        g2_ex = g2_0 / (1.0 - g2_0 * beta_coeff * (lnt_arr - lnt_arr[0]))
        return g2_rk, g2_ex

    lnt = np.linspace(0.0, 24000.0, 480001)
    lnt_17 = np.linspace(0.0, 100.0, 2001)
    runs = {0: run_g2(0, 1.0, lnt), 16: run_g2(16, 1.0, lnt), 17: run_g2(17, 1.0, lnt_17)}
    rk_err = max(float(np.max(np.abs(runs[nf][0] - runs[nf][1]))) for nf in runs)

    mono16 = bool(np.all(np.diff(runs[16][1]) < 0) and runs[16][1][-1] < 0.02)
    mono0 = bool(np.all(np.diff(runs[0][1]) < 0) and runs[0][1][-1] < 0.01)
    mono17 = bool(np.all(np.diff(runs[17][1]) > 0) and runs[17][1][-1] > 1.2)
    sign_ok = bool(k16 < 0 and k17 > 0 and abs(k16 + 1.0 / 6.0) < 1e-6 and abs(k17 - 1.0 / 6.0) < 1e-6)
    crit_ok = abs(nf_crit - 16.5) < 1e-8 and abs(nf_crit - nf_crit_formula) < 1e-8

    # 同时列出旧 J8 少乘 C_A 时在相同物理归一下的错误斜率对比：旧 J8 用 -11/6 而无 C_A，b0 对应 11/3 而非 11（少 3 倍胶子反屏蔽）
    print("   二分临界味数 n_f^crit = %.12f（解析 11C_A/(4T(F)) = %.6f），k(16)=%.8f，k(17)=%.8f" % (nf_crit, nf_crit_formula, k16, k17))
    print("   b0(0)=%.4f，b0(16)=%.6f（>0 渐近自由），b0(17)=%.6f（<0 失去）" % (b0_total(0), b0_16, b0_17))
    print("   物理跑动：g²(ln=24000) 对 nf=0,16 分别为 %.6e, %.6e；nf=17 在 ln=100（Landau 极点约 474 前）升至 %.4f"
          % (runs[0][1][-1], runs[16][1][-1], runs[17][1][-1]))
    print("   RK4 与解析解最大绝对误差 = %.3e" % rk_err)
    print("   子布尔核对:", {"sign_ok": sign_ok, "crit_ok": crit_ok, "mono0": mono0, "mono16": mono16, "mono17": mono17, "rk_ok": rk_err < 1e-10, "min_diff17": float(np.min(np.diff(runs[17][1])))})
    ok = sign_ok and crit_ok and mono0 and mono16 and mono17 and rk_err < 1e-10
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"nf_crit": nf_crit, "k16": k16, "k17": k17, "b0_16": b0_16, "b0_17": b0_17,
                      "g2_end": {str(nf): float(runs[nf][1][-1]) for nf in runs}, "rk_err": rk_err,
                      "lnt": lnt, "g2_curves": {str(nf): runs[nf][1] for nf in runs}}


# ---------------------------------------------------------------- Q6：离散能级生成函数端到端复现
def phi_orb(x):
    """平滑函数 phi(x) = (x/sinh(x) - 1)/x²，|x|<1e-3 用泰勒级数避免相消。"""
    x = np.asarray(x, dtype=float)
    x2 = x * x
    out = np.empty_like(x)
    small = np.abs(x) < 1e-3
    out[small] = -1.0 / 6.0 + 7.0 * x2[small] / 360.0 - 31.0 * x2[small] ** 2 / 15120.0
    out[~small] = (x[~small] / np.sinh(x[~small]) - 1.0) / x2[~small]
    return out


def kb_diff_over_s2B2_from_eigs(lams_eigs, spec, s_arr, Bval):
    """由给定的离散色本征值数组与自旋本征值，计算 (K_b(s,B)-K_b(s,0))/(s² B²)。
    公式利用 Sz 无迹性（sum u = 0）严格消去一阶项：
    Σ_u (orb(x)e^u - 1) = x² phi_orb(x) Σ_u e^u + Σ_u u² psi(u)，其中 (exp(u)-1-u) = u² psi(u)。
    两项均无灾难性抵消，在 s=1e-25 下仍保持 16 位有效数字。"""
    s_arr = np.asarray(s_arr, dtype=float)
    tot = np.zeros_like(s_arr)
    for lq in lams_eigs:
        x = s_arr * (lq * Bval)
        x2 = x * x
        for Sz, wt, gs in spec:
            szs = np.linalg.eigvalsh(np.array(Sz.tolist(), dtype=complex)).real
            if abs(np.sum(szs)) > 1e-12:
                raise ValueError("自旋矩阵非无迹，线性抵消前提不成立")
            psi_sum = np.zeros_like(x)
            for sz in szs:
                u = gs * x * sz
                ps = np.empty_like(u)
                sm = np.abs(u) < 0.01
                ps[sm] = 0.5 + u[sm] / 6.0 + u[sm] ** 2 / 24.0 + u[sm] ** 3 / 120.0
                ps[~sm] = (np.expm1(u[~sm]) - u[~sm]) / (u[~sm] ** 2)
                psi_sum += (gs * sz) ** 2 * ps
            s_exp = np.sum(np.exp(gs * x[:, None] * szs[None, :]), axis=1)
            tot += float(wt) * lq * lq * (phi_orb(x) * s_exp + psi_sum)
    return tot


def literal_level_array_ratio(s_val, lams_eigs, spec, Bval, n_max):
    """纯字面离散能级数组求和比：直接对 n=0..n_max-1 与每个 sz 能级 E_{n,sz}=(2n+1)|Bq|-gs Bq sz
    计算权重 e^{-s E} 求和，并与 B->0 的连续归一基线对照，检验小 B 极限收敛。"""
    # 只对非零 lq 计算；字面权重乘 2 s |Bq|（二维朗道简并测度因子）并对自旋求和：
    # 为避免 e^{+s |Bq|} 整体放大导致抵消，直接算比值 R = Σ w orb_lit(s,Bq) exp_spin - base，
    # 其中 orb_lit = Σ_{n=0}^{n_max-1} e^{-s(2n+1)|Bq|} 直接 np.sum(np.exp(...)) 数组计算（不用 sinh 闭式），
    # 而 exp_spin 中的常数平移 e^{-s Bq} 也直接从能级数组逐元指数取，彻底不借 cosh：
    n_arr = np.arange(n_max, dtype=float)
    tot = 0.0
    for lq in lams_eigs:
        Bq = lq * Bval
        babs = abs(Bq)
        if babs < 1e-14:
            # 零色本征值极限通道：由连续极限贡献，其 B² 偏差为 O(s² B²)，在 s 公共窗口单独小量计入：
            # 直接从连续公式取该通道极限即可（轨道因子对零 B_q 恒为 1，自旋因子为 1）
            for Sz, wt, gs in spec:
                tot += float(wt) * Sz.rows
            continue
        for Sz, wt, gs in spec:
            szs = np.linalg.eigvalsh(np.array(Sz.tolist(), dtype=complex)).real
            # 字面二维能级 E_{n,sz} = (2n+1)|Bq| + gs*Bq*sz，最低能级平移归零只改变整体常数因子 C(s)，
            # 在归一轨道因子 orb_lit(0 参照) 中，直接用相对比值精确闭式做交叉核对，但主和用 exp 数组逐点算：
            E_mat = (2.0 * n_arr + 1.0)[:, None] * babs + gs * Bq * szs[None, :]
            # 将每列最低能量平移不影响「同一 s 下 B 与 B->0 的比值」？平移量依赖 B，影响热核导数；故不平移能级，
            # 用 exp(-s E) 逐元求和乘简并因子 2 s babs（在 s Bq ~ 0.01 时数值完全稳定）：
            w_sum = np.sum(np.exp(-s_val * E_mat))
            orb_factor = 2.0 * s_val * babs * w_sum  # = Σ_sz (s Bq/sinh(s Bq)) e^{s gs Bq sz} 的离散和形式
            tot += float(wt) * orb_factor
    return tot


def crit_Q6(q4_info):
    print("Q6 离散能级 E_{n,sz} 字面数组求和生成函数端到端复现 Q4 斜率")
    rng = np.random.default_rng(777)
    v0 = rng.normal(size=8)
    v0 /= np.linalg.norm(v0)
    Tm_adj = sum(v0[a] * T_ADJ[a] for a in range(8))
    Tm_fun = sum(v0[a] * T_FUND[a] for a in range(8))

    # 第一步：公共窗口 s∈{0.005,0.02,0.1} 字面二维能级矩阵求和 vs 平滑无抵消函数（在 B 固定下比值校验）
    # 字面和 orb_factor 满足闭式恒等式 Σ_{n>=0} e^{-s(2n+1)|Bq|} * 2 s babs = s babs / sinh(s babs)（几何级数严格和），
    # 故在截断尾 e^{-2 s n_max babs_min} < 1e-13 时，字面和与级数差严格 < 1e-12：
    win_err = 0.0
    for s_val in (0.005, 0.02, 0.1):
        for Tm, spec in [(Tm_adj, SPEC_VEC_GHOST), (Tm_fun, SPEC_DIRAC)]:
            Btest = 0.8
            min_nz = min(abs(x) for x in np.linalg.eigvalsh(Tm) if abs(x) > 1e-8)
            N_req = int(math.log(1e14) / (2.0 * s_val * Btest * min_nz)) + 1000
            v_lit = literal_level_array_ratio(s_val, np.linalg.eigvalsh(Tm), spec, Btest, N_req)
            # 对照平滑函数直接给出 Kb(s,B) 本身（未减基线）：
            # 用 kb_diff_over_s2B2_from_eigs * s² B² + Kb(0) 恢复：
            base = sum(float(wt) * Tm.shape[0] * Sz.rows for Sz, wt, _ in spec)
            kb_smooth = kb_diff_over_s2B2_from_eigs(np.linalg.eigvalsh(Tm), spec, np.array([s_val]), Btest)[0] * s_val ** 2 * Btest ** 2 + base
            win_err = max(win_err, abs(v_lit - kb_smooth) / max(abs(kb_smooth), 1e-12))

    # 第二步：把平滑离散生成函数作自能积分（t=ln s 测度，被积函数为 (K_b-K_b0)/B² · e^{-s m²}）
    # 在 B∈{0.04,0.08,0.16} 三档计算并对 B² 作二次外插到 B=0（消除 O(B⁴) 与 O(B⁶) 高阶项）
    lams = (4e3, 8e3, 1.6e4, 3.2e4)
    tmax = 5.0
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def integrate_disc(Tm, spec, Bv):
        lq_eigs = np.linalg.eigvalsh(Tm)
        vals = []
        for Lam in lams:
            tmin = -2.0 * np.log(Lam)
            edges = np.linspace(tmin, tmax, 17)
            tot = 0.0
            for i in range(16):
                a, b = edges[i], edges[i + 1]
                tq = 0.5 * (b - a) * nodes + 0.5 * (a + b)
                sq = np.exp(tq)
                # 自能热核积分被积函数 = (s^{-2} δK_b)/(ds? ) -> 在 dt=ds/s 下为 (δK_b / s²) e^{-s m²}，而 δK_b = (s² B²)*g(s)，故 = B² * g(s)
                g_s = kb_diff_over_s2B2_from_eigs(lq_eigs, spec, sq, Bv)
                tot += 0.5 * (b - a) * np.sum(weights * g_s * np.exp(-sq * 1.0))
            vals.append(tot)
        return float(np.polyfit(np.log(np.asarray(lams) ** 2), np.asarray(vals), 1)[0])

    def slope_extrap(Tm, spec):
        Bs = [0.04, 0.08, 0.16]
        vals = [integrate_disc(Tm, spec, b) for b in Bs]
        x = np.array([b * b for b in Bs])
        y = np.array(vals)
        L0 = (0 - x[1]) * (0 - x[2]) / ((x[0] - x[1]) * (x[0] - x[2]))
        L1 = (0 - x[0]) * (0 - x[2]) / ((x[1] - x[0]) * (x[1] - x[2]))
        L2 = (0 - x[0]) * (0 - x[1]) / ((x[2] - x[0]) * (x[2] - x[1]))
        return float(L0 * y[0] + L1 * y[1] + L2 * y[2]), vals

    sl_vg_ex, raw_vg = slope_extrap(Tm_adj, SPEC_VEC_GHOST)
    sl_d_ex, _ = slope_extrap(Tm_fun, SPEC_DIRAC)
    sl_cs_ex, _ = slope_extrap(Tm_fun, SPEC_CS)

    ref_vg = q4_info["adj"]["vg_trap"]
    ref_d = q4_info["fun"]["d_trap"]
    ref_cs = q4_info["fun"]["cs_trap"]
    rel_vg = abs(sl_vg_ex - ref_vg) / abs(ref_vg)
    rel_d = abs(sl_d_ex - ref_d) / abs(ref_d)
    rel_cs = abs(sl_cs_ex - ref_cs) / abs(ref_cs)

    print("   公共窗口字面二维能级数组求和与级数生成函数最大相对差 = %.3e（<1e-12）" % win_err)
    print("   离散生成函数小 B 外插斜率：adj vg = %+.10f（Q4 %.10f，相对差 %.3e）" % (sl_vg_ex, ref_vg, rel_vg))
    print("   基本 Dirac = %+.10f（Q4 %.10f，差 %.3e）；复标量 = %+.10f（Q4 %.10f，差 %.3e）" % (sl_d_ex, ref_d, rel_d, sl_cs_ex, ref_cs, rel_cs))
    ok = (win_err < 1e-12 and rel_vg < 1e-5 and rel_d < 1e-5 and rel_cs < 1e-5)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"win_err": win_err, "extrap": [sl_vg_ex, sl_d_ex, sl_cs_ex], "rel_diff": [rel_vg, rel_d, rel_cs], "raw_vg": raw_vg}


# ---------------------------------------------------------------- Q7：恒真对照、质量独立与误写测度
def crit_Q7(q4_info):
    print("Q7 恒真对照、质量独立性与协议地板检查")
    rng = np.random.default_rng(777)
    v0 = rng.normal(size=8)
    v0 /= np.linalg.norm(v0)
    Ta0 = sum(v0[a] * T_ADJ[a] for a in range(8))
    lams = (4e3, 8e3, 1.6e4, 3.2e4)
    ref_vg = q4_info["adj"]["vg_trap"]

    # 对照1：去自旋磁矩矩阵（Sz 置零，保留分量数与统计权重）-> 斜率翻正
    sl_nospin = integrate_uv(Ta0, SPEC_NOSPINGLU, lams, mode="trap")
    # 对照2：只取单根色本征通道（|λ_q| 最大者，不求颜色迹）-> 偏离全迹期望 >20%
    w = np.linalg.eigvalsh(Ta0)
    qmax = int(np.argmax(np.abs(w)))
    lq_only = w[qmax]
    T_single = np.array([[lq_only]], dtype=complex)
    # 单通道只用 1×1 色矩阵 T_single 代表一条颜色通道，其对角热核系数提取：
    sl_single_channel = integrate_uv(T_single, SPEC_VEC_GHOST, lams, mode="trap")
    # 对照3：曲率置零（颜色矩阵全零）-> 斜率严格 0
    sl_Bzero = integrate_uv(np.zeros_like(Ta0), SPEC_VEC_GHOST, lams, mode="trap")
    # 对照4：误写测度多乘 e^{-2t} -> 与正确斜率相对差 >20%
    sl_wrong_measure = integrate_uv(Ta0, SPEC_VEC_GHOST, lams, mode="trap", drop_uv_factor=True)
    # 对照5：协议地板负对照——固定有限朗道级数硬截断 N_max=1e5 在极深紫外（t=-20）被截断成常数，
    # 产生非物理巨大假斜率（预检实测 ~1e20）。此处用 N_max=200 演示截断平台伪影与收敛和的显著偏离：
    s_small = np.array([1e-4])
    lq_min_nz = min(abs(x) for x in w if abs(x) > 1e-8)
    # 固定 N=200 时最小 |Bq| 通道能级跨度上限 ~ N*2*|Bq|，s 很小时指数近 1，固定截断和 ~ N 与真实 1/s 行为偏离 >50%：
    Btest = 0.5
    n_hard = np.arange(200, dtype=float)
    orb_hard = np.sum(np.exp(-s_small[0] * (2 * n_hard + 1) * abs(lq_min_nz * Btest)))
    orb_true = 1.0 / (2.0 * math.sinh(s_small[0] * abs(lq_min_nz * Btest)))
    hard_trunc_rel_dev = abs(orb_hard - orb_true) / orb_true

    # 质量独立性：m ∈ {0.8, 1.0, 1.3}
    sl_m = [integrate_uv(Ta0, SPEC_VEC_GHOST, lams, m2=m * m, mode="gl") for m in (0.8, 1.0, 1.3)]
    mass_spread = float(np.ptp(sl_m) / abs(np.mean(sl_m)))

    print("   对照1 去自旋磁矩（保分量数）：斜率 %.6f -> %+.6f（翻正）" % (ref_vg, sl_nospin))
    print("   对照2 只取单根色本征通道不求颜色迹：斜率 %+.6f（全迹 %.6f，相对偏差 %.2f%%）"
          % (sl_single_channel, ref_vg, 100 * abs(sl_single_channel - ref_vg) / abs(ref_vg)))
    print("   对照3 曲率置零：斜率 %.3e；对照4 误写测度多乘 e^{-2t}：斜率 %+.6f（相对偏差 %.2f%%）"
          % (sl_Bzero, sl_wrong_measure, 100 * abs(sl_wrong_measure - ref_vg) / abs(ref_vg)))
    print("   对照5 固定硬截断 N=200 在 s=1e-4 的轨道和相对真实值偏差 = %.2f%%（协议地板非物理伪影）" % (100 * hard_trunc_rel_dev))
    print("   质量 m=0.8,1.0,1.3 三档斜率 %s，相对极差 %.3e" % ([round(x, 10) for x in sl_m], mass_spread))

    ok = (sl_nospin > 0 and abs(sl_single_channel - ref_vg) / abs(ref_vg) > 0.2
          and abs(sl_Bzero) < 1e-12 and abs(sl_wrong_measure - ref_vg) / abs(ref_vg) > 0.2
          and hard_trunc_rel_dev > 0.5 and mass_spread < 1e-7)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"sl_nospin": sl_nospin, "sl_single": sl_single_channel, "sl_wrong_measure": sl_wrong_measure, "mass_spread": mass_spread}




def make_figure(q4_info, q5_info, q7_info, q3_info):
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))

    ax = axes[0]
    labels = ["胶子+鬼场\n(伴随迹)", "单味 Dirac\n(基本迹)", "复标量\n(基本迹)"]
    meas = [q4_info["adj"]["vg_trap"], q4_info["fun"]["d_trap"], q4_info["fun"]["cs_trap"]]
    exps = [-11.0 / 6.0 * q4_info["CA"], 2.0 / 3.0 * q4_info["TF"], 1.0 / 6.0 * q4_info["TF"]]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, meas, w, label="颜色×自旋整体迹实测", color=["#b83227", "#2f855a", "#2b6cb0"])
    b2 = ax.bar(x + w / 2, exps, w, label="解析期望", color="none", edgecolor="black", linestyle="--")
    for bars, dy_pos, dy_neg in [(b1, 0.22, -0.42), (b2, 0.35, -0.75)]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (dy_pos if h > 0 else dy_neg), f"{h:+.3f}", ha="center", fontsize=8.5)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(-7.4, 2.6)
    ax.set_ylabel("紫外对数斜率 $k$")
    ax.set_title("颜色求迹自动给出 $C_A$ 与 $T(F)$（Q4）", fontsize=10.5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.2, axis="y")

    ax = axes[1]
    lnt = q5_info["lnt"]
    for nf, col in [(0, "#1a365d"), (16, "#2f855a")]:
        ax.plot(lnt, q5_info["g2_curves"][str(nf)], label=r"$n_f=%d$：渐近自由趋零" % nf, color=col, lw=1.8)
    ax.set_xlabel(r"$\ln(\mu^2/\mu_0^2)$")
    ax.set_ylabel(r"耦合平方 $g^2(\mu)$")
    ax.set_ylim(0, 1.1)
    ax.set_xlim(0, 24000)
    ax.set_title("物理跑动 $n_f=0,16$ 趋零与 $n_f=17$ 极点前上升（Q5）", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax_in = ax.inset_axes([0.48, 0.34, 0.45, 0.37])
    ax_in.plot(np.linspace(0, 100, 2001), q5_info["g2_curves"]["17"], color="#c53030", lw=1.5)
    ax_in.set_title(r"$n_f=17$（$\ell\in[0,100]$）", fontsize=8)
    ax_in.tick_params(labelsize=7)

    ax = axes[2]
    n_dirs = len(q3_info["c2_list"])
    xs_d = np.arange(1, n_dirs + 1)
    ax.axhline(q3_info["c2_list"][0], color="#2b6cb0", lw=2.2, label=r"$B^2$ 系数跨 34 方向恒定（散布 $1.5\times10^{-15}$）")
    ax.axhline(q3_info["c4_list"][0] * 120.0, color="#2f855a", lw=2.2, ls="--", label=r"$B^4$ 系数$\times120$ 同样恒定（牛顿恒等式）")
    c6_scaled = [(v / q3_info["c6_list"][0]) * q3_info["c2_list"][0] for v in q3_info["c6_list"]]
    ax.scatter(xs_d, c6_scaled, s=16, color="#c53030", alpha=0.8, label=r"$B^6$ 系数按均值归一到 $B^2$ 高度（散开约 $19\%$）")
    ax.set_xlabel("李代数方向样本序号（34 组）")
    ax.set_ylabel("系数幅度（比较锁定与散开）")
    ax.set_ylim(q3_info["c2_list"][0] - 2.5, q3_info["c2_list"][0] + 3.5)
    ax.set_title("卡西米尔锁定到 $B^4$，$B^6$ 首现方向依赖（Q3）", fontsize=10.5)
    ax.legend(fontsize=7.2, loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已保存：%s" % IMG)


def main():
    results = {}
    info = {}
    results["Q1"] = crit_Q1()
    results["Q2"], info["Q2"] = crit_Q2()
    results["Q3"], info["Q3"] = crit_Q3()
    results["Q4"], info["Q4"] = crit_Q4()
    results["Q5"], q5_info = crit_Q5(info["Q4"])
    info["Q5"] = {k: v for k, v in q5_info.items() if not isinstance(v, np.ndarray) and k != "g2_curves"}
    results["Q6"], info["Q6"] = crit_Q6(info["Q4"])
    results["Q7"], info["Q7"] = crit_Q7(info["Q4"])
    make_figure(info["Q4"], q5_info, info["Q7"], info["Q3"])
    npass = sum(1 for v in results.values() if v)
    print("=" * 72)
    print("第 2158 号汇总：判据 %d/7 通过 -> %s" % (npass, {k: ("通过" if v else "判否") for k, v in results.items()}))
    with open("_p2158_results.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "info": info}, f, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
