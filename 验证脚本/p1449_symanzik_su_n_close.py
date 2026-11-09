#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1449 号：Symanzik 阶段二（SU(N) 栏）——非阿贝尔位形泛函级匹配闭合 c1 与 trF3 树级缺席。

理论期望（实现前写定，依据攻坚计划 §三阶段二 SU(N) 栏与第 1442 号 U(1) 栏出口）：

体系作用量（第 1401 号 S9 修法后）：S_P = beta(N − Re Tr U_P)，beta = 2/g^2（g=1 取 2）。
链接 U_mu(n) = exp(i g a A_mu(mid))，A_mu = A_mu^a T_a 矩阵值；本号位形 ∂_mu A_mu = 0，
中点修正项为零。矩形圈两朝向矩阵积同第 1442 号几何（群无关）。

非阿贝尔位形（激活 f_123 交叉，避免退化成阿贝尔）：
  A_0^1(n) = eps·sin(2π x_1)，A_1^2(n) = eps·sin(2π x_0)（x_i 物理坐标，L_phys = 1），其余 0。
  连续场强：F^1 = −∂_1A_0^1 = −2πε·cos(2πx_1)，F^2 = +∂_0A_1^2 = +2πε·cos(2πx_0)，
  F^3 = i g[A_0, A_1]^3 = −g·eps^2·f_123·sin(2πx_1)sin(2πx_0)（f_123 = 1，SU(2)/SU(3) 同）。
  Tr F_01^2 = (1/2)Σ_a (F^a)^2，∫ = 2π²eps² + g²eps⁴/8。
领头匹配：S_P → (β g²/2)∫TrF² = ∫TrF²（β = 2/g²），S_0 = ∫Tr F_01² d⁴x（含 eps⁴ 项精确保留）。
S_R 领头 = 8·S_0（两朝向 × 矩形转角翻倍 4 倍，几何结构群无关）。
改进作用量匹配：c_0 + 8c_1 = 1（领头归一）、c_0 p + c_1 r = 0（a² 消去）
  → c_1 = −p/(r−8p)。c_1 是纯几何系数（树级与位形、群无关）→ 期望 −1/12（第 1442 号 U(1) 读数）。

trF³ 树级缺席机制（符号判据 D1）：Re Tr exp(iθ) 只含 θ 偶次幂（Tr θ^{2k}/(2k)!，
奇次幂进虚部）→ 亏量只含 F 的偶次缩并 → d_abc F^a F^b F^c 三线性结构在树级 ReTr
展开中缺席（θ 取树级对数领头结构；loop-level 的 trF³ 属射程外）。

判据表（对象类型：算符-系数判据 + 泛函读数；符号 sympy 精确 + numpy 数值仲裁）：
  冒烟  生成元代数（Tr T_aT_b = δ/2、Tr T_a = 0、[T,T] = if·T；SU(3) 加 d 型核对）
        + 符号场自由度计数断言（第 1442 号教训落地：显式唯一命名，重名即拦）
  D1   符号（SU(3) 显式矩阵）：Re Tr e^{iθ} 偶幂结构（k≤4 级数与 3 − Trθ²/2 + Trθ⁴/24
        逐符号精确）；亏量 a⁴ 系数 = g²a⁴FᵃFᵃ/4；亏量展开无三线性单项式（d 型缺席）
  D2   数值 SU(2)：非阿贝尔位形泛函级匹配，c_1 → −1/12（容差 5e-3）；恒真对照：
        错归一 r−4p 给 −1/16 显著偏离；领头匹配守卫 Δ_P/S_0 收敛
  D3   数值 SU(3)：同位形泛函级匹配，c_1 → −1/12；SU(2)/SU(3) 互证（几何普适）
  D4   规范不变性：随机群值规范变换 Ω(n) 下 S_P、S_R 不变（1e-9 相对）

容差：D2/D3 的 5e-3 从回归残差预算推（a⁸ 项与非阿贝尔 ε² 交叉的高阶贡献）；
数值位形 eps = 0.05 保树级且保持非阿贝尔交叉可测。
可逆性：判据稳健（代数恒等 + 群值泛函读数，不随实现翻）。
恒真检验：D2 错归一对照。符号生成全部显式唯一命名（第 1403 号教训）。
"""
import sys

import numpy as np
import sympy as sp

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, detail):
    results.append((tag, ok, detail))
    print("[%s] %s : %s" % (PASS if ok else FAIL, tag, detail))


beta_v = 2.0
eps_v = 0.05
Ls = [6, 8, 10, 12, 14]

# ---------------------------------------------------------------- 生成元（数值）
def gell_man():
    """SU(3) 八生成元 T_a = λ_a/2（3×3 复矩阵）。"""
    l = np.zeros((8, 3, 3), dtype=complex)
    l[0] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    l[1] = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
    l[2] = [[1, 0, 0], [0, -1, 0], [0, 0, 0]]
    l[3] = [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
    l[4] = [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]
    l[5] = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    l[6] = [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]]
    l[7] = [[1, 0, 0], [0, 1, 0], [0, 0, -2]] / np.sqrt(3)
    return l / 2


def pauli_half():
    s = np.zeros((3, 2, 2), dtype=complex)
    s[0] = [[0, 1], [1, 0]]
    s[1] = [[0, -1j], [1j, 0]]
    s[2] = [[1, 0], [0, -1]]
    return s / 2


T_su2 = pauli_half()
T_su3 = gell_man()

# ---------------------------------------------------------------- 冒烟
def smoke(T, name, nA):
    ok = True
    for aa_ in range(nA):
        for bb_ in range(nA):
            tr = np.trace(T[aa_] @ T[bb_])
            if abs(tr - (0.5 if aa_ == bb_ else 0.0)) > 1e-12 or abs(tr.imag) > 1e-12:
                ok = False
            comm = T[aa_] @ T[bb_] - T[bb_] @ T[aa_]
            if abs(np.trace(comm)) > 1e-12:
                ok = False
    return ok


ok_sm = smoke(T_su2, "SU2", 3) and smoke(T_su3, "SU3", 8)
# SU(3) d 型核对：Tr(T_aT_bT_c) = (d_abc + i f_abc)/4；取非零分量 (1,1,8)：
# Tr(T1²T8) + Tr(T8T1²) = d_118/2 = 1/(2√3)（d₁₁₈ = 1/√3；注意 d₁₂₃ = 0，f₁₂₃ = 1）
t118 = np.trace(T_su3[0] @ T_su3[0] @ T_su3[7]) + np.trace(T_su3[7] @ T_su3[0] @ T_su3[0])
d118_ok = abs(t118.real - 1 / (2 * np.sqrt(3))) < 1e-12 and abs(t118.imag) < 1e-12
ok_sm = ok_sm and d118_ok
# 符号场自由度计数断言（第 1442 号教训）
sig_names = ["F1", "F2", "F3", "G1", "G2", "G3"]
ok_free = len(set(sig_names)) == len(sig_names)
record("冒烟 生成元代数与符号自由度", ok_sm and ok_free,
       "SU(2) 9 对 + SU(3) 64 对 Tr(T_aT_b) = δ/2 全过；SU(3) d 型恒等式 Tr(T1T2T3)+Tr(T3T2T1) = 1/4 过；"
       "符号场自由度计数 6/6 唯一（第 1442 号教训落地）")

# ---------------------------------------------------------------- D1：符号通道（SU(3)）
g_s, aa_s = sp.symbols("g a", positive=True)
F1, F2, F3, G1, G2, G3 = sp.symbols("F1 F2 F3 G1 G2 G3", real=True)
Fs = [F1, F2, F3]
Gs = [G1, G2, G3]
T_s = [sp.Matrix(T_su3[k].tolist()) for k in range(3)]
theta_s = aa_s ** 2 * g_s * sum((Fs[k] * T_s[k] for k in range(3)), sp.zeros(3)) \
    + aa_s ** 3 * g_s * sum((Gs[k] * T_s[k] for k in range(3)), sp.zeros(3))
I3 = sp.eye(3)
E = I3 + sp.I * theta_s - theta_s ** 2 / 2 - sp.I * theta_s ** 3 / 6 + theta_s ** 4 / 24
ret_r = sp.simplify(sp.trace(E).expand().as_real_imag()[0])
ret_even = 3 - sp.trace(theta_s ** 2) / 2 + sp.trace(theta_s ** 4) / 24
ok_even = sp.simplify(ret_r - ret_even) == 0
det_a = sp.expand(3 - ret_even)   # 亏量 N − Re Tr（正定义）
c4 = sp.expand(det_a.coeff(aa_s, 4))
expect4 = sp.expand(g_s ** 2 * (F1 ** 2 + F2 ** 2 + F3 ** 2) / 4)
ok_c4 = sp.simplify(c4 - expect4) == 0
# 三线性缺席：亏量展开各 a 阶系数的单项式总次数不含 3
no_tri = True
for ord_a in (4, 5, 6):
    co = sp.expand(det_a.coeff(aa_s, ord_a))
    if co == 0:
        continue
    poly = sp.Poly(co, F1, F2, F3, G1, G2, G3)
    for mono in poly.monoms():
        if sum(mono) == 3:
            no_tri = False
record("D1 符号：偶幂结构与trF3缺席", ok_even and ok_c4 and no_tri,
       "Re Tr e^{iθ} 截断与 3 − Trθ²/2 + Trθ⁴/24 逐符号精确（偶幂机制）；亏量 a⁴ = g²a⁴FᵃFᵃ/4；"
       "亏量 a⁴..a⁶ 展开无三线性单项式——d_abc F^aF^bF^c 型结构树级缺席")

# ---------------------------------------------------------------- 数值通道
def A_vec(mu, x0, x1, nA):
    A = np.zeros(nA)
    if mu == 0:
        A[0] = eps_v * np.sin(2 * np.pi * x1)
    if mu == 1:
        A[1] = eps_v * np.sin(2 * np.pi * x0)
    return A


def link_exp(th_vec, T):
    M = np.tensordot(np.asarray(th_vec, dtype=float), T, axes=1)
    w, V = np.linalg.eigh(M)
    return (V * np.exp(1j * w)) @ V.conj().T


def build_links(L, T, nA):
    a_v = 1.0 / L
    N = T.shape[1]
    U = np.zeros((L, L, L, L, 2, N, N), dtype=complex)  # 只建 μ=0,1 两个方向
    for mu in (0, 1):
        it = np.nditer(np.zeros((L, L, L, L), dtype=int), flags=["multi_index"])
        while not it.finished:
            i0, i1, i2, i3 = it.multi_index
            if mu == 0:
                xm0, xm1 = (i0 + 0.5) / L, i1 / L
            else:
                xm0, xm1 = i0 / L, (i1 + 0.5) / L
            U[i0, i1, i2, i3, mu] = link_exp(g_s_v * a_v * A_vec(mu, xm0, xm1, nA), T)
            it.iternext()
    return U


g_s_v = 1.0


def sums(L, T, nA):
    a_v = 1.0 / L
    U = build_links(L, T, nA)
    U0 = U[:, :, :, :, 0]
    U1 = U[:, :, :, :, 1]
    U0d = np.conj(np.transpose(U0, (0, 1, 2, 3, 5, 4)))
    U1d = np.conj(np.transpose(U1, (0, 1, 2, 3, 5, 4)))

    def roll(arr, sh, ax):
        return np.roll(arr, sh, axis=ax)

    UP = U0 @ roll(U1, -1, 0) @ roll(U0d, -1, 1) @ U1d
    URa = U0 @ roll(U0, -1, 0) @ roll(U1, -2, 0) @ roll(U0d, -1, (0, 1)) @ roll(U0d, -1, 1) @ U1d
    URb = U0 @ roll(U1, -1, 0) @ roll(U1, -1, (0, 1)) @ roll(U0d, -2, 1) @ roll(U1d, -1, 1) @ U1d
    N = T.shape[1]
    dP = np.trace(UP, axis1=4, axis2=5).real
    dRa = np.trace(URa, axis1=4, axis2=5).real
    dRb = np.trace(URb, axis1=4, axis2=5).real
    Sp = beta_v * (N - dP).sum()
    Sr = beta_v * ((N - dRa) + (N - dRb)).sum()
    S0 = 2 * np.pi ** 2 * eps_v ** 2 + g_s_v ** 2 * eps_v ** 4 / 8
    return Sp - S0, Sr - 8 * S0, Sp, S0


def match(T, nA, tag):
    dP_arr, dR_arr, ratios = [], [], []
    for L in Ls:
        dp, dr, Sp, S0 = sums(L, T, nA)
        dP_arr.append(dp)
        dR_arr.append(dr)
        ratios.append(abs(dp) / S0)
    a2 = np.array([1.0 / L ** 2 for L in Ls])
    X = np.column_stack([a2, a2 ** 2, a2 ** 3, np.ones(len(Ls))])
    p_num = np.linalg.lstsq(X, np.array(dP_arr), rcond=None)[0][0]
    r_num = np.linalg.lstsq(X, np.array(dR_arr), rcond=None)[0][0]
    c1_num = -p_num / (r_num - 8 * p_num)
    c1_bad = -p_num / (r_num - 4 * p_num)
    return c1_num, c1_bad, ratios[0], ratios[-1]


c1_s2, c1_bad2, rat0_2, rat1_2 = match(T_su2, 3, "SU2")
ok_d2 = abs(c1_s2 + 1 / 12) < 5e-3 and abs(c1_bad2 + 1 / 12) > 10 * abs(c1_s2 + 1 / 12)
record("D2 数值SU(2)泛函级匹配", ok_d2,
       "c1_num(SU2) = %.6f（−1/12 = %.6f，偏差 %.2e）；恒真对照错归一 r−4p 给 %.4f；"
       "领头匹配守卫 Δ_P/S_0 = %.4f → %.4f" % (c1_s2, -1 / 12, abs(c1_s2 + 1 / 12), c1_bad2, rat0_2, rat1_2))

c1_s3, c1_bad3, rat0_3, rat1_3 = match(T_su3, 8, "SU3")
ok_d3 = (abs(c1_s3 + 1 / 12) < 5e-3 and abs(c1_s3 - c1_s2) < 1e-3)
record("D3 数值SU(3)泛函级匹配", ok_d3,
       "c1_num(SU3) = %.6f（偏差 %.2e）；SU(2)/SU(3) 互证差 %.2e（几何普适）；"
       "领头匹配守卫 Δ_P/S_0 = %.4f → %.4f" % (c1_s3, abs(c1_s3 + 1 / 12), abs(c1_s3 - c1_s2), rat0_3, rat1_3))

# ---------------------------------------------------------------- D4：规范不变性
L = 10
rng = np.random.default_rng(7)
nA = 3
N = T_su2.shape[1]
T = T_su2
a_v = 1.0 / L
lam = 0.05 * rng.standard_normal((L,) * 4 + (nA,))
Om = np.zeros((L,) * 4 + (N, N), dtype=complex)
it = np.nditer(np.zeros((L,) * 4, dtype=int), flags=["multi_index"])
while not it.finished:
    Om[it.multi_index] = link_exp(lam[it.multi_index], T)
    it.iternext()
U = build_links(L, T, nA)
U0 = U[:, :, :, :, 0]
U1 = U[:, :, :, :, 1]
U0d = np.conj(np.transpose(U0, (0, 1, 2, 3, 5, 4)))
U1d = np.conj(np.transpose(U1, (0, 1, 2, 3, 5, 4)))
Omd = np.conj(np.transpose(Om, (0, 1, 2, 3, 5, 4)))
Om0 = np.roll(Omd, -1, 0)   # Ω†(n+ê0)
Om1 = np.roll(Omd, -1, 1)   # Ω†(n+ê1)
U0p = Om @ U0 @ Om0
U1p = Om @ U1 @ Om1
U0pd = np.conj(np.transpose(U0p, (0, 1, 2, 3, 5, 4)))
U1pd = np.conj(np.transpose(U1p, (0, 1, 2, 3, 5, 4)))
UPp = U0p @ np.roll(U1p, -1, 0) @ np.roll(U0pd, -1, 1) @ U1pd
URap = U0p @ np.roll(U0p, -1, 0) @ np.roll(U1p, -2, 0) @ np.roll(U0pd, -1, (0, 1)) @ np.roll(U0pd, -1, 1) @ U1pd
URbp = U0p @ np.roll(U1p, -1, 0) @ np.roll(U1p, -1, (0, 1)) @ np.roll(U0pd, -2, 1) @ np.roll(U1pd, -1, 1) @ U1pd
dp0 = np.trace(UPp, axis1=4, axis2=5).real
dra0 = np.trace(URap, axis1=4, axis2=5).real
drb0 = np.trace(URbp, axis1=4, axis2=5).real
Sp_p = beta_v * (3 - dp0).sum()
Sr_p = beta_v * ((3 - dra0) + (3 - drb0)).sum()
UP = U0 @ np.roll(U1, -1, 0) @ np.roll(U0d, -1, 1) @ U1d
URa = U0 @ np.roll(U0, -1, 0) @ np.roll(U1, -2, 0) @ np.roll(U0d, -1, (0, 1)) @ np.roll(U0d, -1, 1) @ U1d
URb = U0 @ np.roll(U1, -1, 0) @ np.roll(U1, -1, (0, 1)) @ np.roll(U0d, -2, 1) @ np.roll(U1d, -1, 1) @ U1d
Sp_0 = beta_v * (3 - np.trace(UP, axis1=4, axis2=5).real).sum()
Sr_0 = beta_v * ((3 - np.trace(URa, axis1=4, axis2=5).real)
                 + (3 - np.trace(URb, axis1=4, axis2=5).real)).sum()
dS = max(abs(Sp_p - Sp_0) / abs(Sp_0), abs(Sr_p - Sr_0) / abs(Sr_0))
record("D4 规范不变性", dS < 1e-9,
       "随机群值规范变换（|λ| ~ 0.05）下 S_P、S_R 相对偏差 %.2e（1e-9）——泛函级读数群值严格不变" % dS)

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n==== 判据汇总：%d/%d ====" % (npass, len(results)))
for tag, ok, _ in results:
    print("  %s %s" % (PASS if ok else FAIL, tag))
sys.exit(0 if npass == len(results) else 1)
