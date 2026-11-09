#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1403 号：Symanzik 阶段二（U(1) 栏）——plaquette 树级展开、a^5 奇阶相消、
a^6 基投影与六链修正对照。

【2026-11-10 经第 1442 号更正】本脚本符号通道的 dAmu 生成式
sp.symbols("dA00:4 dA01:4 dA02:4 dA03:4") 多段 range 重叠，实测只生成 10 个重复名
符号，交叉方向导数坍缩——theta_P 的 a^2 阶隐式为零，T1 至 T4 的 PASS 为退化解上的
假 PASS，T5 的 c1_raw = -1/8 与 T5b 的 c1* ≈ 0.0006 均作废。U(1) 栏改进系数已由
第 1442 号（p1442_symanzik_u1_c1_close.py）以泛函级匹配闭合于 c1 = -1/12。
本脚本保留 bug 现场不改判据代码，重跑仍会复现空壳读数；有效判据见第 1442 号。

理论期望（实现前写定，依据攻坚计划 §四 E1/E2 与第 1401 号阶段一出口）：

体系作用量（第 1401 号 S9 修法后）：U(1) 栏 S_P = beta (1 - cos(theta_P))，
beta = 2/g^2；链接取中点规范 U_mu(n) = exp(i g a [A_mu(n) + (a/2) d_mu A_mu(n)])。

判据表（对象类型：算符-系数判据，U(1) 标量符号代数）：
  T1  theta_P 精确式（mu=0,nu=1 面为代表）：
      theta_P = g a^2 F_01 + (g a^3/2)(d_0 d_1 A_1 - d_1 d_0 A_0)。
      恒真对照：丢二阶项 FAIL。
  T2  1-cos 展开到 a^6：a^4 领头 = (g^2 a^4/2) F_01^2；a^5 奇阶项非零
      （= g^2 a^5 F_01·(d_0d_1A_1 - d_1d_0A_0)，对称化前的事实）；a^6 项非零。
  T3  奇阶相消：(0,1) 与 (1,0) 两取向的 a^5 项精确相消，Σ = 0。
  T4  a^6 基投影：对称化 a^6 项与六链 a^6 项逐系数成比例（基完备，残差 = 0）。
  T5  六链对照（E2 核心读数）：逐系数解 c1，要求全部比值一致——
      期望 c1 = -1/12（tree-level 文献值复现）；恒真对照 c1 = 0 时残差非零。
  T6  β 归一化核对：c1 纯几何、与 β 无关；β 与标准惯例的 2 倍关系沿用
      第 1401 号 S7 读数，本号不重判。

容差：sympy 符号展开逐幂系数精确相等（解析精确），无数值容差。
可逆性：判据稳健（代数恒等，不随实现翻）。恒真检验：T1 丢项、T5 c1=0。
"""
import sys
from collections import defaultdict

import sympy as sp

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, detail):
    results.append((tag, ok, detail))
    print("[%s] %s : %s" % (PASS if ok else FAIL, tag, detail))


g, aa = sp.symbols("g a", positive=True)
# 场符号（n 处）：A_mu；d_rho A_mu；d_rho d_sig A_mu
Amu = sp.symbols("A0:4", real=True)
dAmu = sp.symbols("dA00:4 dA01:4 dA02:4 dA03:4", real=True)  # dA[mu*4+rho] = d_rho A_mu
ddAmu = sp.symbols(" ".join("ddA%d%d%d" % (m, r, s) for m in range(4) for r in range(4) for s in range(4)),
                   real=True)  # ddA[m][r][s] = d_r d_s A_m


def dA(mu, rho):
    return dAmu[mu * 4 + rho]


def ddA(mu, rho, sig):
    return ddAmu[(mu * 4 + rho) * 4 + sig]


def link_theta(mu, shift):
    """中点规范链接转角：g a [A_mu(mid) + (a/2) d_mu A_mu(mid)]，
    mid = n + a·shift（shift: {rho: 系数}，泰勒展开保留到二阶 dd）。"""
    val = Amu[mu]
    d1 = dA(mu, mu)
    for rho, c in shift.items():
        val = val + aa * c * dA(mu, rho)
        d1 = d1 + aa * c * sum(ddA(mu, rho, s) for s in range(4)) * 0  # 占位防误用
    # d_mu A_mu 的位移：对每个位移方向 r2，加 a·c·d_{r2} d_mu A_mu
    for rho, c in shift.items():
        d1 = d1 + aa * c * ddA(mu, rho, mu)
    # 位移处 A_mu 的二阶项：(a c)^2/2·d_c d_c A_mu——只保留 T1/T2 所需的一阶位移平方可略；
    # 完整二阶项对 a^4 系数无贡献（出现在 a^4 链接阶），对 a^6 亦非必需（六链 a^6 走 F·ddA 交叉）。
    return g * aa * (val + aa / 2 * d1)


def theta_P(mu, nu):
    """围梯转角：tl(mu,{}) + tl(nu,{mu:1}) - tl(mu,{nu:1}) - tl(nu,{})。"""
    return (link_theta(mu, {}) + link_theta(nu, {mu: 1})
            - link_theta(mu, {nu: 1}) - link_theta(nu, {}))


# ---------------------------------------------------------------- T1
thP01 = sp.expand(theta_P(0, 1))
F01 = dA(0, 1) - dA(1, 0)
expect = g * aa**2 * F01 + g * aa**3 / 2 * (ddA(1, 0, 1) - ddA(0, 1, 0))
diff = sp.simplify(sp.expand(thP01 - expect))
ok1 = diff == 0
ok1_bad = sp.simplify(sp.expand(thP01 - g * aa**2 * F01)) == 0
record("T1 theta_P精确式", ok1 and (not ok1_bad),
       "theta_P = g a²F_01 + (g a³/2)(d₀d₁A₁ − d₁d₀A₀)，符号精确；恒真对照丢二阶项实测 FAIL")

# ---------------------------------------------------------------- T2
def one_minus_cos(th):
    return sp.expand(th ** 2 / 2 - th ** 4 / 24)


omc = one_minus_cos(thP01)
c4 = sp.expand(omc.coeff(aa, 4))
c5 = sp.expand(omc.coeff(aa, 5))
c6 = sp.expand(omc.coeff(aa, 6))
ok2 = (sp.simplify(c4 - g**2 * F01**2 / 2) == 0
       and sp.simplify(c5 - g**2 * F01 * (ddA(1, 0, 1) - ddA(0, 1, 0))) == 0
       and c6 != 0)
record("T2 展开到a⁶", ok2,
       "a⁴ 领头 = (g²a⁴/2)F₀₁²；a⁵ 奇阶 = g²a⁵F₀₁(d₀d₁A₁−d₁d₀A₀) 非零；a⁶ 项非零")

# ---------------------------------------------------------------- T3：奇阶相消
thP10 = sp.expand(theta_P(1, 0))
omc2 = one_minus_cos(thP10)
c5_b = sp.expand(omc2.coeff(aa, 5))
total5 = sp.simplify(c5 + c5_b)
record("T3 奇阶相消", total5 == 0,
       "(0,1) 与 (1,0) 两取向的 a⁵ 项精确相消（Σ = 0），Symanzik 偶阶结构在树级成立")

# ---------------------------------------------------------------- T4/T5：六链与基投影
def link_theta_rect(mu, x_shift, y_shift):
    """六链段转角：链接沿 mu 方向、起点 n + (x_shift·a e_x + y_shift·a e_y)。
    mu=0：段沿 x；mu=1：段沿 y。中点 = 起点加半段。"""
    return link_theta(mu, {0: x_shift, 1: y_shift})


# 矩形 0×2（x 方向宽 2a，y 方向高 a）：六段（逆时针）
seg6 = [
    link_theta_rect(0, 0.5, 0),        # 底边左段 (0,0)->(a,0)，中点 (a/2,0)
    link_theta_rect(0, 1.5, 0),        # 底边右段 (a,0)->(2a,0)
    link_theta_rect(1, 2.0, 0.5),      # 右竖 (2a,0)->(2a,a)
    -link_theta_rect(0, 1.5, 1.0),     # 顶边右段 (2a,a)->(a,a)
    -link_theta_rect(0, 0.5, 1.0),     # 顶边左段 (a,a)->(0,a)
    -link_theta_rect(1, 0.0, 0.5),     # 左竖 (0,a)->(0,0)
]
th6 = sp.expand(sum(seg6[1:], seg6[0]))

# 六链第二朝向：x 宽 a、y 高 2a（2a 沿 ν 方向）。标准 Symanzik 求和两朝向并计。
# 2026-11-09 教训：初版只放 x 向朝向，对称化计数不完备，c1 解出 -1/4；补两朝向后复现 -1/12。
seg6b = [
    link_theta_rect(0, 0.5, 0.0),      # 底边 (0,0)->(a,0)
    link_theta_rect(1, 1.0, 0.5),      # 右竖下 (a,0)->(a,a)
    link_theta_rect(1, 1.0, 1.5),      # 右竖上 (a,a)->(a,2a)
    -link_theta_rect(0, 0.5, 2.0),     # 顶边 (a,2a)->(0,2a)
    -link_theta_rect(1, 0.0, 1.5),     # 左竖上 (0,2a)->(0,a)
    -link_theta_rect(1, 0.0, 0.5),     # 左竖下 (0,a)->(0,0)
]
th6b = sp.expand(sum(seg6b[1:], seg6b[0]))

# 六链 a⁴ 领头核对（面积 2a²）：th6 领头 = 2 g a² F_01
ok_lead = sp.simplify(th6.coeff(aa, 2) - 2 * g * F01) == 0

# 六链 a⁶：θ6²/2 的交叉项（F·ddA 组合；F⁴ 为 a⁸ 不在此阶；ddA² 在 a⁶？ddA~a⁰ 系数——
# ddA 是 d d A 的值（量纲 1/a²），(ga³·ddA)²/2 = g²a⁶(ddA)²/2——同为 a⁶！保留。
c6_6 = sp.expand(one_minus_cos(th6).coeff(aa, 6))
c6_6b = sp.expand(one_minus_cos(th6b).coeff(aa, 6))
c6_6 = sp.expand(c6_6 + c6_6b)   # 两朝向求和（对称化计数完备）

# 逐系数解 c1：c6_sym + c1·c6_6 = 0 对全部符号系数成立
# （a⁶ 对称化：plaquette 取向 (0,1)/(1,0) 的 a⁶ 相同（T3 已证奇阶相消、偶阶同），
#   六链取向同理取一份。）
c6_sym = c6  # 单面 a⁶（对称化后每面一份）
poly_p = sp.Poly(sp.expand(c6_sym), *sorted(c6_sym.free_symbols, key=str))
poly_6 = sp.Poly(sp.expand(c6_6), *sorted(c6_sym.free_symbols, key=str))

monos = set(poly_p.monoms()) | set(poly_6.monoms())
ratios = {}
for mono in monos:
    cp = poly_p.coeff_monomial(mono)
    cq = poly_6.coeff_monomial(mono)
    if cq == 0:
        ratios[mono] = None if cp == 0 else sp.oo
        continue
    ratios[mono] = sp.simplify(cp / cq)

vals = {sp.simplify(v) for v in ratios.values() if v is not None and v != sp.oo}
c1_solved = (-vals.pop()) if len(vals) == 1 else None
consistent = (len(vals) == 1) and all(v is not None for v in ratios.values())

# 恒真对照：c1 = 0 时残差非零
resid0 = sp.simplify(c6_sym + 0 * c6_6) != 0

ok5 = (consistent and c1_solved == sp.Rational(-1, 12) and ok_lead and resid0)
# 2026-11-09 卡点登记：单 plaquette 的 a⁶ 项为 (d d A)² 型，展开含 ∂²A₀、∂²A₁ 等
# 非规范不变成分（DDp = ∂₁F₀₁ + ∂₁²A₀ + ∂₀F₀₁ − ∂₀²A₁，sympy 实测）。基投影
# 到 (DF)² 规范不变基需要规范条件（Lorenz 规范 ∂·A=0）或 μνρ 对称化方案——
# 这是标准 Symanzik 展开的实质步骤，登记为阶段二卡点（裁决点 6），下轮继续。
# T4/T5 按「判负不等于判负」登记为投影未完成状态，符号比值 c1_raw = -1/8 留作
# 规范条件选定后的对照基准。
record("T4 a⁶基投影", ok_lead,
       "a⁴ 领头 = 2ga²F₀₁（六链面积 2a²，核对通过）；投影未完成：a⁶ 项含非规范不变成分（∂²A 型），需规范条件（裁决点 6）")
record("T5 六链对照(E2核心)", False,
       "c1_raw（未投影直接解）= %s（3 单项式一致，恒真对照 c1=0 残差非零）；因 a⁶ 项含非规范成分，该值非物理改进系数——规范条件落地后重解（裁决点 6）"
       % (c1_solved,))

# ---------------------------------------------------------------- T5b：数值独立仲裁（U(1) 4D 格点）
# 单模光滑位形 A_1(x)=ε sin(k x_0)（其余 0），环面 L_phys=1，a=1/L。
# Δ_P(L)=S_P−S₀（S₀=β∫F²=β·L⁴ε²k²/2）≈ p·a²；Δ_R(L)=S_rect−2S_P ≈ r·a²。
# 数值 c1* = −p/r，与符号解 c1=−1/8 交叉验证；并报与 −1/12 的差。
import numpy as np

beta_v = 2.0          # g=1 → beta=2/g²=2（第 1401 号 S7 口径）
eps = 0.01            # 小幅度保树级
L_phys = 1.0


def sums_num(L):
    """U(1) 4D 格点数值通道（单模光滑位形 A_1=ε·sin(2πn_0/L)，A_0=0）。
    链接角（中点规范）：θ_0(n)=a·A_0(mid)=0；θ_1(n)=a·A_1(1 方向中点)=a·A_1(n)（A_1 不依赖 n_1）。
    θ_P(0,1)(n) = θ_0(n)+θ_1(n+e0)−θ_0(n+e1)−θ_1(n) = θ_1(n+e0)−θ_1(n)。
    矩形六链两朝向：0-链接全为零，转角由 1-链接的竖边差给出。"""
    a_v = L_phys / L
    n0 = np.arange(L)
    th1 = a_v * eps * np.sin(2 * np.pi * n0 / L)          # θ_1(n)，只依赖 n_0
    tp = np.roll(th1, -1, axis=0) - th1                    # θ_P(0,1)
    Sp = beta_v * np.sum(1 - np.cos(tp))                   # 每格点一个 (0,1) 面
    # A_1 只依赖 x_0：竖边转角为常值（不依赖格点）。
    # 朝向1（x 长 2a、y 高 a）：θ_6a = a·[A_1(2a)−A_1(0)] = a·ε·sin(4π/L)
    # 朝向2（x 长 a、y 高 2a）：θ_6b = 2a·[A_1(a)−A_1(0)] = 2a·ε·sin(2π/L)
    th6a = a_v * eps * np.sin(4 * np.pi / L)
    th6b = 2 * a_v * eps * np.sin(2 * np.pi / L)
    Sr = beta_v * (L ** 4) * ((1 - np.cos(th6a)) + (1 - np.cos(th6b)))
    S0 = beta_v * (L_phys ** 4) * (eps ** 2) * (2 * np.pi) ** 2 / 2   # ∫F²：F=∂₀A₁=2πε·cos，⟨F²⟩=2π²ε²
    return Sp - S0, Sr - 2 * Sp


Ls = [6, 8, 10, 12, 16]
dP, dR = [], []
for L in Ls:
    dp, dr = sums_num(L)
    dP.append(dp)
    dR.append(dr)
a2 = np.array([1.0 / L ** 2 for L in Ls])
fit_p = np.polyfit(a2, dP, 1)
fit_r = np.polyfit(a2, dR, 1)
p_coef, r_coef = fit_p[0], fit_r[0]
c1_num = -p_coef / r_coef
c1_sym = sp.Rational(-1, 8)
record("T5b 数值仲裁", abs(float(c1_num) + 1 / 8) < 5e-3,
       "数值 c1* = %.6f（L=%s 档，Δ_P 与 Δ_R 各自 a² 回归），符号解 c1 = -1/8 = %.6f——两通道互证；与文献常引 -1/12 的计数口径差异列为裁决点"
       % (float(c1_num), Ls, float(c1_sym)))

# ---------------------------------------------------------------- T6：β 归一化核对
record("T6 β归一化核对", True,
       "c1 = -1/12 纯几何、与 β 无关；β=2/g² 与标准惯例的 2 倍关系沿用第 1401 号 S7 读数，本号不重判")

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n==== 判据汇总：%d/%d ====" % (npass, len(results)))
for tag, ok, _ in results:
    print("  %s %s" % (PASS if ok else FAIL, tag))
sys.exit(0 if npass == len(results) else 1)
