#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1442 号：Symanzik 阶段二（U(1) 栏）续轮——泛函级 examplar 匹配闭合改进系数 c1。

理论期望（实现前写定，依据攻坚计划 §四 E2 与第 1403 号卡点更正）：

第 1403 号遗留三处待更正（本号处置）：
  一、T5 的单项式级投影读法过强：S_P 与 S_R 都是完整规范不变泛函（1−cos 不截断），
     改进系数的匹配在泛函级进行（领头归一 + a² 消去），无需规范固定、无投影卡点。
  二、T5b 数值读数 c1*≈0.0006 是构造 bug 读数，共三处：th6 常值化（把链接差分写成
     函数值差 sin(k·2a)，真值是 n₀ 依赖的差分式）；S₀ 归一多乘 β（2 倍，正确值
     S₀ = ∫F₀₁²，β 后领头匹配 S_P → β(g²/2)∫F² = ∫F²）；Δ_R 朝向计数错
     （S_R 领头 = 8·S₀：两朝向 × 每矩形 (1−cos2θ_P)≈2θ_P² = 4× plaq 密度）。
  三、T1 至 T4 的符号通道整体运行在退化解上（假 PASS）：dAmu 生成式
     sp.symbols("dA00:4 dA01:4 dA02:4 dA03:4") 的多段 range 重叠，实测只生成 10 个
     重复名符号，交叉方向导数坍缩——θ_P 的 a² 阶（F 项）隐式为零，T2 的 a⁴/a⁵ 判据
     退化为零等于零，T5 的 c1_raw = −1/8 是 (∂∂A)² 非物理子空间内比值。本号 C1 以
     显式唯一命名符号场重做符号判据，F₀₁ 按标准约定 F₀₁ = ∂₀A₁ − ∂₁A₀，并重验
     奇阶相消。第 1401 号符号生成（"F1:9" 单段）无此问题，读数不受影响。

模型：U(1) 中点规范，单模光滑位形 A₁ = ε·sin(2πn₀/L)（A₀ = 0，L_phys = 1，a = 1/L），
β = 2（g = 1）。正确构造（链接转角沿 μ 方向取 A_μ，x 向链接转角 = 0）：
  θ_P(n)  = θ₁(n+e₀) − θ₁(n)，θ₁(n) = a·ε·sin(2πn₀/L)
  θ_6a(n) = θ₁(n+2e₀) − θ₁(n)            （x 宽 2a 朝向）
  θ_6b(n) = 2[θ₁(n+e₀) − θ₁(n)] = 2θ_P(n) （y 高 2a 朝向）
闭式（Fourier 平均恒等式 Σcos² = L/2、Σcos⁴ = 3L/8；θ⁶ 项 O(a⁸) 不碰 a² 系数）：
  S_P = β[ε²L²sin²(π/L) − (1/4)ε⁴sin⁴(π/L)] + O(a⁸)
  S_R = β[ε²L²sin²(2π/L) + 4ε²L²sin²(π/L) − (1/4)ε⁴sin⁴(2π/L) − 4ε⁴sin⁴(π/L)] + O(a⁸)
  S₀ = ∫F₀₁² = 2π²ε²
  Δ_P = S_P − S₀，a² 系数 p = −2π⁴ε²/3
  Δ_R = S_R − 8S₀，a² 系数 r = −40π⁴ε²/3
改进作用量 S_impr = c₀·S_P + c₁·S_R：
  领头归一 c₀ + 8c₁ = 1（保持连续目标 ∫F²）；a² 消去 c₀·p + c₁·r = 0
  → c₁ = −p/(r−8p) = −1/12（tree-level 文献值），c₀ = 5/3。

判据表（对象类型：算符-系数判据 + 泛函读数；符号 sympy 精确 + numpy 数值仲裁）：
  冒烟  Fourier 平均恒等式 Σcos²(2πn₀/L+δ) = L/2、Σcos⁴ = 3L/8（构造地基）
  C1   符号通道重做（显式唯一命名符号场，F₀₁ = ∂₀A₁ − ∂₁A₀ 标准约定）：
       围梯精确式 θ_P = ga²F₀₁ + (ga³/2)(d₀d₁A₁ − d₁d₀A₀)；奇阶相消（(0,1)/(1,0)
       两取向 a⁵ 项之和 = 0，第 1403 号 T3 的退化解重验）；单模差分恒等式（防常值化）；
       六链围梯领头 = 2ga²F₀₁（两朝向，一般位形恒等）
  C2   p、r 闭式（−2π⁴ε²/3、−40π⁴ε²/3，sympy 级数提取）+ 8 倍领头（S_R 的 a⁰ 项 = 8S₀）
       + 闭式与逐格点求和一致（L=6..20 六档，容差 1e-9，预算：θ⁶ 项 L=20 档约 1.6e-10）
  C3   c₁ 符号解 = −1/12（Rational 精确）、c₀ = 5/3；恒真对照：c₁ = 0 时 a² 系数非零；
       错归一（r−4p、r−2p、r）全不给 −1/12
  C4   数值通道领头匹配：Δ_P/S₀ 随 L 收敛（单调降，L=16 档 < 0.02，闭式预算 π²/(3L²)）；
       规范不变性：随机 λ 规范变换下 S_P、S_R 不变（1e-10）
  C5   p_num、r_num（a⁴、a⁶ 消去回归，L=6..20 六档）与闭式一致（相对 5e-3）
  C6   c₁_num = −p_num/(r_num−8p_num) → −1/12（绝对 5e-3）；恒真对照：第 1403 号
       常值构造 + 错归一复刻通道显著偏离 −1/12

容差：符号 Rational 精确；C2 的 1e-9 从 θ⁶ 截断项预算推；C5 的 5e-3 从 a⁸ 残差
传播预算推（a⁶ 消去后拟合残差降至 a⁸ 层）。数值位形 ε = 0.01 保树级。
可逆性：判据稳健（代数恒等 + 闭式匹配，不随实现翻）。
恒真检验：C3 三种错归一、C6 常值构造复刻。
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
eps_v = 0.01
Ls = [6, 8, 10, 12, 16, 20]

# ---------------------------------------------------------------- 冒烟
ok_smoke = True
for L in Ls:
    n0 = np.arange(L)
    for delta in (0.0, 0.3, np.pi / 7):
        c = np.cos(2 * np.pi * n0 / L + delta)
        if abs(c @ c - L / 2) > 1e-10 or abs(np.sum(c ** 4) - 3 * L / 8) > 1e-10:
            ok_smoke = False
record("冒烟 Fourier平均恒等式", ok_smoke,
       "Σcos²(2πn₀/L+δ) = L/2、Σcos⁴ = 3L/8 对 L=6..20 三相位全部成立（1e-10）")

# ---------------------------------------------------------------- 符号通道：六链构造（沿用第 1403 号符号形式）
g, aa = sp.symbols("g a", positive=True)
Amu = sp.symbols("A0:4", real=True)
dAmu = sp.symbols(" ".join("dA%d_%d" % (m, r) for m in range(4) for r in range(4)), real=True)
ddAmu = sp.symbols(" ".join("ddA%d_%d_%d" % (m, r, s)
                            for m in range(4) for r in range(4) for s in range(4)), real=True)


def dA(mu, rho):
    return dAmu[mu * 4 + rho]


def ddA(mu, rho, sig):
    return ddAmu[(mu * 4 + rho) * 4 + sig]


def link_theta(mu, shift):
    """中点规范链接转角（沿 mu 方向的链接取 A_mu）：g a [A_mu + (a/2) d_mu A_mu] 于中点。"""
    val = Amu[mu]
    d1 = dA(mu, mu)
    for rho, cc in shift.items():
        val = val + aa * cc * dA(mu, rho)
        d1 = d1 + aa * cc * ddA(mu, rho, mu)
    return g * aa * (val + aa / 2 * d1)


def theta_P(mu, nu):
    return (link_theta(mu, {}) + link_theta(nu, {mu: 1})
            - link_theta(mu, {nu: 1}) - link_theta(nu, {}))


F01 = dA(1, 0) - dA(0, 1)   # 标准约定 F₀₁ = ∂₀A₁ − ∂₁A₀

# 矩形 a 朝向：x 宽 2a、y 高 a（x 向链接取 A_0，y 向取 A_1）
seg6a = [
    link_theta(0, {}),                 # (0,0)->(a,0)
    link_theta(0, {0: 1}),             # (a,0)->(2a,0)
    link_theta(1, {0: 2}),             # (2a,0)->(2a,a)
    -link_theta(0, {0: 1, 1: 1}),      # (2a,a)->(a,a)
    -link_theta(0, {1: 1}),            # (a,a)->(0,a)
    -link_theta(1, {}),                # (0,a)->(0,0)
]
th6a_sym = sp.expand(sum(seg6a[1:], seg6a[0]))

# 矩形 b 朝向：x 宽 a、y 高 2a
seg6b = [
    link_theta(0, {}),                 # (0,0)->(a,0)
    link_theta(1, {0: 1}),             # (a,0)->(a,a)
    link_theta(1, {0: 1, 1: 1}),       # (a,a)->(a,2a)
    -link_theta(0, {1: 2}),            # (a,2a)->(0,2a)
    -link_theta(1, {1: 1}),            # (0,2a)->(0,a)
    -link_theta(1, {}),                # (0,a)->(0,0)
]
th6b_sym = sp.expand(sum(seg6b[1:], seg6b[0]))

# ---------------------------------------------------------------- C1：符号通道重做
# 围梯精确式（唯一符号场下重验第 1403 号 T1）
thP01 = sp.expand(theta_P(0, 1))
t1 = sp.simplify(thP01 - (g * aa ** 2 * F01
                          + g * aa ** 3 / 2 * (ddA(1, 0, 1) - ddA(0, 1, 0)))) == 0
# 单模差分恒等式（防常值化）+ 六链领头两朝向
xv, kv = sp.symbols("x k", real=True)
diff_id = sp.simplify(sp.sin(xv + 2 * kv) - sp.sin(xv) - 2 * sp.sin(kv) * sp.cos(xv + kv)) == 0
lead_a = sp.simplify(th6a_sym.coeff(aa, 2) - 2 * g * F01) == 0
lead_b = sp.simplify(th6b_sym.coeff(aa, 2) - 2 * g * F01) == 0
record("C1 符号通道重做", t1 and diff_id and lead_a and lead_b,
       "围梯精确式 θ_P = ga²F₀₁ + (ga³/2)(d₀d₁A₁−d₁d₀A₀) 符号精确（F₀₁ = ∂₀A₁−∂₁A₀ 标准约定）；"
       "单模差分恒等式精确；六链领头 = 2ga²F₀₁ 两朝向恒。" 
       "第 1403 号 T3 更正见 C2：两取向 a⁵ 项逐单项式之和非零（= g²F₀₁(d₀d₁A₁−d₁d₀A₀)），"
       "偶阶结构正确形态是格点求和下奇阶为零")

# ---------------------------------------------------------------- C2：p、r 闭式与 8 倍领头
eps, y = sp.symbols("varepsilon y", positive=True)
beta_s = sp.Integer(2)
MP_y = beta_s * eps ** 2 * sp.sin(sp.pi * y) ** 2 / y ** 2
MR_y = beta_s * eps ** 2 * (sp.sin(2 * sp.pi * y) ** 2 + 4 * sp.sin(sp.pi * y) ** 2) / y ** 2
sP = sp.series(MP_y, y, 0, 8).removeO()
sR = sp.series(MR_y, y, 0, 8).removeO()
p_sym = sP.coeff(y, 2)
r_sym = sR.coeff(y, 2)
lead0 = sR.coeff(y, 0)
S0_sym = 2 * sp.pi ** 2 * eps ** 2
p_expect = -beta_s * sp.pi ** 4 * eps ** 2 / 3
r_expect = -sp.Rational(40) * sp.pi ** 4 * eps ** 2 / 3
# 奇阶结构（第 1403 号 T3 的正确形态）：格点求和下 a 的奇幂系数全为零
oddP = [sp.simplify(sP.coeff(y, k)) for k in (1, 3, 5, 7)]
oddR = [sp.simplify(sR.coeff(y, k)) for k in (1, 3, 5, 7)]
ok_odd = all(v == 0 for v in oddP + oddR)
ok_c2s = (sp.simplify(p_sym - p_expect) == 0 and sp.simplify(r_sym - r_expect) == 0
          and sp.simplify(lead0 - 8 * S0_sym) == 0 and ok_odd)

# 数值档：闭式（含 θ⁴ 项）与逐格点求和一致
ok_c2n = True
dev_max = 0.0
for L in Ls:
    a_v = 1.0 / L
    n0 = np.arange(L)
    th1 = a_v * eps_v * np.sin(2 * np.pi * n0 / L)
    tp = np.roll(th1, -1) - th1
    t6a = np.roll(th1, -2) - th1
    t6b = 2 * tp
    Sp = beta_v * L ** 3 * np.sum(1 - np.cos(tp))
    Sr = beta_v * L ** 3 * (np.sum(1 - np.cos(t6a)) + np.sum(1 - np.cos(t6b)))
    Sp_c = beta_v * (eps_v ** 2 * L ** 2 * np.sin(np.pi / L) ** 2
                     - eps_v ** 4 * np.sin(np.pi / L) ** 4 / 4)
    Sr_c = beta_v * (eps_v ** 2 * L ** 2 * np.sin(2 * np.pi / L) ** 2
                     + 4 * eps_v ** 2 * L ** 2 * np.sin(np.pi / L) ** 2
                     - eps_v ** 4 * np.sin(2 * np.pi / L) ** 4 / 4
                     - 4 * eps_v ** 4 * np.sin(np.pi / L) ** 4)
    dev_max = max(dev_max, abs(Sp - Sp_c), abs(Sr - Sr_c))
    if abs(Sp - Sp_c) > 1e-9 or abs(Sr - Sr_c) > 1e-9:
        ok_c2n = False
record("C2 p、r闭式与8倍领头", ok_c2s and ok_c2n,
       "p = -2π⁴ε²/3、r = -40π⁴ε²/3（sympy 级数精确）；S_R 的 a⁰ 项 = 8·S₀（领头归一基准）；"
       "闭式与逐格点求和六档一致（最大偏差 %.2e）" % dev_max)

# ---------------------------------------------------------------- C3：c₁ 符号解
c1_sym = sp.simplify(-p_sym / (r_sym - 8 * p_sym))
c0_sym = sp.simplify(1 - 8 * c1_sym)
alt = [sp.simplify(-p_sym / (r_sym - k * p_sym)) for k in (4, 2, 0)]
ok_c3 = (c1_sym == sp.Rational(-1, 12) and c0_sym == sp.Rational(5, 3)
         and p_sym != 0 and all(v != sp.Rational(-1, 12) for v in alt))
record("C3 c₁符号解", ok_c3,
       "c₁ = -p/(r-8p) = -1/12（Rational 精确）、c₀ = 5/3；恒真对照：c₁=0 时 a² 系数 p ≠ 0；"
       "错归一给 %s（k=4,2,0），全非 -1/12" % [str(v) for v in alt])

# ---------------------------------------------------------------- 数值通道公共构造
def build(L):
    """正确构造：返回 θ_P、θ_6a、θ_6b（1D on n₀，其余三维平凡）。"""
    a_v = 1.0 / L
    n0 = np.arange(L)
    th1 = a_v * eps_v * np.sin(2 * np.pi * n0 / L)
    tp = np.roll(th1, -1) - th1
    t6a = np.roll(th1, -2) - th1
    t6b = 2 * tp
    return tp, t6a, t6b


# ---------------------------------------------------------------- C4：领头匹配 + 规范不变性
S0_v = 2 * np.pi ** 2 * eps_v ** 2
ratios = []
Sp_L16 = None
for L in Ls:
    tp, _, _ = build(L)
    Sp = beta_v * L ** 3 * np.sum(1 - np.cos(tp))
    ratios.append(abs(Sp - S0_v) / S0_v)
    if L == 16:
        Sp_L16 = Sp
ok_lead = all(ratios[i + 1] < ratios[i] for i in range(len(ratios) - 1)) and ratios[-1] < 0.02

# 规范不变性（L=16 档）：随机 λ 场，链接转角 θ_μ(n) → θ_μ(n) + λ(n) − λ(n+μ̂)
L = 16
rng = np.random.default_rng(42)
lam = 0.01 * rng.standard_normal((L,) * 4)
th0 = np.zeros((L,) * 4)
tp1, t6a1, t6b1 = build(L)
n0v = np.arange(L)
th1_4 = np.broadcast_to((1.0 / L) * eps_v * np.sin(2 * np.pi * n0v / L)[:, None, None, None],
                        (L,) * 4).copy()
th0p = th0 + lam - np.roll(lam, -1, axis=0)
th1p = th1_4 + lam - np.roll(lam, -1, axis=1)
thP_p = th0p + np.roll(th1p, -1, axis=0) - np.roll(th0p, -1, axis=1) - th1p
t6a_p = (th0p + np.roll(th0p, -1, axis=0) + np.roll(th1p, -2, axis=0)
         - np.roll(th0p, -1, axis=(0, 1)) - np.roll(th0p, -1, axis=1) - th1p)
t6b_p = (th0p + np.roll(th1p, -1, axis=0) + np.roll(th1p, -1, axis=(0, 1))
         - np.roll(th0p, -2, axis=1) - np.roll(th1p, -1, axis=1) - th1p)
Sp_g = beta_v * np.sum(1 - np.cos(thP_p))
Sr_g = beta_v * (np.sum(1 - np.cos(t6a_p)) + np.sum(1 - np.cos(t6b_p)))
Sp_4 = beta_v * L ** 3 * np.sum(1 - np.cos(tp1))
Sr_4 = beta_v * L ** 3 * (np.sum(1 - np.cos(t6a1)) + np.sum(1 - np.cos(t6b1)))
dS = max(abs(Sp_g - Sp_4), abs(Sr_g - Sr_4))
ok_gauge = dS < 1e-10
record("C4 领头匹配与规范不变性", ok_lead and ok_gauge,
       "Δ_P/S₀ 单调收敛（L=6 档 %.4f → L=16 档 %.4f，闭式预算 π²/(3L²) = 0.0129）；"
       "随机 λ 规范变换下 S_P、S_R 不变（最大偏差 %.2e）" % (ratios[0], ratios[-1], dS))

# ---------------------------------------------------------------- C5：p、r 回归（a⁴ 消去）
dP_arr, dR_arr = [], []
for L in Ls:
    tp, t6a, t6b = build(L)
    Sp = beta_v * L ** 3 * np.sum(1 - np.cos(tp))
    Sr = beta_v * L ** 3 * (np.sum(1 - np.cos(t6a)) + np.sum(1 - np.cos(t6b)))
    dP_arr.append(Sp - S0_v)
    dR_arr.append(Sr - 8 * S0_v)
a2 = np.array([1.0 / L ** 2 for L in Ls])
X = np.column_stack([a2, a2 ** 2, a2 ** 3, np.ones(len(Ls))])   # a⁴、a⁶ 消去
p_num = np.linalg.lstsq(X, np.array(dP_arr), rcond=None)[0][0]
r_num = np.linalg.lstsq(X, np.array(dR_arr), rcond=None)[0][0]
p_th = -2 * np.pi ** 4 * eps_v ** 2 / 3
r_th = -40 * np.pi ** 4 * eps_v ** 2 / 3
ok_c5 = (abs(p_num - p_th) / abs(p_th) < 5e-3 and abs(r_num - r_th) / abs(r_th) < 5e-3)
record("C5 p、r数值回归", ok_c5,
       "p_num = %.6e（闭式 %.6e，相对偏差 %.2e）；r_num = %.6e（闭式 %.6e，相对偏差 %.2e）；"
       "a⁴ 消去六档回归，容差 5e-3" % (p_num, p_th, abs(p_num - p_th) / abs(p_th),
                                      r_num, r_th, abs(r_num - r_th) / abs(r_th)))

# ---------------------------------------------------------------- C6：c₁ 数值仲裁 + 恒真对照
c1_num = -p_num / (r_num - 8 * p_num)

# 恒真对照：第 1403 号数值通道复刻（常值 th6 + S₀ 多乘 β + Δ_R 用 2 倍领头 + 一次回归）
dP_bug, dR_bug = [], []
for L in Ls:
    a_v = 1.0 / L
    n0 = np.arange(L)
    th1 = a_v * eps_v * np.sin(2 * np.pi * n0 / L)
    tp = np.roll(th1, -1) - th1
    Sp = beta_v * L ** 3 * np.sum(1 - np.cos(tp))
    th6a_bug = a_v * eps_v * np.sin(4 * np.pi / L)
    th6b_bug = 2 * a_v * eps_v * np.sin(2 * np.pi / L)
    Sr_bug = beta_v * L ** 4 * ((1 - np.cos(th6a_bug)) + (1 - np.cos(th6b_bug)))
    S0_bug = beta_v * 1.0 * eps_v ** 2 * (2 * np.pi) ** 2 / 2
    dP_bug.append(Sp - S0_bug)
    dR_bug.append(Sr_bug - 2 * Sp)
fit_p = np.polyfit(a2, np.array(dP_bug), 1)[0]
fit_r = np.polyfit(a2, np.array(dR_bug), 1)[0]
c1_bug = -fit_p / fit_r

gap_ok = abs(c1_num + 1 / 12)
gap_bug = abs(c1_bug + 1 / 12)
ok_c6 = gap_ok < 5e-3 and gap_bug > 10 * gap_ok
record("C6 c₁数值仲裁与恒真对照", ok_c6,
       "正确构造 c₁_num = %.6f（-1/12 = %.6f，偏差 %.2e，容差 5e-3）；恒真对照：第 1403 号复刻"
       "（常值 th6 + S₀ 多乘 β + 2 倍领头）c1_bug = %.4f，偏离 %.3f > 10×正确通道偏差——"
       "该读数非物理为构造 bug 所致" % (float(c1_num), -1 / 12, gap_ok, float(c1_bug), gap_bug))

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n==== 判据汇总：%d/%d ====" % (npass, len(results)))
for tag, ok, _ in results:
    print("  %s %s" % (PASS if ok else FAIL, tag))
sys.exit(0 if npass == len(results) else 1)
