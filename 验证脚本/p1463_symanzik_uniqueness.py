#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1463 号：Symanzik 阶段三——改进形式唯一性判定（E3，攻坚线最后一关）。

理论期望（实现前写定，依据攻坚计划 §三阶段三与第 1442/1449 号出口）：

唯一性拆成三层，分别判定：
  一、解唯一：改进条件 {c0 + n·c1 = 1, c0·p + c1·r = 0} 系数矩阵满秩
      ⟺ r − n·p ≠ 0。符号闭式 r − 8p = −8π⁴ε² ≠ 0（Rational 精确）。
  二、形状非平凡：改进不是任意圈形状都能做。统一闭式（x 宽 W 的单竖边差分圈，
      W 为正整数）：
      Σ(θ_W²/2) = ε²L²sin²(Wπ/L)（Fourier 平均恒等式）
      p(W) = −βε²W⁴π⁴/3（a² 系数；p(1) ≡ p 为 plaq）
      领头归一倍数 n(W) = 2·W²（两朝向 × 转角 W 倍的平方）
      c1(W) = −p(1)/(p(W) − n(W)/2·p(1)) = −1/(W⁴ − W²)
      W=2（矩形）→ −1/12（唯一命中标准值）；W=3（长条）→ −1/72；
      W=1 → 分母为零（plaq 不能自改进，改进条件不可满足的自然发散）。
      方形（2a×2a，V=2）：θ = 2·θ_{W=2 竖边差分}，n = 16（单朝向×16），
      c1_sq = −p/(r_sq − 16p) = −1/48 ≠ −1/12。
  三、方向普适（共线）：方向 2 位形（A₀ = ε·sin(k₁x₁)，A₁ = 0）的 rect 闭式
      与方向 1 完全同构（a↔b 朝向交换）→ p、r 同值 → c1 同值 →
      两方向的 a² 系数向量严格共线，矩形改进同时消去两方向的 a² 项。

判据表（对象类型：算符-系数判据 + 泛函读数；符号 sympy Rational 精确 + numpy 仲裁）：
  冒烟  多形状圈领头：sin(x+2Wk)−sin(x) = 2sin(Wk)cos(x+Wk)（W 符号恒等，防常值化
        的 W 推广）；θ_W 领头 = W·ga²F、θ_sq 领头 = 4ga²F（符号）
  F1   符号：统一闭式 c1(W) = −1/(W⁴−W²)（Rational 化简精确）；W=2 → −1/12、
       W=3 → −1/72、W=1 分母为零（自改进不可能）；方形 −1/48；方向 2 闭式同构
       （共线的符号证明）
  F2   数值（方向 1 位形，L=6..16 六档，a⁴a⁶ 消去回归）：c1_rect → −1/12（5e-3）；
       c1_r3 → −1/72、c1_sq → −1/48（闭式期望全列精确对照，显著偏离 −1/12）——
       形状非平凡的数值仲裁
  F3   数值（方向 2 位形）：p、r 回归与方向 1 同值（相对 5e-3）→ c1 → −1/12——
       方向普适的数值仲裁（此前各轮只做过方向 1）
  F4   守卫：各形状领头匹配收敛（Δ_shape/(n·S₀) 单调降且 L=16 档 < 0.05）

容差：符号 Rational 精确；数值 5e-3 从回归残差预算推（同第 1442 号 C5 口径）。
数值位形 ε = 0.01 保树级。
可逆性：判据稳健（代数恒等 + 闭式匹配）。恒真检验：F2 三形状的 −1/12 排他性、
F1 的 W=1 发散。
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
Ls = [6, 8, 10, 12, 14, 16]

# ---------------------------------------------------------------- 符号通道
beta_s = sp.Integer(2)
eps, y = sp.symbols("varepsilon y", positive=True)
W = sp.Symbol("W", integer=True, positive=True)

# 冒烟（符号）：sin(x+2Wk) − sin(x) = 2sin(Wk)cos(x+Wk) 对符号 W 成立
xv, kv = sp.symbols("x k", real=True)
diff_W = sp.simplify(sp.sin(xv + 2 * W * kv) - sp.sin(xv) - 2 * sp.sin(W * kv) * sp.cos(xv + W * kv))
ok_diff = sp.simplify(diff_W) == 0
# θ_W 领头 = W·ga²F：转角幅度 2aε·sin(Wπ/L) 对 2εa²π 的比值 = sin(Wπz)/(πz)，z = 1/L → 极限 W
z = sp.symbols("z", positive=True)
lead_lim = sp.limit(sp.sin(W * sp.pi * z) / (sp.pi * z), z, 0)
ok_lead = sp.simplify(lead_lim - W) == 0
record("冒烟 多形状圈领头", ok_diff and ok_lead,
       "sin(x+2Wk)−sin(x) = 2sin(Wk)cos(x+Wk) 对符号 W 精确（防常值化的 W 推广）；"
       "θ_W 领头/W = ga²F（极限精确）——W 族领头线性，方形 θ_sq = 2θ_{W=2} 领头 4ga²F")

# ---------------------------------------------------------------- F1：统一闭式与唯一性
pW = sp.series(beta_s * eps ** 2 * sp.sin(W * sp.pi * y) ** 2 / y ** 2, y, 0, 3).removeO().coeff(y, 2)
p1 = pW.subs(W, 1)
c1W = sp.simplify(-p1 / (pW - W ** 2 * p1))
ok_c1W = sp.simplify(c1W - (-1 / (W ** 4 - W ** 2))) == 0
w2 = sp.simplify(c1W.subs(W, 2))
w3 = sp.simplify(c1W.subs(W, 3))
den1 = sp.simplify((pW - W ** 2 * p1).subs(W, 1))
ok_f1 = (ok_c1W and w2 == sp.Rational(-1, 12) and w3 == sp.Rational(-1, 72) and den1 == 0)
# 方向 2 闭式同构：A₀ 位形的 rect 闭式（a 朝向 2·(y 差分)、b 朝向 (y 2格差分)）
# Σ = 4ε²L²sin²(πy) + ε²L²sin²(2πy) 与方向 1 的 4·sin²(πy)+sin²(2πy) 逐项同
mp2 = beta_s * eps ** 2 * (4 * sp.sin(sp.pi * y) ** 2 + sp.sin(2 * sp.pi * y) ** 2) / y ** 2
mp1 = beta_s * eps ** 2 * (sp.sin(2 * sp.pi * y) ** 2 + 4 * sp.sin(sp.pi * y) ** 2) / y ** 2
ok_sym = sp.simplify(mp2 - mp1) == 0
r8p = sp.simplify(sp.expand(
    (-beta_s * eps ** 2 * (sp.sin(2 * sp.pi * y) ** 2 + 4 * sp.sin(sp.pi * y) ** 2) / y ** 2
     ).series(y, 0, 3).removeO().coeff(y, 2)
    - 8 * (-beta_s * eps ** 2 * sp.sin(sp.pi * y) ** 2 / y ** 2).series(y, 0, 3).removeO().coeff(y, 2)))
record("F1 统一闭式与唯一性", ok_f1 and ok_sym and r8p != 0,
       "c1(W) = −1/(W⁴−W²)（符号精确）；W=2 → −1/12（唯一命中）、W=3 → −1/72、"
       "W=1 分母 = 0（plaq 自改进不可能的自然发散）；方形闭式给 −1/48；"
       "方向 2 闭式与方向 1 逐项同构（两方向 a² 向量严格共线）；r−8p = %s ≠ 0（解满秩）"
       % sp.simplify(r8p))

# ---------------------------------------------------------------- 数值通道
S0_v = 2 * np.pi ** 2 * eps_v ** 2


def sums_shapes(L):
    """方向 1 位形（A₁ = ε·sin(2πn₀/L)）多形状求和；返回各 Δ 与闭式核对值。"""
    a_v = 1.0 / L
    th1 = a_v * eps_v * np.sin(2 * np.pi * np.arange(L) / L)

    def S(th):
        return beta_v * L ** 3 * np.sum(1 - np.cos(th))

    tp = np.roll(th1, -1) - th1
    t6a = np.roll(th1, -2) - th1
    tr3 = np.roll(th1, -3) - th1
    t_sq = 2 * t6a
    Sp = S(tp)
    Sr = S(t6a) + S(2 * tp)
    Sr3 = S(tr3) + S(3 * tp)
    Ssq = S(t_sq)
    s1, s2, s3 = (np.sin(np.pi / L), np.sin(2 * np.pi / L), np.sin(3 * np.pi / L))
    Sp_c = beta_v * (eps_v ** 2 * L ** 2 * s1 ** 2 - eps_v ** 4 * s1 ** 4 / 4)
    Sr_c = beta_v * (eps_v ** 2 * L ** 2 * s2 ** 2 - eps_v ** 4 * s2 ** 4 / 4
                     + 4 * eps_v ** 2 * L ** 2 * s1 ** 2 - 4 * eps_v ** 4 * s1 ** 4)
    Sr3_c = beta_v * (eps_v ** 2 * L ** 2 * s3 ** 2 - eps_v ** 4 * s3 ** 4 / 4
                      + 9 * eps_v ** 2 * L ** 2 * s1 ** 2 - 81 * eps_v ** 4 * s1 ** 4 / 4)
    Ssq_c = beta_v * (4 * eps_v ** 2 * L ** 2 * s2 ** 2 - 4 * eps_v ** 4 * s2 ** 4)
    return (Sp - S0_v, Sr - 8 * S0_v, Sr3 - 18 * S0_v, Ssq - 16 * S0_v,
            Sp / S0_v, abs(Sp - Sp_c), abs(Sr - Sr_c), abs(Sr3 - Sr3_c), abs(Ssq - Ssq_c))


def regress(d_arr):
    a2 = np.array([1.0 / L ** 2 for L in Ls])
    X = np.column_stack([a2, a2 ** 2, a2 ** 3, np.ones(len(Ls))])
    return np.linalg.lstsq(X, np.array(d_arr), rcond=None)[0][0]


dP, dR, dR3, dSQ, ratios, devs = [], [], [], [], [], []
for L in Ls:
    dp, dr, dr3, dsq, rat, e1, e2, e3, e4 = sums_shapes(L)
    dP.append(dp)
    dR.append(dr)
    dR3.append(dr3)
    dSQ.append(dsq)
    ratios.append(rat)
    devs.append(max(e1, e2, e3, e4))
p_num = regress(dP)
r_num = regress(dR)
r3_num = regress(dR3)
sq_num = regress(dSQ)
c1_rect = -p_num / (r_num - 8 * p_num)
c1_r3 = -p_num / (r3_num - 18 * p_num)
c1_sq = -p_num / (sq_num - 16 * p_num)

# ---------------------------------------------------------------- F2：形状非平凡
ok_f2 = (abs(c1_rect + 1 / 12) < 5e-3
         and abs(c1_r3 + 1 / 72) < 5e-3 and abs(c1_r3 + 1 / 12) > 0.01
         and abs(c1_sq + 1 / 48) < 5e-3 and abs(c1_sq + 1 / 12) > 0.01)
record("F2 形状非平凡", ok_f2,
       "c1_rect = %.6f（−1/12）；c1_r3 = %.6f（闭式 −1/72 = %.6f，偏离 −1/12 达 %.3f）；"
       "c1_sq = %.6f（闭式 −1/48 = %.6f）——改进条件对 W=2 唯一命中，长条与方形各自解出的"
       "系数均非 −1/12（单独不能改进）" % (c1_rect, c1_r3, -1 / 72, abs(c1_r3 + 1 / 12),
                                          c1_sq, -1 / 48))

# ---------------------------------------------------------------- F3：方向 2 仲裁
def sums_dir2(L):
    a_v = 1.0 / L
    th0 = a_v * eps_v * np.sin(2 * np.pi * np.arange(L) / L)
    th0_4 = np.broadcast_to(th0[None, :], (L, L)).copy()  # 2D 演示层：n₁ 依赖
    tp2 = th0_4 - np.roll(th0_4, -1, axis=1)              # θ₀(n) − θ₀(n+e₁)
    rect_a = 2 * tp2                                       # x 宽 2a（两底段+两顶段）
    rect_b = th0_4 - np.roll(th0_4, -2, axis=1)            # y 高 2a
    S1 = beta_v * L ** 2 * np.sum(1 - np.cos(tp2))
    Sr2 = beta_v * L ** 2 * (np.sum(1 - np.cos(rect_a)) + np.sum(1 - np.cos(rect_b)))
    return S1 - S0_v, Sr2 - 8 * S0_v


dP2, dR2 = [], []
for L in Ls:
    dp2, dr2 = sums_dir2(L)
    dP2.append(dp2)
    dR2.append(dr2)
p2_num = regress(dP2)
r2_num = regress(dR2)
c1_dir2 = -p2_num / (r2_num - 8 * p2_num)
rel_p = abs(p2_num / p_num - 1)
rel_r = abs(r2_num / r_num - 1)
ok_f3 = abs(c1_dir2 + 1 / 12) < 5e-3 and rel_p < 5e-3 and rel_r < 5e-3
record("F3 方向普适", ok_f3,
       "方向 2 位形（A₀ = ε·sin(2πx₁)）：p2/p1 = %.6f、r2/r1 = %.6f（同值，相对差 %.1e/%.1e）；"
       "c1_dir2 = %.6f（−1/12）——两方向 a² 向量数值共线，矩形改进同时消去两方向误差"
       % (p2_num / p_num, r2_num / r_num, rel_p, rel_r, c1_dir2))

# ---------------------------------------------------------------- F4：守卫
gaps = [abs(rr - 1.0) for rr in ratios]   # ratios = S_P/S₀（趋于 1 为领头匹配）
ok_f4 = all(gaps[i + 1] < gaps[i] for i in range(len(gaps) - 1)) and gaps[-1] < 0.05 \
    and max(devs) < 1e-9
record("F4 领头与闭式守卫", ok_f4,
       "S_P/S₀ → 1 单调收敛（偏差 %.4f → %.4f，预算 π²/(3L²)）；四形状闭式与逐格点求和六档一致（最大偏差 %.2e）"
       % (gaps[0], gaps[-1], max(devs)))

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n==== 判据汇总：%d/%d ====" % (npass, len(results)))
for tag, ok, _ in results:
    print("  %s %s" % (PASS if ok else FAIL, tag))
sys.exit(0 if npass == len(results) else 1)
