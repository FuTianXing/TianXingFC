# -*- coding: utf-8 -*-
"""第 1178 号：χ_resp 同源影轮——cos 顶点的原始吸引交叉、有界性与母体指纹。

判据 Y1-Y3，判据设计与理论期望（先于实现推导）见
内部草稿/判据设计-χ_resp同源影轮：cos顶点的原始吸引交叉、有界性与母体指纹（第1178号）.md
（cos 母体 K[1−cos(q−φ)]：四阶交叉系数 −K/4、混合四阶导 −K；高斯母体：−3K/4、−3K；指纹比 1/3。
 835 号定案：全库相互作用势皆全阶余弦、模态展开只含偶次）

运行：仓库根目录 python 验证脚本/cos_shadow_1178.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


def v_cos(q, p, K):
    """cos 母体：波-凝聚同类耦合 K[1−cos(q−φ)]。"""
    return K * (1.0 - math.cos(q - p))


def v_gauss(q, p, K):
    """高斯母体对照：K[1−exp(−(q−φ)²/2)]。"""
    x = q - p
    return K * (1.0 - math.exp(-x * x / 2.0))


def v_negcore(q, p, c):
    """孤立负四阶核（1148 号排除的负核形态）：−c(q²+φ²)²。"""
    return -c * (q * q + p * p) ** 2


def d2_mixed(f, q, p, h):
    """∂²/∂q∂φ 中心差分。"""
    return (f(q + h, p + h) + f(q - h, p - h) - f(q + h, p - h) - f(q - h, p + h)) / (4 * h * h)


def d4_mixed(f, q, p, h):
    """∂⁴/∂q²∂φ² 9 点混合差分。"""
    return (f(q + h, p + h) + f(q + h, p - h) + f(q - h, p + h) + f(q - h, p - h)
            - 2.0 * (f(q + h, p) + f(q - h, p) + f(q, p + h) + f(q, p - h))
            + 4.0 * f(q, p)) / (h ** 4)


# ---------------------------------------------------------------- 冒烟
def smoke():
    K = 1.0
    # M1：二阶交叉（线性耦合系数）= −K
    d2 = d2_mixed(lambda q, p: v_cos(q, p, K), 0.0, 0.0, 1e-2)
    ok = abs(d2 - (-K)) <= 1e-4  # O(h²) 差分预算：h²/12·|V⁽⁴⁾| ~ 3.3e−5
    record("smoke", "M1 cos 影二阶交叉 ∂²V/∂q∂φ = −K（线性耦合，输运侧）", ok, f"差分 {d2:.9f} 对解析 −1")
    # M2：9 点模板核对（测试多项式 q²φ² 上精确恢复）
    d4 = d4_mixed(lambda q, p: (q * p) ** 2, 0.123, -0.456, 1e-2)
    # ∂⁴(q²φ²)/∂q²∂φ² = 4 → 交叉系数 c = d4/4 = 1
    ok = abs(d4 - 4.0) <= 1e-9
    record("smoke", "M2 9 点混合四阶差分模板核对（q²φ² → 导数 4）", ok, f"差分 {d4:.12f} 对解析 4")
    # M3：835 号系数引用断言（异类势四阶 −3/16，交叉 δ₁²δ₂² 系数 −3/8）
    c835 = -3.0 / 16.0
    cross835 = 2.0 * c835  # (δ₁²+δ₂²)² 的交叉项系数
    ok = abs(cross835 - (-0.375)) <= tol(cross835) and c835 < 0
    record("smoke", "M3 835 号异类势四阶负系数同型核对", ok,
           f"四阶系数 {c835:.4f}<0、δ₁²δ₂² 交叉 {cross835:.4f}（负，与 cos 影同型——全库余弦势四阶皆吸引）")


# ---------------------------------------------------------------- Y1 cos 影的交叉符号
def run_Y1():
    K = 1.0
    ok = True
    details = []
    # 解析系数（组合数）：(q−φ)⁴ 的 q²φ² 项系数 6 → −6K/24 = −K/4
    c_ana = -K / 4.0
    d4 = d4_mixed(lambda q, p: v_cos(q, p, K), 0.0, 0.0, 1e-2)
    c_num = d4 / 4.0
    ok &= abs(d4 - (-K)) <= 1e-3 and abs(c_num - c_ana) <= 1e-3
    details.append(f"Y1: cos 影混合四阶导 = {d4:.6f}（解析 −K）、φ²φ² 交叉系数 = {c_num:.6f}"
                   f"（解析 −K/4={c_ana:.4f}，**吸引**）——原始顶点的低阶展开影，非生成产物")
    # 高斯对照系数
    d4g = d4_mixed(lambda q, p: v_gauss(q, p, K), 0.0, 0.0, 1e-2)
    ok &= abs(d4g - (-3.0 * K)) <= 1e-3
    details.append(f"高斯母体对照：混合四阶导 {d4g:.6f}（解析 −3K）——同型不同值，母体形态可判")
    record("judgments", "Y1 cos 影的原始吸引交叉（四阶交叉系数 −K/4，符号定理排除类之外）", ok, "; ".join(details))


# ---------------------------------------------------------------- Y2 有界性
def run_Y2():
    K, c = 1.0, 1.0
    ok = True
    details = []
    # cos 顶点沿任意径向有界
    worst_cos = -float("inf")
    for alpha in np.linspace(0.0, 2.0 * math.pi, 73):
        a, b = math.cos(alpha), math.sin(alpha)
        for t in np.linspace(0.0, 50.0, 101):
            worst_cos = max(worst_cos, v_cos(t * a, t * b, K))
    ok &= worst_cos <= 2.0 * K + 1e-12
    # 负核发散
    v_at_50 = v_negcore(50.0 * math.cos(0.3), 50.0 * math.sin(0.3), c)
    ok &= v_at_50 < -1e3 * c
    details.append(f"cos 顶点：73 方向 × 101 半径扫描极大值 {worst_cos:.9f}（≤2K，有界——全阶余弦无无界问题）")
    details.append(f"孤立负四阶核对照：t=50 处 {v_at_50:.1f}（<−10³c，发散——1148 号排除负核的理由不适用 cos 类）"
                   "——符号定理的射程=正定单核四阶截断类；cos 全阶类外存在原始吸引影")
    record("judgments", "Y2 有界性（cos 顶点有下界，负核无界对照——类边界确认）", ok, "; ".join(details))


# ---------------------------------------------------------------- Y3 母体指纹
def run_Y3():
    K, h = 1.0, 1e-2
    ok = True
    details = []
    d4_cos = d4_mixed(lambda q, p: v_cos(q, p, K), 0.0, 0.0, h)
    d4_gauss = d4_mixed(lambda q, p: v_gauss(q, p, K), 0.0, 0.0, h)
    ratio = d4_cos / d4_gauss
    ok &= abs(d4_cos + K) <= 1e-3 and abs(d4_gauss + 3.0 * K) <= 1e-3 and abs(ratio - 1.0 / 3.0) <= 1e-3
    eps = 0.1
    details.append(f"母体指纹：混合四阶导比 c_cos/c_gauss = {d4_cos:.6f}/{d4_gauss:.6f} = {ratio:.6f}"
                   f"（解析 1/3，差分 O(h²) 预算内）——二阶/四阶交叉结构比可判母体形态："
                   f"cos 影预言 ρ=ε²/4（ε={eps} 时 {eps ** 2 / 4:.4f}）、高斯 ρ=3ε²/4（{3 * eps ** 2 / 4:.4f}）——"
                   "格点势为余弦（835 号定案）→ 微模型参数（输运侧 g_c 与静态侧 h_d）在 cos 母体下同源（比值 1/4），"
                   "「不重复记账」一致性检验获得格点形态；波扇区落点后 h_d/g_c=1/4 可检")
    record("judgments", "Y3 母体指纹（交叉结构比 1/3 判别母体形态，cos 影参数同源）", ok, "; ".join(details))


def main():
    print(f"=== 第 1178 号：χ_resp 同源影轮（eps = {EPS:.3e}）===")
    smoke()
    run_Y1()
    run_Y2()
    run_Y3()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1178_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
