# -*- coding: utf-8 -*-
"""第 1157 号：通道耦合压低归因轮——等幅构形下混合方向与强度方向共线。

判据 G1-G3，判据设计与理论期望见
内部草稿/判据设计-通道耦合压低归因轮：等幅构形下混合方向与强度方向共线（第1157号）.md
（判据先于实现；解析恒等式容差 = 50*eps*(1+量级)）

运行：仓库根目录 python 验证脚本/channel_collapse_1157.py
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


def roots(g, phi):
    return np.array([1.0 + g * math.cos(phi + 2.0 * math.pi * k / 3.0) for k in range(3)])


def M_matrix(phi):
    return np.array([[math.cos((phi + 2.0 * math.pi * i / 3.0) - (phi + 2.0 * math.pi * j / 3.0))
                      for j in range(3)] for i in range(3)])


# ---------------------------------------------------------------- 冒烟
def smoke():
    phi = 0.2222
    M = M_matrix(phi)
    r = roots(math.sqrt(2.0), phi)
    Mr = M @ r
    # M 对称、行和为零（等幅图样上第一项求和为零的矩阵版）
    record("smoke", "M1 M 对称", float(np.max(np.abs(M - M.T))) <= tol(1.0), "M = Mᵀ")
    record("smoke", "M2 M 行和为零（Z₃ 求和相消）", float(np.max(np.abs(M.sum(axis=1)))) <= tol(1.0),
           f"行和最大 {float(np.max(np.abs(M.sum(axis=1)))):.2e}")


# ---------------------------------------------------------------- G1 方向共线
def run_G1():
    g = math.sqrt(2.0)
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 241, endpoint=False)
    worst = 0.0
    for phi in phis:
        r = roots(g, float(phi))
        Mr = M_matrix(float(phi)) @ r
        c = np.array([math.cos(float(phi) + 2.0 * math.pi * k / 3.0) for k in range(3)])
        denom = float(c @ c)
        ratio = float(c @ Mr) / denom if denom > 0 else 0.0
        resid = Mr - ratio * c
        worst = max(worst, float(np.max(np.abs(resid))) / tol(max(1.0, float(np.max(np.abs(Mr))))))
        if abs(ratio - 1.5 * math.sqrt(2.0)) > 1e-9:
            worst = max(worst, 10.0)
    # 恒真对照：根向量离图（扰动一根根值）
    r_bad = roots(g, 0.2222)
    r_bad[1] += 0.01
    Mrb = M_matrix(0.2222) @ r_bad
    c = np.array([math.cos(0.2222 + 2.0 * math.pi * k / 3.0) for k in range(3)])
    ratio_b = float(c @ Mrb) / float(c @ c)
    orth_b = float(np.max(np.abs(Mrb - ratio_b * c)))
    record("judgments", "G1 方向共线（M·r* ∝ cosθ_k，比例 3√2/2）",
           worst <= 1.0 and orth_b > 1e-3,
           f"241 点扫描正交分量/容差最大 {worst:.3f}；比例逐点 = 3√2/2 = {1.5 * math.sqrt(2.0):.9f}；"
           f"恒真对照（根值扰动 0.01）正交分量 {orth_b:.4f}")


# ---------------------------------------------------------------- G2 无混合自由度
def run_G2():
    g, phi = math.sqrt(2.0), 0.2222
    r = roots(g, phi)
    M = M_matrix(phi)
    ok = True
    out = []
    for eps in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        r_shift = r + eps * (M @ r)
        # 对图样族 {1+g'cos(θ_k)} 拟合：g' 与常数项
        c = np.array([math.cos(phi + 2.0 * math.pi * k / 3.0) for k in range(3)])
        A = np.stack([np.ones(3), c], axis=1)
        coef, res, *_ = np.linalg.lstsq(A, r_shift, rcond=None)
        resid = float(np.max(np.abs(A @ coef - r_shift)))
        ok &= resid <= 50 * EPS * 10 + 1e-12
        out.append(f"ε={eps:.0e}: 拟合残差 {resid:.2e}, g'−g={coef[1] - g:.3e}（换算 {eps * 1.5 * math.sqrt(2.0):.3e}）")
    # 恒真对照：真正的图样外方向 (1,-1,0)/√2
    d_out = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    r_out = r + 1e-3 * d_out
    coef2, *_ = np.linalg.lstsq(np.stack([np.ones(3), c], axis=1), r_out, rcond=None)
    resid_out = float(np.max(np.abs(np.stack([np.ones(3), c], axis=1) @ coef2 - r_out)))
    ok &= resid_out > 1e-4
    record("judgments", "G2 无混合自由度（M 微扰留在图样族内）",
           ok, "; ".join(out) + f"；恒真对照（图样外方向）拟合残差 {resid_out:.4f}")


# ---------------------------------------------------------------- G3 上界换算
def run_G3():
    conv = 1.5 * math.sqrt(2.0)
    lo, hi = 9.2e-6, 1.5e-5
    dg_lo, dg_hi = conv * lo, conv * hi
    dg_obs = abs(-1.3e-5)  # 第 1139 号拟合 g 偏离 |Δg| ≈ 1.3e-5（g² 偏 −3.69e-5 → Δg ≈ −1.3e-5）
    ok = dg_lo < dg_hi and 0.3e-5 < dg_obs < dg_hi * 3
    record("judgments", "G3 上界换算与观测 g-窗同量级",
           ok,
           f"Δg^max = (3√2/2)·ε_cc^max：双口径 {lo:.1e}–{hi:.1e} → {dg_lo:.2e}–{dg_hi:.2e}；"
           f"观测 g-窗 ≈{dg_obs:.1e}（第 1139 号拟合）——同量级，上界即强度窗口的换算")


def main():
    print(f"=== 第 1157 号：通道耦合压低归因轮（eps = {EPS:.3e}）===")
    smoke()
    run_G1()
    run_G2()
    run_G3()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1157_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
