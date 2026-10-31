# -*- coding: utf-8 -*-
"""第 1129 号：双井中心的模数强制——φ平坦分类、等边恒等式与结构候选集唯一存活。

判据 C1-C6，判据设计与理论期望见
内部草稿/判据设计-双井中心的模数强制：φ平坦分类、等边恒等式与结构候选集唯一存活（第1129号）.md
（判据先于实现；容差 = 50*eps*(1+max|单项|)，误差预算见设计文档第五节）

运行：仓库根目录 python 验证脚本/doublewell_center_1129.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)
Q_OBS = 0.66666051      # pole 层观测 Koide 值（第 1106 号第二档两通道）
N_OBS = 1.999982        # 观测占有数（第 1106 号第四档）
PHI_TARGET = 2.0 / 9.0

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


def shares(g, phi, n_modes=3):
    return np.array([g * math.cos(phi + 2.0 * math.pi * k / n_modes) for k in range(n_modes)])


def shares_perturbed(g, phi, delta=0.01):
    """恒真对照构型：第二根指针相位偏移 delta，破坏三等分。"""
    th = [phi + 2.0 * math.pi * k / 3.0 for k in range(3)]
    th[1] += delta
    return np.array([g * math.cos(t) for t in th])


def pm(e, m):
    return float(np.sum(np.asarray(e) ** m))


# ---------------------------------------------------------------- 冒烟检查（实现层前置）
def smoke():
    g, phi = math.sqrt(2.0), 0.2222
    e = shares(g, phi)
    record("smoke", "M1 Z3投影和为零", abs(pm(e, 1)) <= tol(float(np.max(np.abs(e)))),
           f"|sum eps| = {abs(pm(e, 1)):.3e}")
    s_num, s_ana = pm(e, 2), 1.5 * g * g
    record("smoke", "M2 S=3g^2/2 解析数值对照", abs(s_num - s_ana) <= tol(s_num, s_ana),
           f"S 数值 {s_num:.15f} vs 解析 {s_ana:.15f}")
    p3_num, p3_ana = pm(e, 3), 0.75 * g ** 3 * math.cos(3 * phi)
    record("smoke", "M3 p3=3g^3 cos3phi/4 对照", abs(p3_num - p3_ana) <= tol(p3_num, p3_ana),
           f"p3 数值 {p3_num:.15f} vs 解析 {p3_ana:.15f}")
    e3 = e[0] * e[1] * e[2]
    record("smoke", "M4 Newton p3=3e3 对照", abs(p3_num - 3 * e3) <= tol(p3_num, 3 * e3),
           f"p3 {p3_num:.15f} vs 3e3 {3 * e3:.15f}")
    # 双向对表：已知写错的对照构型必须使 M2 不通过
    e_bad = shares_perturbed(g, phi)
    bad_ok = abs(pm(e_bad, 2) - 1.5 * g * g) > tol(pm(e_bad, 2))
    record("smoke", "M5 双向对表：偏移构型破坏 M2", bad_ok,
           f"偏移构型 |S-3g^2/2| = {abs(pm(e_bad, 2) - 1.5 * g * g):.3e}（须显著超容差）")


# ---------------------------------------------------------------- C1/C2：等边恒等式
def identity_residuals(g, phi, order):
    e = shares(g, phi)
    S, p4, p6, p3 = pm(e, 2), pm(e, 4), pm(e, 6), pm(e, 3)
    if order == 4:
        return abs(p4 - 0.5 * S * S), p4
    return abs(p6 - 0.25 * S ** 3 - p3 * p3 / 3.0), p6


def run_C1():
    gs = [0.5, math.sqrt(2.0), 2.0]
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 601)
    worst = 0.0
    scale_max = 0.0
    for g in gs:
        for phi in phis:
            r, p4 = identity_residuals(g, float(phi), 4)
            worst = max(worst, r / tol(p4))
            scale_max = max(scale_max, abs(p4))
    c1 = worst <= 1.0
    # 恒真对照：等边破坏后残差跳升
    jump = 0.0
    for g in gs:
        for phi in phis[::50]:
            _, p4_ok = identity_residuals(g, float(phi), 4)
            e_bad = shares_perturbed(g, float(phi))
            r_bad = abs(pm(e_bad, 4) - 0.5 * pm(e_bad, 2) ** 2)
            jump = max(jump, r_bad / tol(p4_ok))
    record("judgments", "C1 恒等式I1 p4=S^2/2",
           c1 and jump >= 1e3,
           f"601×3 扫描最大残差/容差 = {worst:.3f}（≤1）；恒真对照跳升 {jump:.2e} 倍（≥1e3）；max|p4|={scale_max:.2f}")


def run_C2():
    gs = [0.5, math.sqrt(2.0), 2.0]
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 601)
    worst = 0.0
    cross_worst = 0.0
    for g in gs:
        for phi in phis:
            r, p6 = identity_residuals(g, float(phi), 6)
            worst = max(worst, r / tol(p6))
            # 三角形式交叉：p6 - 30g^6/32 == 3g^6 cos6phi / 32
            cross = abs((p6 - 30.0 * g ** 6 / 32.0) - 3.0 * g ** 6 * math.cos(6 * float(phi)) / 32.0)
            cross_worst = max(cross_worst, cross / tol(p6))
    jump = 0.0
    for g in gs:
        for phi in phis[::50]:
            _, p6_ok = identity_residuals(g, float(phi), 6)
            e_bad = shares_perturbed(g, float(phi))
            r_bad = abs(pm(e_bad, 6) - 0.25 * pm(e_bad, 2) ** 3 - pm(e_bad, 3) ** 2 / 3.0)
            jump = max(jump, r_bad / tol(p6_ok))
    record("judgments", "C2 恒等式I2 p6=S^3/4+p3^2/3 与cos6phi交叉",
           worst <= 1.0 and cross_worst <= 1.0 and jump >= 1e3,
           f"恒等式最大残差/容差 = {worst:.3f}；cos6φ 交叉最大残差/容差 = {cross_worst:.3f}；恒真对照跳升 {jump:.2e} 倍")


# ---------------------------------------------------------------- C3：φ平坦分类数值支撑
def run_C3():
    rng = np.random.default_rng(1129)
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 241, endpoint=False)
    g = 1.0
    conf = [shares(g, float(phi)) for phi in phis]
    S_vals = np.array([pm(e, 2) for e in conf])
    e3_vals = np.array([e[0] * e[1] * e[2] for e in conf])
    # 构造侧：随机 f(S)（S 的三次多项式）必须平坦
    flat_fail = 0
    for _ in range(1000):
        a = rng.uniform(-2.0, 2.0, size=4)
        vals = a[0] + a[1] * S_vals + a[2] * S_vals ** 2 + a[3] * S_vals ** 3
        if float(vals.max() - vals.min()) > tol(float(np.abs(vals).max())):
            flat_fail += 1
    # 排除侧：混入 e3 或 e3^2 的随机不变势必须依赖
    dep_fail = 0
    for _ in range(1000):
        a = rng.uniform(-2.0, 2.0, size=4)
        b1 = rng.uniform(0.1, 2.0) * rng.choice([-1.0, 1.0])
        b2 = rng.uniform(0.1, 2.0) * rng.choice([-1.0, 1.0])
        vals = a[0] + a[1] * S_vals + a[2] * S_vals ** 2 + a[3] * S_vals ** 3 + b1 * e3_vals + b2 * e3_vals ** 2
        if float(vals.max() - vals.min()) < 1e-6:
            dep_fail += 1
    # 恒真对照：单一 f(S) 混入一项 e3 即出现极差
    a = np.array([0.3, -1.1, 0.7, 0.4])
    base = a[0] + a[1] * S_vals + a[2] * S_vals ** 2 + a[3] * S_vals ** 3
    mixed = base + 0.5 * e3_vals
    taut = float(mixed.max() - mixed.min()) > 1e-6
    record("judgments", "C3 φ平坦分类：f(S)平坦且含e3必依赖",
           flat_fail == 0 and dep_fail == 0 and taut,
           f"构造侧 1000 个 f(S) 反例 {flat_fail}；排除侧 1000 个含 e3 势零依赖 {dep_fail}；恒真对照极差 {float(mixed.max() - mixed.min()):.3e}")


# ---------------------------------------------------------------- C4：结构候选集扫描
def run_C4():
    cands = [1.0 / 3.0, 0.75, 1.0, 9.0 / 8.0, 1.5, 3.0]
    rows = []
    for c in cands:
        g = math.sqrt(2.0 * c / 3.0)
        q = (3.0 + c) / 9.0
        n = 1.0 + c / 3.0
        e = shares(g, PHI_TARGET)
        rmin = float(np.min(1.0 + e))
        rows.append({"c": c, "g": g, "Q": q, "n": n, "r_min": rmin,
                     "survive": abs(q - Q_OBS) <= 1e-3})
    survivors = [r["c"] for r in rows if r["survive"]]
    c3_row = [r for r in rows if abs(r["c"] - 3.0) < 1e-12][0]
    ok = survivors == [3.0] and c3_row["r_min"] > 0.0
    # 恒真对照：Q_obs 换成败者预测值 0.5，存活者应变为 c=1.5
    alt = [r["c"] for r in rows if abs(r["Q"] - 0.5) <= 1e-3]
    taut = alt == [1.5]
    detail = "; ".join(
        f"c={r['c']:.4g}: g={r['g']:.6f}, Q*={r['Q']:.6f}, n*={r['n']:.6f}, r_min={r['r_min']:.6f}"
        + (" [存活]" if r["survive"] else "")
        for r in rows)
    record("judgments", "C4 结构候选集唯一存活 c=3=|b|^2",
           ok and taut, detail + f"；恒真对照（Q_obs→0.5）存活者 = {alt}")


# ---------------------------------------------------------------- C5：N 扫描穷举
def run_C5():
    phis = np.linspace(0.0, 2.0 * math.pi, 721, endpoint=False)
    out = []
    ok = True
    for n_modes in [2, 3, 4, 5, 6, 8]:
        p2 = np.array([pm(shares(1.0, float(phi), n_modes), 2) for phi in phis])
        p4 = np.array([pm(shares(1.0, float(phi), n_modes), 4) for phi in phis])
        rng2 = float(p2.max() - p2.min())
        rng4 = float(p4.max() - p4.min())
        ratio = p4 / (0.5 * p2 ** 2)
        ratio_target = 1.0 if n_modes in (2, 3) else 3.0 / n_modes
        # 比值读法按平坦性分流（首跑教训：φ依赖档的 3/N 只是扫描均值，不能逐点比对）：
        # 平坦档（N=3,5,6,8）逐点比对；N=2 恒等式逐点成立但仍须 φ 依赖；N=4 比对扫描均值。
        if n_modes in (3, 5, 6, 8):
            ratio_ok = bool(np.max(np.abs(ratio - ratio_target)) <= tol(float(np.abs(p4).max())))
        elif n_modes == 2:
            ratio_ok = bool(np.max(np.abs(ratio - 1.0)) <= tol(float(np.abs(p4).max()))) and rng2 > 0.0
        else:
            ratio_ok = bool(abs(float(ratio.mean()) - 0.75) <= tol(float(np.abs(p4).max()))) and rng4 > 0.0
        flat_ok = (rng2 <= tol(2.0) and rng4 <= tol(2.0)) if n_modes not in (2, 4) else (rng2 > 0.0 or rng4 > 0.0)
        triple = (n_modes == 3 and rng2 <= tol(2.0) and rng4 <= tol(2.0) and ratio_ok)
        out.append(f"N={n_modes}: range(p2)={rng2:.2e}, range(p4)={rng4:.2e}, 比值={float(ratio.mean()):.6f}（期望 {ratio_target:.6f}）")
        ok = ok and flat_ok and ratio_ok and (triple if n_modes == 3 else True)
        if n_modes == 3:
            c5_triple = triple
    record("judgments", "C5 半恒等式模数排他（三条件唯N=3）",
           ok and c5_triple, "; ".join(out))


# ---------------------------------------------------------------- C6：占有数推论
def run_C6():
    g = math.sqrt(2.0)
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 601)
    worst = 0.0
    for phi in phis:
        e = shares(g, float(phi))
        n = (3.0 + pm(e, 2)) / 3.0
        worst = max(worst, abs(n - 2.0))
    cands = [1.0 / 3.0, 0.75, 1.0, 9.0 / 8.0, 1.5, 3.0]
    n_star = {c: 1.0 + c / 3.0 for c in cands}
    ok = worst <= 50.0 * EPS and abs(n_star[3.0] - 2.0) < 1e-12
    record("judgments", "C6 占有数推论 n*=2",
           ok,
           f"g=√2 全相位扫描 max|n-2| = {worst:.3e}（≤{50 * EPS:.2e}）；n*表 = { {('%.4g' % c): round(v, 6) for c, v in n_star.items()} }；n_obs=1.999982 与中心读数差 {abs(N_OBS - 2.0):.1e}")


def main():
    print(f"=== 第 1129 号：双井中心的模数强制（eps = {EPS:.3e}）===")
    smoke()
    run_C1()
    run_C2()
    run_C3()
    run_C4()
    run_C5()
    run_C6()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1129_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
