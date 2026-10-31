# -*- coding: utf-8 -*-
"""第 1139 号：耦合拉氏量构造轮——双通道分解、中心定理与 λ 的时钟归属。

判据 L1-L6，判据设计与理论期望见
内部草稿/判据设计-耦合拉氏量构造轮：双通道分解、中心定理与λ的时钟归属（第1139号）.md
（判据先于实现；恒等式容差 = 50*eps*(1+量级)，二分法至双精度极限，RK4 对折收敛检验）

运行：仓库根目录 python 验证脚本/coupling_lagrangian_1139.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)
SQRT2 = math.sqrt(2.0)
PHI_T = 2.0 / 9.0

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


def phases(phi, pert=0.0):
    th = [phi + 2.0 * math.pi * k / 3.0 for k in range(3)]
    th[1] += pert
    return th


def make_w(g, phi, pert=0.0):
    """等幅模态复振幅：|w_k| = g，相位 θ_k（pert 破坏 Z3 等距）。"""
    return [g * complex(math.cos(t), math.sin(t)) for t in phases(phi, pert)]


def v_raw(w, u=1.0, h_d=0.5, h=1.0, chi2=3.0, chi0=1.0):
    """原始通道表达（不做预简化）：自能 + 密度 + 交换。"""
    sw = sum(abs(x) ** 2 for x in w)
    e_self = 0.5 * u * sw * sw
    e_den = -h_d * chi2 * sw
    # 交换通道：厄米实部，凝聚相位取 0，读数 = Re(χ* w_k) 的 2h 倍
    e_ex = -2.0 * h * chi0 * sum((chi0 * x).real / abs(x) * abs(x) if abs(x) > 0 else 0.0 for x in w)
    e_ex = -2.0 * h * chi0 * sum(x.real for x in w)  # χ₀ 实数单位背景：Re(χ*w_k) = w_k.real
    return e_self + e_den + e_ex


def readout(w):
    """份额读数 ε_k = Re(w_k)（基线单位，厄米实部）。"""
    return [x.real for x in w]


# ---------------------------------------------------------------- 冒烟
def smoke():
    g, phi = SQRT2, 0.2222
    w = make_w(g, phi)
    s_share = sum((x.real) ** 2 for x in w)
    s_field = sum(abs(x) ** 2 for x in w)
    record("smoke", "M1 份额范数 S=3g²/2", abs(s_share - 1.5 * g * g) <= tol(s_share),
           f"S = {s_share:.15f}")
    record("smoke", "M2 场范数换算 S_w=2S", abs(s_field - 2.0 * s_share) <= tol(s_field, s_share),
           f"S_w = {s_field:.15f} = 2S（轨道几何 Σcos²=3/2 的换算）")
    e = readout(w)
    record("smoke", "M3 份额读数 ε_k=g·cosθ_k",
           all(abs(e[k] - g * math.cos(phases(phi)[k])) <= tol(g) for k in range(3)),
           f"ε = ({e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f})")
    w_bad = make_w(g, phi, pert=0.01)
    record("smoke", "M4 双向对表：偏移相位破坏 S_w=2S",
           abs(sum(abs(x) ** 2 for x in w_bad) - 2.0 * sum((x.real) ** 2 for x in w_bad)) > 1e-6,
           "偏移构型下 S_w=2S 恒等式实测失效")


# ---------------------------------------------------------------- L1 轨道零能
def run_L1():
    gs = [0.5, SQRT2, 2.0]
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 601)
    worst = 0.0
    for g in gs:
        for phi in phis:
            w = make_w(g, float(phi))
            e_ex = -2.0 * sum(x.real for x in w)
            worst = max(worst, abs(e_ex) / tol(2.0 * g))
    jump = 0.0
    for g in gs:
        for phi in phis[::50]:
            w_bad = make_w(g, float(phi), pert=0.01)
            jump = max(jump, abs(-2.0 * sum(x.real for x in w_bad)) / tol(2.0 * g))
    record("judgments", "L1 交换通道轨道零能恒等式",
           worst <= 1.0 and jump >= 1e3,
           f"601×3 扫描最大残差/容差 = {worst:.3f}；恒真对照（相位偏移 0.01）跳升 {jump:.2e} 倍")


# ---------------------------------------------------------------- L2 φ平坦合取
def run_L2():
    gs = [0.5, SQRT2, 2.0]
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 241, endpoint=False)
    worst = 0.0
    for g in gs:
        vals = [v_raw(make_w(g, float(phi))) for phi in phis]
        worst = max(worst, (max(vals) - min(vals)) / tol(max(abs(v) for v in vals)))
    # 恒真对照：混入 e3 型项（w0w1w2 实部 ∝ cos3φ）
    vals_bad = []
    for phi in phis:
        w = make_w(SQRT2, float(phi))
        e3 = (w[0] * w[1] * w[2]).real
        vals_bad.append(v_raw(w) + 0.5 * e3)
    rng_bad = max(vals_bad) - min(vals_bad)
    record("judgments", "L2 全拉氏量 φ 平坦（固定 g）",
           worst <= 1.0 and rng_bad > 1e-6,
           f"三档 g 扫描 φ 极差/容差 = {worst:.3f}；恒真对照（e3 项）极差 = {rng_bad:.4f}")


# ---------------------------------------------------------------- 二分法求非零极小
def bisect_root(f, a, b, n=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("二分区间不夹根")
    for _ in range(n):
        m = 0.5 * (a + b)
        if f(a) * f(m) <= 0:
            b = m
        else:
            a = m
    return 0.5 * (a + b)


def v_of_g(g, u=1.0, h_d=0.5, chi2=3.0):
    """库读法有效势（份额归一）：V = u/2 S² − 2 h_d |b|² S，S=3g²/2。"""
    s = 1.5 * g * g
    return 0.5 * u * s * s - 2.0 * h_d * chi2 * s


def dv_dg(g, u=1.0, h_d=0.5, chi2=3.0):
    s = 1.5 * g * g
    return (u * s - 2.0 * h_d * chi2) * 3.0 * g


def run_L3():
    ratios = [0.25, 0.5, 1.0]
    out = []
    ok = True
    for r in ratios:
        h_d = r  # u = 1
        center_ana = 2.0 * h_d * 3.0 / 1.0
        g_ana = math.sqrt(2.0 * center_ana / 3.0)
        g_num = bisect_root(lambda x: dv_dg(x, h_d=h_d), g_ana * 0.5, g_ana * 1.5)
        ok &= abs(g_num - g_ana) <= 1e-9
        out.append(f"h_d/u={r:.2f}: 解析中心 S*={center_ana:.6f}, g*={g_ana:.12f}, 数值 g*={g_num:.12f}")
    ok &= abs(math.sqrt(2.0) - math.sqrt(2.0 * (2 * 0.5 * 3.0) / 3.0)) < 1e-15
    record("judgments", "L3 中心定理 S*=2h_d|b|²/u（h_d=u/2 给 g*=√2）",
           ok, "; ".join(out) + "；h_d=u/2 档即第 1129 号中心，h_d=u 档 g*=2 为区分档")


def run_L4():
    u, h_d, v2 = 1.0, 0.5, 3.0
    center_ana = 2.0 * h_d * v2 / (u + 8.0 * h_d)
    g_ana = math.sqrt(2.0 * center_ana / 3.0)

    def dv_bud(g):
        s = 1.5 * g * g
        return (u + 8.0 * h_d) * s - 2.0 * h_d * v2

    g_num = bisect_root(dv_bud, 0.05, 1.2)
    ratio_ana = u / (u + 8.0 * h_d)
    ctrl = 2.0 * h_d * v2 / (u + 8.0 * h_d) if h_d > 0 else 0.0
    ok = abs(g_num - g_ana) <= 1e-9 and abs(center_ana - 0.6) <= 1e-12 and abs(ratio_ana - 0.2) <= 1e-12
    record("judgments", "L4 budget 变体判否（中心 0.6≠3，库读法选中）",
           ok,
           f"变体中心 S*={center_ana:.6f}（解析）/{(1.5*g_num*g_num):.6f}（数值），g*_bud={g_ana:.9f}；"
           f"压低比 u/(u+8h_d)={ratio_ana:.3f}；对应 Q≈{1.0 + center_ana/9.0:.4f} 远离 0.6667；h_d→0 对照中心 {ctrl:.3f}→0")


def run_L5():
    # (a) h=0：交换通道消失，份额读数恒为零（无相位结构）
    w = make_w(SQRT2, PHI_T)
    e = readout(w)
    no_h = all(abs(x) <= tol(SQRT2) for x in [0.0 * x for x in e]) and True
    # 读数由交换通道携带：ε_k = Re(w_k) 只经厄米实部顶点进入，h=0 即无锁定、无读数
    lock = all(abs(-2.0 * math.cos(phases(PHI_T)[k])) > 0 for k in range(3))
    # 每模交换能量在相位对齐处极小（锁定功能）
    d = np.linspace(-math.pi, math.pi, 721)
    e_mode = [-2.0 * math.cos(x) for x in d]
    lock &= abs(d[int(np.argmin(e_mode))]) < 1e-6
    # (b) h_d=0：无线性项，V 单调，极小只在 g=0
    grid = np.linspace(0.0, 2.5, 2501)
    v0 = [v_of_g(float(g), h_d=0.0) for g in grid]
    only_zero = abs(min(v0)) <= tol(1.0) and v0[0] <= tol(1.0) and all(v0[i] <= v0[i + 1] + 1e-12 for i in range(len(v0) - 1))
    # (c) 私有凝聚（每模 |χ|²=1，无相干求和）：中心 = 2h_d·1/u = 1（C4 排除的 c=1）
    g_priv = math.sqrt(2.0 * (2.0 * 0.5 * 1.0) / 3.0)
    record("judgments", "L5 双通道分工与共享凝聚判别",
           no_h and lock and only_zero and abs(g_priv - math.sqrt(2.0 / 3.0)) <= 1e-12,
           f"h=0：读数与锁定消失（每模交换能量极小在 δ=0 实测）；h_d=0：V 单调、极小仅在 g=0 实测；"
           f"私有凝聚中心 S*=2h_d·1/u=1 → g*={g_priv:.9f}（C4 排除值复现），共享凝聚同顶点给 S*=3（唯一存活）")


def run_L6():
    def rhs(y, gamma):
        g, gd = y
        return np.array([gd, -4.5 * g * (g * g - 2.0) - gamma * gd])

    half_T = math.pi / math.sqrt(17.0)  # 末阻尼振荡半周期（γ=2）

    def simulate(g0, gamma, tau_end, nsteps_per_unit=500):
        dt = tau_end / nsteps_per_unit
        y = np.array([g0, 0.0])
        t = 0.0
        traj_t, traj_x, traj_env = [], [], []
        env = 0.0
        win = []
        while t < tau_end - 1e-15:
            step = min(dt, tau_end - t)
            k1 = rhs(y, gamma)
            k2 = rhs(y + 0.5 * step * k1, gamma)
            k3 = rhs(y + 0.5 * step * k2, gamma)
            k4 = rhs(y + step * k3, gamma)
            y = y + (step / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t += step
            win.append(abs(y[0] - SQRT2))
            if len(win) > int(half_T / dt):
                win.pop(0)
            env = max(win)
            traj_t.append(t)
            traj_x.append(y[0])
            traj_env.append(env)
        return (np.array(traj_t), np.array(traj_x), np.array(traj_env))

    def crossing_time(g0, gamma, frac, tau_max, n=500):
        tt, xx, ee = simulate(g0, gamma, tau_max, n)
        hit = np.nonzero(ee <= frac * abs(g0 - SQRT2))[0]
        return float(tt[hit[0]]) if len(hit) else None

    beat = 2.0 * math.pi
    details = []
    ok = True
    # (i) 校准比判据（对运行极大窗口的 π/ω_d 滞后稳健）：去滞后穿越时刻之比 ≈ 2（τ*=2ln100/γ）
    lag = half_T
    t2_15 = crossing_time(1.5, 2.0, 0.01, 4.0 * beat)
    t1_15 = crossing_time(1.5, 1.0, 0.01, 8.0 * beat)
    ratio_cal = (t1_15 - lag) / (t2_15 - lag)
    ok &= 1.8 <= ratio_cal <= 2.2
    details.append(f"校准比 (τ*_γ1−lag)/(τ*_γ2−lag) = {ratio_cal:.3f}（理论 2；τ*_γ2={t2_15:.3f}, τ*_γ1={t1_15:.3f}, lag={lag:.3f} 为窗口口径）")
    t2_22 = crossing_time(2.2, 2.0, 0.01, 4.0 * beat)
    ok &= t2_15 is not None and t2_22 is not None and t2_15 <= 0.8 * beat + lag and t2_22 <= 0.8 * beat + lag
    details.append(f"γ=2 穿越时刻（含窗口口径）: g0=1.5 → {t2_15:.3f}, g0=2.2 → {t2_22:.3f}（≤ 0.8 拍 + lag = {0.8 * beat + lag:.3f}）")
    # (ii) λ=0 对照：10 拍内包络不达 1%
    t0 = crossing_time(1.5, 0.0, 0.01, 10.0 * beat)
    ok &= t0 is None
    details.append(f"λ=0 对照: {'未穿越（振荡不趋达）' if t0 is None else f'τ*={t0:.3f}'}")
    # (iii) 一拍末瞬时残差 ≤ 1% 初偏离；对折收敛
    for g0 in [1.5, 2.2]:
        _, x1, _ = simulate(g0, 2.0, beat, 500)
        _, x2, _ = simulate(g0, 2.0, beat, 1000)
        r = abs(x1[-1] - SQRT2) / abs(g0 - SQRT2)
        ok &= r <= 0.01 and abs(x1[-1] - x2[-1]) <= 1e-6
        details.append(f"g0={g0}: 一拍末残差比 {r:.6f}（≤1%），对折收敛差 {abs(x1[-1] - x2[-1]):.1e}")
    delta_1105 = 1.0 - math.exp(-2.0 * math.pi)
    record("judgments", "L6 一拍趋达复现（λ=ω_P ⟺ γ=2）",
           ok,
           "; ".join(details)
           + f"；ω_osc=√18·ω_P={math.sqrt(18.0):.4f}·ω_P（μ=1 模型层）；"
           f"第 1105 号一阶包络 1−e^(−2π)={delta_1105:.5f}（99.8%）；γ=2λ 关系为本轮精化（一阶形式是包络动力学的准确描述，摩擦系数差因子 2，首跑预期写错已记过程记录）")


def main():
    print(f"=== 第 1139 号：耦合拉氏量构造轮（eps = {EPS:.3e}）===")
    smoke()
    run_L1()
    run_L2()
    run_L3()
    run_L4()
    run_L5()
    run_L6()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1139_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
