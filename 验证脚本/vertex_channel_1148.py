# -*- coding: utf-8 -*-
"""第 1148 号：顶点组合与辐射通道清点轮——符号定理、自能部欠定与 λ 机制的通道判定。

判据 W1-W5，判据设计与理论期望见
内部草稿/判据设计-顶点组合与辐射通道清点轮：中心选择的混合比欠定与λ机制的通道判定（第1148号）.md
（判据先于实现；首跑勘误已入设计文档 T1——共享核交叉部为正号，吸引性密度通道必为生成顶点）

运行：仓库根目录 python 验证脚本/vertex_channel_1148.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)
SQRT2 = math.sqrt(2.0)

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


def make_w(g, phi, amp_pert=None):
    """等幅三模态；amp_pert=(k, factor) 把第 k 根振幅乘 factor（振幅扰动，非相位）。"""
    th = [phi + 2.0 * math.pi * k / 3.0 for k in range(3)]
    amps = [g, g, g]
    if amp_pert is not None:
        k, f = amp_pert
        amps[k] *= f
    return [amps[k] * complex(math.cos(th[k]), math.sin(th[k])) for k in range(3)]


def self_sector(w, kind, g4=1.0):
    """三纯核的模式自能部（不含密度交叉——交叉部符号另查）。"""
    sw = sum(abs(x) ** 2 for x in w)
    if kind == "shared":
        return 0.25 * g4 * sw * sw
    if kind == "pm":
        return 0.25 * g4 * sum(abs(x) ** 4 for x in w)
    if kind == "x":
        s = sum(abs(w[i]) ** 2 * abs(w[j]) ** 2 for i in range(3) for j in range(i + 1, 3))
        return 0.5 * g4 * s
    raise ValueError(kind)


def c2_of(kind, g4=1.0):
    return {"shared": 0.25 * g4, "pm": g4 / 12.0, "x": 0.5 * g4 * (1.0 / 3.0)}[kind]


# ---------------------------------------------------------------- 冒烟
def smoke():
    g, phi = SQRT2, 0.2222
    w = make_w(g, phi)
    sw = sum(abs(x) ** 2 for x in w)
    p2 = sum(abs(x) ** 4 for x in w)
    record("smoke", "M1 轨道恒等式 Σ|w|⁴=S_w²/3", abs(p2 - sw * sw / 3.0) <= tol(p2),
           f"Σ|w|⁴ = {p2:.12f}")
    w_bad = make_w(g, phi, amp_pert=(1, 1.01))
    swb = sum(abs(x) ** 2 for x in w_bad)
    p2b = sum(abs(x) ** 4 for x in w_bad)
    record("smoke", "M2 双向对表：振幅扰动破坏轨道恒等式", abs(p2b - swb * swb / 3.0) > 1e-8,
           f"振幅扰动构型 |Σ|w|⁴−S_w²/3| = {abs(p2b - swb * swb / 3.0):.2e}（首跑教训：恒真对照须扰动振幅，相位扰动不破坏等幅恒等式）")


# ---------------------------------------------------------------- W1 符号定理 + 自能部约化
def run_W1():
    # (a) 符号检查：共享全核 (χ²+S_w)² 展开的交叉部系数 +g4/2（排斥）
    g4, chi2 = 1.0, 3.0
    g = SQRT2
    w = make_w(g, 0.2222)
    sw = sum(abs(x) ** 2 for x in w)
    full = 0.25 * g4 * (chi2 + sw) ** 2
    cross_num = full - 0.25 * g4 * chi2 * chi2 - self_sector(w, "shared", g4)
    cross_ana = 0.5 * g4 * chi2 * sw
    sign_ok = abs(cross_num - cross_ana) <= tol(cross_ana) and cross_ana > 0
    # (b) 三纯核轨道约化 c₂ 表
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 61, endpoint=False)
    worst = 0.0
    for kind in ["shared", "pm", "x"]:
        c2 = c2_of(kind)
        for gg in [0.5, SQRT2, 2.0]:
            for ph in phis:
                w_ = make_w(gg, float(ph))
                worst = max(worst, abs(self_sector(w_, kind) - c2 * (sum(abs(x) ** 2 for x in w_) ** 2)) / tol(c2))
    # (c) 恒真对照：振幅扰动破坏逐模/跨模核的约化（共享核约化是恒等式，本就不破——首跑教训）
    w_bad = make_w(SQRT2, 0.2222, amp_pert=(1, 1.01))
    swb = sum(abs(x) ** 2 for x in w_bad)
    p2b = sum(abs(x) ** 4 for x in w_bad)
    jump = max(abs(self_sector(w_bad, "pm") - (g4 / 12.0) * swb * swb),
               abs(self_sector(w_bad, "x") - 0.5 * g4 * (swb * swb - p2b) / 2.0)) / tol(1.0)
    record("judgments", "W1 符号定理（交叉部+g4/2·χ²S_w 排斥）与自能部 c₂ 表",
           sign_ok and worst <= 1.0 and jump > 1e3,
           f"共享核交叉部 数值 {cross_num:.12f} = 解析 +g4/2·χ²S_w（正号=排斥，吸引密度必为生成顶点）；"
           f"三核 c₂ 约化最大残差/容差 = {worst:.3f}；恒真对照（振幅扰动，逐模/跨模核）失配 {jump:.2e} 倍")


# ---------------------------------------------------------------- W2 混合族中心曲线
def bisect(f, a, b, n=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("区间不夹根")
    for _ in range(n):
        m = 0.5 * (a + b)
        if f(a) * f(m) <= 0:
            b = m
        else:
            a = m
    return 0.5 * (a + b)


def center_of_c2(c2, g4=1.0, chi2=3.0):
    """库读法中心（份额范数）：V = 4c2·S² − g4·chi2·S → dV/dS = 8c2·S − g4·chi2 → S* = g4·chi2/(8c2)。
    （首跑勘误：导数链式因子 2 又丢一次——数值二分一直是对的，解析式错的总是先暴露。）"""
    return g4 * chi2 / (8.0 * c2)


def run_W2():
    alphas = np.linspace(0.0, 1.0, 101)
    centers = []
    ok = True
    for a in alphas:
        c2 = 1.0 * (1.0 / 12.0 + a / 6.0)
        s_star = center_of_c2(c2)
        g_star = math.sqrt(2.0 * s_star / 3.0)

        def dv_num(gv, c2=c2):
            # V(g) = 4c2·S² − g4·chi2·S，S=3g²/2 → dV/dg = 3g(12c2·g² − g4·chi2)
            return 3.0 * gv * (12.0 * c2 * gv * gv - 3.0)

        g_num = bisect(dv_num, max(0.05, g_star * 0.5), g_star * 1.5)
        ok &= abs(g_num - g_star) <= 1e-9
        centers.append(s_star)
    mono = all(centers[i] >= centers[i + 1] - 1e-12 for i in range(len(centers) - 1))
    c025 = center_of_c2(1.0 * (1.0 / 12.0 + 0.25 / 6.0))
    e0 = center_of_c2(1.0 / 12.0)
    e1 = center_of_c2(0.25)
    ok &= mono and abs(c025 - 3.0) <= 1e-12 and abs(e0 - 4.5) <= 1e-12 and abs(e1 - 1.5) <= 1e-12
    record("judgments", "W2 混合族中心曲线（4.5→1.5 单调，α=1/4 命中 3）",
           ok,
           f"S*(0)={e0:.12f}, S*(0.25)={c025:.12f}, S*(1)={e1:.12f}；101 点二分全过；解析 S*(α)=3/(2/3+4α/3)——中心钉住欠定线 c₂=g₄/8")


# ---------------------------------------------------------------- W3 Higgs 通道 EFT 越界
def run_W3():
    omega_osc = math.sqrt(18.0)  # τ=ω_P t 单位
    m_planck_gev = 1.2209e19
    echi_gev = 246.0
    echi_in_omegap = echi_gev / m_planck_gev * (2.0 * math.pi)  # E=ℏω 口径
    ratio1 = omega_osc / echi_in_omegap
    mgap_alt = 2.0 * math.pi * math.sqrt(0.1)  # 口径二：锚核 m_gap=2π√K，K̃=0.1（亚普朗克自然值）
    ratio2 = omega_osc / mgap_alt
    ctrl = 1.0 / mgap_alt  # 恒真对照：ω=ω_P 低于口径二 gap 时比值 <1（判据区分方向）
    ok = ratio1 >= 1e10 and ratio2 > 1.0 and ctrl < 1.0
    record("judgments", "W3 Higgs 通道 EFT 越界（口径一 ≥1e10，口径二对照定向）",
           ok,
           f"ω_osc={omega_osc:.4f} ω_P；口径一 E_χ=246GeV={echi_in_omegap:.3e} ω_P → 越界 {ratio1:.2e} 倍；"
           f"口径二 m_gap(K̃=0.1)={mgap_alt:.3f} ω_P → 越界 {ratio2:.2f} 倍；恒真对照（ω=ω_P 对口径二）比值 {ctrl:.3f}<1（区分方向确认）")


# ---------------------------------------------------------------- W4 顶点阶数判定
def run_W4():
    g, phi = SQRT2, 0.2222
    d = 1e-6
    # (a) 三纯核对相位全盲：固定振幅转 θ₁，V 不变
    worst_flat = 0.0
    for kind in ["shared", "pm", "x"]:
        for ph in np.linspace(0.0, 2.0 * math.pi / 3.0, 31, endpoint=False):
            th = [ph + 2.0 * math.pi * k / 3.0 for k in range(3)]
            wp = [g * complex(math.cos(t), math.sin(t)) for t in th]
            th1p = th[1] + d
            wp[1] = g * complex(math.cos(th1p), math.sin(th1p))
            th1m = th[1] - d
            wm = [g * complex(math.cos(t), math.sin(t)) for t in th]
            wm[1] = g * complex(math.cos(th1m), math.sin(th1m))
            dv = (self_sector(wp, kind) - self_sector(wm, kind)) / (2.0 * d)
            worst_flat = max(worst_flat, abs(dv))
    # (b) 交换通道混合二阶导 ∂²E_ex/∂g∂θ₁ = 2 sinθ₁（d=1e-3，舍入误差预算内）
    d2 = 1e-3
    th1 = phi + 2.0 * math.pi / 3.0

    def e_ex(gv, t1):
        return -2.0 * (gv * math.cos(phi) + gv * math.cos(t1) + gv * math.cos(phi + 4.0 * math.pi / 3.0))

    mixed = (e_ex(g * (1 + d2), th1 + d2) - e_ex(g * (1 + d2), th1 - d2)
             - e_ex(g * (1 - d2), th1 + d2) + e_ex(g * (1 - d2), th1 - d2)) / (4.0 * d2 * d2 * g)
    ana = 2.0 * math.sin(th1)
    rel = abs(mixed - ana) / abs(ana)
    # 差分舍入预算：|V|·ε/d ≈ 10×2.2e-16/1e-6 ≈ 2.2e-9 → 阈值取 1e-8（首跑以 1e-9 卡掉舍入噪声）
    ok = worst_flat <= 1e-8 and rel <= 1e-4 and abs(mixed) > 1e-3
    record("judgments", "W4 顶点阶数判定（四阶相位全盲、交换顶点兼辐射）",
           ok,
           f"三核相位导数最大 |∂V/∂θ₁| = {worst_flat:.2e}（≤1e-8=差分舍入预算 |V|·ε/d，φ 盲确认）；"
           f"交换混合导数 数值 {mixed:.6f} 对解析 2sinθ₁={ana:.6f}（相对差 {rel:.1e}，d=1e-3 差分预算内）；恒真对照：h=0 则混合导数恒 0（解析）")


def main():
    print(f"=== 第 1148 号：顶点组合与辐射通道清点轮（eps = {EPS:.3e}）===")
    smoke()
    run_W1()
    run_W2()
    run_W3()
    run_W4()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1148_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
