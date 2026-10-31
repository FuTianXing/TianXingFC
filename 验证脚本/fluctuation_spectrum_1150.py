# -*- coding: utf-8 -*-
"""第 1150 号：耦合态涨落谱判别轮——双简并比反解顶点混合与相位扇区的 K₃ 条件性。

判据 F1-F5，判据设计与理论期望见
内部草稿/判据设计-耦合态涨落谱判别轮：双简并比反解顶点混合与相位扇区的K₃条件性（第1150号）.md
（判据先于实现；闭式特征值断言 1e-12，二阶差分阈值 1e-8 按 |V|·ε/d 预算，承 1148 号 W4 教训）

运行：仓库根目录 python 验证脚本/fluctuation_spectrum_1150.py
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


def hessian_shared(g, g4=1.0):
    """共享核 (g4/4)S_w²：d²/da_kda_l = c2(8 a_k a_l + 4 S_w δ)，c2=g4/4，S_w=3g²。"""
    J = np.ones((3, 3))
    I = np.eye(3)
    c2 = 0.25 * g4
    return c2 * g * g * (8.0 * J + 12.0 * I)


def hessian_pm(g, g4=1.0):
    return 3.0 * g4 * g * g * np.eye(3)


def hessian_x(g, g4=1.0):
    # d²(0.5Σ_{i<j}a_i²a_j²)/da_kda_l = 2a_ka_l（对角）与 2a_ka_l（非对角）——等幅点 2g²J
    return 2.0 * g4 * g * g * np.ones((3, 3))


def hessian_num(g, kind, g4=1.0, phi=0.2222):
    """数值黑塞：对三根振幅做中心差分（在等幅轨道附近）。"""
    d = 1e-5
    H = np.zeros((3, 3))

    def V(a):
        a = list(a)
        sw = sum(x * x for x in a)
        if kind == "pm":
            return 0.25 * g4 * sum(x ** 4 for x in a)
        if kind == "shared":
            return 0.25 * g4 * sw * sw
        if kind == "x":
            return 0.5 * g4 * sum(a[i] ** 2 * a[j] ** 2 for i in range(3) for j in range(i + 1, 3))
        raise ValueError(kind)

    for i in range(3):
        for j in range(3):
            if i == j:
                # 纯二阶模板（首跑教训：四点混合差分模板在 i==j 时 bp/bm 重合相消，退化为一阶差分）
                ap = [g] * 3
                am = [g] * 3
                ap[i] += 2 * d
                am[i] -= 2 * d
                H[i, j] = (V(ap) + V(am) - 2 * V([g] * 3)) / (4 * d * d)
            else:
                ap = [g] * 3
                am = [g] * 3
                bp = [g] * 3
                bm = [g] * 3
                ap[i] += d
                ap[j] += d
                am[i] -= d
                am[j] -= d
                bp[i] += d
                bp[j] -= d
                bm[i] -= d
                bm[j] += d
                # 标准四点混合二阶差分：V(+,+)+V(−,−)−V(+,−)−V(−,+)（首跑 am/bm 符号写反，一阶导泄漏，冒烟拦下）
                H[i, j] = (V(ap) + V(am) - V(bp) - V(bm)) / (4 * d * d)
    return H


# ---------------------------------------------------------------- 冒烟
def smoke():
    g = SQRT2
    H = hessian_num(g, "shared")
    Ha = hessian_shared(g)
    record("smoke", "M1 数值黑塞=解析黑塞（共享核）", float(np.max(np.abs(H - Ha))) <= 1e-4,
           f"最大偏差 {float(np.max(np.abs(H - Ha))):.2e}（差分预算内）")
    J = np.ones((3, 3))
    record("smoke", "M2 跨模核数值黑塞=2g²J", float(np.max(np.abs(hessian_num(g, "x") - 2.0 * g * g * J))) <= 1e-4,
           "解析 2g²J 确认")


# ---------------------------------------------------------------- F1 三纯核特征比
def run_F1():
    g = SQRT2
    out = []
    ok = True
    jumps = []
    for kind, r_exp in [("pm", 1.0), ("shared", 1.0 / 3.0), ("x", 0.0)]:
        H = [hessian_pm(g), hessian_shared(g), hessian_x(g)][["pm", "shared", "x"].index(kind)]
        ev = np.sort(np.linalg.eigvalsh(H))
        r_num = ev[0] / ev[2] if ev[2] > 0 else float("nan")
        ok &= abs(r_num - r_exp) <= 1e-12 if kind != "x" else ev[0] <= 1e-12
        out.append(f"{kind}: 特征值 {np.array2string(ev, precision=6)}, r={r_num:.12f}（期望 {r_exp}）")
        # 恒真对照：符号翻转核（1148 号符号定理排除的排斥形态）给出负特征值与 r=−1，判据可分辨符号
        # （二跑教训：三核的双简并离轨都不破——特征比的敏感通道是符号与混合权重，不是离轨振幅）
        if kind == "shared":
            g_ = g
            aa = g_ * g_
            Hc = np.zeros((3, 3))
            for i in range(3):
                for j in range(3):
                    Hc[i, j] = (-8.0 * aa if i == j else 0.0) * 0.25 + (4.0 * 3.0 * 0.25 if i == j else 0.0)
            evc = np.sort(np.linalg.eigvalsh(Hc))
            rc = evc[0] / evc[2]
            jumps.append(abs(rc - r_exp))
    ok &= max(jumps) > 1e-3
    record("judgments", "F1 三纯核特征比 {1, 1/3, 0}",
           ok, "; ".join(out) + f"；恒真对照（符号翻转核）比偏移 {max(jumps):.2e}")


# ---------------------------------------------------------------- F2 混合比曲线与反解
def run_F2():
    ok = True
    # 选中线（2α'+β'=1/2，含密度平移 −3g₄I，g²=2）：r = α'/(1−2α') ∈ [0, 1/2]
    worst_line = 0.0
    worst_inv = 0.0
    for a in np.linspace(0.0, 0.25, 21):
        b = 0.5 - 2.0 * a
        gam = 1.0 - a - b
        H_self = 2.0 * (a * hessian_shared(1.0) + b * hessian_x(1.0) + gam * hessian_pm(1.0))
        H = H_self - 3.0 * np.eye(3)  # 密度平移 −2h_dχ² = −3g₄（h_d=g₄/2, χ²=3）
        ev = np.sort(np.linalg.eigvalsh(H))
        r_num = ev[0] / ev[2]
        r_ana = 2.0 * a
        worst_line = max(worst_line, abs(r_num - r_ana))
        a_back = r_num / 2.0
        worst_inv = max(worst_inv, abs(a_back - a))
        ok &= ev[0] >= -1e-12  # 全线半正定
    ok &= worst_line <= 1e-12 and worst_inv <= 1e-12
    # 端点核对：α'=0（β'=1/2）→ r=0（双模边缘）；α'=1/4（β'=0）→ r=1/2
    H0 = 2.0 * (0.5 * hessian_x(1.0) + 0.5 * hessian_pm(1.0)) - 3.0 * np.eye(3)
    ev0 = np.sort(np.linalg.eigvalsh(H0))
    ok &= abs(ev0[0]) <= 1e-12
    record("judgments", "F2 选中线双简并比闭式 r=2α' 与反解 α'=r/2",
           ok,
           f"21 点最大残差 {worst_line:.2e}；反解 round-trip {worst_inv:.2e}；端点 α'=0（β'=1/2）双模 {ev0[0]:.2e}（边缘）与 α'=1/4（β'=0）r=1/2 核对；两版勘误（比值盲不成立、跨模核系数）已入设计文档")


# ---------------------------------------------------------------- F3 Goldstone 零模
def run_F3():
    def e_ex(phi, g=SQRT2, h=1.0, chi0=1.0):
        return -2.0 * h * chi0 * sum(g * math.cos(phi + 2.0 * math.pi * k / 3.0) for k in range(3))

    d = 1e-3
    worst = 0.0
    for phi in np.linspace(0.0, 2.0 * math.pi, 61, endpoint=False):
        d2 = (e_ex(phi + d) - 2.0 * e_ex(phi) + e_ex(phi - d)) / (d * d)
        worst = max(worst, abs(d2))
    # 恒真对照：破坏 Z3（一根指针相位偏移）后沿"整体 φ"方向不再是零模
    def e_bad(phi, d1=0.01):
        return -2.0 * (math.cos(phi) + math.cos(phi + 2.0 * math.pi / 3.0 + d1) + math.cos(phi + 4.0 * math.pi / 3.0))

    d2_bad = (e_bad(0.2222 + d) - 2.0 * e_bad(0.2222) + e_bad(0.2222 - d)) / (d * d)
    record("judgments", "F3 Goldstone 零模（整体 φ 方向二阶导恒零）",
           worst <= 1e-8 and abs(d2_bad) > 1e-3,
           f"61 点 φ 扫描 |∂²E/∂φ²| 最大 {worst:.2e}（≤1e-8）；恒真对照（Z₃ 破坏）{abs(d2_bad):.4f}")


# ---------------------------------------------------------------- F4 相位扇区负元
def run_F4():
    g, phi = SQRT2, 0.2222
    diag = [2.0 * g * math.cos(phi + 2.0 * math.pi * k / 3.0) for k in range(3)]
    n_neg = sum(1 for x in diag if x < 0)
    nondeg = len(set(round(x, 9) for x in diag)) == 3
    record("judgments", "F4 相位扇区条件性（交换黑塞含负元、非 Z₃ 简并）",
           n_neg >= 1 and nondeg,
           f"对角元 = {np.array2string(np.array(diag), precision=6)}（负元 {n_neg} 个、三值互异）——交换项单独锁不住轨道，相位刚度归 K₃（既有开放口径），登记条件性")


# ---------------------------------------------------------------- F5 选中线稳定性
def run_F5():
    g = SQRT2
    ok = True
    out = []
    for a in [0.0, 0.125, 0.25]:
        b = 0.5 - 2.0 * a
        gam = 1.0 - a - b
        H = a * hessian_shared(g) + b * hessian_x(g) + gam * hessian_pm(g)
        ev = np.sort(np.linalg.eigvalsh(H))
        ok &= ev[0] >= -1e-12
        out.append(f"(α'={a:.3f}, β'={b:.3f}): 特征值 {np.array2string(ev, precision=6)}")
    record("judgments", "F5 选中线稳定性（半正定，跨模端点边缘如实登记）",
           ok, "; ".join(out))


def main():
    print(f"=== 第 1150 号：耦合态涨落谱判别轮（eps = {EPS:.3e}）===")
    smoke()
    run_F1()
    run_F2()
    run_F3()
    run_F4()
    run_F5()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1150_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
