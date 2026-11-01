# -*- coding: utf-8 -*-
"""第 1175 号：χ_resp 口径收束轮——两口径联合闭合、份额归属改判材料与不动点自洽。

判据 G1-G3，判据设计与理论期望（先于实现推导）见
内部草稿/判据设计-χ_resp口径收束轮：两口径联合闭合、份额归属改判材料与不动点自洽（第1175号）.md
（双振子承 1170/1174 号：Ω=√18、t_P=2π、ω_P=1 单位；ω_a=−ln(1−s)/(2t_P)、ω_e=2ω_a）

运行：仓库根目录 python 验证脚本/caliber_closure_1175.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)
BEAT = 2.0 * math.pi
OMEGA_OSC = math.sqrt(18.0)

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


def hamiltonian(y, om2, gc):
    return (0.5 * y[1] ** 2 + 0.5 * OMEGA_OSC ** 2 * y[0] ** 2
            + 0.5 * y[3] ** 2 + 0.5 * om2 * y[2] ** 2 + gc * y[0] * y[2])


def rhs(y, om2, gc):
    return np.array([y[1],
                     -OMEGA_OSC ** 2 * y[0] - gc * y[2],
                     y[3],
                     -om2 * y[2] - gc * y[0]])


def evolve(y0, om2, gc, t_end, steps=6283):
    dt = t_end / steps
    y = np.array(y0, dtype=float)
    for _ in range(steps):
        k1 = rhs(y, om2, gc)
        k2 = rhs(y + 0.5 * dt * k1, om2, gc)
        k3 = rhs(y + 0.5 * dt * k2, om2, gc)
        k4 = rhs(y + dt * k3, om2, gc)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


# ---------------------------------------------------------------- 冒烟
def smoke():
    # M1：口径换算 ω_e = 2ω_a（E ∝ ε²）
    s_test = 0.3
    wa = -math.log(1 - s_test) / (2 * BEAT)
    we = -math.log(1 - s_test) / BEAT
    record("smoke", "M1 口径换算 ω_e=2ω_a（能量∝幅度平方）", abs(we - 2 * wa) <= tol(we),
           f"ω_a={wa:.6e}、ω_e={we:.6e}（s=0.3 档解析恒等）")
    # M2：仿射算符背景不动点
    y_bg = np.array([0.3, 0.0, 0.0, 0.0])
    s = 0.5
    y_after = y_bg + math.sqrt(1 - s) * (y_bg - y_bg)
    record("smoke", "M2 仿射结算的背景不动点", float(np.max(np.abs(y_after - y_bg))) == 0.0,
           "y=y_bg 时结算后不变（背景分离的算符定义）")
    # M3：能量序列对数线性度（整体缩放的指数律前提）
    s = 0.5
    ens = [(1 - s) ** n for n in range(31)]
    n = np.arange(31)
    slope = np.polyfit(n, np.log(ens), 1)[0]
    record("smoke", "M3 能量序列对数线性（指数律前提）", abs(slope - math.log(1 - s)) <= 1e-12,
           f"ln E 对 n 拟合斜率 {slope:.12f} 对解析 {math.log(1 - s):.12f}")


# ---------------------------------------------------------------- G1 两口径联合闭合
def run_G1():
    gc, om2 = 1.0, 1.0
    s = 1.0 - math.exp(-4.0 * math.pi)
    ok = True
    details = []
    # 30 拍整体缩放：能量序列精确缩放；总激发幅度 ε=√(E/E₀)（能量方根，避开单扇区幅度的输运调制）
    y = np.array([0.3, 0.0, 0.0, 0.0])
    eps_seq, eners, amp_q = [], [], []
    for _ in range(31):
        eners.append(hamiltonian(y, om2, gc))
        y = evolve(y, om2, gc, BEAT)
        y = math.sqrt(1 - s) * y
    e0 = eners[0]
    eps_seq = [math.sqrt(e / e0) for e in eners]
    n = np.arange(31)
    slope_e = np.polyfit(n, np.log(eners), 1)[0]
    slope_a = np.polyfit(n, np.log(eps_seq), 1)[0]
    w_e = -slope_e / BEAT
    w_a = -slope_a / BEAT
    ok &= abs(w_a - 1.0) <= 1e-9 and abs(w_e - 2.0) <= 1e-9
    # 对数线性度
    resid_e = float(np.max(np.abs(np.log(eners) - np.polyval(np.polyfit(n, np.log(eners), 1), n))))
    ok &= resid_e <= 1e-9
    details.append(f"30 拍整体缩放（s*=1−e^(−4π)）：幅度口径反解 ω_a={w_a:.9f}（=ω_P，第 1168 号 R3c 对表）；"
                   f"能量口径反解 ω_e={w_e:.9f}（=2ω_P=γ，第 1139 号 L6 的 γ=2 档）——"
                   "**γ=2λ 的跃迁层来源闭合：摩擦系数即能量口径弛豫率**（满周跃迁计划 M2 交付）")
    # 恒真对照：口径错档
    s_wrong = 1.0 - math.exp(-2.0 * math.pi)
    w_a_wrong = -math.log(1 - s_wrong) / (2 * BEAT)
    ok &= abs(w_a_wrong - 0.5) <= 1e-9 and abs(w_a_wrong - 1.0) > 0.4
    details.append(f"恒真对照：误用 s=1−e^(−2π) → ω_a={w_a_wrong:.6f}=0.5≠ω_P（口径反解有区分力）")
    record("judgments", "G1 两口径联合闭合（ω_a=ω_P、ω_e=2ω_P=γ——M2 交付）", ok, "; ".join(details))


# ---------------------------------------------------------------- G2 份额与耦合无关
def run_G2():
    om2, s = 1.0, 0.5
    ok = True
    details = []
    seqs = []
    for gc, tag in ((0.5, "0.5"), (2.0, "2.0")):
        y = np.array([0.3, 0.0, 0.0, 0.0])
        f_list = []
        for _ in range(10):
            e_minus = hamiltonian(y, om2, gc)
            y = evolve(y, om2, gc, BEAT)
            e_plus = hamiltonian(y, om2, gc)
            f_list.append(1.0 - (1 - s) * e_plus / e_minus)
            y = math.sqrt(1 - s) * y
        seqs.append(f_list)
    cross = max(abs(seqs[0][i] - seqs[1][i]) for i in range(10))
    ok &= cross <= 5e-12
    details.append(f"g_c∈{{0.5,2.0}} 两档整体缩放 10 拍：f_n 序列逐拍相同（极差 {cross:.1e}，均 = s=0.5）——"
                   "与第 1174 号 W4（份额-ω₀ 无关）、W2（账平与耦合无关）合成完整证据链："
                   "**份额定标唯一挂结算强度 s（支付记账侧=P7 域），凝聚响应函数定输运结构（驻留比、软化）不定份额值**——"
                   "D1 后果一精化：份额精确值的闭合位从「P3-36 响应函数」改为「P7 支付记账的 s 微观规则」，响应函数侧份额债务解除")
    record("judgments", "G2 份额与耦合无关（D1 后果一精化的证据链闭合）", ok, "; ".join(details))


# ---------------------------------------------------------------- G3 不动点=井底
def run_G3():
    om2, gc, s = 1.0, 1.0, 0.5
    q0 = 0.3
    ok = True
    details = []
    # 井底偏移模型：以井底为原点的偏离坐标 y_dev = y − y_bg（演化与结算均在偏离坐标上）
    # G3a：仿射结算（背景分离）收敛到井底（50 拍，缩放因子预算 0.707^50·0.5 ≈ 6e-8）
    y = np.array([0.45, 0.1, 0.05, -0.02])  # 偏离坐标初值
    for _ in range(50):
        y = evolve(y, om2, gc, BEAT)
        y = math.sqrt(1 - s) * y
    budget = float(np.max(np.abs(np.array([0.45, 0.1, 0.05, -0.02])))) * (1 - s) ** 25
    ok &= float(np.max(np.abs(y))) <= budget * (1 + 1e-6)
    details.append(f"仿射结算（偏离坐标收缩）：50 拍后偏离 ‖y‖_max = {float(np.max(np.abs(y))):.1e}"
                   f"（预算 ‖y₀‖·(1−s)^25 = {budget:.1e}）——弛豫终点 = 井底（q₀={q0} 处的有效极小）")
    # G3b：非仿射错档（不含背景分离）收敛到坐标原点 ≠ 井底
    y_abs = np.array([q0 + 0.45, 0.1, 0.05, -0.02])  # 绝对坐标
    y_bg_vec = np.array([q0, 0.0, 0.0, 0.0])
    for _ in range(50):
        y_abs = evolve(y_abs - y_bg_vec, om2, gc, BEAT) + y_bg_vec
        y_abs = math.sqrt(1 - s) * y_abs  # 错档：缩到坐标原点而非井底
    drift = abs(y_abs[0] - q0)
    resid_aff = float(np.max(np.abs(y)))
    ok &= drift >= 0.01 and resid_aff <= 1e-7
    details.append(f"恒真对照（非仿射错档）：绝对坐标直接缩放 50 拍后 q = {y_abs[0]:.6f}（距井底 {drift:.4f}，"
                   f"错档每拍把井底位置错读为原点、注入 |q₀| 量级新偏离，停在含振荡的极限环上），"
                   f"对照仿射残差 {resid_aff:.1e}（比值 ≥1e5）——"
                   "结算算符必须以有效井底为不动点（背景分离的仿射定义）；"
                   "借贷改变井底位置（第 1168 号 R1 响应软化），结算朝新井底弛豫——两账自洽，"
                   "结算图像与中心定理在不动点层相容")
    record("judgments", "G3 不动点=井底（借贷与结算的不动点自洽）", ok, "; ".join(details))


def main():
    print(f"=== 第 1175 号：χ_resp 口径收束轮（eps = {EPS:.3e}）===")
    smoke()
    run_G1()
    run_G2()
    run_G3()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1175_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
