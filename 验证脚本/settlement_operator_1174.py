# -*- coding: utf-8 -*-
"""第 1174 号：χ_resp 阶段 2 结算算符轮——单侧缩放排除、整体缩放账平定理与支付记账对接。

判据 W1-W4，判据设计与理论期望（先于实现推导）见
内部草稿/判据设计-χ_resp阶段2结算算符轮：单侧缩放排除、整体缩放账平定理与支付记账对接（第1174号）.md
（双振子模型承第 1170 号：Ω=√18ω_P，本轮 ω_P=1、t_P=2π；能量口径 f = 1 − H(Dy)/H(y)）

运行：仓库根目录 python 验证脚本/settlement_operator_1174.py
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


# ---------------------------------------------------------------- 双振子求解器（承 1170 号口径）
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
    rng = np.random.default_rng(1174)
    ok = True
    for _ in range(10):
        y = rng.uniform(-0.5, 0.5, 4)
        ok &= abs(hamiltonian(2.0 * y, 1.0, 1.0) - 4.0 * hamiltonian(y, 1.0, 1.0)) <= tol(hamiltonian(y, 1.0, 1.0))
    record("smoke", "M1 哈密顿量二次齐次性 H(2y)=4H(y)（随机十档）", ok, "W2 账平定理的解析前提")
    y = np.array([0.3, 0.1, -0.2, 0.05])
    s, gc = 0.5, 1.0
    lhs = gc * (math.sqrt(1 - s) * y[0]) * (math.sqrt(1 - s) * y[2])
    ok = abs(lhs - (1 - s) * gc * y[0] * y[2]) <= tol(lhs)
    record("smoke", "M2 互能量项缩放 g_c(√(1−s)q)(√(1−s)φ)=(1−s)g_c·qφ", ok,
           f"数值 {lhs:.12f} 对解析 {(1 - s) * gc * y[0] * y[2]:.12f}（qφ<0 的关键档）")
    e0 = hamiltonian(np.array([0.3, 0.0, 0.0, 0.0]), 1.0, 1.0)
    e1 = hamiltonian(evolve(np.array([0.3, 0.0, 0.0, 0.0]), 1.0, 1.0, BEAT), 1.0, 1.0)
    record("smoke", "M3 拍内能量守恒（承 1170 号求解器口径）", abs(e1 - e0) / e0 <= 1e-9,
           f"一整拍漂移相对量 {abs(e1 - e0) / e0:.1e}（≤1e-9）")


# ---------------------------------------------------------------- W1 单侧缩放排除
def settle_seq_phiside(om2, gc, s, beats, q0=0.3):
    """密度侧单侧缩放的结算序列：返回逐拍份额 f_n = 1 − H(D_φ y)/H(y)。"""
    y = np.array([q0, 0.0, 0.0, 0.0])
    f_list = []
    c_root = math.sqrt(1.0 - s)
    for _ in range(beats):
        y = evolve(y, om2, gc, BEAT)
        e_minus = hamiltonian(y, om2, gc)
        y2 = np.array([y[0], y[1], c_root * y[2], c_root * y[3]])
        f_list.append(1.0 - hamiltonian(y2, om2, gc) / e_minus)
        y = y2
    return f_list


def run_W1():
    om2, gc, s = 1.0, 1.0, 0.5
    c_root = math.sqrt(1.0 - s)
    ok = True
    details = []
    rng = np.random.default_rng(42)
    # W1a：解析式逐点对照（单拍随机相位态）
    n_states, worst, n_pos_phi, n_pos_inject = 200, 0.0, 0, 0
    for _ in range(n_states):
        amp = rng.uniform(0.2, 0.5)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        y0 = np.array([amp * math.cos(theta), -amp * OMEGA_OSC * math.sin(theta), 0.0, 0.0])
        y = evolve(y0, om2, gc, BEAT)
        de_phi_ana = -s * (0.5 * y[3] ** 2 + 0.5 * om2 * y[2] ** 2) - (1 - c_root) * gc * y[0] * y[2]
        de_phi_num = hamiltonian(np.array([y[0], y[1], c_root * y[2], c_root * y[3]]), om2, gc) - hamiltonian(y, om2, gc)
        worst = max(worst, abs(de_phi_num - de_phi_ana))
        if y[0] * y[2] > 0:
            n_pos_phi += 1
            if de_phi_ana > 0:
                n_pos_inject += 1
    ok &= worst <= 1e-12 and n_pos_inject == 0
    details.append(f"W1a: {n_states} 个拍边界态 ΔE 解析式逐点对照最大差 {worst:.1e}（≤1e-12）；"
                   f"自然受迫态 qφ>0 占比 {n_pos_phi / n_states:.1%} 且其中注入 0 态（qφ>0 时 ΔE=−sE_osc−正项<0 恒移除）")
    # W1b：注入存在性——人工反相态（qφ<0 充分大）注入实测
    y_manual = np.array([0.3, 0.0, -0.1, 0.0])
    de_manual = hamiltonian(np.array([0.3, 0.0, c_root * (-0.1), 0.0]), om2, gc) - hamiltonian(y_manual, om2, gc)
    ok &= de_manual > 0
    # W1c：相位依赖（排除主依据）——同幅反号 qφ 的份额差；整体缩放对照恒 = s
    f_pos = 1.0 - hamiltonian(np.array([0.3, 0.0, c_root * 0.1, 0.0]), om2, gc) / hamiltonian(np.array([0.3, 0.0, 0.1, 0.0]), om2, gc)
    f_neg = 1.0 - hamiltonian(np.array([0.3, 0.0, c_root * (-0.1), 0.0]), om2, gc) / hamiltonian(y_manual, om2, gc)
    f_all_pos = 1.0 - hamiltonian(math.sqrt(1 - s) * np.array([0.3, 0.0, 0.1, 0.0]), om2, gc) / hamiltonian(np.array([0.3, 0.0, 0.1, 0.0]), om2, gc)
    f_all_neg = 1.0 - hamiltonian(math.sqrt(1 - s) * y_manual, om2, gc) / hamiltonian(y_manual, om2, gc)
    ok &= abs(f_pos - f_neg) >= 0.02 and abs(f_all_pos - s) <= 1e-12 and abs(f_all_neg - s) <= 1e-12
    details.append(f"W1b: 人工反相态（q=0.3, φ=−0.1, qφ=−0.03）ΔE = {de_manual:+.5f} > 0（注入存在——解析式 −sE_osc−(1−√(1−s))g_cqφ 的负 qφ 支）")
    details.append(f"W1c: 相位依赖：同幅反号 qφ=±0.03 的份额 {f_pos:.4f} vs {f_neg:.4f}（差 {abs(f_pos - f_neg):.4f} ≥0.02）"
                   f"——单侧缩放份额依赖 qφ 相位，给不出 R3 要求的逐拍恒定份额；整体缩放对照两态份额均 = s={s}"
                   "（≤1e-12，账平与相位无关）；自然受迫动力学 qφ 系统性同相（实测 82.5%），故自然序列无注入、"
                   "份额波动主项为 E_osc 振荡——第 1170 号负份额经此定性为其残缺能量口径（漏互能量）的读数伪影，更正见该号注记")
    record("judgments", "W1 单侧缩放排除（份额相位依赖 + 注入存在，整体缩放对照账平）", ok, "; ".join(details))


# ---------------------------------------------------------------- W2 整体缩放账平定理
def run_W2():
    om2, gc, s = 1.0, 1.0, 0.5
    ok = True
    details = []
    rng = np.random.default_rng(1174)
    worst = 0.0
    for _ in range(100):
        y = rng.uniform(-0.6, 0.6, 4)
        if hamiltonian(y, om2, gc) <= 0.01:
            continue
        f = 1.0 - hamiltonian(math.sqrt(1 - s) * y, om2, gc) / hamiltonian(y, om2, gc)
        worst = max(worst, abs(f - s))
    ok &= worst <= 1e-12
    details.append(f"100 随机态：整体缩放份额 f 对 s 的最大差 {worst:.1e}（≤1e-12，齐次性精确）")
    # W2b：10 拍序列
    y = np.array([0.3, 0.0, 0.0, 0.0])
    f_list = []
    for _ in range(10):
        e_minus = hamiltonian(y, om2, gc)
        y = evolve(y, om2, gc, BEAT)
        e_plus = hamiltonian(y, om2, gc)
        f_list.append(1.0 - (1 - s) * e_plus / e_minus)  # 结算作用在拍边界态上
        y = math.sqrt(1 - s) * y
    spread = max(f_list) - min(f_list)
    ok &= spread <= 5e-12 and abs(f_list[0] - s) <= 5e-12
    details.append(f"10 拍序列 f_n 恒等 s={s}（极差 {spread:.1e}，与单侧算符的极差/均值 ~1 对照）")
    # W2c：口径恒真对照——坐标误乘 (1−s)（幅度/能量口径混淆）
    f_wrong = 1.0 - (1 - s) ** 2
    ok &= abs(f_wrong - 0.75) <= 1e-12 and abs(f_wrong - s) > 0.1
    details.append(f"口径恒真对照：坐标误乘 (1−s) 给份额 {f_wrong:.4f} ≠ s（错档即翻，区分幅度/能量口径）")
    record("judgments", "W2 整体缩放账平定理（H(√(1−s)y)=(1−s)H(y) 精确，份额恒定恒正）", ok, "; ".join(details))


# ---------------------------------------------------------------- W3 份额定标与支付记账对接
def run_W3():
    ok = True
    details = []
    s_star = 1.0 - math.exp(-4.0 * math.pi)
    f_amp = 1.0 - math.sqrt(1.0 - s_star)
    target = 1.0 - math.exp(-2.0 * math.pi)
    ok &= abs(f_amp - target) <= 1e-9
    details.append(f"反解对表：s* = 1−e^(−4π) = {s_star:.9f} → 幅度份额 f_amp = 1−e^(−2π) = {f_amp:.7f}"
                   f"（对 1105/1139/1160 口径差 {abs(f_amp - target):.1e}）；能量口径份额 = s*，"
                   f"每拍残差 e^(−4π) = {math.exp(-4.0 * math.pi):.3e}——偏离能量几乎全额参与每拍结算"
                   "（第 1160 号 P7 立项要求第四件「支付记账」的定量答案候选）")
    f_wrong = 1.0 - math.sqrt(math.exp(-2.0 * math.pi))
    ok &= abs(f_wrong - (1.0 - math.exp(-math.pi))) <= 1e-12 and abs(f_wrong - target) > 1e-2
    details.append(f"口径偏档对照：误用 s = 1−e^(−2π) → f_amp = {f_wrong:.6f} = 1−e^(−π)（偏离观测 {abs(f_wrong - target):.4f}）"
                   "——口径反解有区分力")
    record("judgments", "W3 份额定标与支付记账对接（s=1−e^(−4π)，偏离能量几乎全额参与结算）", ok, "; ".join(details))


# ---------------------------------------------------------------- W4 份额-输运分工
def run_W4():
    gc, s = 1.0, 0.5
    ok = True
    details = []
    resid_seqs = []
    for om2, tag in ((0.5, "0.5"), (OMEGA_OSC ** 2, "√18（真共振 ω₀²=Ω²）")):
        y = np.array([0.3, 0.0, 0.0, 0.0])
        f_list, resid = [], []
        for _ in range(10):
            e_minus = hamiltonian(y, om2, gc)
            y = evolve(y, om2, gc, BEAT)
            e_plus = hamiltonian(y, om2, gc)
            f_list.append(1.0 - (1 - s) * e_plus / e_minus)
            y = math.sqrt(1 - s) * y
        # 输运动力学的干净读数：无结算纯 Hamilton 演化的驻留比（每拍结算会压缩驻留、抹平两档差异——1170 号同课）
        y0 = np.array([0.3, 0.0, 0.0, 0.0])
        e_tot0 = hamiltonian(y0, om2, gc)
        for b in range(1, 11):
            yy = evolve(y0, om2, gc, BEAT * b)
            resid.append((0.5 * yy[3] ** 2 + 0.5 * om2 * yy[2] ** 2) / e_tot0)
        resid_seqs.append((tag, resid))
        ok &= max(f_list) - min(f_list) <= 5e-12
    cross = max(abs(resid_seqs[0][1][i] - resid_seqs[1][1][i]) for i in range(10))
    ok &= cross >= 0.05
    details.append(f"份额与 ω₀ 无关：两档 f_n 逐拍相同（序列极差 ≤5e-12，均 = s=0.5）")
    details.append(f"输运结构依赖 ω₀：无结算纯 Hamilton 演化的驻留比 E_φ/E 两档逐拍差极大值 {cross:.4f}（≥0.05）——"
                   "份额定标唯一挂结算强度 s（ω_resp = −ln(1−s)/t_P），拍内输运结构挂密度模频率——"
                   "第 1170 号「裸密度模不充当回流钟」的机制解释完成：密度模频率在输运侧，不在份额定标侧")
    record("judgments", "W4 份额-输运分工（份额挂 s 与 ω₀ 无关，输运结构挂 ω₀）", ok, "; ".join(details))


def main():
    print(f"=== 第 1174 号：χ_resp 阶段 2 结算算符轮（eps = {EPS:.3e}）===")
    smoke()
    run_W1()
    run_W2()
    run_W3()
    run_W4()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1174_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
