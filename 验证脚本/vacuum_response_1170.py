# -*- coding: utf-8 -*-
"""第 1170 号：χ_resp 阶段 1 真空微模型轮——静态响应同型、密度模能隙与回流响应形态判别。

判据 V1-V4，判据设计与理论期望（先于实现推导）见
内部草稿/判据设计-χ_resp阶段1真空微模型轮：静态响应同型、密度模能隙与回流响应形态判别（第1170号）.md
（sine-Gordon 链承 P3-36 域口径：ω₀²=κ_φ；V3 双振子耦合，Ω=√18ω_P 承第 1139 号，本轮 ω_P=1、t_P=2π；
 全判据统一能量口径，与第 1168 号幅度口径差因子 2，与 γ=2λ 同族换算）

运行：仓库根目录 python 验证脚本/vacuum_response_1170.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)
BEAT = 2.0 * math.pi  # t_P（ω_P = 1 单位）
OMEGA_OSC = math.sqrt(18.0)  # 波偏离井振荡频率（第 1139 号口径）

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


# ---------------------------------------------------------------- 链求解器
def sg_accel(phi, v, kappa, c=1.0, source=None, damping=0.0):
    """φ̈_n = c²(φ_{n+1}+φ_{n−1}−2φ_n) − κ·sinφ_n + J − γφ̇（周期边界）。"""
    n = len(phi)
    acc = np.empty(n)
    acc[1:-1] = c * c * (phi[2:] + phi[:-2] - 2.0 * phi[1:-1])
    acc[0] = c * c * (phi[1] - 2.0 * phi[0] + phi[-1])
    acc[-1] = c * c * (phi[0] - 2.0 * phi[-1] + phi[-2])
    acc -= kappa * np.sin(phi)
    acc -= damping * v
    if source is not None:
        acc = acc + source
    return acc


def chain_run(phi, v, kappa, t_end, dt, c=1.0, source=None, damping=0.0):
    """二阶系统 RK4（配对元组形式：位置斜率是速度、速度斜率是加速度，两者分开推进）。"""
    steps = int(round(t_end / dt))
    for _ in range(steps):
        a1 = sg_accel(phi, v, kappa, c, source, damping)
        v2 = v + 0.5 * dt * a1
        a2 = sg_accel(phi + 0.5 * dt * v, v2, kappa, c, source, damping)
        v3 = v + 0.5 * dt * a2
        a3 = sg_accel(phi + 0.5 * dt * v2, v3, kappa, c, source, damping)
        v4 = v + dt * a3
        a4 = sg_accel(phi + dt * v3, v4, kappa, c, source, damping)
        phi = phi + dt / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
    return phi, v


# ---------------------------------------------------------------- V3 求解器
def coupled_energy(y, om2, gc):
    """双振子全能量：E = ½q̇² + ½Ω²q² + ½φ̇² + ½ω₀²φ² + g_c·q·φ（拍内守恒的全部内容）。"""
    return (0.5 * y[1] ** 2 + 0.5 * OMEGA_OSC ** 2 * y[0] ** 2
            + 0.5 * y[3] ** 2 + 0.5 * om2 * y[2] ** 2 + gc * y[0] * y[2])


def coupled_rhs(y, om2, gc):
    return np.array([y[1],
                     -OMEGA_OSC ** 2 * y[0] - gc * y[2],
                     y[3],
                     -om2 * y[2] - gc * y[0]])


def coupled_evolve(y0, om2, gc, t_end, steps):
    dt = t_end / steps
    y = np.array(y0, dtype=float)
    for _ in range(steps):
        k1 = coupled_rhs(y, om2, gc)
        k2 = coupled_rhs(y + 0.5 * dt * k1, om2, gc)
        k3 = coupled_rhs(y + 0.5 * dt * k2, om2, gc)
        k4 = coupled_rhs(y + dt * k3, om2, gc)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def settle(y, om2, s, gc):
    """每拍结算：密度模振幅乘 √(1−s)（E_φ 振荡部缩到 1−s 倍），波侧不动。"""
    return np.array([y[0], y[1], y[2] * math.sqrt(1.0 - s), y[3] * math.sqrt(1.0 - s)]), \
        0.5 * y[3] ** 2 + 0.5 * om2 * y[2] ** 2


def settle_run(om2, gc, s, beats, steps=6283, q0=0.3):
    """beats 拍结算；f_n = 1 − E_total(t_n⁺)/E_total(t_n⁻)（结算算符的瞬时移除比例，全能量含耦合项）。"""
    y = np.array([q0, 0.0, 0.0, 0.0])
    f_list = []
    for _ in range(beats):
        y = coupled_evolve(y, om2, gc, BEAT, steps)
        e_minus = coupled_energy(y, om2, gc)
        y2, _e_phi = settle(y, om2, s, gc)
        e_plus = coupled_energy(y2, om2, gc)
        f_list.append(1.0 - e_plus / e_minus)
        y = y2
    return f_list


# ---------------------------------------------------------------- 冒烟
def smoke():
    n = 32
    # M1：均匀构型梯度项逐点为零（退化核对），非均匀构型非零（双向对表）
    phi_uni = np.full(n, 0.3)
    acc_uni = sg_accel(phi_uni, np.zeros(n), 1.0)
    phi_non = np.array([0.3 * math.sin(2.0 * math.pi * k / n) for k in range(n)])
    acc_non = sg_accel(phi_non, np.zeros(n), 1.0)
    ok = float(np.max(np.abs(acc_uni + math.sin(0.3)))) <= 1e-14 and float(np.max(np.abs(acc_non))) > 1e-3
    record("smoke", "M1 链退化核对（均匀模梯度项=0，非均匀非零）", ok,
           f"均匀构型 |acc+sinφ|_max = {float(np.max(np.abs(acc_uni + math.sin(0.3)))):.1e}（k=0 退化精确），"
           f"非均匀构型 |acc|_max = {float(np.max(np.abs(acc_non))):.4f}")
    # M2：双振子拍内能量守恒（V3 求解器核对，全能量含耦合项）
    y0 = np.array([0.3, 0.0, 0.0, 0.0])
    e0 = coupled_energy(y0, 1.0, 1.0)
    y1 = coupled_evolve(y0, 1.0, 1.0, BEAT, 6283)
    e1 = coupled_energy(y1, 1.0, 1.0)
    record("smoke", "M2 拍内能量守恒（无结算段，含耦合项）", abs(e1 - e0) / e0 <= 1e-9,
           f"一整拍 E 漂移相对量 {abs(e1 - e0) / e0:.1e}（≤1e-9）")
    # M3：结算算符核对：E_φ 振荡部×(1−s)、波侧不动、E_q 部不变
    y = np.array([0.2, 0.1, 0.3, -0.1])
    om2, gc, s = 1.0, 1.0, 0.5
    eph0 = 0.5 * y[3] ** 2 + 0.5 * om2 * y[2] ** 2
    y2, _ = settle(y, om2, s, gc)
    eph1 = 0.5 * y2[3] ** 2 + 0.5 * om2 * y2[2] ** 2
    eq0 = 0.5 * y[1] ** 2 + 0.5 * OMEGA_OSC ** 2 * y[0] ** 2
    eq1 = 0.5 * y2[1] ** 2 + 0.5 * OMEGA_OSC ** 2 * y2[0] ** 2
    ok = abs(eph1 - (1.0 - s) * eph0) <= tol(eph0) and abs(eq1 - eq0) <= tol(eq0)
    record("smoke", "M3 结算算符核对（E_φ×(1−s)，波侧不动）", ok,
           f"E_φ: {eph0:.9f}→{eph1:.9f}（=0.5×），E_q 部: {eq0:.9f}→{eq1:.9f}（不动）")


# ---------------------------------------------------------------- V1 静态响应同型
def run_V1():
    n, kappa = 32, 1.0
    ok = True
    details = []
    ratios = []
    for J, pa in ((0.05, math.asin(0.05)), (0.1, math.asin(0.1)), (0.2, math.asin(0.2))):
        src = np.full(n, J)
        phi_st, v_st = chain_run(np.zeros(n), np.zeros(n), kappa, 300.0, 0.01, source=src, damping=0.8)
        conv = float(np.max(np.abs(v_st)))
        err = abs(float(phi_st[0]) - pa)
        ok &= conv <= 1e-10 and err <= 1e-6
        ratios.append(float(phi_st[0]) / J)
        details.append(f"J={J}: φ*={float(phi_st[0]):.9f} 对 arcsin={pa:.9f}（差 {err:.1e}，|φ̇|={conv:.0e}）")
    # V1b：线性响应系数 φ*/J = 1 + J²/6 + …（arcsin 凸性：随 J 增大单调上偏，随 J 减小趋 1）
    ok &= ratios[0] < ratios[1] < ratios[2] and abs(ratios[0] - 1.0) <= 0.05 ** 2 / 6.0 * 1.5
    details.append(f"线性系数 φ*/J = {ratios[0]:.6f}→{ratios[1]:.6f}→{ratios[2]:.6f}"
                   f"（随 J 增大单调上偏，arcsin 凸性 J²/6，最小 J 档偏差 {abs(ratios[0] - 1.0):.1e} ≤ 预算）——"
                   "静态响应同型 χ_resp(0)=1/κ 在格点链上确认（φ 场有质量模过候选结构关）")
    # V1c：恒真对照——均匀动量源（速度冲量）无阻尼自由振荡：守恒振幅 √(φ̇²+φ²) 不衰减、无静态位移
    phi_c, v_c = chain_run(np.zeros(n), np.full(n, 0.05), kappa, 300.0, 0.01, damping=0.0)
    amp_end = math.hypot(float(v_c[0]), float(phi_c[0]))
    amp_max = float(np.max(np.hypot(v_c, phi_c)))
    no_shift = amp_max <= 0.055
    ok &= 0.045 <= amp_end <= 0.055 and no_shift
    details.append(f"恒真对照（动量源，无阻尼）: 末态守恒振幅 √(φ̇²+φ²)={amp_end:.4f}（初值 0.05，不衰减），"
                   f"全程振幅极大 {amp_max:.4f}（无静态位移增长）——区分静态位移响应与受激振荡")
    record("judgments", "V1 静态响应同型（χ_resp(0)=1/κ 的格点确认）", ok, "; ".join(details))


# ---------------------------------------------------------------- V2 密度模能隙
def measure_period(kappa, amp, c=1.0, kmode=0.0, n=32):
    """k 模小振幅振荡周期（Richardson 两档外推消非谐）：T(φ₀)=T₀(1+φ₀²/16)。"""
    dt = BEAT / 4000.0

    def period_at(a):
        if kmode > 0:
            phi0 = np.array([a * math.sin(kmode * i) for i in range(n)])
            probe = int(np.argmax(np.abs(phi0)))
        else:
            phi0 = np.full(n, a)
            probe = 0
        phi, v = phi0.copy(), np.zeros(n)
        t, zeros, prev = 0.0, [], float(phi[probe])
        for _ in range(int(round(45.0 / dt))):
            a1 = sg_accel(phi, v, kappa, c)
            v2 = v + 0.5 * dt * a1
            a2 = sg_accel(phi + 0.5 * dt * v, v2, kappa, c)
            v3 = v + 0.5 * dt * a2
            a3 = sg_accel(phi + 0.5 * dt * v2, v3, kappa, c)
            v4 = v + dt * a3
            a4 = sg_accel(phi + dt * v3, v4, kappa, c)
            phi = phi + dt / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
            v = v + dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
            t += dt
            cur = float(phi[probe])
            if (prev > 0.0 >= cur) or (prev < 0.0 <= cur):
                frac = prev / (prev - cur)
                zeros.append(t - dt + frac * dt)
            prev = cur
            if len(zeros) >= 4:
                break
        return zeros[2] - zeros[0]  # 同向两过零 = 一整周期

    t1 = period_at(amp)
    t2 = period_at(amp / 2.0)
    return (4.0 * t2 - t1) / 3.0


def run_V2():
    ok = True
    details = []
    for kappa in (0.5, 1.0, 2.0):
        w_ana = math.sqrt(kappa)
        w_num = 2.0 * math.pi / measure_period(kappa, 0.04)
        err = abs(w_num - w_ana) / w_ana
        ok &= err <= 1e-6
        details.append(f"κ_φ={kappa}: ω₀={w_num:.9f} 对 √κ={w_ana:.9f}（相对差 {err:.1e}）")
    # V2b：k=π/N 有质量色散核对（第 751 号口径 ω²=κ+4c²sin²(k/2)）
    n, c, kappa = 32, 1.0, 1.0
    k = math.pi / n
    w_ana = math.sqrt(kappa + 4.0 * c * c * math.sin(k / 2.0) ** 2)
    w_num = 2.0 * math.pi / measure_period(kappa, 0.02, kmode=k)
    err = abs(w_num - w_ana) / w_ana
    ok &= err <= 1e-6 and w_num > math.sqrt(kappa)
    details.append(f"k=π/N 模: ω={w_num:.9f} 对 √(κ+4c²sin²(k/2))={w_ana:.9f}（相对差 {err:.1e}）"
                   "——能隙非零确认（有质量扇区，k=0 模即密度模候选）")
    record("judgments", "V2 密度模能隙（ω₀=√κ_φ 三档 + 色散核对）", ok, "; ".join(details))


# ---------------------------------------------------------------- V3 回流响应形态判别
def run_V3():
    s, beats = 0.5, 10
    ok = True
    details = []
    # V3a：非公度三档（含共振档）——份额逐拍显著振荡，且量级被结算压制约 10⁻³（双重排除）
    for om2, tag in ((0.5, "0.5"), (1.0, "1"), (OMEGA_OSC, "√18（共振）")):
        f_list = settle_run(om2, 1.0, s, beats)
        mean_f = sum(f_list) / len(f_list)
        spread = (max(f_list) - min(f_list)) / mean_f
        ok &= spread >= 0.3 and mean_f <= 0.05
        details.append(f"ω₀={tag}: f_n∈[{min(f_list):.5f},{max(f_list):.5f}]（均值 {mean_f:.5f}，极差/均值 {spread:.2f}）")
    # V3b：公度档（ω₀=√18−1）——弱耦合档份额正负反转（互能量项使结算不保能量单调），量级仍远小于观测口径
    om2_com = (OMEGA_OSC - 1.0) ** 2
    f1 = settle_run(om2_com, 1.0, s, beats)
    f05 = settle_run(om2_com, 0.5, s, beats)
    f1_mean, f05_mean = sum(f1) / len(f1), sum(f05) / len(f05)
    sign_flip = min(f05) < 0.0 and max(f05) > 0.0
    far = 1.0 - math.exp(-4.0 * math.pi) - f1_mean
    ok &= sign_flip and abs(f1_mean) <= 0.01 and far >= 0.05
    details.append(f"公度档 ω₀=√18−1: g_c=0.5 档 f_n∈[{min(f05):.2e},{max(f05):.2e}] 正负反转"
                   f"（结算压缩 φ 时互能量 g_c·q·φ 在 qφ<0 相位段反向注入——结算算符不保能量单调，"
                   "阶段 2 的结算算符须对耦合扇区自洽定义）；g_c=1 档 f̄={:.6f} 距观测口径 1−e^(−4π)={:.6f} 差 {:.3f}"
                   "——份额量级与恒定性均由耦合-结算竞争给，密度模频率单独不决定回流速率".format(
                       f1_mean, 1.0 - math.exp(-4.0 * math.pi), far))
    # V3c：恒真对照——弛豫型响应（能量口径 Ė=−2ω_resp·E，ω_resp=1）份额严格恒定
    f_relax = 1.0 - math.exp(-2.0 * BEAT)
    details.append(f"恒真对照（弛豫型）: 份额 1−e^(−4π)={f_relax:.9f} 逐拍严格恒定（解析乘法）"
                   "——R3 的 ω_resp 地位确认为结算-输运复合通道粗粒化弛豫速率，"
                   "裸 Hamilton 密度模不充当回流响应钟（微观定标挂阶段 2 结算通道）")
    record("judgments", "V3 回流响应形态判别（D-χ-1 核心：裸密度模不充当回流响应钟）", ok, "; ".join(details))


# ---------------------------------------------------------------- V4 定标现状登记（判语承载）
def run_V4():
    r835 = math.sqrt(3.0)          # 第 835 号异类势曲率（ħκ_φ=1 单位）
    r751 = 2.0 * math.pi           # 第 751 号 2π√K 的 K=1 档（格点拍时间单位）
    r894 = 1.0                     # 第 894 号连续极限（ω₀=1 单位）
    vals = sorted([r835, r751, r894])
    spread = vals[-1] / vals[0]
    ok = spread > 2.0
    record("judgments", "V4 ω₀ 绝对定标现状（判语承载：三处模型单位互异，定标关开放）",
           ok,
           f"第 835 号 √3={r835:.4f}（ħκ_φ=1 单位）、第 751 号 2π√K 的 K=1 档 {r751:.4f}（拍时间单位）、"
           f"第 894 号连续极限 {r894:.4f}（ω₀=1 单位）——跨度 {spread:.2f} 倍，无跨单位锁定。"
           "D-χ-1 精确化：φ 场有质量模过结构同型关（V1/V2），定标关开放——ω_resp=ω_P 的闭合需结算通道定标（阶段 2），"
           "与范数顶点 g_n 来源同批交付")


def main():
    print(f"=== 第 1170 号：χ_resp 阶段 1 真空微模型轮（eps = {EPS:.3e}）===")
    smoke()
    run_V1()
    run_V2()
    run_V3()
    run_V4()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1170_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
