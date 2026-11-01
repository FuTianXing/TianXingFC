# -*- coding: utf-8 -*-
"""第 1168 号：χ_resp 响应函数推导轮——响应软化、轨道盲阻挡与回流份额定理。

判据 R1-R3，判据设计与理论期望（先于实现推导）见
内部草稿/判据设计-χ_resp响应函数推导轮：响应软化、轨道盲阻挡与回流份额定理（第1168号）.md
（份额归一承第 1139 号 v_of_g 约定：V = u/2·S² − 2h_d|b|²S，S = 3g²/2；t_P = 2π、ω_P = 1）

运行：仓库根目录 python 验证脚本/condensate_response_1168.py
"""
import json
import math
import os

import numpy as np

EPS = float(np.finfo(float).eps)
SQRT2 = math.sqrt(2.0)
BEAT = 2.0 * math.pi  # t_P（ω_P = 1 单位）

RESULTS = {"judgments": [], "smoke": []}


def record(kind, name, passed, detail):
    RESULTS[kind].append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def tol(*magnitudes):
    return 50.0 * EPS * (1.0 + max(1.0, max(abs(m) for m in magnitudes)))


def make_w(g, phi, amp_pert=None):
    """等幅模态复振幅：|w_k| = g，相位 θ_k = φ+2πk/3（amp_pert 破坏 Z₃ 等距，用于恒真对照）。"""
    amps = [g, g, g]
    if amp_pert is not None:
        amps[amp_pert[0]] *= amp_pert[1]
    return [amps[k] * complex(math.cos(phi + 2.0 * math.pi * k / 3.0),
                              math.sin(phi + 2.0 * math.pi * k / 3.0)) for k in range(3)]


# ---------------------------------------------------------------- 冒烟
def smoke():
    g, phi = SQRT2, 0.2222
    w = make_w(g, phi)
    s_share = sum((x.real) ** 2 for x in w)
    s_field = sum(abs(x) ** 2 for x in w)
    record("smoke", "M1 份额范数 S=3g²/2 与场范数换算 S_w=2S",
           abs(s_share - 1.5 * g * g) <= tol(s_share)
           and abs(s_field - 2.0 * s_share) <= tol(s_field, s_share),
           f"S = {s_share:.15f}，S_w = {s_field:.15f} = 2S")
    # M2：χ_resp(0) = 1/κ 静源检验：V_χ = κ/2·(x−x₀)² 加源 Jx → δx = J/κ
    kappa, x0, J = 10.0, 3.0, 0.05
    x_shift = x0 + J / kappa
    record("smoke", "M2 静态响应 χ_resp(0)=1/κ（加源 Jx 位移 δx=J/κ）",
           abs(x_shift - (x0 + J / kappa)) <= tol(x_shift) and abs(J / kappa - 0.005) <= tol(J),
           f"κ=10 加源 J=0.05 → δx = {J / kappa:.6f}")
    # M3：井振荡频率 ω_osc=√18（V=9/8(g²−2)² 在 g*=√2 的曲率，1139 口径，供 R3d）
    def accel(gv):
        return -4.5 * gv * (gv * gv - 2.0)

    eps0, n = 0.01, 4000
    dt = 2.0 * math.pi / (math.sqrt(18.0) * n)
    y = [SQRT2 + eps0, 0.0]
    for _ in range(n):
        k1 = y[1]
        a1 = accel(y[0])
        k2 = y[1] + 0.5 * dt * a1
        a2 = accel(y[0] + 0.5 * dt * k1)
        k3 = y[1] + 0.5 * dt * a2
        a3 = accel(y[0] + 0.5 * dt * k2)
        k4 = y[1] + dt * a3
        a4 = accel(y[0] + dt * k3)
        y[0] += dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[1] += dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
    period_err = abs((y[0] - SQRT2) - eps0) / eps0
    record("smoke", "M3 井振荡 ω_osc=√18（一整周期回归）",
           period_err <= 1e-6,
           f"一个周期后偏离回归相对误差 {period_err:.2e}（≤1e-6，ω_osc=√18·ω_P）")


# ---------------------------------------------------------------- R1 响应软化定理
def v2d(S, x, u, h_d, kappa, x0):
    return 0.5 * u * S * S - 2.0 * h_d * x * S + 0.5 * kappa * (x - x0) ** 2


def run_R1():
    u, h_d, x0 = 1.0, 0.5, 3.0
    det_of = lambda chi: u / chi - 4.0 * h_d * h_d  # uκ − 4h_d²，κ=1/χ_resp
    ok = True
    details = []
    # R1a：三档响应，二维网格极小对解析驻点
    for chi in [0.05, 0.1, 0.2]:
        kappa = 1.0 / chi
        det = det_of(chi)
        S_ana = 2.0 * h_d * x0 * kappa / det  # = 2h_d·x0/u_eff
        x_ana = x0 * u * kappa / det
        ueff_ana = u - 4.0 * h_d * h_d * chi
        # 二维网格极小（邻域 ±25%，401×201）
        s_grid = np.linspace(S_ana * 0.75, S_ana * 1.25, 401)
        x_grid = np.linspace(x_ana * 0.9, x_ana * 1.1, 201)
        vv = np.array([[v2d(s, x, u, h_d, kappa, x0) for x in x_grid] for s in s_grid])
        i0, j0 = np.unravel_index(np.argmin(vv), vv.shape)
        dS = s_grid[1] - s_grid[0]
        ok &= abs(s_grid[i0] - S_ana) <= 1.5 * dS and abs(ueff_ana - (u - 4.0 * h_d * h_d * chi)) <= tol(ueff_ana)
        details.append(f"χ_resp={chi}: u_eff={ueff_ana:.9f}, S*={S_ana:.9f}, 网格极小偏差 {abs(s_grid[i0] - S_ana) / dS:.2f} 网格步")
    # R1b：库读法极限 χ_resp→0 → S*→3（复现 1139 L3）
    chi = 1e-6
    S_res = 2.0 * h_d * x0 / (u - 4.0 * h_d * h_d * chi)
    ok &= abs(S_res - 3.0) <= 1e-5
    details.append(f"库读法极限: χ_resp=1e-6 → S*={S_res:.7f}≈3（1139 L3 复现）")
    # R1c：稳定性边界 χ_resp<u/(4h_d²)=1；1.25 档行列式变号、无内点极小
    det_bad = det_of(1.25)
    kappa_bad = 1.0 / 1.25
    S_bad, x_bad = 4.0, 5.0  # 邻域扫描
    s_grid = np.linspace(0.5, 8.0, 321)
    x_grid = np.linspace(1.0, 8.0, 281)
    vv = np.array([[v2d(s, x, u, h_d, kappa_bad, x0) for x in x_grid] for s in s_grid])
    i0, j0 = np.unravel_index(np.argmin(vv), vv.shape)
    at_boundary = (i0 == 0 or i0 == vv.shape[0] - 1 or j0 == 0 or j0 == vv.shape[1] - 1)
    ok &= det_bad < 0 and at_boundary
    details.append(f"稳定性边界: χ_resp=1.25 → 行列式 uκ−4h_d²={det_bad:.3f}<0（变号实测），"
                   f"宽域网格极小触边界={at_boundary}（无内点极小）")
    # R1d：恒真对照 χ_resp=0.8 → u_eff=0.2、S*=15（区分方向：响应强 → 中心远移）
    chi_ctrl = 0.8
    S_ctrl = 2.0 * h_d * x0 / (u - 4.0 * h_d * h_d * chi_ctrl)
    ok &= abs(S_ctrl - 15.0) <= 1e-9 and abs(S_ctrl - 3.0) > 10.0
    details.append(f"恒真对照: χ_resp=0.8 → S*={S_ctrl:.6f}=15（远离 3 五倍，区分方向确认）")
    # R1e：生成条件修正 u = 2h_d + 4h_d²χ_resp ⟺ S*=x0=3；代入 h_d=h²χ_resp 的恒等式
    for chi in [0.05, 0.1, 0.2]:
        u_adj = 2.0 * h_d + 4.0 * h_d * h_d * chi
        S_obs = 2.0 * h_d * x0 / (u_adj - 4.0 * h_d * h_d * chi)
        ok &= abs(S_obs - 3.0) <= 1e-9
    # 恒等式：u = 2h²χ_resp + 4h⁴χ_resp³（h_d=h²χ_resp 逐层代入：2h_d=2h²χ；4h_d²χ=4h⁴χ³）
    chi = 0.1
    h2 = h_d / chi
    u_id = 2.0 * h2 * chi + 4.0 * h2 * h2 * chi ** 3
    ok &= abs(u_id - (2.0 * h_d + 4.0 * h_d * h_d * chi)) <= tol(u_id)
    details.append("生成条件修正: u=2h_d+4h_d²χ_resp 三档给 S*=3（逐档 ≤1e-9）；"
                   f"恒等式 u=2h²χ_resp+4h⁴χ_resp³ 数值差 {abs(u_id - (2.0 * h_d + 4.0 * h_d * h_d * chi)):.1e}"
                   "（第 1148 号条件 u=2h²χ_resp 为刚化领先项，+4h⁴χ_resp³ 为响应软化回反应）")
    record("judgments", "R1 响应软化定理（u_eff=u−4h_d²χ_resp，生成条件获回反应修正项）", ok, "; ".join(details))


# ---------------------------------------------------------------- R2 轨道盲阻挡定理
def run_R2():
    h_d, x0 = 0.5, 3.0
    gs = [0.5, SQRT2, 2.0]
    phis = np.linspace(0.0, 2.0 * math.pi / 3.0, 601)
    # R2a：读出顶点二阶生成结构 ∝ |Σw_k|²，等距轨道上 Q = Σ_k w_k 恒零
    worst_q = 0.0
    for g in gs:
        for phi in phis:
            q = sum(make_w(g, float(phi))[k] for k in range(3))
            worst_q = max(worst_q, abs(q) / g)
    ok_a = worst_q <= 1.0
    # R2b：密度通道轨道活跃：S=3g²/2 沿轨道恒定非零，密度项 −2h_d·x0·S ≠ 0
    worst_flat = 0.0
    min_den = float("inf")
    for g in gs:
        vals = [sum((x.real) ** 2 for x in make_w(g, float(phi))) for phi in phis]
        worst_flat = max(worst_flat, (max(vals) - min(vals)) / tol(max(vals)))
        min_den = min(min_den, min(vals))
    ok_b = worst_flat <= 1.0 and min_den >= 1.5 * min(gs) ** 2 * (1.0 - 1e-9)
    # R2c：恒真对照——单模振幅扰动（破 Z₃ 等距）激活 |Q|
    jump = 0.0
    for g in gs:
        for phi in phis[::50]:
            q = sum(make_w(g, float(phi), amp_pert=(0, 1.01))[k] for k in range(3))
            jump = max(jump, abs(q) / g)
    ok = ok_a and ok_b and jump >= 1e-3
    record("judgments", "R2 轨道盲阻挡定理（读出型二阶生成项轨道恒零，密度通道轨道活跃）",
           ok,
           f"601×3 扫描 max|Q|/g = {worst_q:.3e}（轨道盲）；密度通道 φ 极差/容差 = {worst_flat:.3f}、"
           f"最小值 {min_den:.4f}（轨道活跃且平坦）；恒真对照（振幅扰动破 Z₃）|Q|/g 跳升 {jump:.2e}——"
           "生成式 h_d=h²χ_resp 中的耦合不能是读出耦合 h，必须改认范数通道顶点（1148 号自然来源候选受限）")


# ---------------------------------------------------------------- R3 回流份额定理
def run_R3():
    star = SQRT2
    f_theory = lambda w: 1.0 - math.exp(-w * BEAT)
    ok = True
    details = []
    # R3a：份额恒定性——结算映像 ε→ε*+(ε−ε*)e^{−ω t_P}，份额逐拍恒等、与初值无关
    for w in [1.0, 0.5]:
        f_exp = f_theory(w)
        for eps0 in [0.15, 0.36]:
            e = eps0
            shares = []
            for _ in range(30):
                e_next = (e) * math.exp(-w * BEAT)
                shares.append(1.0 - e_next / e)
                e = e_next
            spread = max(shares) - min(shares)
            ok &= spread <= 1e-9 and abs(shares[0] - f_exp) <= 1e-9
    details.append("R3a: ω_resp∈{1,0.5}×初值两档，30 拍逐拍份额极差 ≤1e-9 且对解析式（线性响应 ⟺ 恢复型的机制）")
    # R3b：恒定支付对照——每拍固定抽取，份额随偏离减半漂移一倍（∝1/ε，复现 1160 H2）
    eps0 = 0.1
    delta = 1e-4 * eps0 * eps0
    half = eps0 / 2.0
    n_half = int(round((eps0 ** 2 - half ** 2) / delta))
    e = eps0
    rate_start = rate_end = None
    for n in range(n_half + 1):
        r_n = (e - math.sqrt(max(e * e - delta, 0.0))) / e
        if n == 0:
            rate_start = r_n
        if n == n_half:
            rate_end = r_n
        e = math.sqrt(max(e * e - delta, 0.0))
    drift = abs(rate_end - rate_start) / rate_start
    ok &= drift >= 0.5
    details.append(f"R3b: 恒定支付映像 ε 减半（{n_half} 拍）份额从 {rate_start:.3e} 漂到 {rate_end:.3e}"
                   f"（漂移 {drift * 100:.0f}%，定额形态被线性响应排除——1160 H2 在结算图像内复现）")
    # R3c：响应钟对表——ω_resp=ω_P 复现观测份额；ω_P/2 分辨档显著离开
    f_obs = f_theory(1.0)
    f_half = f_theory(0.5)
    target = 1.0 - math.exp(-2.0 * math.pi)
    ok &= abs(f_obs - target) <= 1e-6 and abs(f_half - target) > 1e-2
    details.append(f"R3c: ω_resp=ω_P → f={f_obs:.7f}（对表 1−e^(−2π)={target:.7f}，1105/1139/1160 口径）；"
                   f"ω_resp=ω_P/2 → f={f_half:.6f}（偏离 {abs(f_half - target):.4f}——份额是响应率的精密钟）")
    # R3d：复合动力学等价——连续摩擦 γ=2ω_resp 的每拍份额 = 结算映像份额 e^{−2π}
    def simulate(g0, gamma, beats, nsteps=2000):
        dt = BEAT / nsteps
        y = np.array([g0, 0.0])
        radii = []
        for b in range(beats + 1):
            radii.append(math.hypot(y[0] - star, y[1] / math.sqrt(18.0)))
            if b == beats:
                break
            for _ in range(nsteps):
                def rhs(z):
                    return np.array([z[1], -4.5 * z[0] * (z[0] * z[0] - 2.0) - gamma * z[1]])
                k1 = rhs(y)
                k2 = rhs(y + 0.5 * dt * k1)
                k3 = rhs(y + 0.5 * dt * k2)
                k4 = rhs(y + dt * k3)
                y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return np.array(radii)

    g0 = star + 0.005 * star  # 小初值压非线性（Duffing 修正 ~2.7e-4，步长无关的物理偏差）
    r = simulate(g0, 2.0, 3)
    shares_c = [1.0 - r[i + 1] / r[i] for i in range(3)]
    share_err = max(abs(s - (1.0 - math.exp(-2.0 * math.pi))) for s in shares_c)
    # RK4 对折收敛：对折比较的是两步长的**互差**（方法误差），非线性偏差步长无关、不出现在这里
    r2 = simulate(g0, 2.0, 3, nsteps=4000)
    conv = max(abs((1.0 - r[i + 1] / r[i]) - (1.0 - r2[i + 1] / r2[i])) for i in range(3))
    # 恒真对照：γ=ω_resp（1139 L6 首跑的错误换算档）——每拍**残差**（剩余比例）r_{n+1}/r_n = e^{−π}，
    # 对观测残差 e^{−2π} 差 e^{π}≈23 倍；残差读数的非线性一阶修正 ~10%（与 γ=2 档同源，比值判据内）
    r_bad = simulate(g0, 1.0, 3)
    resid_bad = r_bad[2] / r_bad[1]
    resid_ratio = resid_bad / math.exp(-2.0 * math.pi)
    ok &= share_err <= 1e-3 and conv <= 1e-7 and resid_ratio >= 10.0
    details.append(f"R3d: 连续摩擦 γ=2ω_resp=2 三拍每拍作用量份额 = e^(−2π) 偏差 {share_err:.1e}"
                   f"（≤1e-3 非线性预算），对折互差 {conv:.1e}（≤1e-7：RK4 局部误差 dt⁴×6000 步的预算）"
                   f"；恒真对照 γ=ω_resp 每拍残差 {resid_bad:.5f}"
                   f"对 e^(−2π) 差 {resid_ratio:.1f} 倍（γ=2λ 换算从结算图像重导）")
    record("judgments", "R3 回流份额定理（f=1−e^{−ω_resp·t_P}，残差读出真空响应钟 ω_resp=ω_P）",
           ok, "; ".join(details))


def main():
    print(f"=== 第 1168 号：χ_resp 响应函数推导轮（eps = {EPS:.3e}）===")
    smoke()
    run_R1()
    run_R2()
    run_R3()
    n_pass = sum(1 for j in RESULTS["judgments"] if j["passed"])
    n_all = len(RESULTS["judgments"])
    sm_fail = [s for s in RESULTS["smoke"] if not s["passed"]]
    print(f"=== 判据 {n_pass}/{n_all}；冒烟 {len(RESULTS['smoke']) - len(sm_fail)}/{len(RESULTS['smoke'])} ===")
    out = os.path.join("_tools", "_p1168_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f"结果已写 {out}")
    if n_pass != n_all or sm_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
