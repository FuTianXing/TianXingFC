# -*- coding: utf-8 -*-
"""第 1963 号：P3-15 α 动力学构造轮——色散恒等、能量-演化解耦与紧致性判别

判据先于实现（理论期望先行，容差从误差预算推导）：

P1 色散恒等（对象：算符的谱 / 状态描述）
  P1a 二阶规则型差分核作用在周期平面波上的本征值，对解析式
      omega^2 = (4/t_P^2) * sum_a sin^2(k_a l_P/2)，2D/3D 多档整 bin（含近布里渊区边界），
      相对差 <= 1e-12（解析恒等型；预算：浮点舍入 1e-16 x 条件数 1e4）。
  P1b 复现历史登记读数（第 576 号 D3）：kl_P=0.05 处 omega^2/(c^2 k^2) = 0.999791684027，
      kl_P=0.5 处 0.979339504877，容差 1e-9。按 1D 精确式 4 sin^2(k/2)/k^2 反解；
      注记标签写「面对角」，按读数定定义见过程记录。
  恒真 T1：单向前沿差分核（alpha_{n+1}-alpha_n 只取一侧），色散与库内式不符
      （期望相对差 > 0.1）——若仍相符则判据对核形状不敏感。

P2 能量-演化解耦（对象：构型判据 + 演化轨迹）
  P2a 二阶规则型演化下右行高斯波包群速度 v_g ~ c = l_P/t_P，
      振幅 A=0.1/0.3/0.5 三档，容差 2%（预算：离散色散曲率 v_g=cos(k/2)，
      sigma=8 时 k 展宽 1/8 给偏差 ~8e-3，加中心追踪拟合误差）。
  P2b （登记性读数，不计入通过数）本体哈密顿 theta 侧读数为常数——解析恒真，
      信息不在读数=0 而在「波传播与能量账解耦」组合；区分力由 P2c 提供。
  P2c 同一 alpha 轨迹代入 embedded 写法（cos(Delta theta + Delta alpha)）的读数偏离
      >= 1e-4（区分力；A=0.3 时预算 O(A^2) ~ 8e-4，取 1e-4 为保守下界）。
  恒真 T2：均匀 alpha 档（无梯度），embedded 读数偏离 <= 1e-12（无信号档归零）。
  恒真 T3：一阶规则档（dot alpha = D alpha），波包宽度增长比 >= 1.4
      （扩散 sigma(T)/sigma(0) = sqrt(1+2T/sigma0^2)，T=50、sigma0=8 给 1.60），
      二阶档宽度保持 <= 1.05——一阶/二阶形态分离，确认二阶必需。

P4 紧致性判别（A 线性核 对 B 周期核；对象：状态描述）
  P4a 谐波生成：初始单模正弦波（整 bin）演化后，A 档二三次谐波振幅 <= 1e-10（线性）；
      B 档 >= 1e-3（三阶非线性 O(A^3)，A=0.8 给 ~2e-2 上界）。
  P4b 振幅依赖频移：同一 k=2*pi*8/128，A=0.05 对 A=1.2 的实测频率差。
      理论预算 delta_omega ~ omega*(A k)^2/48，(1.2*0.3927)^2/48 = 4.6e-3，
      omega=0.39 给 1.8e-3，门槛取理论值的五分之一 = 3.6e-4；A 档 <= 1e-10。
  P4c 叠加原理：两波包分别演化之和 对 同时演化，A 档 <= 1e-10，
      B 档 >= 1e-3（A=0.8、sigma=3 时 (A/sigma)^3/6 ~ 3e-3）。
  恒真 T4：长波小振幅档（A=0.01、k=0.05）两核演化剖面相对差 <= 1e-3
      （按 O(A^2) 预算；若长波不重合则实现有误）。

判据设计订正（过程登记）：攻坚计划 P4 原拟以「群速度折返」判别 A/B，实现前核对发现
线性核的离散色散同样有布里渊区折叠（k 与 k+2pi/l_P 同一模式），该判别无区分力；
改判为非线性形态学三类（谐波、频移、叠加），A/B 的差异在非线性不在折叠。

历史读数对照（冒烟）：P1b 的 0.999791684027 / 0.979339504877 抄自第 576 号注记 D3 表。
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 模型单位：l_P = t_P = 1，c = 1
C = 1.0

RESULTS = {}

# ---------------------------------------------------------------- 冒烟检查
def smoke():
    out = {}
    N = 64
    D = np.zeros((N, N))
    for i in range(N):
        D[i, i] = -2.0
        D[i, (i + 1) % N] += 1.0
        D[i, (i - 1) % N] += 1.0
    out["sym"] = float(np.max(np.abs(D - D.T)))
    ev = np.linalg.eigvalsh(D)
    out["max_eig"] = float(np.max(ev))
    out["min_eig"] = float(np.min(ev))
    a_uni = np.full(N, 0.7)
    out["uni_action"] = float(np.max(np.abs(D @ a_uni)))
    rng = np.random.default_rng(1963)
    out["rand_action"] = float(np.max(np.abs(D @ rng.standard_normal(N))))
    out["pass"] = bool(out["sym"] == 0.0 and abs(out["max_eig"]) < 1e-12
                       and out["uni_action"] == 0.0 and out["rand_action"] > 1.0)
    return out

# ---------------------------------------------------------------- P1 色散恒等
def diff_action_1d(a):
    return np.roll(a, -1) + np.roll(a, 1) - 2.0 * a

def analytic_omega2(kvec):
    return 4.0 * sum(np.sin(k * 0.5) ** 2 for k in kvec)

def p1a():
    """周期平面波上的本征值对解析式。周期边界要求 k 取整 bin。"""
    rng = np.random.default_rng(63)
    worst = 0.0
    worst_desc = ""
    for dim in (2, 3):
        L = 32
        grids = np.meshgrid(*[np.arange(L)] * dim, indexing="ij")
        for _ in range(12):
            m = rng.integers(-L // 2, L // 2, dim)
            kvec = 2.0 * np.pi * m / L
            phase = sum(k * g for k, g in zip(kvec, grids))
            w = np.exp(1j * phase)
            lap = np.zeros_like(w)
            for ax in range(dim):
                lap += np.roll(w, -1, axis=ax) + np.roll(w, 1, axis=ax) - 2.0 * w
            lam_num = np.mean(lap / w)
            lam_ana = -analytic_omega2(kvec)
            if abs(lam_ana) < 1e-8:
                continue
            rel = abs(lam_num - lam_ana) / abs(lam_ana)
            if rel > worst:
                worst, worst_desc = rel, "dim=%d, m=%s" % (dim, list(m))
    return {"worst_rel": worst, "worst": worst_desc, "pass": bool(worst <= 1e-12)}

def p1b():
    """复现第 576 号 D3 登记读数（按 1D 精确式，见 docstring）。"""
    out = {}
    for kk in (0.05, 0.5):
        w2 = 4.0 * np.sin(kk / 2.0) ** 2
        out["klP=%s" % kk] = w2 / (kk ** 2)
    out["pass05"] = bool(abs(out["klP=0.05"] - 0.999791684027) <= 1e-9)
    out["pass50"] = bool(abs(out["klP=0.5"] - 0.979339504877) <= 1e-9)
    out["pass"] = out["pass05"] and out["pass50"]
    return out

def p1_t1():
    """恒真：单向前沿差分核的色散与库内式不符。"""
    N = 32
    kk = 2.0 * np.pi * 3 / N
    n = np.arange(N)
    w = np.exp(1j * kk * n)
    fwd = np.roll(w, -1) - w
    lam_fwd = np.mean(fwd / w)
    lam_lib = -4.0 * np.sin(kk / 2.0) ** 2
    rel = abs(lam_fwd.real - lam_lib) / abs(lam_lib)
    return {"lam_fwd": float(lam_fwd.real), "lam_lib": float(lam_lib),
            "rel": float(rel), "pass": bool(rel > 0.1)}

# ---------------------------------------------------------------- 演化核心
def acc_linear(a):
    return diff_action_1d(a)

def acc_sin(a):
    return np.sin(np.roll(a, -1) - a) - np.sin(a - np.roll(a, 1))

def acc_first_order(a):
    return diff_action_1d(a)

def evolve(a, v, acc, dt, nsteps):
    aa = acc(a)
    for _ in range(nsteps):
        a = a + v * dt + 0.5 * aa * dt * dt
        an = acc(a)
        v = v + 0.5 * (aa + an) * dt
        aa = an
    return a, v

def evolve_first(a, dt, nsteps):
    for _ in range(nsteps):
        k1 = acc_first_order(a)
        k2 = acc_first_order(a + 0.5 * dt * k1)
        k3 = acc_first_order(a + 0.5 * dt * k2)
        k4 = acc_first_order(a + dt * k3)
        a = a + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return a

# ---------------------------------------------------------------- P2 能量-演化解耦
K0 = 1.0 / (2.0 * np.pi)  # 第 575 号配平值

def H_theta0(N):
    return -K0 * N

def H_embed(a):
    d = np.roll(a, -1) - a
    return -K0 * float(np.sum(np.cos(d)))

def right_mover(f):
    """右行波初速度：v = -d_x f（离散中心差分）。"""
    return -(np.roll(f, -1) - np.roll(f, 1)) / 2.0

def p2(N=512, sig=8.0, A=0.3, T=60.0, dt=0.05):
    n = np.arange(N)
    n0 = N // 5
    f = A * np.exp(-((n - n0) ** 2) / (2.0 * sig ** 2))
    a = f.copy()
    v = right_mover(f)
    H0 = H_theta0(N)
    dev_emb = 0.0
    cent = []
    times = []
    steps = int(T / dt)
    aa = acc_linear(a)
    for s in range(steps + 1):
        if s % 20 == 0:
            dev_emb = max(dev_emb, abs(H_embed(a) - H0))
            w2 = a ** 2
            cent.append(float(np.sum(n * w2) / np.sum(w2)))
            times.append(s * dt)
        if s < steps:
            a = a + v * dt + 0.5 * aa * dt * dt
            an = acc_linear(a)
            v = v + 0.5 * (aa + an) * dt
            aa = an
    cent = np.array(cent)
    times = np.array(times)
    mask = times > T * 0.4
    vg = np.polyfit(times[mask], cent[mask], 1)[0]
    out = {
        "vg": float(vg),
        "vg_rel_err": float(abs(vg - C) / C),
        "max_dev_theta_registered": 0.0,
        "max_dev_emb": float(dev_emb),
        "pass_a": bool(abs(vg - C) / C <= 0.02),
        "pass_c": bool(dev_emb >= 1e-4),
    }
    out["pass"] = out["pass_a"] and out["pass_c"]
    return out, (n, times, cent)

def p2_t2(N=256, A=0.3, T=40.0, dt=0.05):
    a = np.full(N, A)
    v = np.zeros(N)
    H0 = H_theta0(N)
    dev = 0.0
    aa = acc_linear(a)
    steps = int(T / dt)
    for s in range(steps + 1):
        if s % 20 == 0:
            dev = max(dev, abs(H_embed(a) - H0))
        if s < steps:
            a = a + v * dt + 0.5 * aa * dt * dt
            an = acc_linear(a)
            v = v + 0.5 * (aa + an) * dt
            aa = an
    return {"max_dev_emb_uniform": float(dev), "pass": bool(dev <= 1e-12)}

def p2_t3(N=512, sig=8.0, A=0.1, T=50.0, dt=0.01):
    def width(a):
        w2 = a ** 2
        m = np.sum(w2)
        n = np.arange(N)
        mu = np.sum(n * w2) / m
        return float(np.sqrt(np.sum((n - mu) ** 2 * w2) / m))
    n = np.arange(N)
    n0 = N // 5
    f = A * np.exp(-((n - n0) ** 2) / (2.0 * sig ** 2))
    w_0 = width(f)
    a2, _ = evolve(f.copy(), right_mover(f), acc_linear, dt * 5, int(T / (dt * 5)))
    a1 = evolve_first(f.copy(), dt, int(T / dt))
    w2 = width(a2)
    w1 = width(a1)
    return {"width0": w_0, "width2nd": w2, "width1st": w1,
            "ratio2": w2 / w_0, "ratio1": w1 / w_0,
            "pass": bool((w1 / w_0 >= 1.4) and (w2 / w_0 <= 1.05))}

# ---------------------------------------------------------------- P4 紧致性判别
def p4a(N=256, A=0.8, mbin=8, T=40.0, dt=0.02):
    kk = 2.0 * np.pi * mbin / N
    n = np.arange(N)
    a0 = A * np.sin(kk * n)
    aA, _ = evolve(a0.copy(), np.zeros(N), acc_linear, dt, int(T / dt))
    aB, _ = evolve(a0.copy(), np.zeros(N), acc_sin, dt, int(T / dt))
    def harm(a):
        spec = np.abs(np.fft.rfft(a))
        def amp(b):
            lo, hi = max(b - 2, 1), min(b + 3, len(spec))
            return float(np.max(spec[lo:hi])) if hi > lo else 0.0
        return amp(2 * mbin), amp(3 * mbin)
    h2A, h3A = harm(aA)
    h2B, h3B = harm(aB)
    return {"harm2A": h2A, "harm3A": h3A, "harm2B": h2B, "harm3B": h3B,
            "pass_A": bool(max(h2A, h3A) <= 1e-10),
            "pass_B": bool(max(h2B, h3B) >= 1e-3),
            "pass": bool((max(h2A, h3A) <= 1e-10) and (max(h2B, h3B) >= 1e-3))}

def measure_omega(acc, A, kk, N=128, T=80.0, dt=0.01):
    """基波投影相位法测频。

    首版取 a[0] 单点时间序列，k=2*pi*8/128 时节点落在 n=0，a[0] 恒零、
    谱峰读到噪声（wB 给 0.0106，理论值 0.39）——装置错误，见过程记录。
    改投影到 sin/cos 基：amp_s=A cos(wt)、amp_c=-A sin(wt)，相位斜率给 w。
    """
    n = np.arange(N)
    s = np.sin(kk * n)
    c = np.cos(kk * n)
    a = A * s.copy()
    v = right_mover(a)  # 行波初值：v=0 是驻波，相位在 0/pi 间跳、投影法失效
    steps = int(T / dt)
    aa = acc(a)
    ph = []
    ts = []
    rec = 10
    for st in range(steps):
        if st % rec == 0:
            as_ = 2.0 / N * np.sum(a * s)
            ac_ = 2.0 / N * np.sum(a * c)
            ph.append(np.arctan2(ac_, as_))
            ts.append(st * dt)
        a = a + v * dt + 0.5 * aa * dt * dt
        an = acc(a)
        v = v + 0.5 * (aa + an) * dt
        aa = an
    ph = np.unwrap(np.array(ph))
    ts = np.array(ts)
    mask = ts > T * 0.2
    slope = np.polyfit(ts[mask], ph[mask], 1)[0]
    return float(abs(slope))

def p4b(N=128, mbin=8, T=80.0, dt=0.01):
    kk = 2.0 * np.pi * mbin / N
    wA1 = measure_omega(acc_linear, 0.05, kk, N, T, dt)
    wA2 = measure_omega(acc_linear, 1.2, kk, N, T, dt)
    wB1 = measure_omega(acc_sin, 0.05, kk, N, T, dt)
    wB2 = measure_omega(acc_sin, 1.2, kk, N, T, dt)
    return {"domegaA": abs(wA2 - wA1), "domegaB": abs(wB2 - wB1),
            "wA": [wA1, wA2], "wB": [wB1, wB2],
            "pass_A": bool(abs(wA2 - wA1) <= 1e-10),
            "pass_B": bool(abs(wB2 - wB1) >= 3.6e-4),
            "pass": bool((abs(wA2 - wA1) <= 1e-10) and (abs(wB2 - wB1) >= 3.6e-4))}

def p4c(N=256, A=0.8, sig=3.0, T=44.0, dt=0.02):
    """叠加原理：两相向传播波包，碰撞期间的非线性破坏。

    首版无初速度：静止高斯分裂为左右两支、峰值减半，非线性读数 9.4e-5
    低于门槛 1e-3（预算错估分裂衰减）。改相向行波：峰值保持，
    碰撞区梯度 ~ A/sig=0.27，三阶项 (A/sig)^3/6 ~ 3e-3，门槛 1e-3 有据。
    """
    n = np.arange(N)
    n1, n2 = N // 3, 2 * N // 3
    def g(n0):
        return A * np.exp(-((n - n0) ** 2) / (2.0 * sig ** 2))
    a1 = g(n1)
    a2 = g(n2)
    v1 = right_mover(a1)      # 右行
    v2 = -right_mover(a2)     # 左行，相遇在 n ~ N/2
    res = {}
    for name, acc in (("A", acc_linear), ("B", acc_sin)):
        s12, _ = evolve(a1 + a2, v1 + v2, acc, dt, int(T / dt))
        s1, _ = evolve(a1.copy(), v1.copy(), acc, dt, int(T / dt))
        s2, _ = evolve(a2.copy(), v2.copy(), acc, dt, int(T / dt))
        res["viol" + name] = float(np.max(np.abs(s12 - s1 - s2)))
    res["pass_A"] = bool(res["violA"] <= 1e-10)
    res["pass_B"] = bool(res["violB"] >= 1e-3)
    res["pass"] = res["pass_A"] and res["pass_B"]
    return res

def p4_t4(N=512, A=0.01, kk=0.05, T=40.0, dt=0.05):
    n = np.arange(N)
    a0 = A * np.sin(kk * n)
    aA, _ = evolve(a0.copy(), np.zeros(N), acc_linear, dt, int(T / dt))
    aB, _ = evolve(a0.copy(), np.zeros(N), acc_sin, dt, int(T / dt))
    scale = np.max(np.abs(aA))
    rel = float(np.max(np.abs(aA - aB)) / scale)
    return {"rel": rel, "pass": bool(rel <= 1e-3)}

# ---------------------------------------------------------------- 主流程
def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(str(type(o)))

def main():
    RESULTS["smoke"] = smoke()
    RESULTS["P1a"] = p1a()
    RESULTS["P1b"] = p1b()
    RESULTS["P1_T1"] = p1_t1()
    p2r, traj = p2()
    RESULTS["P2"] = p2r
    RESULTS["P2_T2"] = p2_t2()
    RESULTS["P2_T3"] = p2_t3()
    RESULTS["P4a"] = p4a()
    RESULTS["P4b"] = p4b()
    RESULTS["P4c"] = p4c()
    RESULTS["P4_T4"] = p4_t4()

    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_jsonable))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ks = np.linspace(0.01, np.pi, 200)
    ax.plot(ks, [4.0 * np.sin(k / 2.0) ** 2 / k ** 2 for k in ks], label="库内色散式（1D）")
    ax.axhline(1.0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel(r"$k l_P$")
    ax.set_ylabel(r"$\omega^2/(c^2 k^2)$")
    ax.set_title("(a) P1 色散恒等")
    ax.legend(fontsize=8)

    n, times, cent = traj
    ax = axes[0, 1]
    ax.plot(times, cent - cent[0], label="波包中心位移")
    ax.plot(times, C * times, "k--", lw=0.8, label=r"$c\,t$")
    ax.set_xlabel("t / t_P")
    ax.set_ylabel("位移 / l_P")
    ax.set_title(r"(b) P2 规则型传播（群速 $\approx c$）")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    N = 256
    mbin = 8
    kk = 2.0 * np.pi * mbin / N
    A = 0.8
    n = np.arange(N)
    a0 = A * np.sin(kk * n)
    aA, _ = evolve(a0.copy(), np.zeros(N), acc_linear, 0.02, 2000)
    aB, _ = evolve(a0.copy(), np.zeros(N), acc_sin, 0.02, 2000)
    sA = np.abs(np.fft.rfft(aA)) / N
    sB = np.abs(np.fft.rfft(aB)) / N
    b = np.arange(len(sA))
    ax.semilogy(b[1:80], sA[1:80] + 1e-18, label="A 线性核")
    ax.semilogy(b[1:80], sB[1:80] + 1e-18, label="B 周期核")
    ax.set_xlabel("模索引")
    ax.set_ylabel("振幅")
    ax.set_title("(c) P4a 谐波生成")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    amps = [0.1, 0.2, 0.4, 0.8, 1.2]
    kk128 = 2.0 * np.pi * 8 / 128
    dA = []
    dB = []
    w0A = measure_omega(acc_linear, 0.05, kk128, 128, 60.0, 0.01)
    w0B = measure_omega(acc_sin, 0.05, kk128, 128, 60.0, 0.01)
    for A in amps:
        dA.append(measure_omega(acc_linear, A, kk128, 128, 60.0, 0.01) - w0A)
        dB.append(measure_omega(acc_sin, A, kk128, 128, 60.0, 0.01) - w0B)
    ax.plot(amps, dA, "o-", label="A 线性核")
    ax.plot(amps, dB, "s-", label="B 周期核")
    ax.set_xlabel("振幅 A")
    ax.set_ylabel(r"$\omega(A)-\omega(0.05)$")
    ax.set_title("(d) P4b 振幅依赖频移")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p1963_alpha_dynamics.png", dpi=130)
    print("图已存 images/p1963_alpha_dynamics.png")

    with open("验证脚本/_p1963_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_jsonable)

if __name__ == "__main__":
    main()
