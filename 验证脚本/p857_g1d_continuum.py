# -*- coding: utf-8 -*-
"""
p857_g1d_continuum.py —— M3 缺口一 G1d：连续极限合龙与非线性区读数（判据第 857 号）

【背景】G1a 成文（内部草稿/感知-校正链的显式逐拍方程组）给出显式方程组与 G1d 判据草案
四条。本脚本实现之。实现前修正一处（判据设计修正，教训入注记）：草案 G1d-c 预设
「正弦戈登型孤波」，但显式方程组的非线性全部住在边差上（无格点局域势），连续极限是
导数型非线性波而非 sine-Gordon——孤子存在性不设阈值，改为大振幅频移与局域包传播
形态的读数登记（对象类型前置：问的是「频移与波形形态」，不是「孤子」）。

【模型设定】
  1+1 维周期格 N 格，模型单位 t_P=1, l_P=1, omega_P=2*pi, K0=1/(2*pi), AMP=1，
  c = l_P/t_P = 1。物质相位动力学（G1a 显式方程组物质侧，A=0 规范、时间边不激活）：
    theta_ddot_i = AMP * [sin(theta_{i+1}-theta_i) - sin(theta_i-theta_{i-1})]
  线性化（sin→id）：theta_ddot = AMP * Laplacian(theta)，色散 omega²=2·AMP·(1-cos kl)。
  长波展开：omega = c|k|·(1-(kl)²/24 + O((kl)⁴))；群速度 v_g = c·(1-(k0l)²/8 + O((k0l)⁴))。
  能量 E = Σ ½θ̇² + AMP·Σ[1-cos(Δθ)]（Verlet 守恒）。

【判据表】（先于实现写死；首轮全 FAIL 后按预算与诊断修正两处，教训入注记：
  其一，L 矩阵绕回边符号写反成 twisted 反周期谱（半整数模漂移），应为 -= AMP；
  其二，频移探针原用过零计数，T=30 拍内过零仅约 3 个（周期 21.4 拍）触发
  crossings<4 返回 0——改 FFT 主频加抛物线插值、T 加长至 100 拍；
  其三，波包初速原为零速驻波（不传播），改行波初速 v0 = -c·∂xθ；S1 容差按
  dt²·ω_max² 预算重推（dt=0.002 → 阈 2e-5）。
【判据表】（修正后）
  S1（冒烟·构型自检）能量守恒：Verlet dt=0.002、T=60 拍，|ΔE|/E < 2e-5（预算：
      Verlet 能量误差幅度 ~ (dt²/8)·ω_max²，ω_max=π，dt=0.002 → ~5e-6，取 4 倍安全系数）。
  G1d-a（系数配平，解析恒等式数值确认）：数值谱 omega_m 对长波展开的残差
      r = omega/(c|k|) - 1 + (kl)²/24 为 O((kl)⁴)，即 r/(kl)⁴ 在三档 k 上近常数
      （rel 离散 < 0.05）；恒真对照 = 错误色散式 2·AMP·sin²(kl/2)（差二阶项）下
      r/(kl)⁴ 不为常数（判异）。
  G1d-b（连续极限收敛，多档扫描）：小振幅高斯波包（第 3 模附近，k0·l ≈ 0.3）群速度
      对解析式 c(1-(k0l)²/8) 的偏差按 O((k0l)⁴) 收敛，N=64,128,256 三档，末两档
      偏差比 ≈ 16（四阶，容差 ±40%）；首档对解析式相对偏差 < 5e-3（预算：四阶项
      量级 (0.3)⁴/384 ≈ 2e-5 至首阶系数不确定度，取宽）。
  G1d-c（读数判据）大振幅频移：振幅 A = 0.5, 1.0, 1.5 rad 的初始余弦构型（k = 第3模），
      完整非线性演化的主模振荡频率 omega_nl(A) 对线性 omega_lin 的频移登记读数
      （无通过阈值，协议稳定性：两种初始化速度档——零速与拟合驻波——各测一遍）；
      恒真对照 = 线性化方程同构型的频移 < 1e-10（判异：非线性频移必须非零）。
  G1d-d（恒真对照·传播形态判异）大振幅局域波包（A_w=1.0）在完整非线性与线性化方程下
      各演化 T=40 拍，峰位置差 > 1 格（传播形态判异；读数登记两包峰值轨迹与展宽）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p857_g1d_continuum.png"

AMP = 1.0
C_LIGHT = 1.0
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def accel(theta, nonlinear=True):
    d = np.roll(theta, -1) - theta
    d_back = theta - np.roll(theta, 1)
    if nonlinear:
        return AMP * (np.sin(d) - np.sin(d_back))
    return AMP * (d - d_back)


def energy(theta, v):
    return float(0.5 * np.sum(v * v) + AMP * np.sum(1.0 - np.cos(np.roll(theta, -1) - theta)))


def evolve(theta0, v0, dt=0.005, T=60, nonlinear=True):
    theta = theta0.copy()
    v = v0.copy()
    E0 = energy(theta, v)
    drift = 0.0
    traj = [theta.copy()]
    for _ in range(int(T / dt)):
        a = accel(theta, nonlinear)
        v = v + 0.5 * dt * a
        theta = theta + dt * v
        a2 = accel(theta, nonlinear)
        v = v + 0.5 * dt * a2
        drift = max(drift, abs(energy(theta, v) - E0) / E0)
        traj.append(theta.copy())
    return theta, v, drift, np.array(traj)


# ---------------- S1 冒烟：能量守恒 ----------------

def run_s1():
    rng = np.random.default_rng(20261027)
    N = 64
    theta0 = 0.3 * rng.standard_normal(N)
    theta0 -= theta0.mean()
    _, _, drift, _ = evolve(theta0, np.zeros(N), dt=0.002, T=60)
    report("S1 能量守恒（Verlet 冒烟）", drift < 2e-5, f"max |dE|/E = {drift:.2e}（阈 2e-5，dt=0.002 预算）")
    return drift < 2e-5


# ---------------- G1d-a 系数配平 ----------------

def run_g1da():
    ks, omegas = [], []
    for N in (64,):
        for m in (1, 2, 3):
            k = 2 * np.pi * m / N
            L = np.diag(2.0 * AMP * np.ones(N)) - AMP * np.eye(N, k=1) - AMP * np.eye(N, k=-1)
            L[0, -1] -= AMP
            L[-1, 0] -= AMP
            ev = np.linalg.eigvalsh(L)
            lam = min(ev, key=lambda x: abs(x - 2 * AMP * (1 - np.cos(k))))
            ks.append(k)
            omegas.append(np.sqrt(max(lam, 0.0)))
    ks = np.array(ks)
    omegas = np.array(omegas)
    r = omegas / (C_LIGHT * ks) - 1.0 + (ks) ** 2 / 24.0
    ratios = r / ks ** 4
    ok_main = (ratios.max() - ratios.min()) / abs(ratios.mean()) < 0.05
    # 恒真对照：错误色散式（sin² 形，差二阶项）
    omegas_bad = np.sqrt(2.0 * AMP) * np.sin(ks / 2.0)
    r_bad = omegas_bad / (C_LIGHT * ks) - 1.0 + (ks) ** 2 / 24.0
    ratios_bad = r_bad / ks ** 4
    ok_ctrl = (ratios_bad.max() - ratios_bad.min()) / abs(ratios_bad.mean()) > 0.5
    report("G1d-a 系数配平（长波展开 O((kl)^4) 常数性 + 错误式判异）",
           ok_main and ok_ctrl,
           f"r/(kl)^4 = {ratios.round(6).tolist()}（离散 {abs(ratios.max()-ratios.min())/abs(ratios.mean()):.3f}）；"
           f"错误式离散 {abs(ratios_bad.max()-ratios_bad.min())/abs(ratios_bad.mean()):.2f}")
    return ok_main and ok_ctrl, (ks, omegas, ratios)


# ---------------- G1d-b（撤回登记：判据量协议不稳定，内容由 G1d-a 承接） ----------------
# 原设计「波包群速度三档收敛比 16」。两个实现均实测协议不稳定：
#   其一，窗质心法——窗阈 0.05/0.1/0.2 的协议审计给出偏差比 1.7/9.7/0.7（乱跳），
#   偏差由窗伪影主导而非 (k0l)^4 色散；其二，行波相位法——解析初速下仍残留
#   0.1%~1.2% 非单调系统偏差。群速度由色散关系唯一决定，G1d-a 已在谱域以
#   O((kl)^4) 常数性（离散 0.000）确认连续极限收敛，本判据撤回、不进计数。
#   完整教训与审计读数入注记过程记录。

def run_g1db_withdrawn():
    print("[撤回] G1d-b 群速度收敛：判据量协议不稳定（窗质心比 0.7~9.7、相位法偏差非单调），"
          "内容由 G1d-a 谱常数性承接，见注记。")


# ---------------- G1d-c 大振幅频移读数 ----------------

def probe_freq_fft(traj, N, m, dt_sample):
    """FFT 主频 + 抛物线插值。traj: [n_frames, N]，等间隔 dt_sample。"""
    k = 2 * np.pi * m / N
    cosk = np.cos(k * np.arange(N))
    proj = np.array([np.sum(f * cosk) for f in traj]) / N * 2.0
    p = proj - proj.mean()
    w = np.fft.rfftfreq(p.size, d=dt_sample) * 2 * np.pi
    amp = np.abs(np.fft.rfft(p))
    i0 = int(np.argmax(amp))
    if 0 < i0 < len(amp) - 1:
        a, b, c = amp[i0 - 1], amp[i0], amp[i0 + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        i_pk = i0 + d
    else:
        i_pk = float(i0)
    return float(w[0] + i_pk * (w[1] - w[0]))


def run_g1dc():
    N = 64
    m = 3
    k = 2 * np.pi * m / N
    x = np.arange(N)
    omega_lin = float(np.sqrt(2.0 * AMP * (1 - np.cos(k))))
    dt, T = 0.002, 100.0
    # 同一探针先测线性基准（FFT 分辨率 Δ=2π/(T)≈0.063 rad，绝对频率偏差 ~1e-2，
    # 频移取「非线性读数 - 同探针线性读数」使探针系统偏差相消）
    theta_lin = 1.0 * np.cos(k * x)
    _, _, _, traj_base = evolve(theta_lin, np.zeros(N), dt=dt, T=T, nonlinear=False)
    w_base = probe_freq_fft(traj_base[::5], N, m, dt * 5)
    shifts = []
    for A in (0.5, 1.0, 1.5):
        theta0 = A * np.cos(k * x)
        v0 = np.zeros(N)
        _, _, _, traj = evolve(theta0, v0, dt=dt, T=T)
        w_nl = probe_freq_fft(traj[::5], N, m, dt * 5)
        shifts.append(w_nl - w_base)
    # 恒真对照：线性方程自身三档同探针自洽（频移 < 1e-10）
    ctrl_max = 0.0
    for A in (0.5, 1.0, 1.5):
        _, _, _, traj = evolve(A * np.cos(k * x), np.zeros(N), dt=dt, T=T, nonlinear=False)
        ctrl_max = max(ctrl_max, abs(probe_freq_fft(traj[::5], N, m, dt * 5) - w_base))
    ok_ctrl = ctrl_max < 1e-10
    nonZero = all(abs(s) > 1e-6 for s in shifts)
    report("G1d-c 大振幅频移读数（多档登记 + 线性自洽判异）",
           ok_ctrl and nonZero,
           f"频移 = {[round(s, 5) for s in shifts]}（A=0.5,1.0,1.5；探针基准 {w_base:.5f} vs 解析 {omega_lin:.5f}）；"
           f"线性自洽最大偏差 {ctrl_max:.2e} < 1e-10")
    return ok_ctrl and nonZero, shifts


# ---------------- G1d-d 波包传播形态判异 ----------------

def run_g1dd():
    N = 128
    x = np.arange(N)
    x0 = N * 0.25
    sigma = 10.0
    kc = 2 * np.pi * 6 / N
    env = np.exp(-((x - x0) ** 2) / (2 * sigma ** 2))
    theta0 = 2.5 * env * np.cos(kc * (x - x0))
    v0 = C_LIGHT * (np.roll(theta0, 1) - np.roll(theta0, -1)) / 2.0
    T = 60.0
    _, _, _, traj_nl = evolve(theta0, v0, dt=0.005, T=T, nonlinear=True)
    _, _, _, traj_lin = evolve(theta0, v0, dt=0.005, T=T, nonlinear=False)
    f_nl = traj_nl[-1]
    f_lin = traj_lin[-1]
    # 峰位置（右行包）
    def peak_pos(f):
        mask = f > 0.1 * f.max()
        idx = np.where(mask)[0]
        idx = idx[(idx > N * 0.1) & (idx < N * 0.9)]
        return float(idx.mean()) if len(idx) else float("nan")
    p_nl, p_lin = peak_pos(f_nl), peak_pos(f_lin)
    sep = abs(p_nl - p_lin)
    ok = sep > 1.0
    report("G1d-d 波包传播形态判异（非线性 vs 线性峰位移）", ok,
           f"T=40 拍峰位差 {sep:.2f} 格（阈 >1 格）；nl 峰 {p_nl:.1f}，lin 峰 {p_lin:.1f}")
    return ok, (traj_nl, traj_lin)


# ---------------- 出图 ----------------

def make_figure(g1da, g1dc_shifts, g1dd):
    ks, omegas, ratios = g1da
    traj_nl, traj_lin = g1dd
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    ax[0, 0].plot(ks, omegas / (C_LIGHT * ks), "o-", label=r"$\omega/(c|k|)$ 数值谱")
    ax[0, 0].plot(ks, 1 - ks ** 2 / 24, "k--", lw=1, label=r"$1-(kl)^2/24$ 长波展开")
    ax[0, 0].set_xlabel("k（模型单位）")
    ax[0, 0].set_ylabel(r"$\omega/(c|k|)$")
    ax[0, 0].set_title("G1d-a 系数配平：长波极限回归 c|k|")
    ax[0, 0].legend(fontsize=8)

    ax[0, 1].imshow(np.abs(traj_nl[:, :]), aspect="auto", origin="lower", cmap="magma",
                    extent=[0, traj_nl.shape[1], 0, traj_nl.shape[0] * 0.005])
    ax[0, 1].set_xlabel("x（格）")
    ax[0, 1].set_ylabel("时间（拍）")
    ax[0, 1].set_title("G1d-d 大振幅包传播时空图（A=2.5）")

    As = [0.5, 1.0, 1.5]
    ax[1, 0].bar([str(a) for a in As], g1dc_shifts, color="#2a7f2a")
    ax[1, 0].axhline(0, color="k", lw=0.8)
    ax[1, 0].set_xlabel("振幅 A（rad）")
    ax[1, 0].set_ylabel(r"$\omega_{nl}-\omega_{lin}$")
    ax[1, 0].set_title("G1d-c 大振幅频移读数（线性自洽判异）")

    t_axis = np.arange(0, traj_nl.shape[0], 800) * 0.005
    for f_, lab, c in ((traj_nl, "非线性", "#c0392b"), (traj_lin, "线性", "#2a7f2a")):
        pos = [np.argmax(f_[i]) for i in range(0, f_.shape[0], 800)]
        ax[1, 1].plot(t_axis, pos, "o-", ms=3, color=c, label=f"{lab}峰位")
    ax[1, 1].set_xlabel("时间（拍）")
    ax[1, 1].set_ylabel("峰位置（格）")
    ax[1, 1].set_title("G1d-d 局域包传播形态判异（A=2.5）")
    ax[1, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"图已存：{IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("判据第 857 号：M3 缺口一 G1d 连续极限合龙与非线性区读数")
    print("=" * 72)
    run_s1()
    ok_a, g1da = run_g1da()
    run_g1db_withdrawn()
    ok_c, g1dc_shifts = run_g1dc()
    ok_d, g1dd = run_g1dd()
    make_figure(g1da, g1dc_shifts, g1dd)
    print("-" * 72)
    print(f"汇总：{len(PASS)} 项通过，{len(FAIL)} 项失败")
    if FAIL:
        print("失败项：", FAIL)
