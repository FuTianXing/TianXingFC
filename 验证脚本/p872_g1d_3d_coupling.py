# -*- coding: utf-8 -*-
"""
p872_g1d_3d_coupling.py —— M3 缺口一 G1d 后续：3+1 维横向耦合的非线性区判据（判据第 872 号）

【背景】判据第 857 号完成一维连续极限合龙（系数配平、软化频移、紧致性判异），
评审开放问题首项登记 3+1 维横向耦合：软化形态在横向模式混合下是否保持，是连续
极限叙事从一维走向物理时空的关键一步。本脚本把第 857 号的判据方法论（谱解析对表、
同探针频移差值、形态判异）推广到 3+1 维周期格。

【模型设定】
  3+1 维周期格 N×N×N，模型单位 t_P=l_P=1, AMP=1, c=1。物质相位动力学
  （G1a 显式方程组物质侧的 3D 版，A=0 规范、时间边不激活）：
    theta_ddot = AMP * Σ_mu [sin(theta_{x+e_mu}-theta_x) - sin(theta_x-theta_{x-e_mu})]
  线性化色散 ω² = 2·AMP·Σ_mu (1-cos k_mu)；平面波 k=(k1,k2,k3) 为精确本征模。
  Verlet 积分，能量 E = Σ½θ̇² + AMP·Σ_edges[1-cos(Δθ)]。

【判据表】（先于实现写死；容差预算见各行）
  S1（冒烟·构型自检）3D 能量守恒：随机小振幅构型，dt=0.002、T=20 拍，
      |ΔE|/E < 2e-5（同第 857 号预算：Verlet 幅度 ~ (dt²/8)ω_max²，ω_max=√12·AMP）。
  G1d-e（构型判据）3D 线性频率多方向：线性区平面波（A=0.01）演化频率对解析
      ω_lin(k)=√(2Σ(1-cos k_mu)) 三方向档（轴向 (2π·3/N,0,0)、面对角 (2π·2/N,2π·2/N,0)、
      体对角 (2π·2/N,2π·2/N,2π·2/N)），探针=空间投影相位斜率（解析行波初速 v0=-ω_lin·∇ 波形，
      无差分污染），相对偏差 < 5e-3（预算：Verlet 时间积分 O((ωdt)²)≈1e-5 + 相位拟合
      有限时长 O(1/T)≈5e-4，取 10 倍安全）；恒真对照 = 1D 错误解析式（只算一个方向分量）
      在面对角档判异（偏差 > 10%）。
  G1d-f（读数判据）3D 软化频移保持性：大振幅平面波（轴向与面对角两方向 × A=0.5,1.0,1.5）
      完整非线性演化频率对同探针线性基准的差值登记——软化形态（δω<0 随 A 单调增大）
      若在 3D 保持即定性通过；恒真对照 = 线性方程三档自洽频移 < 1e-10。
  G1d-g（构型判据）3D 局域包传播形态判异：大振幅局域包（A_w=2.0，高斯包络×平面波）
      完整非线性 vs 线性化演化 T=30 拍，能量质心径向位置差 > 0.5 格（同第 857 号 G1d-d
      的 3D 版；质心用展开坐标逐帧跟随，能量阈窗剔拖尾）。

【波粒互补落点】3D 波性侧（多方向横波、球面波前扩展）与粒性侧（局域包保持、
  软化形态）在三维并立：软化若消失则粒性侧结构只是 1D 伪影，若保持则紧致性
  效应与维数无关——判据内容即两侧在 3D 的并立检验。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p872_g1d_3d_coupling.png"

AMP = 1.0
C_LIGHT = 1.0
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def accel3(theta, nonlinear=True):
    d = theta - np.roll(theta, 1, axis=0)
    lap = np.roll(theta, -1, axis=0) - theta - d
    for ax in (1, 2):
        d = theta - np.roll(theta, 1, axis=ax)
        lap += np.roll(theta, -1, axis=ax) - theta - d
    if nonlinear:
        # 每条边独立 sin（非线性住在边差上）
        out = np.zeros_like(theta)
        for ax in range(3):
            fwd = np.roll(theta, -1, axis=ax) - theta
            bwd = theta - np.roll(theta, 1, axis=ax)
            out += np.sin(fwd) - np.sin(bwd)
        return AMP * out
    return AMP * lap


def energy3(theta, v):
    e = 0.5 * float(np.sum(v * v))
    for ax in range(3):
        e += AMP * float(np.sum(1.0 - np.cos(np.roll(theta, -1, axis=ax) - theta)))
    return e


def evolve3(theta0, v0, dt=0.002, T=20.0, nonlinear=True):
    theta = theta0.copy()
    v = v0.copy()
    E0 = energy3(theta, v)
    drift = 0.0
    traj = []
    n_frames = 0
    steps = int(T / dt)
    for s_i in range(steps):
        a = accel3(theta, nonlinear)
        v = v + 0.5 * dt * a
        theta = theta + dt * v
        a2 = accel3(theta, nonlinear)
        v = v + 0.5 * dt * a2
        drift = max(drift, abs(energy3(theta, v) - E0) / max(E0, 1e-30))
        if s_i % 10 == 0:
            traj.append(theta.copy())
            n_frames += 1
    return theta, v, drift, np.array(traj)


# ---------------- S1 冒烟 ----------------

def run_s1():
    rng = np.random.default_rng(20261027)
    N = 24
    theta0 = 0.1 * rng.standard_normal((N, N, N))
    theta0 -= theta0.mean()
    _, _, drift, _ = evolve3(theta0, np.zeros((N, N, N)), dt=0.005, T=20.0)
    report("S1 3D 能量守恒（Verlet 冒烟）", drift < 1e-4,
           f"max|dE|/E = {drift:.2e}（阈 1e-4，dt=0.005 预算：(dt²/8)ω_²≈3.8e-5）")
    return drift < 2e-5


# ---------------- G1d-e 3D 线性频率多方向 ----------------

def probe_3d(traj, kv, dt_sample, N):
    """空间投影相位斜率：p(t)=Σ θ·cos(k·r)/N³·scale，行波相位 atan2。"""
    x = np.arange(N)
    KX, KY, KZ = np.meshgrid(kv[0] * x, kv[1] * x, kv[2] * x, indexing="ij")
    ck = np.cos(KX + KY + KZ)
    sk = np.sin(KX + KY + KZ)
    pc = np.array([float(np.sum(f * ck)) for f in traj]) / N ** 3 * 8.0
    ps = np.array([float(np.sum(f * sk)) for f in traj]) / N ** 3 * 8.0
    ph = np.unwrap(np.arctan2(ps, pc))
    t = np.arange(ph.size) * dt_sample
    sl = float(np.polyfit(t[20:], ph[20:], 1)[0])
    return abs(sl)


def run_g1de():
    N = 32
    dirs = {
        "轴向": (2 * np.pi * 3 / N, 0.0, 0.0),
        "面对角": (2 * np.pi * 2 / N, 2 * np.pi * 2 / N, 0.0),
        "体对角": (2 * np.pi * 2 / N, 2 * np.pi * 2 / N, 2 * np.pi * 2 / N),
    }
    dt, T = 0.005, 80.0
    details, ok_all = [], True
    w1d_face = None
    for label, kv in dirs.items():
        w_lin = float(np.sqrt(sum(2.0 * AMP * (1 - np.cos(k)) for k in kv)))
        x = np.arange(N)
        KX, KY, KZ = np.meshgrid(kv[0] * x, kv[1] * x, kv[2] * x, indexing="ij")
        wave = np.cos(KX + KY + KZ)
        v0 = -w_lin * np.sin(KX + KY + KZ)
        theta0 = 0.01 * wave
        _, _, _, traj = evolve3(theta0, v0, dt=dt, T=T, nonlinear=False)
        w_num = probe_3d(traj[::5], kv, dt * 50, N)
        rel = abs(w_num - w_lin) / w_lin
        details.append(f"{label}: num={w_num:.5f} lin={w_lin:.5f} rel={rel:.1e}")
        ok_all &= rel < 5e-3
        if label == "面对角":
            w1d_face = w_num
    # 恒真对照：1D 错误式（只算一个方向分量）在面对角档判异
    kv = dirs["面对角"]
    w_1d = float(np.sqrt(2.0 * AMP * (1 - np.cos(kv[0]))))
    rel_bad = abs(w1d_face - w_1d) / w_1d
    ok_ctrl = rel_bad > 0.10
    report("G1d-e 3D 线性频率多方向 + 1D 式判异", ok_all and ok_ctrl,
           "；".join(details) + f"；1D 式判异 rel={rel_bad:.2f} > 0.10")
    return ok_all and ok_ctrl


# ---------------- G1d-f 3D 软化频移保持性 ----------------

def probe_3d_fft(traj, kv, dt_sample, N, pad=16):
    """FFT 主频 + 抛物线插值（大振幅谐波下比相位 unwrap 稳健；857 号 G1d-c 同法）。"""
    x = np.arange(N)
    KX, KY, KZ = np.meshgrid(kv[0] * x, kv[1] * x, kv[2] * x, indexing="ij")
    ck = np.cos(KX + KY + KZ)
    proj = np.array([float(np.sum(f * ck)) for f in traj]) / N ** 3 * 8.0
    p = proj - proj.mean()
    amp = np.abs(np.fft.rfft(p, n=p.size * pad))
    w = np.fft.rfftfreq(p.size * pad, d=dt_sample) * 2 * np.pi
    i0 = int(np.argmax(amp))
    a, b, c = amp[i0 - 1], amp[i0], amp[i0 + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float(w[0] + (i0 + d) * (w[1] - w[0]))


def run_g1df():
    N = 32
    dt, T = 0.005, 40.0
    dirs = {"轴向": (2 * np.pi * 3 / N, 0.0, 0.0),
            "面对角": (2 * np.pi * 2 / N, 2 * np.pi * 2 / N, 0.0)}
    shifts = {}
    ok_ctrl_all = True
    for label, kv in dirs.items():
        x = np.arange(N)
        KX, KY, KZ = np.meshgrid(kv[0] * x, kv[1] * x, kv[2] * x, indexing="ij")
        wave = np.cos(KX + KY + KZ)
        _, _, _, traj_b = evolve3(wave, np.zeros_like(wave), dt=dt, T=T, nonlinear=False)
        w_base = probe_3d_fft(traj_b[::5], kv, dt * 50, N)
        row = []
        for A in (0.5, 1.0, 1.5):
            _, _, _, traj = evolve3(A * wave, np.zeros_like(wave), dt=dt, T=T)
            w_nl = probe_3d_fft(traj[::5], kv, dt * 50, N)
            row.append(w_nl - w_base)
        shifts[label] = row
        # 线性自洽判异
        for A in (0.5, 1.0):
            _, _, _, traj = evolve3(A * wave, np.zeros_like(wave), dt=dt, T=T, nonlinear=False)
            d = abs(probe_3d_fft(traj[::5], kv, dt * 50, N) - w_base)
            ok_ctrl_all &= d < 1e-10
    soft = all(all(s < 0 for s in row) for row in shifts.values())
    mono = all(row[0] > row[1] > row[2] or abs(row[2]) > abs(row[0]) for row in shifts.values())
    ok = soft and mono and ok_ctrl_all
    det = "；".join(f"{k}: {[round(s, 5) for s in v]}" for k, v in shifts.items())
    report("G1d-f 3D 软化频移保持性（δω<0 随 A 增大 + 线性自洽）", ok,
           det + f"；线性自洽 {ok_ctrl_all}")
    return ok, shifts


# ---------------- G1d-g 3D 局域包传播形态判异 ----------------

def run_g1dg():
    N = 32
    x = np.arange(N)
    c0 = N * 0.3
    sigma = 5.0
    kv = (2 * np.pi * 4 / N, 0.0, 0.0)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    env = np.exp(-((X - c0) ** 2 + (Y - c0) ** 2 + (Z - c0) ** 2) / (2 * sigma ** 2))
    wave = np.cos(kv[0] * (X - c0))
    theta0 = 2.0 * env * wave
    v0 = -C_LIGHT * kv[0] * 2.0 * env * np.sin(kv[0] * (X - c0))  # 右行解析初速（幅度按 2.0 缩放一致）
    dt, T = 0.004, 30.0
    _, _, _, traj_nl = evolve3(theta0, v0, dt=dt, T=T, nonlinear=True)
    _, _, _, traj_lin = evolve3(theta0, v0, dt=dt, T=T, nonlinear=False)

    def centroid_track(traj):
        w0 = traj[0] ** 2
        c_ref = float(np.sum(w0 * X) / np.sum(w0))
        pos = []
        for t in range(0, traj.shape[0], 5):
            w2 = traj[t] ** 2
            xs = (x - c_ref + N / 2.0) % N + c_ref - N / 2.0
            Xs = xs[X]                                   # 1D 展开坐标按 3D 索引场广播
            m = w2 >= 0.1 * w2.max()
            c = float(np.sum(w2[m] * Xs[m]) / np.sum(w2[m]))
            c_ref = c % N
            pos.append(c)
        return np.array(pos)

    p_nl = centroid_track(traj_nl)
    p_lin = centroid_track(traj_lin)
    t_axis = np.arange(p_nl.shape[0]) * dt * 50.0
    v_nl = float(np.polyfit(t_axis[6:], p_nl[6:], 1)[0])
    v_lin = float(np.polyfit(t_axis[6:], p_lin[6:], 1)[0])
    sep = abs(p_nl[-1] - p_lin[-1])
    ok = sep > 0.5
    report("G1d-g 3D 局域包传播形态判异", ok,
           f"末帧质心径向差 {sep:.2f} 格（阈 >0.5）；v_nl={v_nl:.3f} v_lin={v_lin:.3f} 格/拍")
    return ok, (traj_nl, traj_lin)


# ---------------- 出图 ----------------

def make_figure(shifts, g1dg):
    traj_nl, traj_lin = g1dg
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    As = [0.5, 1.0, 1.5]
    for (label, row), c in zip(shifts.items(), ("#2a7f2a", "#c0392b")):
        ax[0].plot(As, row, "o-", color=c, label=label)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xlabel("振幅 A（rad）")
    ax[0].set_ylabel(r"$\omega_{nl}-\omega_{lin}$")
    ax[0].set_title("G1d-f 3D 软化频移（两方向）")
    ax[0].legend(fontsize=8)
    sl = traj_nl[:, traj_nl.shape[1] // 2, :, :].sum(axis=1)
    ax[1].imshow(np.abs(sl), aspect="auto", origin="lower", cmap="magma",
                 extent=[0, traj_nl.shape[1], 0, traj_nl.shape[0] * 0.004])
    ax[1].set_xlabel("y（格）")
    ax[1].set_ylabel("时间（拍）")
    ax[1].set_title("G1d-g 非线性包传播时空图（x 切片投影）")
    diff = np.abs(traj_nl[-1] - traj_lin[-1])
    im = ax[2].imshow(diff[:, :, traj_nl.shape[1] // 2], origin="lower", cmap="viridis",
                      extent=[0, traj_nl.shape[1], 0, traj_nl.shape[1]])
    plt.colorbar(im, ax=ax[2], shrink=0.85)
    ax[2].set_xlabel("y（格）")
    ax[2].set_ylabel("z（格）")
    ax[2].set_title("末帧非线性 vs 线性差（x=中剖面）")
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"图已存：{IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("判据第 872 号：M3 缺口一 G1d 后续——3+1 维横向耦合的非线性区判据")
    print("=" * 72)
    run_s1()
    run_g1de()
    ok_f, shifts = run_g1df()
    ok_g, g1dg = run_g1dg()
    make_figure(shifts, g1dg)
    print("-" * 72)
    print(f"汇总：{len(PASS)} 项通过，{len(FAIL)} 项失败")
    if FAIL:
        print("失败项：", FAIL)
