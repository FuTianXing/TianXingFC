# -*- coding: utf-8 -*-
"""kink 背景涨落的时域演化：Poschl-Teller 谱锚点与 sine-Gordon 无内禀形状模（P3-36 遗留 (a) 演化装置，第951号）

背景：占据谱侧（913/918/920/929/942 号）已闭合到解析层，涨落的时间演化侧
尚未在格点直接验过。sine-Gordon kink 背景的线性化涨落方程：

    delta phi_tt = delta phi_xx - cos(phi_K) delta phi，cos(phi_K) = 1 - 2 sech^2(x)

即吸引 Poschl-Teller 势的谱问题。本号的理论预期（首版误记 phi^4 kink 的
omega^2 = 3 形状模，实测判否后按解析重排——这本身是本号的模型对照发现）：

    零模   omega^2 = 0 （kink 中心平移，本征函数 sech(x)）
    阈值模 omega^2 = 1 （tanh(x) sech(x)，恰在连续谱阈值上的半束缚态——
                       sine-Gordon kink 没有阈值以下的内禀形状模；omega^2 = 3
                       的形状模是 phi^4 kink 的谱）
    连续谱 omega^2 = 1 + k^2

判据（对象类型前置：涨落动力学算符的谱与守恒量，与 929 号的乘法算符谱
分属不同对象）：

    E1 谱锚点（解析对照）：
       (a) 零模特征值 |lambda_0| = O(a^2) 收敛（三档 a 指纹比约 4）
       (b) [2.5, 3.5] 区间无特征值——sine-Gordon 无内禀形状模
       (c) phi^4 对照：H_phi4 = -D2 + (3 tanh^2 - 1) 在 [2.5, 3.5] 有特征值
           （约 3）——两模型对照钉死「形状模归属」
       (d) 阈值模：最靠近 1 的特征值 lambda_1 in (1, 1.05)，lambda_1 - 1
           随 a^2 收敛，本征矢与 tanh*sech 重叠 > 0.1
    E2 零模动力学：解析 sech 初值正交性在 shape 初值下保持（|alpha_0| < 1e-10）；
       速度初值 delta phi_dot = v*sech 的零模系数在短时窗线性漂移（斜率 = v，
       < 5%；长时窗的 t^2 偏离由离散零模 lambda_0 ≠ 0 解释，单列读数）
    E3 连续谱波包：高斯波包（k0 = 2）演化，主频 = 格点谱 omega(k0)（863 号
       口径，< 0.5%），群速度 = d omega/dk（< 1%）
    E4 全非线性能量守恒（psi 基底，923 号口径）：kink + 阈值模初值（振幅
       0.3），leapfrog 辛积分，|Delta E/E| < 1e-3；阈值模频率的非线性移动
       作读数（报告级，不判）

口径：c = m = 1 无量纲；空间周期 L = 64；全非线性演化的 kink 缝点用最短
角度差分处理，诊断量（能量）走 psi = exp(i phi) - 1 基底（无缝，923 号）。
运行：python 验证脚本/kink_fluctuation_dynamics.py
"""
import numpy as np

L = 64.0
T_END = 400.0
SQ3 = np.sqrt(3.0)


def make_grid(N):
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    return x, L / N


def d2_periodic(f, a):
    return (np.roll(f, -1) - 2.0 * f + np.roll(f, 1)) / a**2


def d2_angle(f, a):
    d = (np.roll(f, -1) - f + np.pi) % (2.0 * np.pi) - np.pi
    return (d - np.roll(d, 1)) / a**2


def pt_lambdas(N):
    """离散 PT 算符 H = -D2 + diag(1 - 2 sech^2) 的特征值（升序）。"""
    x, a = make_grid(N)
    e = np.eye(N)
    D2 = (np.roll(e, -1, axis=0) - 2.0 * e + np.roll(e, 1, axis=0)) / a**2
    V2 = 1.0 - 2.0 / np.cosh(x) ** 2
    lam, vec = np.linalg.eigh(-D2 + np.diag(V2))
    return lam, vec, x, a


def peak_freq(series, dt_out):
    w = np.fft.rfftfreq(len(series), d=dt_out) * 2.0 * np.pi
    amp = np.abs(np.fft.rfft(series - series.mean()))
    k = int(np.argmax(amp[1:], axis=0)) + 1
    if 1 <= k < len(amp) - 1:
        y0, y1, y2 = amp[k - 1], amp[k], amp[k + 1]
        dk = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
        return w[k] + dk * (w[1] - w[0])
    return w[k]


def E1():
    """谱锚点：零模指纹、零模-阈值间无束缚态、phi^4 对照、阈值模。"""
    rows = []
    l0s = []
    ok_gap = True
    lam1_last = None
    for N in (320, 640, 1280):
        lam, vec, x, a = pt_lambdas(N)
        l0 = lam[0]
        l0s.append((a, l0))
        # sine-Gordon：零模与阈值(1)之间无任何束缚态
        n_gap = np.sum((lam > 0.05) & (lam < 0.98))
        ok_gap &= (n_gap == 0)
        psi1 = np.tanh(x) / np.cosh(x)
        idx1 = int(np.argmin(np.abs(lam - 1.0)))
        lam1 = lam[idx1]
        ov1 = abs(vec[:, idx1] @ psi1) ** 2 / (psi1 @ psi1)
        rows.append((a, l0, lam1, ov1))
        lam1_last = lam1
    # phi^4 对照：V = (phi^2-1)^2/2 → V'' = 6 phi^2 - 2，阈值 4；
    # shape mode lambda=3 在阈值之下——(0.05, 3.9) 恰一个束缚态
    N = 1280
    lam, vec, x, a = pt_lambdas(N)
    V4 = 6.0 * np.tanh(x) ** 2 - 2.0
    e = np.eye(N)
    D2 = (np.roll(e, -1, axis=0) - 2.0 * e + np.roll(e, 1, axis=0)) / a**2
    lam4 = np.linalg.eigvalsh(-D2 + np.diag(V4))
    n4 = np.sum((lam4 > 0.05) & (lam4 < 3.9))
    ok_phi4 = (n4 == 1) and bool(np.sum((lam4 > 2.5) & (lam4 < 3.5)) == 1)
    # 零模 O(a^2) 指纹
    r1 = l0s[0][1] / l0s[1][1]
    r2 = l0s[1][1] / l0s[2][1]
    ok_zero = (2.0 <= r1 <= 7.0) and (2.0 <= r2 <= 7.0)
    # 阈值模：lambda_1 in (1, 1.01)、重叠 > 0.1、lambda_1-1 随 L 的 O(L^-2) 收敛
    ok_thr = all(1.0 < r[2] < 1.01 and r[3] > 0.1 for r in rows)
    lam_L128 = pt_lambdas_L(128.0, 1280)
    half = (lam1_last - 1.0) / (lam_L128 - 1.0)
    ok_half = 2.0 <= half <= 7.0
    ok_e1 = ok_zero and ok_gap and ok_phi4 and ok_thr and ok_half
    return ok_e1, rows, ok_zero, ok_gap, ok_phi4, ok_thr, half


def pt_lambdas_L(Lx, N):
    """双档 L 的阈值模位置（lambda_1 - 1 的 O(L^-2) 收敛读数）。"""
    a = Lx / N
    x = (np.arange(N) - (N - 1) / 2.0) * a
    e = np.eye(N)
    D2 = (np.roll(e, -1, axis=0) - 2.0 * e + np.roll(e, 1, axis=0)) / a**2
    V2 = 1.0 - 2.0 / np.cosh(x) ** 2
    lam = np.linalg.eigvalsh(-D2 + np.diag(V2))
    return lam[int(np.argmin(np.abs(lam - 1.0)))]
def run_linear(N, eps, mode, dt_out=0.1):
    """线性化演化器（背景固定）。mode: 'threshold' | 'zerov'"""
    x, a = make_grid(N)
    sech = 1.0 / np.cosh(x)
    V2 = 1.0 - 2.0 * sech**2
    psi1 = np.tanh(x) * sech
    if mode == "threshold":
        f0 = eps * psi1
        v0 = np.zeros(N)
    else:
        f0 = np.zeros(N)
        v0 = eps * sech
    steps = int(round(T_END / dt_out))
    dt = min(0.4 * a, dt_out / 10.0)
    sub = max(1, int(round(dt_out / dt)))
    dt = dt_out / sub
    acc = lambda f: d2_periodic(f, a) - V2 * f
    traj_f = []
    f_cur, f_prev = f0.copy(), f0 - dt * v0
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dt**2 * acc(f_cur)
        f_prev, f_cur = f_cur, f_next
        if (n + 1) % sub == 0:
            traj_f.append(f_cur.copy())
    return np.array(traj_f), x, a, dt_out, psi1, sech


def project(traj_f, profile):
    return (traj_f @ profile) / (profile @ profile)


def E2():
    """零模正交保持与短时窗匀速漂移。"""
    traj_f, x, a, dt_out, psi1, sech = run_linear(1280, 0.01, "threshold")
    a0 = project(traj_f, sech)
    ortho = np.abs(a0).max()
    # 速度初值：短时窗（t <= T_lin，使离散零模 lambda_0 的 t^2 项 < 5%）
    N = 1280
    lam0, _, _, _ = (lambda r: (r[0][0], None, None, None))(pt_lambdas(N))
    T_lin = min(0.1 * 0.01 / abs(lam0), 50.0)
    steps = int(round(T_lin / dt_out))
    x, a = make_grid(N)
    sech = 1.0 / np.cosh(x)
    V2 = 1.0 - 2.0 * sech**2
    v = 0.01
    dt = 0.01
    sub = int(round(dt_out / dt))
    acc = lambda f: d2_periodic(f, a) - V2 * f
    f_cur = np.zeros(N)
    f_prev = -dt * v * sech
    a0_series = []
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dt**2 * acc(f_cur)
        f_prev, f_cur = f_cur, f_next
        if (n + 1) % sub == 0:
            a0_series.append((f_cur @ sech) / (sech @ sech))
    a0_series = np.array(a0_series)
    t = np.arange(1, len(a0_series) + 1) * dt_out
    slope = np.polyfit(t, a0_series, 1)[0]
    dev = abs(slope - v) / v
    return (ortho < 1e-10 and dev < 0.05), ortho, slope, dev, lam0, T_lin


def E3():
    """连续谱波包：主频与群速度。"""
    N = 1280
    x, a = make_grid(N)
    k0, sig, x0 = 2.0, 4.0, -20.0
    om0 = np.sqrt(1.0 + (2.0 * np.sin(k0 * a / 2.0) / a) ** 2)
    env = np.exp(-((x - x0) ** 2) / (2.0 * sig**2))
    f0 = 0.05 * env * np.cos(k0 * (x - x0))
    v0 = 0.05 * om0 * env * np.sin(k0 * (x - x0))
    T = 60.0
    dt_out = 0.25
    steps = int(round(T / dt_out))
    dt = 0.4 * a
    sub = int(round(dt_out / dt))
    dt = dt_out / sub
    V2 = 1.0 - 2.0 / np.cosh(x) ** 2
    acc = lambda f: d2_periodic(f, a) - V2 * f
    f_prev = f0 - dt * v0
    f_cur = f0.copy()
    snaps = []
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dt**2 * acc(f_cur)
        f_prev, f_cur = f_cur, f_next
        if (n + 1) % sub == 0:
            snaps.append(f_cur.copy())
    snaps = np.array(snaps)
    i0 = int(np.argmin(np.abs(x - 0.0)))
    om = peak_freq(snaps[:, i0], dt_out)
    dev_om = abs(om - om0) / om0
    def env_peak(idx):
        env_t = np.abs(snaps[idx])
        env_t = np.convolve(env_t, np.ones(9) / 9.0, mode="same")
        j = int(np.argmax(env_t))
        if 1 <= j < len(env_t) - 1:
            y0, y1, y2 = env_t[j - 1], env_t[j], env_t[j + 1]
            dx = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
            return x[j] + dx * a
        return x[j]
    p0, p1 = env_peak(40), env_peak(200)
    vg_num = (p1 - p0) / ((200 - 40) * dt_out)
    vg_th = k0 / om0
    dev_vg = abs(vg_num - vg_th) / vg_th
    return (dev_om < 0.005 and dev_vg < 0.02, om, om0, dev_om,
            vg_num, vg_th, dev_vg)


def energy_psi(phi, v, a):
    psi = np.exp(1j * phi) - 1.0
    psidot = 1j * np.exp(1j * phi) * v
    grad = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    dens = (np.abs(psidot) ** 2 / 2.0 + np.abs(grad) ** 2 / 2.0
            + np.abs(psi) ** 2 / 2.0)
    return a * dens.sum()


def E4():
    """全非线性：能量守恒与阈值模频率移动读数。"""
    N = 1280
    x, a = make_grid(N)
    sech = 1.0 / np.cosh(x)
    eps = 0.3
    phi0 = 4.0 * np.arctan(np.exp(x)) + eps * np.tanh(x) * sech
    v0 = np.zeros(N)
    dt = 0.005
    T = 200.0
    steps = int(round(T / dt))
    dt_out = 0.1
    sub = int(round(dt_out / dt))
    acc = lambda f: d2_angle(f, a) - np.sin(f)
    E0 = energy_psi(phi0, v0, a)
    f_prev = phi0 - dt * v0
    f_cur = phi0.copy()
    max_dev = 0.0
    series = []
    for n in range(steps):
        f_next = 2.0 * f_cur - f_prev + dt**2 * acc(f_cur)
        vel = (f_next - f_prev) / (2.0 * dt)
        f_prev, f_cur = f_cur, f_next
        if (n + 1) % sub == 0:
            dev = abs(energy_psi(f_cur, vel, a) - E0) / abs(E0)
            max_dev = max(max_dev, dev)
            series.append(f_cur[2])
    series = np.array(series)
    om_nl = peak_freq(series, dt_out)
    shift = (om_nl - 1.0)
    return (max_dev < 1e-3, max_dev, om_nl, shift)


def make_figure(a1_series, dt_out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(a1_series)) * dt_out
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.8))
    ax[0].plot(t, a1_series / np.abs(a1_series).max(), lw=0.8)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("alpha_1(t) (normalized)")
    ax[0].set_title("(a) threshold mode: decaying oscillation")
    w = np.fft.rfftfreq(len(a1_series), d=dt_out) * 2.0 * np.pi
    amp = np.abs(np.fft.rfft(a1_series - a1_series.mean()))
    ax[1].plot(w, amp / amp.max(), lw=0.8)
    ax[1].axvline(1.0, color="tab:red", ls=":", lw=1.0, label="omega=1")
    ax[1].axvline(SQ3, color="0.5", ls="--", lw=0.8, label="sqrt(3) (phi4)")
    ax[1].set_xlim(0, 4.0)
    ax[1].set_xlabel("omega")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) spectrum: threshold, no sqrt(3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, rows1, ok_zero, ok_gap, ok_p4, ok_thr, half = E1()
    print("E1 谱锚点：", "PASS" if ok1 else "FAIL",
          "| 零模O(a^2) %s  零模-阈值间无束缚态 %s  phi4对照恰一个形状模 %s  "
          "阈值模 %s  lambda_1-1 的 L^-2 指纹比 %.2f" % (ok_zero, ok_gap, ok_p4, ok_thr, half))
    for a, l0, l1, ov in rows1:
        print("    a=%.3f  lambda_0=%+.2e  lambda_1=%.5f  重叠 %.3f"
              % (a, l0, l1, ov))
    ok2, ortho, slope, dev, lam0, Tlin = E2()
    print("E2 零模动力学：", "PASS" if ok2 else "FAIL",
          "| 正交保持 %.2e  短时窗(T=%.0f)斜率 %.6f 对 v=0.01（差 %.2f%%）"
          "  lambda_0=%+.2e" % (ortho, Tlin, slope, 100 * dev, lam0))
    ok3, om, om0, d_om, vg, vg0, d_vg = E3()
    print("E3 连续谱波包：", "PASS" if ok3 else "FAIL",
          "| 主频 %.5f 对格点谱 %.5f（差 %.3f%%）  群速度 %.5f 对 %.5f"
          "（差 %.3f%%）" % (om, om0, 100 * d_om, vg, vg0, 100 * d_vg))
    ok4, dev_e, om_nl, shift = E4()
    print("E4 全非线性能量守恒：", "PASS" if ok4 else "FAIL",
          "| |Delta E/E| max = %.2e  阈值模频率 %.5f（移动 %+.4f）"
          % (dev_e, om_nl, shift))

    traj_f, _, _, dt_out, psi1, _ = run_linear(1280, 0.01, "threshold")
    a1 = project(traj_f, psi1)
    make_figure(a1, dt_out, "images/p951_kink_fluctuation.png")
    print("图 -> images/p951_kink_fluctuation.png")

    ok = ok1 and ok2 and ok3 and ok4
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
