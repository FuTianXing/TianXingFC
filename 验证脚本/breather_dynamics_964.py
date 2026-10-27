# -*- coding: utf-8 -*-
"""呼吸子的时域演化：非线性精确解的格点复现与能量定标（第964号）

背景：第 951 号交付涨落时域演化装置（线性 PT 谱锚点），并裁定 sine-Gordon
kink 无内禀形状模。sine-Gordon 的第二族精确解是呼吸子——周期束缚的
kink-antikink 对：

    phi_B(x, t) = 4 arctan[ eta sin(omega_B t) / cosh(eta omega_B x) ]
    eta = sqrt(1 - omega_B^2) / omega_B，  0 < omega_B < 1
    E_B = 16 sqrt(1 - omega_B^2)   （m = lambda = 1 口径；kink 能量 8）

初值特点：t = 0 时 phi_B = 0（空场），速度脉冲 phi_dot(x,0) = 4 eta omega_B
sech(eta omega_B x) 把解析解踢起来——演化器若与解析解自洽，呼吸子应精确
周期运动（非线性解的精确复现，比线性 PT 更强的检验）。与 951 号的对照
结构互补：kink 无内禀形状模但有一族呼吸子（束缚谱的两极）。

判据（对象类型前置：非线性精确解的复现与守恒量）：

    Br1 精确周期：omega_B = 0.7 解析初值，中心点 phi(0,t) 主频 = omega_B
       （< 0.5%）；t* = pi/(2 omega_B) 峰值构型与解析式逐点对照（< 1%）；
       a 双档（0.05/0.025）离散误差 O(a^2) 收敛读数。恒真对照：初值幅度
       偏 5% 后与解析解的偏差显著放大（改掉解析参数即失配）
    Br2 能量定标：三档 omega_B（0.5/0.7/0.9）的 psi 基底能量（923 号口径）
       对解析 E_B = 16 sqrt(1 - omega_B^2)（< 1%），演化中 |Delta E/E| < 1e-3
    Br3 占据谱振荡：总占据 sum_k n_k(t)（913 号读数式的时域版）主振荡
       频率 = 2 omega_B（占据是 |cos|^2 型二次量，频率倍频）（< 1%）

口径：c = m = lambda = 1；L = 64；呼吸子局域无 kink 缝，普通周期差分。
运行：python 验证脚本/breather_dynamics_964.py
"""
import numpy as np

L = 64.0


def make_grid(N):
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    return x, L / N


def d2_periodic(f, a):
    return (np.roll(f, -1) - 2.0 * f + np.roll(f, 1)) / a**2


def breather_init(omB, N):
    x, a = make_grid(N)
    eta = np.sqrt(1.0 - omB**2) / omB
    phi0 = np.zeros(N)
    v0 = 4.0 * eta * omB / np.cosh(eta * omB * x)
    return phi0, v0, x, a, eta


def run(omB, N, T, dt_out, eps_scale=1.0, dt_force=None):
    """呼吸子演化，返回采样帧（场）与能量序列。"""
    phi0, v0, x, a, eta = breather_init(omB, N)
    v0 = v0 * eps_scale
    dt = 0.4 * a if dt_force is None else dt_force
    sub = max(1, int(round(dt_out / dt)))
    dt = dt_out / sub
    steps = int(round(T / dt_out))
    acc = lambda f: d2_periodic(f, a) - np.sin(f)
    E0 = energy_psi(phi0, v0, a)
    f_prev = phi0 - dt * v0
    f_cur = phi0.copy()
    frames = []
    emax = 0.0
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dt**2 * acc(f_cur)
        vel = (f_next - f_prev) / (2.0 * dt)
        # 能量读数必须在交换前：f_cur 此刻是 t_n，vel 是 v(t_n)，同刻配对；
        # 交换后再取 f_cur 得 t_{n+1}，错位一拍给 O(dt) 假漂移（951 号教训重现）
        if (n + 1) % sub == 0:
            dev = abs(energy_psi(f_cur, vel, a) - E0) / abs(E0)
            emax = max(emax, dev)
        f_prev, f_cur = f_cur, f_next
        if (n + 1) % sub == 0:
            frames.append(f_cur.copy())
    return np.array(frames), emax, E0, x, a, eta


def energy_psi(phi, v, a):
    psi = np.exp(1j * phi) - 1.0
    psidot = 1j * np.exp(1j * phi) * v
    grad = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    dens = (np.abs(psidot) ** 2 / 2.0 + np.abs(grad) ** 2 / 2.0
            + np.abs(psi) ** 2 / 2.0)
    return a * dens.sum()


def peak_freq(series, dt_out):
    w = np.fft.rfftfreq(len(series), d=dt_out) * 2.0 * np.pi
    amp = np.abs(np.fft.rfft(series - series.mean()))
    k = int(np.argmax(amp[1:], axis=0)) + 1
    if 1 <= k < len(amp) - 1:
        y0, y1, y2 = amp[k - 1], amp[k], amp[k + 1]
        dk = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
        return w[k] + dk * (w[1] - w[0])
    return w[k]


def total_occupancy(frame_phi, frame_v, a):
    psi = np.exp(1j * frame_phi) - 1.0
    psidot = 1j * np.exp(1j * frame_phi) * frame_v
    tk = a * np.fft.fft(psi)
    vk = a * np.fft.fft(psidot)
    N = len(psi)
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    om = np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)
    n = om * (np.abs(tk) ** 2 / (2.0 * a) / (2.0 * np.pi) * 0
              + 0.0)
    # 913 号读数式：n_k = omega_k |tilde psi_k|^2 / (2 L)，tilde = a*FFT
    Lx = N * a
    n = om * np.abs(tk) ** 2 / (2.0 * Lx)
    return n.sum()


def Br1():
    """精确周期：频率、峰值构型、a 收敛、恒真对照。"""
    omB = 0.7
    T = 5.0 * 2.0 * np.pi / omB
    res = []
    for N in (1280, 2560):
        frames, emax, E0, x, a, eta = run(omB, N, T, 0.05)
        i0 = int(np.argmin(np.abs(x)))
        om_num = peak_freq(frames[:, i0], 0.05)
        dev_om = abs(om_num - omB) / omB
        # 峰值构型：t* = pi/(2 omB) 后的第一个采样帧
        tstar = np.pi / (2.0 * omB)
        idx = int(round(tstar / 0.05))
        phi_num = frames[idx]
        u = eta / np.cosh(eta * omB * x)
        phi_ref = 4.0 * np.arctan(u)
        dev_prof = np.max(np.abs(phi_num - phi_ref)) / 4.0
        res.append((a, om_num, dev_om, dev_prof, emax))
    dev_a = res[0][3] - res[1][3]
    ok_om = all(r[2] < 0.005 for r in res)
    ok_prof = all(r[3] < 0.01 for r in res)
    # 恒真对照：初值幅度偏 5%，与解析解偏差放大
    frames5, _, _, x, a, eta = run(omB, 1280, T, 0.05, eps_scale=1.05)
    tstar = np.pi / (2.0 * omB)
    idx = int(round(tstar / 0.05))
    phi_ref = 4.0 * np.arctan(eta / np.cosh(eta * omB * x))
    dev5 = np.max(np.abs(frames5[idx] - phi_ref)) / 4.0
    ok_vac = dev5 > 5.0 * res[0][3]
    return (ok_om and ok_prof and ok_vac), res, ok_om, ok_prof, ok_vac, dev5


def Br2():
    """能量定标：三档 omega_B。dt 收细到 0.002（leapfrog 能量漂移 O(dt^2)。"""
    rows = []
    ok = True
    for omB in (0.5, 0.7, 0.9):
        T = 6.0 * 2.0 * np.pi / omB
        frames, emax, E0, x, a, eta = run(omB, 1280, T, 0.1, dt_force=0.002)
        EB = 16.0 * np.sqrt(1.0 - omB**2)
        dev = abs(E0 - EB) / EB
        rows.append((omB, E0, EB, dev, emax))
        ok &= (dev < 0.01 and emax < 1e-3)
    return ok, rows


def Br3():
    """占据谱振荡：总占据主频 = 2 omega_B。"""
    omB = 0.7
    T = 5.0 * 2.0 * np.pi / omB
    dt_out = 0.05
    N = 1280
    phi0, v0, x, a, eta = breather_init(omB, N)
    dt = 0.4 * a
    sub = int(round(dt_out / dt))
    dt = dt_out / sub
    steps = int(round(T / dt_out))
    acc = lambda f: d2_periodic(f, a) - np.sin(f)
    f_prev = phi0 - dt * v0
    f_cur = phi0.copy()
    occ = []
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dt**2 * acc(f_cur)
        vel = (f_next - f_prev) / (2.0 * dt)
        f_prev, f_cur = f_cur, f_next
        if (n + 1) % sub == 0:
            occ.append(total_occupancy(f_cur, vel, a))
    occ = np.array(occ)
    om = peak_freq(occ, dt_out)
    dev = abs(om - 2.0 * omB) / (2.0 * omB)
    return dev < 0.01, om, dev


def make_figure(frames, x, omB, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.8))
    tarr = np.arange(frames.shape[0]) * 0.05
    ax[0].plot(tarr, frames[:, int(len(x) / 2)], lw=0.8)
    ax[0].set_xlabel("t")
    ax[0].set_ylabel("phi(0,t)")
    ax[0].set_title("(a) breather center: period 2 pi / omega_B")
    for frac in (0.0, 0.25, 0.5):
        idx = int(frac * frames.shape[0])
        ax[1].plot(x, frames[idx], lw=0.9, label="t=%.1f" % (idx * 0.05))
    ax[1].set_xlabel("x")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) profile oscillation (omega_B=0.7)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, res1, ok_om, ok_prof, ok_vac, dev5 = Br1()
    print("Br1 精确周期：", "PASS" if ok1 else "FAIL",
          "| 主频 %s  构型 %s  恒真对照(偏5%%幅度偏差 %.4f) %s"
          % (ok_om, ok_prof, dev5, ok_vac))
    for a, om, d_om, d_pr, em in res1:
        print("    a=%.4f  omega=%.6f  频率差 %.4f%%  构型差 %.4f%%  能量漂移 %.2e"
              % (a, om, 100 * d_om, 100 * d_pr, em))
    ok2, rows2 = Br2()
    print("Br2 能量定标：", "PASS" if ok2 else "FAIL")
    for omB, E0, EB, dev, emax in rows2:
        print("    omega_B=%.1f  E0=%.5f  解析=%.5f  差 %.4f%%  漂移 %.2e"
              % (omB, E0, EB, 100 * dev, emax))
    ok3, om3, dev3 = Br3()
    print("Br3 占据谱振荡：", "PASS" if ok3 else "FAIL",
          "| 总占据主频 %.5f 对 2*omega_B=%.5f（差 %.4f%%）"
          % (om3, 2.0 * 0.7, 100 * dev3))

    frames, _, _, x, a, eta = run(0.7, 1280, 3.0 * 2 * np.pi / 0.7, 0.05)
    make_figure(frames, x, 0.7, "images/p964_breather.png")
    print("图 -> images/p964_breather.png")

    ok = ok1 and ok2 and ok3
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
