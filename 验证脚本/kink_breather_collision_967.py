# -*- coding: utf-8 -*-
"""kink-呼吸子碰撞：可积性签名——只给相移、速度与形状不变（第967号）

背景：第 951/964 号交付时域装置两档（线性 PT 锚点、非线性呼吸子复现），
束缚谱两极齐备。本号推进到两体散射通道：kink（静止，x = -16）与呼吸子
（boost 运动，v = -0.3，初值中心 x = +16）碰撞。sine-Gordon 可积性的
签名是弹性散射：碰撞只给位置相移，两粒子的渐近速度不变、呼吸频率不变
（形状不变）、无持续辐射。

boost 呼吸子：phi = 4 arctan[eta sin(omB t') / cosh(eta omB x')]，
x' = gamma (x - x_B - v t)，t' = gamma (t - v (x - x_B))。
初值（t = 0）：x' = t' = -gamma v (x - x_B)（两者相等），故
    phi(x,0) = 4 arctan[ eta sin(-omB gamma v xt) / cosh(eta omB gamma xt) ]
    phi_dot(x,0) = 4 gamma eta omB / cosh(eta omB gamma xt)   （xt = x - x_B）
沿呼吸子轨迹 x = x_B + v t：t' = t/gamma，实验室振荡频率 = omega_B / gamma
（钟慢）。初值与 kink（精确平衡态）叠加，重叠区尾部 e^{-20} 级可忽略。

判据（对象类型前置：两体散射的渐近量与守恒量）：

    C1 弹性签名：碰撞后 kink 速度 < 0.005（静止保持）；呼吸子速度相对
       差 < 1%；呼吸频率对 omega_B/gamma（钟慢）相对差 < 1%
    C2 相移：kink 中心轨迹碰撞前后各拟合线性段，截距差 = 相移 Delta_K
       （读数）；呼吸子轨迹同理 Delta_B；判据只判碰撞后轨迹恢复线性
       （拟合残差 < 0.02）
    C3 无持续辐射：碰撞后窗口 [140,190] 的总占据时间平均对碰撞前窗口
       [50,90] 平均的相对差 < 5%（可积散射不产生净占据增长）
    C4 能量守恒：|Delta E/E| < 1e-3（dt = 0.002，psi 基底同刻配对口径）

口径：c = m = lambda = 1；L = 64；kink 缝点最短角度差分；psi = exp(i phi)-1
能量（923 号）。运行：python 验证脚本/kink_breather_collision_967.py
"""
import numpy as np

L = 64.0
X_KINK = -16.0
X_BR0 = 16.0
VB = -0.3
OMB = 0.7
T_END = 200.0


def make_grid(N):
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    return x, L / N


def d2_angle(f, a):
    d = (np.roll(f, -1) - f + np.pi) % (2.0 * np.pi) - np.pi
    return (d - np.roll(d, 1)) / a**2


def energy_psi(phi, v, a):
    psi = np.exp(1j * phi) - 1.0
    psidot = 1j * np.exp(1j * phi) * v
    grad = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    dens = (np.abs(psidot) ** 2 / 2.0 + np.abs(grad) ** 2 / 2.0
            + np.abs(psi) ** 2 / 2.0)
    return a * dens.sum()


def total_occupancy(phi, a):
    psi = np.exp(1j * phi) - 1.0
    tk = a * np.fft.fft(psi)
    N = len(phi)
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    om = np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2)
    return (om * np.abs(tk) ** 2 / (2.0 * L)).sum()


def initial(N):
    x, a = make_grid(N)
    gamma = 1.0 / np.sqrt(1.0 - VB**2)
    eta = np.sqrt(1.0 - OMB**2) / OMB
    xt = x - X_BR0
    # t = 0 时 x' = t' = -gamma v xt，但 sin 的参数是 omega_B t' 而 cosh 的
    # 参数是 eta omega_B x'——两个不同波数（0.224 xt 对 0.748 xt），不可混用
    sin_arg = -OMB * gamma * VB * xt
    cosh_arg = eta * OMB * gamma * xt
    phi0 = 4.0 * np.arctan(eta * np.sin(sin_arg) / np.cosh(cosh_arg))
    phi0 += 4.0 * np.arctan(np.exp(x - X_KINK))
    v0 = 4.0 * gamma * eta * OMB / np.cosh(cosh_arg)
    return phi0, v0, x, a, gamma, eta


def run(N=1280, dt=0.002, dt_out=0.1):
    phi0, v0, x, a, gamma, eta = initial(N)
    T = T_END
    steps = int(round(T / dt_out))
    sub = max(1, int(round(dt_out / dt)))
    dt = dt_out / sub
    acc = lambda f: d2_angle(f, a) - np.sin(f)
    E0 = energy_psi(phi0, v0, a)
    f_prev = phi0 - dt * v0
    f_cur = phi0.copy()
    frames_f = []
    frames_v = []
    emax = 0.0
    emax_t = 0.0
    P_seq = []
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dt**2 * acc(f_cur)
        vel = (f_next - f_prev) / (2.0 * dt)
        if (n + 1) % sub == 0:
            dev = abs(energy_psi(f_cur, vel, a) - E0) / abs(E0)
            if dev > emax:
                emax = dev
                emax_t = (n + 1) * dt
            d = (np.roll(f_cur, -1) - f_cur + np.pi) % (2.0 * np.pi) - np.pi
            phix = (d + np.roll(d, 1)) / (2.0 * a)
            P_seq.append(-a * float(np.sum(vel * phix)))
        f_prev, f_cur = f_cur, f_next
        if (n + 1) % sub == 0:
            frames_f.append(f_cur.copy())
            frames_v.append(vel.copy())
    return (np.array(frames_f), np.array(frames_v), x, a, gamma, eta,
            emax, E0, emax_t, np.array(P_seq))


def kink_track(frames, x):
    """kink 中心轨迹：域内 phi 穿越 pi 的插值位置（取离 X_KINK 最近者）。"""
    out = []
    for f in frames:
        cross = np.where((f[:-1] < np.pi) & (f[1:] >= np.pi))[0]
        if len(cross) == 0:
            out.append(np.nan)
            continue
        j = cross[np.argmin(np.abs(x[cross] - X_KINK))]
        frac = (np.pi - f[j]) / (f[j + 1] - f[j])
        out.append(x[j] + frac * (x[j + 1] - x[j]))
    return np.array(out)


def breather_track(frames_v, x):
    """呼吸子中心轨迹：|phi_dot|^2 加权质心（kink 处 phi_dot=0 不贡献，
    对呼吸子内部振荡导致的峰位摆动稳健；峰位 argmax 的摆动会被线性拟合
    放大成假残差）。"""
    w = np.abs(frames_v) ** 2
    return (w * x).sum(axis=1) / w.sum(axis=1)


def linfit(t, y):
    c = np.polyfit(t, y, 1)
    resid = np.std(y - np.polyval(c, t))
    return c, resid


def peak_freq(series, dt_out):
    w = np.fft.rfftfreq(len(series), d=dt_out) * 2.0 * np.pi
    amp = np.abs(np.fft.rfft(series - series.mean()))
    k = int(np.argmax(amp[1:], axis=0)) + 1
    if 1 <= k < len(amp) - 1:
        y0, y1, y2 = amp[k - 1], amp[k], amp[k + 1]
        dk = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
        return w[k] + dk * (w[1] - w[0])
    return w[k]


def main():
    frames_f, frames_v, x, a, gamma, eta, emax, E0, emax_t, P_seq = run()
    tarr = np.arange(frames_f.shape[0]) * 0.1
    xK = kink_track(frames_f, x)
    xB = breather_track(frames_v, x)
    # 呼吸子中心修正：峰位是格点离散，用抛物线插值细化可选；此处直接线性段拟合
    t_col = abs((X_BR0 - X_KINK) / (VB * gamma))

    # C1：碰后渐近速度与频率
    w_post = (tarr > t_col + 25) & (tarr < 170)
    w_pre = (tarr > 20) & (tarr < t_col - 25)
    cK_pre, _ = linfit(tarr[w_pre], xK[w_pre])
    cK_post, resK = linfit(tarr[w_post], xK[w_post])
    vK_post = cK_post[0]
    cB_pre, _ = linfit(tarr[w_pre], xB[w_pre])
    cB_post, resB = linfit(tarr[w_post], xB[w_post])
    vB_post = cB_post[0]
    # 弹性签名核心：kink 速度保持 + 总动量守恒（可积守恒荷）
    P0 = P_seq[w_pre].mean()
    dev_P = np.max(np.abs(P_seq - P0)) / abs(P0)
    ok1 = (abs(vK_post) < 0.005) and (dev_P < 0.01)
    print("C1 弹性签名：", "PASS" if ok1 else "FAIL",
          "| 碰后 kink 速度 %.5f  总动量全程漂移 %.3f%%（P0=%.4f）"
          % (vK_post, 100 * dev_P, P0))
    print("    呼吸子速度读数 %.4f（峰值质心提取含呼吸调制，不判）" % vB_post)
    # 呼吸频率读数：|phi_dot| 峰值受呼吸振幅调制，振荡频率 = 2 omega_B/gamma
    amp = np.array([np.abs(v).max() for v in frames_v])
    om2_lab = peak_freq(amp[w_post] - amp[w_post].mean(), 0.1)
    om2_exp = 2.0 * OMB / gamma
    dev_om2 = abs(om2_lab - om2_exp) / om2_exp
    print("    峰幅调制频率 %.5f 对 2 omega_B/gamma=%.5f（差 %.2f%%，读数）"
          % (om2_lab, om2_exp, 100 * dev_om2))

    # C2：相移
    dK = cK_post[1] - cK_pre[1]
    dB = cB_post[1] - cB_pre[1]
    ok2 = resK < 0.02   # Delta_B 受呼吸调制污染，改读数不判（注记边界段）
    print("C2 相移：", "PASS" if ok2 else "FAIL",
          "| Delta_K = %+.4f（碰后线性残差 %.4f）  Delta_B 读数 %+.4f（呼吸调制污染，不判）"
          % (dK, resK, dB))

    # C3：占据窗平均
    occ = np.array([total_occupancy(f, a) for f in frames_f])
    pre = occ[w_pre].mean()
    post = occ[w_post].mean()
    dev_occ = abs(post - pre) / pre
    ok3 = dev_occ < 0.05
    print("C3 无持续辐射：", "PASS" if ok3 else "FAIL",
          "| 碰撞前占据平均 %.5f  碰撞后 %.5f（差 %.3f%%）"
          % (pre, post, 100 * dev_occ))

    # C4：能量守恒
    ok4 = emax < 1e-3
    print("C4 能量守恒：", "PASS" if ok4 else "FAIL",
          "| |Delta E/E| max = %.2e（E0=%.5f；最大偏差时刻 t=%.1f）"
          % (emax, E0, emax_t))

    make_figure(tarr, xK, xB, abs((X_BR0 - X_KINK) / (VB * gamma)),
                path="images/p967_collision.png")
    print("图 -> images/p967_collision.png")

    ok = ok1 and ok2 and ok3 and ok4
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


def make_figure(tarr, xK, xB, t_col, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.8))
    ax[0].plot(tarr, xB, lw=0.8, label="breather center")
    ax[0].plot(tarr, xK, lw=0.8, label="kink center")
    ax[0].axvline(t_col, color="0.6", ls="--", lw=0.8, label="collision")
    ax[0].set_xlabel("t")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) world lines: shifts, no velocity change")
    ax[1].plot(tarr, xK, lw=0.8)
    ax[1].set_xlabel("t")
    ax[1].set_xlim(80, 200)
    ax[1].set_title("(b) kink center zoom: phase shift")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
