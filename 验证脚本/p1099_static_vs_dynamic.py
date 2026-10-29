#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1099_static_vs_dynamic.py：静态截断与动态解的收敛性对照（判据 N1 至 N4，第 1099 号）

背景：
第 1077 号在三维静态泊松内测得「收缩像恒等式」失效，读数为 v=0.3 时 θ_max 的 5.85%，
并裁定改取动态场方程恢复协变。第 1092 号定死动态振幅为 A=γ²，第 1096 号标定二阶
格式可按 h² 表达该解。本条交付重做核验的本体：

若 5.85% 确是**静态截断**（丢掉 ∂t²）的误差，则它有两个可检验特征：
    其一，它是模型误差而非离散误差，故**不随分辨率下降**；
    其二，同一源改用动态方程求解后，误差应回到离散误差量级并按 h² 下降。

判据组：
  N1  静态残差不随 N 收敛：三档 N 上对收缩像的相对残差斜率 |slope| < 0.3
  N2  动态残差按 h² 收敛：同三档 N 上斜率 ∈ [1.7, 2.3]
  N3  同分辨率对照：静态残差 / 动态残差 > 10（最大 N 档）
  N4  恒真对照（一维）：去掉横向维度后静态残差降到离散地板，说明失效源于横向项
      ——复现第 885 号的一维精确，并锁死「失效来自 ∂⊥²」这一归因

装置：2+1 维（x 纵向、y 横向）或一维（N4），周期边界，c=1，κ=1。
静态解用 FFT 泊松（谱精度，残差只反映模型误差，不掺离散误差）。
动态解沿用第 1096 号的二阶格式与精确初值。
"""

import numpy as np

FOUR_PI_K = 4.0 * np.pi
SIGMA = 2.0
L, T, V = 48.0, 8.0, 0.3


def theta0(xi, y, s=SIGMA):
    return np.exp(-(xi ** 2 + y ** 2) / (2.0 * s ** 2))


def lap_theta0(xi, y, s=SIGMA):
    s2 = s ** 2
    u = np.exp(-(xi ** 2 + y ** 2) / (2.0 * s2))
    return ((xi ** 2 - s2) + (y ** 2 - s2)) / s2 ** 2 * u


def rho0(xi, y, s=SIGMA):
    return -lap_theta0(xi, y, s) / FOUR_PI_K


def contraction(x, y, t, v, s=SIGMA, amp=None):
    g = 1.0 / np.sqrt(1.0 - v * v)
    A = g ** 2 if amp is None else amp
    return A * theta0(g * (x - v * t), y, s)


def relerr(num, ref):
    d = np.max(np.abs(ref))
    return np.max(np.abs(num - ref)) / d


def grid(N, L):
    xs = -L / 2 + (np.arange(N) + 0.5) * (L / N)
    return np.meshgrid(xs, xs, indexing='ij')


def static_solve(N, v, t=T, s=SIGMA, pad=4):
    """2D 静态泊松：∇²θ = −4πκρ_dust，谱解法。

    泊松格林函数是长程的（2D 为对数型），周期边界会叠一个二次项污染读数。
    故在大域 pad*L 上求解再截取中心 L 区，逼近自由边界。
    动态解无须此举：波场局域、域外尾巴远低于舍入。
    """
    M = N * pad
    Xp, Yp = grid(M, L * pad)
    g = 1.0 / np.sqrt(1.0 - v * v)
    src = FOUR_PI_K * g ** 2 * rho0(g * (Xp - v * t), Yp, s)
    k = 2 * np.pi * np.fft.fftfreq(M, d=L * pad / M)
    KX, KY = np.meshgrid(k, k, indexing='ij')
    k2 = KX ** 2 + KY ** 2
    k2[0, 0] = 1.0
    th = np.real(np.fft.ifft2(np.fft.fft2(-src) / (-k2)))
    th -= th.mean()
    lo = (M - N) // 2
    X, Y = grid(N, L)
    return X, Y, th[lo:lo + N, lo:lo + N]


def static_solve_1d(N, v, t=T, s=SIGMA, hfine=0.005, half=100.0):
    """一维静态泊松，零空间两次梯形积分（避开周期格林函数的二次污染）。

    θ'' = −src，两端 θ'→0、θ→0；源零均值，故两次累积积分即得自由解。
    积分网格独立于出示网格：细网格 h=0.005（σ 的 1/400），误差 O(h²)。
    """
    xp = np.arange(-half, half + hfine * 0.5, hfine)
    g = 1.0 / np.sqrt(1.0 - v * v)
    xi_p = g * (xp - v * t)
    src = -(xi_p ** 2 / s ** 4 - 1.0 / s ** 2) * np.exp(-xi_p ** 2 / (2 * s * s)) * g ** 2

    def cumtrapz(f, h):
        out = np.zeros_like(f)
        out[1:] = np.cumsum(0.5 * (f[:-1] + f[1:]) * h)
        return out

    thp = cumtrapz(-src, hfine)        # θ'
    th = cumtrapz(thp, hfine)          # θ
    th -= th[-1]
    xs = -L / 2 + (np.arange(N) + 0.5) * (L / N)
    xi = g * (xs - v * t)
    return xs, np.interp(xs, xp, th), xi


def dyn_solve(N, v, t_end=T, s=SIGMA, cfl=0.4):
    """2D 动态波方程：∂t²θ − ∇²θ = 4πκρ_dust，二阶中心差分。"""
    h = L / N
    dt = cfl * h
    nsteps = int(round(t_end / dt))
    dt = t_end / nsteps
    X, Y = grid(N, L)
    g = 1.0 / np.sqrt(1.0 - v * v)

    def src(t):
        return FOUR_PI_K * g ** 2 * rho0(g * (X - v * t), Y, s)

    def lap(f):
        return ((np.roll(f, 1, 0) - 2 * f + np.roll(f, -1, 0)) +
                (np.roll(f, 1, 1) - 2 * f + np.roll(f, -1, 1))) / h ** 2

    prev = contraction(X, Y, 0.0, v, s)
    cur = contraction(X, Y, dt, v, s)
    for n in range(1, nsteps):
        nxt = 2 * cur - prev + dt ** 2 * (lap(cur) + src(n * dt))
        prev, cur = cur, nxt
    return X, Y, cur


def main():
    Ns = [96, 144, 192]
    print('=== 第 1099 号：静态截断 vs 动态解（二维，v=%.2f，T=%.2f）===' % (V, T))
    print('')
    print('三种比较分开报：静态解对 A=1 收缩像（复现 1077 的比较）、'
          '静态解对 A=γ²（对真解的截断误差）、动态解对 A=γ²。')
    print('')

    e1077, etrunc, edyn = [], [], []
    for N in Ns:
        X, Y, th_s = static_solve(N, V)
        ref1 = contraction(X, Y, T, V, amp=1.0)
        refg = contraction(X, Y, T, V)
        e1 = relerr(th_s, ref1)
        eg = relerr(th_s, refg)
        _, _, th_d = dyn_solve(N, V)
        ed = relerr(th_d, refg)
        e1077.append(e1); etrunc.append(eg); edyn.append(ed)
        print('  N=%3d  静态vsA=1 %.4e   静态vsA=γ² %.4e   动态vsA=γ² %.4e'
              % (N, e1, eg, ed))

    hs = [L / N for N in Ns]
    s1 = np.polyfit(np.log(hs), np.log(e1077), 1)[0]
    sg = np.polyfit(np.log(hs), np.log(etrunc), 1)[0]
    sd = np.polyfit(np.log(hs), np.log(edyn), 1)[0]
    print('')
    print('  N1 静态→A=1 斜率 %.3f（应近零，复现 1077 的模型误差性质）%s'
          % (s1, 'PASS' if abs(s1) < 0.3 else 'FAIL'))
    print('  N2 静态→A=γ² 斜率 %.3f（应近零，真截断误差）%s'
          % (sg, 'PASS' if abs(sg) < 0.3 else 'FAIL'))
    print('  N3 动态→A=γ² 斜率 %.3f（应近 2）%s'
          % (sd, 'PASS' if 1.7 <= sd <= 2.3 else 'FAIL'))
    ratio = etrunc[-1] / edyn[-1]
    print('  N4 末档 静态/动态 = %.1f（应 > 10）%s'
          % (ratio, 'PASS' if ratio > 10 else 'FAIL'))

    print('')
    print('  N5 一维对照')
    g2 = 1.0 / (1.0 - V * V)
    for N in [96, 192]:
        xs, th_s, xi = static_solve_1d(N, V)
        refA1 = np.exp(-xi ** 2 / (2 * SIGMA ** 2))
        refg = g2 * refA1
        print('    N=%3d  静态vsA=1 %.3e（应趋零，复现 885）  静态vsA=γ² %.4f（归一后应=v²=%.4f）'
              % (N, relerr(th_s, refA1), relerr(th_s, refg), V * V))
    x1, t1, xi1 = static_solve_1d(192, V)
    e_a1 = relerr(t1, np.exp(-xi1 ** 2 / (2 * SIGMA ** 2)))
    e_g = relerr(t1, g2 * np.exp(-xi1 ** 2 / (2 * SIGMA ** 2)))
    ok5 = (e_a1 < 1e-3) and abs(e_g - V * V) < 0.05 * V * V
    print('    N5 %s：一维静态精确等于 θ0(γx)（885 成立），但该解与真解差 v²'
          '——静态截断在一维错的是振幅而非形状' % ('PASS' if ok5 else 'FAIL'))

    make_figure(Ns, etrunc, edyn)


def make_figure(Ns, est, edy):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        print('（未出图：%s）' % exc)
        return
    hs = [L / N for N in Ns]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax[0].loglog(hs, est, 's-', label='静态泊松（截断）')
    ax[0].loglog(hs, edy, 'o-', label='动态方程')
    ax[0].loglog(hs, np.array(edy)[0] * (np.array(hs) / hs[0]) ** 2, 'k:', lw=1,
                 label=r'$\propto h^2$')
    ax[0].set_xlabel('h'); ax[0].set_ylabel('对收缩像的最大相对残差')
    ax[0].set_title('静态截断不收敛，动态解按 $h^2$ 收敛')
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, which='both')

    X, Y, th_s = static_solve(192, V)
    ref = contraction(X, Y, T, V)
    _, _, th_d = dyn_solve(192, V)
    xx = np.linspace(-10, 10, 200)
    it = int(np.argmin(np.abs(X[:, 0])))
    ax[1].plot(xx, np.interp(xx, X[:, 0], ref[:, it]), 'k-', lw=2, label='收缩像（解析）')
    ax[1].plot(xx, np.interp(xx, X[:, 0], th_s[:, it]), 's--', label='静态泊松解')
    ax[1].plot(xx, np.interp(xx, X[:, 0], th_d[:, it]), 'o', ms=3, label='动态解')
    ax[1].set_xlabel('x'); ax[1].set_ylabel(r'$\theta$')
    ax[1].set_title('剖面对照（y=0 线，N=192）')
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout()
    out = 'images/p1099_static_vs_dynamic.png'
    fig.savefig(out, dpi=140)
    print('\n图已出：%s' % out)


if __name__ == '__main__':
    main()
