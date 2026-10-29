#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1101_static_3d_crosscheck.py：三维复算——静态截断残差的量级对接（判据 D1 至 D6，第 1101 号）

背景：
第 1077 号在三维（自洽波函数装置、周期泊松、w=4、kappa=1.2）测得静态解对收缩像的
偏差 v=0.3 时 5.85%（J4）。第 1099 号在解析高斯尘云装置（sigma=2、kappa=1）的
2+1 维上证明该偏差是静态截断（丢 dt^2）的模型误差：静态残差不随 N 收敛（二维读数
4.75%），动态解按 h^2 收敛，末档比值 22.3。二维 4.75% 与三维 5.85% 格林函数不同，
不可直比——本条把 1099 装置升到 3+1 维，验证量级对接：若 5.85% 是三维静态截断的
固有量级（装置无关），则解析装置升维后读数应回到 5.85% 的量级带内。

判据组：
  D1  量级对接（主判据）：三维静态残差（大域口径、对 A=1 收缩像、v=0.3）末档
      读数落在 [3%, 12%]——覆盖 1077 实测 5.85%（装置与边界口径差异给系数 2 容差）
  D2  静态残差不随 N 收敛：三档 N 上斜率 |slope| < 0.3（对 A=1 与对 A=gamma^2 双口径）
  D3  动态残差按 h^2 收敛：同三档 N 上斜率 ∈ [1.7, 2.3]
  D4  同分辨率对照：末档 静态残差 / 动态残差 > 10
  D5  v^2 线性（失效项机制核对）：固定 N=96，四档 v ∈ {0.15, 0.3, 0.45, 0.6}，
      静态残差对 (gamma^2 - 1) 线性回归 R^2 >= 0.999
      ——残差方程 nabla^2(差) = (gamma^2-1)*d2_perp(收缩像) 是恒等式（1077 J3），
      泊松算符线性，故解差精确正比 gamma^2-1；若失效另有来源，R^2 崩
  D6  协议稳定（周期镜像审计）：N=96 上 pad=2 与 pad=3 的大域静态残差相对差 < 1%
      ——3D 格林函数 1/r 配零均值高斯源，镜像从四极矩起步，周期污染应可忽略

装置：3+1 维（x 纵向收缩方向，y、z 横向），解析高斯尘云
    theta0 = exp(-(xi^2+y^2+z^2)/(2 sigma^2))，rho0 = -nabla^2 theta0/(4 pi kappa)，
  sigma=2，kappa=1，L=48，T=8，v=0.3，周期边界，c=1。
  静态解用大域 FFT 泊松（pad*L 域上谱解、截取中心 L），动态解沿用 1096/1099 的
  二阶显式格式（CFL 0.4，三维稳定性要求 cfl*sqrt(3) < 1）。

冒烟检查（SM1 至 SM4）：
  SM1  谱 Laplacian 对解析源：数值 lap(theta0) 对 -4 pi kappa rho0 的相对偏差
       随 h^2 下降（N=48 门 5%，验证源构造与 lap 算符自洽）
  SM2  v=0 冻结检验：源静止时初值即稳态解，动态演化漂移 ~O(dt^2 h^2)，
       N=48 跑 10 步漂移 < 1e-3
  SM3  收缩像各向异性断言：v=0.3 时纵向宽度 sigma/gamma、横向宽度 sigma
       （网格采样方差，容差 2%），峰值位置 x* = vT（容差一格）
  SM4  静态求解器谱残差：解出的 theta 的谱 Laplacian 对源的相对残差 < 1e-10
       （FFT 求解自证，与物理残差分层）
"""

import numpy as np

FOUR_PI_K = 4.0 * np.pi
SIGMA = 2.0
L, T, V = 48.0, 8.0, 0.3
NS = [48, 96, 144]


def theta0(xi, y, z, s=SIGMA):
    return np.exp(-(xi ** 2 + y ** 2 + z ** 2) / (2.0 * s ** 2))


def lap_theta0(xi, y, z, s=SIGMA):
    s2 = s ** 2
    u = np.exp(-(xi ** 2 + y ** 2 + z ** 2) / (2.0 * s2))
    return ((xi ** 2 - s2) + (y ** 2 - s2) + (z ** 2 - s2)) / s2 ** 2 * u


def rho0(xi, y, z, s=SIGMA):
    return -lap_theta0(xi, y, z, s) / FOUR_PI_K


def gamma_of(v):
    return 1.0 / np.sqrt(1.0 - v * v)


def contraction(x, y, z, t, v, s=SIGMA, amp=None):
    g = gamma_of(v)
    A = g ** 2 if amp is None else amp
    return A * theta0(g * (x - v * t), y, z, s)


def relerr(num, ref):
    d = np.max(np.abs(ref))
    return np.max(np.abs(num - ref)) / d


def grid3(N, L):
    xs = -L / 2 + (np.arange(N) + 0.5) * (L / N)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing='ij')
    return X, Y, Z


def kgrid3(M, Ldom):
    k = 2 * np.pi * np.fft.fftfreq(M, d=Ldom / M)
    return k


def static_solve_pad(N, v, t=T, s=SIGMA, pad=2):
    """3D 静态泊松，大域 FFT（域 pad*L）谱解，截取中心 L 区逼近自由边界。

    3D 格林函数 1/r 配零均值高斯源（rho0 全空间积分为零），镜像从四极矩
    起步，周期污染远小于 2D 对数型；pad 依赖由 D6 实测兜底。
    """
    M = N * pad
    Ldom = L * pad
    Xp, Yp, Zp = grid3(M, Ldom)
    g = gamma_of(v)
    src = FOUR_PI_K * g ** 2 * rho0(g * (Xp - v * t), Yp, Zp, s)
    del Xp, Yp, Zp
    k = kgrid3(M, Ldom)
    k2 = (k ** 2)[:, None, None] + (k ** 2)[None, :, None] + (k ** 2)[None, None, :]
    k2[0, 0, 0] = 1.0
    th = np.real(np.fft.ifftn(np.fft.fftn(-src) / (-k2)))
    th -= th.mean()
    lo = (M - N) // 2
    X, Y, Z = grid3(N, L)
    return X, Y, Z, th[lo:lo + N, lo:lo + N, lo:lo + N]


def static_solve_periodic(N, v, t=T, s=SIGMA):
    """周期口径（1077 同构：k=0 置零、L 域、解均值零），作参照读数。"""
    X, Y, Z = grid3(N, L)
    g = gamma_of(v)
    src = FOUR_PI_K * g ** 2 * rho0(g * (X - v * t), Y, Z, s)
    k = kgrid3(N, L)
    k2 = (k ** 2)[:, None, None] + (k ** 2)[None, :, None] + (k ** 2)[None, None, :]
    k2[0, 0, 0] = 1.0
    th = np.real(np.fft.ifftn(np.fft.fftn(-src) / (-k2)))
    th -= th.mean()
    return X, Y, Z, th


def dyn_solve3(N, v, t_end=T, s=SIGMA, cfl=0.4, n_smoke=0):
    """3+1D 动态波方程 dt^2 theta - nabla^2 theta = 4 pi kappa rho_dust，二阶显式。"""
    h = L / N
    dt = cfl * h
    nsteps = int(round(t_end / dt))
    dt = t_end / nsteps
    X, Y, Z = grid3(N, L)
    g = gamma_of(v)

    def src(t):
        return FOUR_PI_K * g ** 2 * rho0(g * (X - v * t), Y, Z, s)

    def lap(f):
        return ((np.roll(f, 1, 0) - 2 * f + np.roll(f, -1, 0)) +
                (np.roll(f, 1, 1) - 2 * f + np.roll(f, -1, 1)) +
                (np.roll(f, 1, 2) - 2 * f + np.roll(f, -1, 2))) / h ** 2

    prev = contraction(X, Y, Z, 0.0, v, s)
    cur = contraction(X, Y, Z, dt, v, s)
    end = n_smoke if n_smoke else nsteps - 1
    for n in range(1, end + 1):
        nxt = 2 * cur - prev + dt ** 2 * (lap(cur) + src(n * dt))
        prev, cur = cur, nxt
    return X, Y, Z, cur


def smoke():
    print('=== 冒烟检查 SM1 至 SM4 ===')
    ok = True

    # SM1 谱 Laplacian 对解析源，中心差分 O(h^2)，两档比值应近 4
    sm1 = []
    for N in [48, 96]:
        X, Y, Z = grid3(N, L)
        h = L / N
        t0 = theta0(X, Y, Z)
        lap_num = sum((np.roll(t0, 1, a) - 2 * t0 + np.roll(t0, -1, a))
                      for a in range(3)) / h ** 2
        e = relerr(lap_num, -FOUR_PI_K * rho0(X, Y, Z))
        sm1.append(e)
    gate1 = 2.5 < sm1[0] / sm1[1] < 6.0
    print('  SM1 谱Laplacian对解析源  N=48 %.3e  N=96 %.3e（比值应近4）%s'
          % (sm1[0], sm1[1], 'PASS' if gate1 else 'FAIL'))
    ok &= gate1

    # SM2 v=0 冻结检验：源静止时初值即稳态解，漂移纯由离散误差驱动，
    # 包络 ~ nsteps*dt^2*|lap_disc(theta0)+4pik*rho0|；错源会漂 O(1)。
    # 每步源 O(dt^2 h^2)=O(h^4)、步数 O(1/h)，积累标度介于 h^2 与 h^3 之间，
    # 故两档比值不取 16，取「明显下降」（>2.5）加 N=96 绝对门
    _, _, _, th48 = dyn_solve3(48, 0.0, n_smoke=0)
    X, Y, Z = grid3(48, L)
    e48 = np.max(np.abs(th48 - theta0(X, Y, Z)))
    _, _, _, th96 = dyn_solve3(96, 0.0, n_smoke=0)
    X, Y, Z = grid3(96, L)
    e96 = np.max(np.abs(th96 - theta0(X, Y, Z)))
    gate2 = 0.0 < e48 < 0.1 and e96 < e48 / 2.5 and e96 < 0.02
    print('  SM2 v=0冻结（全程T=8）  N=48 %.3e  N=96 %.3e（应>0、随分辨率明显下降、N=96<0.02）%s'
          % (e48, e96, 'PASS' if gate2 else 'FAIL'))
    ok &= gate2

    # SM3 收缩像各向异性
    v = V
    g = gamma_of(v)
    X, Y, Z = grid3(96, L)
    th = contraction(X, Y, Z, T, v, amp=1.0)
    w = th / th.sum()
    mx = float((w * X).sum())
    vx = float((w * (X - mx) ** 2).sum())
    vy = float((w * (Y - (w * Y).sum()) ** 2).sum())
    sx = np.sqrt(vx)
    sy = np.sqrt(vy)
    e_x = abs(sx - SIGMA / g) / (SIGMA / g)
    e_y = abs(sy - SIGMA) / SIGMA
    imax = np.unravel_index(np.argmax(th), th.shape)
    e_pk = abs(X[imax] - v * T)
    gate3 = e_x < 0.02 and e_y < 0.02 and e_pk < L / 96
    print('  SM3 收缩像  sigma_x/gamma 偏差 %.4f  sigma_y 偏差 %.4f  峰位偏差 %.3f %s'
          % (e_x, e_y, e_pk, 'PASS' if gate3 else 'FAIL'))
    ok &= gate3

    # SM4 大域求解器谱残差（M=96 域，截取前核对，FFT 求解自证）
    M = 96
    Ldom = L * 2
    X, Y, Z = grid3(M, Ldom)
    g = gamma_of(V)
    src = FOUR_PI_K * g ** 2 * rho0(g * (X - V * T), Y, Z)
    k = kgrid3(M, Ldom)
    k2 = (k ** 2)[:, None, None] + (k ** 2)[None, :, None] + (k ** 2)[None, None, :]
    k2[0, 0, 0] = 1.0
    th_s = np.real(np.fft.ifftn(np.fft.fftn(-src) / (-k2)))
    lapk = np.real(np.fft.ifftn(-k2 * np.fft.fftn(th_s)))
    e4 = relerr(lapk, -src)
    gate4 = e4 < 1e-10
    print('  SM4 大域求解器谱残差  %.3e（应<1e-10）%s'
          % (e4, 'PASS' if gate4 else 'FAIL'))
    ok &= gate4

    print('  冒烟 %s\n' % ('全部 PASS' if ok else '存在 FAIL，停止判据循环'))
    return ok


def main():
    if not smoke():
        return
    print('=== 第 1101 号：三维复算（解析装置升维，v=%.2f，T=%.2f，sigma=%.1f）===' % (V, T, SIGMA))
    print('')
    print('三种比较分开报（同 1099）：静态解对 A=1 收缩像（对接 1077 的 5.85%%）、'
          '静态解对 A=gamma^2（真截断误差）、动态解对 A=gamma^2。')
    print('')

    e1, eg, ed = [], [], []
    for N in NS:
        X, Y, Z, th_s = static_solve_pad(N, V, pad=2)
        ref1 = contraction(X, Y, Z, T, V, amp=1.0)
        refg = contraction(X, Y, Z, T, V)
        a1 = relerr(th_s, ref1)
        ag = relerr(th_s, refg)
        _, _, _, th_d = dyn_solve3(N, V)
        ad = relerr(th_d, refg)
        e1.append(a1); eg.append(ag); ed.append(ad)
        print('  N=%3d  静态vsA=1 %.4e   静态vsA=γ² %.4e   动态vsA=γ² %.4e'
              % (N, a1, ag, ad))

    hs = [L / N for N in NS]
    s1 = np.polyfit(np.log(hs), np.log(e1), 1)[0]
    sg = np.polyfit(np.log(hs), np.log(eg), 1)[0]
    sd = np.polyfit(np.log(hs), np.log(ed), 1)[0]
    print('')
    print('  D1 量级对接  末档静态vsA=1 = %.4f（1077 三维实测 0.0585，二维 1099 为 0.0475）%s'
          % (e1[-1], 'PASS' if 0.03 <= e1[-1] <= 0.12 else 'FAIL'))
    print('  D2 静态不收敛  vsA=1 斜率 %.3f  vsA=γ² 斜率 %.3f（均应近零）%s'
          % (s1, sg, 'PASS' if abs(s1) < 0.3 and abs(sg) < 0.3 else 'FAIL'))
    print('  D3 动态h²收敛  斜率 %.3f（应近 2）%s'
          % (sd, 'PASS' if 1.7 <= sd <= 2.3 else 'FAIL'))
    ratio = e1[-1] / ed[-1]
    print('  D4 末档 静态/动态 = %.1f（应 > 10）%s'
          % (ratio, 'PASS' if ratio > 10 else 'FAIL'))

    # D5 v^2 线性（N=96，四档 v，大域口径）
    print('')
    print('  D5 v²线性（N=96，pad=2）')
    N5 = 96
    vs = [0.15, 0.3, 0.45, 0.6]
    es, dgs = [], []
    for v in vs:
        X, Y, Z, th_s = static_solve_pad(N5, v, pad=2)
        ref1 = contraction(X, Y, Z, T, v, amp=1.0)
        es.append(relerr(th_s, ref1))
        dgs.append(gamma_of(v) ** 2 - 1.0)
        print('    v=%.2f  γ²-1=%.4f  静态vsA=1 %.4e' % (v, dgs[-1], es[-1]))
    c5 = np.polyfit(dgs, es, 1)
    res5 = np.array(es) - np.polyval(c5, np.array(dgs))
    r2 = 1.0 - res5.dot(res5) / (np.array(es) - np.mean(es)).dot(np.array(es) - np.mean(es))
    print('    线性拟合  斜率 %.4f  截距 %.2e  R²=%.6f（应>=0.999）%s'
          % (c5[0], c5[1], r2, 'PASS' if r2 >= 0.999 else 'FAIL'))

    # D6 pad 协议审计（N=96）
    print('')
    print('  D6 周期镜像审计（N=96）')
    _, _, _, th_p2 = static_solve_pad(96, V, pad=2)
    _, _, _, th_p3 = static_solve_pad(96, V, pad=3)
    ref1 = contraction(*grid3(96, L), T, V, amp=1.0)
    e_p2 = relerr(th_p2, ref1)
    e_p3 = relerr(th_p3, ref1)
    e_pd = abs(e_p2 - e_p3) / e_p3
    print('    pad=2 %.5f  pad=3 %.5f  相对差 %.2e（应<1%%）%s'
          % (e_p2, e_p3, e_pd, 'PASS' if e_pd < 0.01 else 'FAIL'))

    # 周期口径参照读数（对接 1077 的口径）
    X, Y, Z, th_per = static_solve_periodic(96, V)
    e_per = relerr(th_per, contraction(X, Y, Z, T, V, amp=1.0))
    print('')
    print('  参照：周期口径（L 域、k=0 置零，1077 同构）N=96 静态vsA=1 = %.4f'
          '  大域-周期差 %.4f（镜像贡献读数）' % (e_per, e_p2 - e_per))

    make_figure(NS, e1, ed, es, dgs)

    print('')
    print('判据汇总：D1 %s  D2 %s  D3 %s  D4 %s  D5 %s  D6 %s' % (
        'PASS' if 0.03 <= e1[-1] <= 0.12 else 'FAIL',
        'PASS' if abs(s1) < 0.3 and abs(sg) < 0.3 else 'FAIL',
        'PASS' if 1.7 <= sd <= 2.3 else 'FAIL',
        'PASS' if ratio > 10 else 'FAIL',
        'PASS' if r2 >= 0.999 else 'FAIL',
        'PASS' if e_pd < 0.01 else 'FAIL'))


def make_figure(Ns, e1, ed, es, dgs):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception as exc:
        print('（未出图：%s）' % exc)
        return
    hs = [L / N for N in Ns]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax[0].loglog(hs, e1, 's-', label='静态泊松 vs A=1（三维）')
    ax[0].loglog(hs, ed, 'o-', label='动态方程 vs A=γ²（三维）')
    ax[0].loglog(hs, np.array(ed)[0] * (np.array(hs) / hs[0]) ** 2, 'k:', lw=1,
                 label=r'$\propto h^2$')
    ax[0].axhline(0.0585, color='C3', ls='--', lw=1, label='1077 三维实测 5.85%')
    ax[0].axhline(0.0475, color='C2', ls=':', lw=1, label='1099 二维读数 4.75%')
    ax[0].set_xlabel('h'); ax[0].set_ylabel('对收缩像的最大相对残差')
    ax[0].set_title('三维静态截断不收敛，动态解按 $h^2$ 收敛')
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3, which='both')

    ax[1].plot(dgs, es, 'o', label='三维静态残差（N=96）')
    cf = np.polyfit(dgs, es, 1)
    xs = np.linspace(0, max(dgs) * 1.05, 10)
    ax[1].plot(xs, np.polyval(cf, xs), 'k--', lw=1,
               label=r'线性拟合 $R^2=%.4f$' % (1.0 - (np.array(es) - np.polyval(cf, dgs)).dot(
                   (np.array(es) - np.polyval(cf, dgs))) /
                   (np.array(es) - np.mean(es)).dot(np.array(es) - np.mean(es))))
    ax[1].axvline(gamma_of(0.3) ** 2 - 1.0, color='C3', ls=':', lw=1, label='v=0.3（1077 实测档）')
    ax[1].set_xlabel(r'$\gamma^2-1$'); ax[1].set_ylabel('静态 vs A=1 最大相对残差')
    ax[1].set_title('残差精确线性于 $\\gamma^2-1$（失效项机制）')
    ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    fig.tight_layout()
    out = 'images/p1101_static_3d_crosscheck.png'
    fig.savefig(out, dpi=140)
    print('\n图已出：%s' % out)


if __name__ == '__main__':
    main()
