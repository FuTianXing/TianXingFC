#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1096_dyn_apparatus.py：动源波器械的解析标定（判据 M1 至 M3，第 1096 号）

背景：
第 1092 号在算符层面定死了振幅约定——动态方程下收缩像须乘 γ²：
    θ_a(x,y,t) = γ²·θ0(γ(x−vt), y)，□θ_a ≡ ∂t²θ_a − ∇²θ_a = 4πκρ_dust。
第 1077 号裁决取动态方程恢复三维协变，重做核验列为阶段 2 余项。
重做之前须先答一个问题：**离散时域器械能不能表达这个解**。若不能，重做读出的
残差会混入器械自身的缺陷（第 883 号「合成平流 CFL 违反」即此类教训）。

本轮因此不跑未知问题，跑已知解析解：
    M1  二阶收敛：误差随格距按 h² 下降（多档扫描，判斜率为 2）
    M2  振幅敏感（恒真腿）：同一数值解对错误候选（A=1）的偏差不随分辨率下降，
        稳定在 v² 量级——证明判据对振幅取错是敏感的，M1 不是恒真
    M3  阻尼（报告级）：解开阻尼后残差由阻尼项主导，量级随阻尼系数线性

装置：2+1 维（x 纵向 + y 横向），二阶中心差分，周期边界，c=1，κ=1。
初值取解析解在 t=0 与 t=dt 的精确值（避免初值误差污染收敛阶读数）。
"""

import numpy as np

FOUR_PI_K = 4.0 * np.pi
SIGMA = 2.0


def theta0(xi, y, s=SIGMA):
    return np.exp(-(xi ** 2 + y ** 2) / (2.0 * s ** 2))


def lap_theta0(xi, y, s=SIGMA):
    """∂ξ²θ0 + ∂y²θ0，解析式。"""
    s2 = s ** 2
    u = np.exp(-(xi ** 2 + y ** 2) / (2.0 * s2))
    return ((xi ** 2 - s2) + (y ** 2 - s2)) / s2 ** 2 * u


def rho0(xi, y, s=SIGMA):
    """静止系源：−∇'²θ0 / (4πκ)。"""
    return -lap_theta0(xi, y, s) / FOUR_PI_K


def analytic(x, y, t, v, s=SIGMA, amp=None):
    g = 1.0 / np.sqrt(1.0 - v * v)
    A = g ** 2 if amp is None else amp
    return A * theta0(g * (x - v * t), y, s)


def run(N, L, v, T, damp=0.0, s=SIGMA, cfl=0.4):
    h = L / N
    dt = cfl * h
    nsteps = int(round(T / dt))
    dt = T / nsteps

    xs = -L / 2 + (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    g = 1.0 / np.sqrt(1.0 - v * v)

    def src(t):
        return FOUR_PI_K * g ** 2 * rho0(g * (X - v * t), Y, s)

    def lap(f):
        # 周期二阶中心差分
        return ((np.roll(f, 1, 0) - 2 * f + np.roll(f, -1, 0)) +
                (np.roll(f, 1, 1) - 2 * f + np.roll(f, -1, 1))) / h ** 2

    th_prev = analytic(X, Y, 0.0, v, s)
    th_cur = analytic(X, Y, dt, v, s)

    if damp == 0.0:
        for n in range(1, nsteps):
            t = n * dt
            th_next = 2 * th_cur - th_prev + dt ** 2 * (lap(th_cur) + src(t))
            th_prev, th_cur = th_cur, th_next
    else:
        a = 1.0 / (1.0 + 0.5 * damp * dt)
        b = 1.0 - 0.5 * damp * dt
        for n in range(1, nsteps):
            t = n * dt
            th_next = a * (2 * th_cur - b * th_prev + dt ** 2 * (lap(th_cur) + src(t)))
            th_prev, th_cur = th_cur, th_next

    return X, Y, th_cur


def relerr(num, ref):
    d = np.max(np.abs(ref))
    return np.max(np.abs(num - ref)) / d if d > 0 else np.max(np.abs(num - ref))


def main():
    L, T = 48.0, 8.0
    Ns = [96, 144, 192, 288]
    vs = [0.2, 0.3, 0.5]
    print('=== 第 1096 号：动源波器械的解析标定 ===')
    print('L=%.1f  T=%.2f  σ=%.1f  c=1\n' % (L, T, SIGMA))

    all_slopes, all_m2 = [], []
    store = {}
    for v in vs:
        print('--- v=%.2f ---' % v)
        g2 = 1.0 / (1.0 - v * v)
        tgt = g2 - 1.0          # A=1 候选与真解的渐近偏差（归一后）
        errs, errs_wrong, hs = [], [], []
        for N in Ns:
            X, Y, num = run(N, L, v, T)
            e_ok = relerr(num, analytic(X, Y, T, v))
            e_bad = relerr(num, analytic(X, Y, T, v, amp=1.0))
            h = L / N
            hs.append(h); errs.append(e_ok); errs_wrong.append(e_bad)
            print('  N=%3d  h=%.4f  对 A=γ² 误差 %.3e   对 A=1 误差 %.3e'
                  % (N, h, e_ok, e_bad))
        slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
        slope_bad = np.polyfit(np.log(hs), np.log(errs_wrong), 1)[0]
        floor = errs_wrong[-1]
        # 判据力：错误候选的误差不按 h 收敛（斜率近零），且落在 γ²−1 附近
        m2 = (abs(slope_bad) < 0.5) and (abs(floor - tgt) < 0.05 * tgt)
        all_slopes.append(slope); all_m2.append(m2)
        store[v] = (hs, errs, errs_wrong)
        print('  斜率 %.3f %s | 对 A=1：末档 %.4f（γ²−1=%.4f，v²=%.4f）'
              '斜率 %.3f %s\n'
              % (slope, 'PASS' if 1.7 <= slope <= 2.3 else 'FAIL',
                 floor, tgt, v * v, slope_bad, 'PASS' if m2 else 'FAIL'))

    m1_all = all(1.7 <= s <= 2.3 for s in all_slopes)
    m2_all = all(all_m2)
    print('M1 三档速度收敛阶均在 [1.7, 2.3]：%s' % ('PASS' if m1_all else 'FAIL'))
    print('M2 三档速度振幅敏感均成立：%s\n' % ('PASS' if m2_all else 'FAIL'))

    print('M3 阻尼（报告级，v=0.3，N=192）')
    for damp in [0.0, 0.05, 0.2]:
        X, Y, num = run(192, L, 0.3, T, damp=damp)
        e = relerr(num, analytic(X, Y, T, 0.3))
        print('  γ_d=%.2f  对 A=γ² 的误差 %.3e' % (damp, e))

    print('\n=== 结论 ===')
    ok = m1_all and m2_all
    print('器械标定：%s' % ('通过' if ok else '未通过'))

    make_figure(store, vs)


def make_figure(store, vs):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        print('（未出图：%s）' % exc)
        return

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for v in vs:
        hs, errs, errs_wrong = store[v]
        ax[0].loglog(hs, errs, 'o-', label='v=%.1f，A=γ²' % v)
        ax[0].loglog(hs, errs_wrong, 's--', alpha=.55, label='v=%.1f，A=1' % v)
    ref = np.array(store[vs[0]][1])
    hs0 = np.array(store[vs[0]][0])
    ax[0].loglog(hs0, ref[0] * (hs0 / hs0[0]) ** 2, 'k:', lw=1, label=r'$\propto h^2$')
    ax[0].set_xlabel('h'); ax[0].set_ylabel('最大相对误差')
    ax[0].set_title('器械对两类候选的误差')
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3, which='both')

    ds = [0.0, 0.05, 0.2]
    es = []
    for damp in ds:
        X, Y, num = run(192, 48.0, 0.3, 8.0, damp=damp)
        es.append(relerr(num, analytic(X, Y, 8.0, 0.3)))
    ax[1].plot(ds, es, 'o-')
    ax[1].set_xlabel(r'阻尼系数 $\gamma_d$'); ax[1].set_ylabel('最大相对误差')
    ax[1].set_title('阻尼项引入的残差（v=0.3，N=192）')
    ax[1].grid(alpha=.3)

    fig.tight_layout()
    out = 'images/p1096_dyn_apparatus.png'
    fig.savefig(out, dpi=140)
    print('图已出：%s' % out)


if __name__ == '__main__':
    main()
