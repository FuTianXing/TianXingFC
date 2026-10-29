#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1112_damping_criterion.py：阻尼判据化——动态方程唯一破缺片段的量级收口（判据 P1 至 P4，第 1112 号）

背景：
第 1077 号裁决段与《元相子理论的时空观》「线性动态半边」段明写：动态方程
    η^{μν}∂_μ∂_ν θ + (γ/c) u^μ ∂_μ θ = (4πG/c²) ρ
中破坏洛伦兹协变的片段只有阻尼项一处，观测上界 γ ≤ 1.04×10⁻¹⁶ 每秒（候选率阶梯唯一
候选为膨胀落位率 3H₀）。第 1077 号注记遗留待检预测：「无阻尼极限下残差降到采样地板
量级、阻尼致残差在 10⁻¹⁶ 量级」。第 1096 号 M3 只做了报告级（三档 γ_d 的方向与量级）。
本条把该预测升为正式判据：装置用第 1101 号三维带源动态（N=144 主档），阻尼格式沿用
第 1096 号的中点系数（a = 1/(1+γ_d·dt/2)，b = 1−γ_d·dt/2，二阶精度）。

判据量（首版 ε(γ_d)−ε(0) 两个 max 在不同位置取值、读数干涉，改为场差）：
    Δ场(γ_d; N) = max|θ_num(γ_d) − θ_num(0)| / max|收缩像|
  格式线性，同 N 同初值路径下 Δ场 是纯阻尼效应场（离散共同项相消），N 收敛到模型层。

判据组：
  P1  地板恢复：γ_d = 10⁻³（γ_d·t = 8×10⁻³）档 Δ场/ε(0) < 0.15
  P2  线性律：γ_d ∈ {0.0025, 0.005, 0.01, 0.02}（γ_d·t ≤ 0.16，线性区）四档，
      Δ场 对 γ_d 线性拟合 R² ≥ 0.999、斜率 k > 0；
      γ_d ∈ {0.05, 0.1}（γ_d·t = 0.4、0.8）作非线性显影延伸读数——首版四档
      {0.01..0.1} 的 R²=0.9908 正是 γ_d·t 超出线性区所致，控制参数是阻尼相角 γ_d·t
  P3  量纲桥：物理上界 γ_phys ≤ 1.04×10⁻¹⁶ /s 经时间标定 τ₀ 换算为模型阻尼率
      γ_d^obs = γ_phys·τ₀，阻尼致残差 k·γ_d^obs 对静态读数 5.85% 的比值，
      τ₀ ∈ {t_P = 5.39×10⁻⁴⁴ s, 1 s, 1 yr = 3.156×10⁷ s} 三档全部 < 10⁻⁷
      （1 s 档即 1077 预测「10⁻¹⁶ 量级」的原口径；t_P 档为体系时间格、1 yr 档为
      极端激进标定的两翼）
  P4  归因锁定：γ_d = 0.05 档 Δ场 在 N=96 与 N=144 两档比值 ∈ [0.8, 1.2]
      （阻尼效应场是模型层量，N 收敛），而 ε(0) 比值 < 0.6（离散层按 h² 收敛）

冒烟检查（SM1 至 SM3）：
  SM1  阻尼格式退化：damp=0 走无阻尼分支，粗档对收缩像误差为 h² 离散量级
  SM2  欠阻尼模解析解：无源 k_min 模（γ_d=0.05）终态对解析解 relerr < 0.05，
       同时锁衰减率 γ_d/2 与频率 ω'——与总纲「本征衰减率 γ/2」口径直接对接；
       初值取均值零纯模（防零模 e^{-γ_d t} 污染），解析解含空间因子
  SM3  稳定性：γ_d = 0.2 档（延伸档外）演化无发散、峰值有限
装置：第 1101 号三维解析高斯尘云（σ=2、κ=1、L=48、T=8、v=0.3、c=1），周期边界。
"""

import numpy as np

FOUR_PI_K = 4.0 * np.pi
SIGMA = 2.0
L, T, V = 48.0, 8.0, 0.3
GAMMA_PHYS = 1.04e-16          # 观测上界，每秒（时空观「线性动态半边」段）
EPS_STATIC = 0.0585            # 1077 号三维静态读数（比较基准，原口径）
TAU_P = 5.39e-44               # 普朗克时间，秒
TAU_YR = 3.156e7               # 一年，秒


def theta0(xi, y, z, s=SIGMA):
    return np.exp(-(xi ** 2 + y ** 2 + z ** 2) / (2.0 * s ** 2))


def rho0(xi, y, z, s=SIGMA):
    s2 = s ** 2
    u = np.exp(-(xi ** 2 + y ** 2 + z ** 2) / (2.0 * s2))
    lap = ((xi ** 2 - s2) + (y ** 2 - s2) + (z ** 2 - s2)) / s2 ** 2 * u
    return -lap / FOUR_PI_K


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
    return np.meshgrid(xs, xs, xs, indexing='ij')


def run_damp3(N, v, t_end=T, damp=0.0, s=SIGMA, cfl=0.4, src_on=True, field0=None):
    """三维带阻尼动态波方程，二阶格式（1096 中点系数升维）。

    damp=0 走无阻尼分支（与 1101 同款，保证地板读数一致）；
    damp>0 用 a = 1/(1+γ_d·dt/2)、b = 1−γ_d·dt/2 的中点隐式系数。
    field0 传入时复用其网格与初值缓存（返回场与初值网格严格同路径）。
    """
    h = L / N
    dt = cfl * h
    nsteps = int(round(t_end / dt))
    dt = t_end / nsteps
    X, Y, Z = grid3(N, L) if field0 is None else field0
    g = gamma_of(v)

    def src(t):
        return FOUR_PI_K * g ** 2 * rho0(g * (X - v * t), Y, Z, s) if src_on else 0.0

    def lap(f):
        return ((np.roll(f, 1, 0) - 2 * f + np.roll(f, -1, 0)) +
                (np.roll(f, 1, 1) - 2 * f + np.roll(f, -1, 1)) +
                (np.roll(f, 1, 2) - 2 * f + np.roll(f, -1, 2))) / h ** 2

    prev = contraction(X, Y, Z, 0.0, v, s)
    cur = contraction(X, Y, Z, dt, v, s)
    if damp == 0.0:
        for n in range(1, nsteps):
            nxt = 2 * cur - prev + dt ** 2 * (lap(cur) + src(n * dt))
            prev, cur = cur, nxt
    else:
        a = 1.0 / (1.0 + 0.5 * damp * dt)
        b = 1.0 - 0.5 * damp * dt
        for n in range(1, nsteps):
            nxt = a * (2 * cur - b * prev + dt ** 2 * (lap(cur) + src(n * dt)))
            prev, cur = cur, nxt
    return (X, Y, Z), cur


def smoke():
    print('=== 冒烟检查 SM1 至 SM3 ===')
    ok = True

    # SM1 damp=0 分支退化：粗档对收缩像误差为 h² 离散量级
    g3, th = run_damp3(48, V, t_end=2 * T / 8, damp=0.0)
    e1 = relerr(th, contraction(g3[0], g3[1], g3[2], 2 * T / 8, V))
    gate1 = 0.0 < e1 < 0.3
    print('  SM1 damp=0粗档对收缩像  %.3e（应>0且<0.3，h²离散量级）%s'
          % (e1, 'PASS' if gate1 else 'FAIL'))
    ok &= gate1

    # SM2 本征衰减率：无源欠阻尼 k_min 模终态对解析解（含空间因子）
    N = 64
    damp = 0.05
    h = L / N
    dt = 0.4 * h
    nsteps = int(20.0 / dt)
    dt = 20.0 / nsteps
    xs = -L / 2 + (np.arange(N) + 0.5) * h
    Z1 = xs[None, None, :]
    prev = 0.01 * np.cos(2 * np.pi * Z1 / L)  # 均值零纯模：防零模 e^{-γ_d t} 污染
    cur = prev.copy()

    def lap(f):
        return ((np.roll(f, 1, 0) - 2 * f + np.roll(f, -1, 0)) +
                (np.roll(f, 1, 1) - 2 * f + np.roll(f, -1, 1)) +
                (np.roll(f, 1, 2) - 2 * f + np.roll(f, -1, 2))) / h ** 2

    a = 1.0 / (1.0 + 0.5 * damp * dt)
    b = 1.0 - 0.5 * damp * dt
    t_end2 = 20.0
    for n in range(1, nsteps + 1):
        nxt = a * (2 * cur - b * prev + dt ** 2 * lap(cur))
        prev, cur = cur, nxt
    w0 = 2 * np.pi / L
    wp = np.sqrt(w0 ** 2 - damp ** 2 / 4.0)
    th_exact = 0.01 * np.exp(-damp * t_end2 / 2.0) * (
        np.cos(wp * t_end2) + damp / (2.0 * wp) * np.sin(wp * t_end2)) \
        * np.cos(2 * np.pi * Z1 / L)
    e2 = relerr(cur, th_exact)
    gate2 = e2 < 0.05
    print('  SM2 欠阻尼模对解析解  relerr=%.3e（应<0.05，锁γ_d/2与ω\'）%s'
          % (e2, 'PASS' if gate2 else 'FAIL'))
    ok &= gate2

    # SM3 大档稳定性（γ_d=0.2，延伸档外）
    _, th3 = run_damp3(48, V, t_end=T, damp=0.2)
    finite = np.all(np.isfinite(th3))
    pk = float(np.max(np.abs(th3)))
    gate3 = finite and pk < 10.0
    print('  SM3 γ_d=0.2稳定性  峰值 %.3f 有限（应<10）%s'
          % (pk, 'PASS' if gate3 else 'FAIL'))
    ok &= gate3

    print('  冒烟 %s\n' % ('全部 PASS' if ok else '存在 FAIL，停止判据循环'))
    return ok


def main():
    if not smoke():
        return
    print('=== 第 1112 号：阻尼判据化（三维带源，v=%.2f，T=%.2f）===' % (V, T))
    print('')

    Nmain = 144
    ref_max = None
    fields = {}

    def dfield(N, d, cache={}):
        """Δ场 = max|θ(γ_d) − θ(0)| / max|收缩像|，同 N 同路径。"""
        if N not in cache:
            g3, th0 = run_damp3(N, V, damp=0.0)
            ref = contraction(g3[0], g3[1], g3[2], T, V)
            cache[N] = (g3, th0, ref, float(np.max(np.abs(ref))),
                        relerr(th0, ref))
        g3, th0, ref, rmax, e0 = cache[N]
        _, thd = run_damp3(N, V, damp=d, field0=g3)
        return float(np.max(np.abs(thd - th0))) / rmax, e0

    ds_main = [0.0025, 0.005, 0.01, 0.02]
    dfs, e0144 = [], None
    for d in ds_main:
        df_, e0144 = dfield(Nmain, d)
        dfs.append(df_)
        print('  N=%d  γ_d=%.4g  Δ场=%.4e' % (Nmain, d, df_))
    ds_ext = [0.05, 0.1]
    dfs_ext = []
    for d in ds_ext:
        df_, _ = dfield(Nmain, d)
        dfs_ext.append(df_)
        print('  N=%d  γ_d=%.4g  Δ场=%.4e（延伸档，非线性显影）' % (Nmain, d, df_))

    # P1 地板恢复（γ_d·t = 8e-3）
    df1, e0144 = dfield(Nmain, 1e-3)
    p1 = df1 / e0144
    print('')
    print('  P1 地板恢复  Δ场(10⁻³)=%.3e  /ε(0)=%.3f（应<0.15）%s'
          % (df1, p1, 'PASS' if p1 < 0.15 else 'FAIL'))

    # P2 线性律（线性区四档，γ_d·t ≤ 0.16）
    c2 = np.polyfit(ds_main, dfs, 1)
    res = np.array(dfs) - np.polyval(c2, np.array(ds_main))
    r2 = 1.0 - res.dot(res) / (np.array(dfs) - np.mean(dfs)).dot(np.array(dfs) - np.mean(dfs))
    k = c2[0]
    print('  P2 线性律  斜率 k=%.4f  截距 %.2e  R²=%.6f（应>=0.999且k>0）%s'
          % (k, c2[1], r2, 'PASS' if r2 >= 0.999 and k > 0 else 'FAIL'))
    print('    非线性显影：γ_d·t=0.4 实测/线性外推=%.2f，γ_d·t=0.8 实测/线性外推=%.2f'
          % (dfs_ext[0] / (k * 0.05), dfs_ext[1] / (k * 0.1)))

    # P3 量纲桥
    print('  P3 量纲桥（γ_phys=%.2e /s，对静态读数 %.4f）' % (GAMMA_PHYS, EPS_STATIC))
    p3_all = True
    for name, tau in [('t_P', TAU_P), ('1s', 1.0), ('1yr', TAU_YR)]:
        gd = GAMMA_PHYS * tau
        eps_d = k * gd
        ratio = eps_d / EPS_STATIC
        dec = np.log10(EPS_STATIC / eps_d) if eps_d > 0 else np.inf
        ok3 = ratio < 1e-7
        p3_all &= ok3
        print('    τ₀=%-6s γ_d^obs=%.3e  阻尼致残差=%.3e  比静态=%.2e（小%.1f个量级）%s'
              % (name, gd, eps_d, ratio, dec, 'PASS' if ok3 else 'FAIL'))

    # P4 归因锁定（γ_d=0.05 的 Δ场 两档 N）
    print('  P4 归因锁定（γ_d=0.05 的 Δ场）')
    df96, e0_96 = dfield(96, 0.05)
    df144, _ = dfield(Nmain, 0.05)
    ratio_df = df96 / df144
    ratio_e0 = e0144 / e0_96
    ok4 = 0.8 <= ratio_df <= 1.2 and ratio_e0 < 0.6
    print('    N=96:  ε(0)=%.4e  Δ场=%.4e' % (e0_96, df96))
    print('    N=144: ε(0)=%.4e  Δ场=%.4e' % (e0144, df144))
    print('    Δ场 比（96/144）=%.3f（应∈[0.8,1.2]，模型层收敛）  ε(0) 比=%.3f（应<0.6，离散层收敛）%s'
          % (ratio_df, ratio_e0, 'PASS' if ok4 else 'FAIL'))

    print('')
    print('判据汇总：P1 %s  P2 %s  P3 %s  P4 %s' % (
        'PASS' if p1 < 0.15 else 'FAIL',
        'PASS' if r2 >= 0.999 and k > 0 else 'FAIL',
        'PASS' if p3_all else 'FAIL',
        'PASS' if ok4 else 'FAIL'))

    make_figure(ds_main, dfs, ds_ext, dfs_ext, k, r2)


def make_figure(ds_main, dfs, ds_ext, dfs_ext, k, r2):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception as exc:
        print('（未出图：%s）' % exc)
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax[0].plot(ds_main, dfs, 'o', label='线性区四档（γd·t ≤ 0.16）')
    allds = list(ds_main) + list(ds_ext)
    allfs = list(dfs) + list(dfs_ext)
    ax[0].plot(ds_ext, dfs_ext, 's', color='C3', label='非线性显影（γd·t = 0.4, 0.8）')
    xs = np.linspace(0, 0.11, 20)
    ax[0].plot(xs, k * xs, 'k--', lw=1,
               label=r'线性拟合 $k=%.3f$, $R^2=%.5f$' % (k, r2))
    for d, f in zip(allds, allfs):
        ax[0].annotate('%.4g' % d, (d, f), textcoords='offset points',
                       xytext=(4, 4), fontsize=7)
    ax[0].set_xlabel(r'阻尼率 $\gamma_d$（模型单位，$t=8$）')
    ax[0].set_ylabel(r'阻尼效应场 $\Delta$场')
    ax[0].set_title('线性区严格线性，阻尼相角超 1 显影二次项')
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)

    taus = np.array([TAU_P, 1.0, TAU_YR])
    ratios = k * GAMMA_PHYS * taus / EPS_STATIC
    names = ['$t_P$', '1 s', '1 yr']
    ax[1].loglog(taus, ratios, 's', color='C0')
    for x, y, nm in zip(taus, ratios, names):
        ax[1].annotate(nm, (x, y), textcoords='offset points', xytext=(6, -3), fontsize=9)
    ax[1].axhline(1e-7, color='C3', ls='--', lw=1, label='P3 门 $10^{-7}$')
    ax[1].axhline(1.0, color='gray', ls=':', lw=1, label='静态读数 5.85%（基准）')
    ax[1].set_xlabel(r'时间标定 $\tau_0$（秒）')
    ax[1].set_ylabel(r'物理上界阻尼致残差 / 5.85%')
    ax[1].set_title('量纲桥三档：物理上界下阻尼可忽略')
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, which='both')
    fig.tight_layout()
    out = 'images/p1112_damping_criterion.png'
    fig.savefig(out, dpi=140)
    print('\n图已出：%s' % out)


if __name__ == '__main__':
    main()
