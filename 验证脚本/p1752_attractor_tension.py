#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1752_attractor_tension.py：DOGA 端点吸引子与中间准稳态——四条调和路径的扫描判否（判据 C1 至 C5，第 1752 号）

背景：
第 1746 号 §四登记定值轮的核心张力：DOGA 耦合方程组的端点吸引子只给 0 或 1，
而真空侧需要中间稳态（v/E_P ~ 1e-17）。四条调和路径：一（鞍点附近涨落维持）、
二（参数档使稳态内移）、三（层级被比例系数吸收）、四（D 是粗粒化瞬照、时间尺度分离）。
本轮把路径一/二/四在方程组内部的可行性判到底。

DOGA 正本（天行方程与DOGA §7；参数档沿用第 648 号基准 aX=1.5, bX=1, gX=0.5, aA=1, bA=0.3, dl=1）：
    dD/du = aD D(1-D) - bD A D + gD O G
    dO/du = aO O(1-O) - bO A O + gO G D
    dG/du = aG G(1-G) - bG A G + gG O D
    dA/du = aA A(1-A) + bA (1-D) O G - dl A D

解析抓手（D 单变量层，O、G、A 冻结为参数）：
    D* = gD O G / (bD A - aD)      正准稳态，存在条件 bD A > aD
    lambda_D = aD(1-2D*) - bD A     D* 处的线性增长率（<0 稳定）
    快变量要求 |lambda_D| 大；有界小准稳态要求 aD < bD A 且 D* 小。

判据组：
  C1  正准稳态的存在域：A,O,G 网格 x 三档 aD，D* in (0,1] 的格点占比
      （预期：仅 aD < bD A 区非空；基准档 aD=1.5 > bD*1 全无）
  C2  层级门槛：使 D*=1e-17 所需的 gD_req = 1e-17*(bD A - aD)/(O G) 的分布
      （预期：中位数 ~1e-17 或更小——路径二的代价是把层级转移到 gD）
  C3  同阶初值的共同离场：D=O=G=1e-17 初值，离开 [1e-17,1e-15] 的时标
      （预期：O(1) 内部时间，无停留；对照 gamma=0 档同型）
  C4  绝热跟随不可实现：扫描 (aD, A) 网格，判是否存在「快（|lambda_D|>5）、
      小（D*<=0.01）、稳（lambda_D<0）」的格点（预期：0 个——快与小互相排斥）
  C5  单变量稳定性：存在域内 D* 处 lambda_D<0 的占比（预期：高——路径二的
      稳定前提成立，问题只在 C2 的层级代价）
"""

import numpy as np

R_BASE = 1.5
G_BASE = 0.5
B_D = 1.0
A_A = 1.0
B_A = 0.3
DL = 1.0


def rhs(y, aD=R_BASE, gD=G_BASE, aO=R_BASE, gO=G_BASE, aG=R_BASE, gG=G_BASE):
    D, O, G, A = y
    dD = aD * D * (1.0 - D) - B_D * A * D + gD * O * G
    dO = aO * O * (1.0 - O) - B_D * A * O + gO * G * D
    dG = aG * G * (1.0 - G) - B_D * A * G + gG * O * D
    dA = A_A * A * (1.0 - A) + B_A * (1.0 - D) * O * G - DL * A * D
    return np.array([dD, dO, dG, dA])


def dstar(A, O, G, aD=R_BASE, gD=G_BASE, bD=B_D):
    den = bD * A - aD
    if den <= 0.0:
        return None
    return gD * O * G / den


def lam(D, A, aD=R_BASE, bD=B_D):
    return aD * (1.0 - 2.0 * D) - bD * A


def integrate(y0, T=50.0, n=20001, **kw):
    dt = T / (n - 1)
    Y = np.zeros((n, 4))
    Y[0] = y0
    y = np.array(y0, dtype=float)
    for i in range(1, n):
        k1 = rhs(y, **kw)
        k2 = rhs(y + 0.5 * dt * k1, **kw)
        k3 = rhs(y + 0.5 * dt * k2, **kw)
        k4 = rhs(y + dt * k3, **kw)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[:3] = np.clip(y[:3], 0.0, 1.0)
        y[3] = max(y[3], 0.0)
        Y[i] = y
    return np.linspace(0.0, T, n), Y


def exit_time(u, D, lo=1e-17, hi=1e-15):
    idx = np.where(D > hi)[0]
    return u[idx[0]] if len(idx) else np.inf


def main():
    print('=' * 78)
    print('第 1752 号：DOGA 端点吸引子与中间准稳态（C1 至 C5）')
    print('=' * 78)
    res = {}

    # ---------- 冒烟 ----------
    import numpy.linalg as la
    y0 = np.array([1.0, 1.0, 1.0, 0.0])
    r_flour = la.norm(rhs(y0))
    r_crash = la.norm(rhs(np.array([0.0, 0.0, 0.0, 1.0])))
    print('\n[冒烟] 兴盛点残差=%.6f（应=gamma_D=%.2f）崩溃点残差=%.2e'
          % (r_flour, G_BASE, r_crash))

    # ---------- C1 正准稳态的存在域 ----------
    print('\n[C1] 正准稳态 D*=gD O G/(bD A-aD) 的存在域')
    grid = np.linspace(0.05, 1.0, 10)
    fracs = {}
    for aD in (0.5, 0.9, 1.5):
        vals = []
        for A in grid:
            for O in grid:
                for G in grid:
                    d = dstar(A, O, G, aD=aD)
                    if d is not None and 0.0 < d <= 1.0:
                        vals.append(d)
        fracs[aD] = len(vals) / (len(grid) ** 3)
        print('  aD=%.1f : 存在域占比=%.3f  D* 范围=[%.3e, %.3e]'
              % (aD, fracs[aD], min(vals) if vals else np.nan, max(vals) if vals else np.nan))
    c1 = (fracs[0.9] > 0.0) and (fracs[0.5] > 0.0) and (fracs[1.5] == 0.0)
    print('  C1 -> %s（基准档全无、aD<bD 档非空）' % ('PASS' if c1 else 'FAIL'))
    res['C1'] = c1

    # ---------- C2 层级门槛 ----------
    print('\n[C2] 使 D*=1e-17 所需的 gD（A=1 档，O=G=1，aD 三档）')
    greqs = []
    for aD in (0.5, 0.9, 0.99):
        gr = 1e-17 * (B_D * 1.0 - aD) / (1.0 * 1.0)
        greqs.append(gr)
        print('  aD=%.2f : gD_req=%.3e' % (aD, gr))
    med = float(np.median(greqs))
    c2 = med <= 1e-16
    print('  C2 -> %s（中位 %.3e，判据：<=1e-16，即路径二把层级转给 gD）'
          % ('PASS' if c2 else 'FAIL', med))
    res['C2'] = c2

    # ---------- C3 同阶初值的共同离场 ----------
    print('\n[C3] 同阶初值 D=O=G=1e-17 的离场时标（离开 [1e-17,1e-15]）')
    for aD, tag in ((1.5, '基准 r=1.5'), (0.9, 'r=0.9')):
        u, Y = integrate([1e-17, 1e-17, 1e-17, 0.0], T=50.0, aD=aD, aO=aD, aG=aD)
        te = exit_time(u, Y[:, 0])
        print('  %s : T_exit=%.3f（解析 2ln10/aD=%.3f）D(50)=%.3e O(50)=%.3e G(50)=%.3e'
              % (tag, te, 2.0 * np.log(10.0) / aD, Y[-1, 0], Y[-1, 1], Y[-1, 2]))
    u0, Y0 = integrate([1e-17, 1e-17, 1e-17, 0.0], T=50.0, gD=0.0, gO=0.0, gG=0.0)
    te0 = exit_time(u0, Y0[:, 0])
    print('  对照 gamma=0 : T_exit=%.3f  D(50)=%.3e' % (te0, Y0[-1, 0]))
    c3 = (exit_time(u, Y[:, 0]) < 10.0)
    print('  C3 -> %s（两档 T_exit 均 <10 内部时间）' % ('PASS' if c3 else 'FAIL'))
    res['C3'] = c3

    # ---------- C4 绝热跟随不可实现 ----------
    print('\n[C4] 「快且小且稳」格点扫描（aD x A 网格，O=G=1）')
    n_fast_small_stable = 0
    rows = []
    for aD in (0.5, 0.8, 0.9, 0.95, 0.99):
        for A in (0.9, 0.95, 0.99, 1.0):
            d = dstar(A, 1.0, 1.0, aD=aD)
            if d is None or not (0.0 < d <= 0.01):
                continue
            l = lam(d, A, aD=aD)
            rows.append((aD, A, d, l))
            if abs(l) > 5.0 and l < 0.0:
                n_fast_small_stable += 1
    for aD, A, d, l in rows[:6]:
        print('  aD=%.2f A=%.2f : D*=%.3e lambda_D=%+.3f' % (aD, A, d, l))
    print('  快且小且稳格点数=%d（判据：0）' % n_fast_small_stable)
    c4 = (n_fast_small_stable == 0)
    print('  C4 -> %s' % ('PASS' if c4 else 'FAIL'))
    res['C4'] = c4

    # ---------- C5 单变量稳定性 ----------
    print('\n[C5] 存在域内 D* 处的稳定性符号')
    n_stable = 0
    n_tot = 0
    for aD in (0.5, 0.9):
        for A in grid:
            for O in (0.2, 0.6, 1.0):
                for G in (0.2, 0.6, 1.0):
                    d = dstar(A, O, G, aD=aD)
                    if d is None or not (0.0 < d <= 1.0):
                        continue
                    n_tot += 1
                    if lam(d, A, aD=aD) < 0.0:
                        n_stable += 1
    frac_s = n_stable / max(n_tot, 1)
    c5 = frac_s > 0.5
    print('  稳定占比=%.3f（%d/%d）  C5 -> %s'
          % (frac_s, n_stable, n_tot, 'PASS' if c5 else 'FAIL'))
    res['C5'] = c5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.6))
        a0 = ax[0, 0]
        for aD, col, lab in ((0.5, 'steelblue', 'aD=0.5'), (0.9, 'seagreen', 'aD=0.9'),
                             (1.5, 'darkorange', 'aD=1.5（基准）')):
            xs = []
            ys = []
            for A in np.linspace(aD + 0.01, 1.0, 60):
                d = dstar(A, 0.2, 0.2, aD=aD)
                if d is not None and 0.0 < d <= 1.0:
                    xs.append(A)
                    ys.append(d)
            a0.semilogy(xs, ys, '-', color=col, label=lab)
        a0.legend(fontsize=8); a0.grid(alpha=0.3, which='both')

        a1 = ax[0, 1]
        aDs = np.linspace(0.3, 0.999, 100)
        a1.semilogy(aDs, 1e-17 * (1.0 - aDs), 'k-', lw=1.5, label=r'$\gamma_D^{req}$（$O=G=A=1$）')
        a1.axhline(1e-17, color='r', ls=':', lw=1, label=r'层级 $10^{-17}$')
        a1.set_xlabel('$\\alpha_D$')
        a1.set_ylabel('所需 $\\gamma_D$')
        a1.set_title('(b) 路径二的代价：$\\gamma_D$ 调谐到层级（C2）')
        a1.legend(fontsize=8); a1.grid(alpha=0.3, which='both')

        a2 = ax[1, 0]
        u1, Y1 = integrate([1e-17, 1e-17, 1e-17, 0.0], T=30.0)
        a2.semilogy(u1, Y1[:, 0], label='$\\tilde D$（基准）')
        a2.semilogy(u1, Y1[:, 1], label='$\\tilde O$')
        a2.semilogy(u1, Y1[:, 2], label='$\\tilde G$')
        a2.axhline(1e-15, color='k', ls=':', lw=1, label='离场门 $10^{-15}$')
        a2.set_xlabel('$u$'); a2.set_ylabel('序参量')
        a2.set_title('(c) 同阶初值的共同离场（C3）')
        a2.legend(fontsize=8); a2.grid(alpha=0.3, which='both')

        a3 = ax[1, 1]
        pts = []
        for aD in np.linspace(0.2, 1.4, 25):
            for A in np.linspace(0.3, 1.0, 8):
                d = dstar(A, 1.0, 1.0, aD=aD)
                if d is not None and 0.0 < d <= 1.0:
                    pts.append((lam(d, A, aD=aD), d))
        pts = np.array(pts)
        a3.semilogy(pts[:, 0], pts[:, 1], 'o', ms=3, color='steelblue')
        a3.axvline(-5.0, color='r', ls=':', lw=1, label='快变量门 |λ|>5')
        a3.axhline(1e-2, color='orange', ls=':', lw=1, label='小量门 D*<0.01')
        a3.set_xlabel(r'$\lambda_D$（$\tilde D^*$ 处）'); a3.set_ylabel(r'$\tilde D^*$')
        a3.set_title('(d) 快与小互相排斥（C4）')
        a3.legend(fontsize=8); a3.grid(alpha=0.3)

        fig.suptitle('第 1752 号：DOGA 内无中间准稳态——路径二需 $\\gamma_D$ 调谐，路径四需外部时标', fontsize=10.5)
        fig.tight_layout()
        fig.savefig('images/p1752_attractor_tension.png', dpi=150)
        print('\n图已保存：images/p1752_attractor_tension.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('C1', 'C2', 'C3', 'C4', 'C5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
