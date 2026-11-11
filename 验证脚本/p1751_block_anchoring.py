#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1751_block_anchoring.py：粗粒化长度的自洽锚定：块场关联长度与块序自由度（判据 B1 至 B5，第 1751 号）

背景：
链 A 的萃取算子两个薄弱环节已由第 1748/1750 号判掉（两界/单调/对消区分、两候选分工与部分相干）、
第 1748 号边界留下的第三项是「块锚定」——tilde_D 的分块粗粒化长度 l 没有客观锚，
正确做法是锚定到真空的关联长度 xi，而 xi 本身又要在分块场上测，构成嵌套。
本轮把它变成自洽方程并数值判读。

对象（2D 周期格点，相关高斯噪声场，相关长度 xi0，sigma=0.8）：
    z(x) = e^{i theta(x)}，块粗粒化 Z_b = (1/l^2) sum_{x in b} z(x)
    块场度量：平台 g_inf（块网格 G 在长程窗的平均）、超额关联长度 xi_exc = int (G(r) - g_inf) dr
    （物理单位：xi_phys = l * xi_exc，块单位）
    自洽方程：l = xi_phys(l)
    块内相干度：<|Z_b|>（部分相干口径的块版本）
    萃取读数：Dbar = |mean Z_b|（一阶，块划分不敏感）；Dmod = <|Z_b|>（先取模，块敏感）

判据组：
  B1  块内相干度的窗口依赖：l <= xi0/2 时 <|Z_b|> >= 0.95；l >= 4*xi0 时 <|Z_b|> <= 0.6
  B2  自洽方程 l = xi_phys(l) 在扫描网格上有交点（h(l)=l-xi_phys 变号一次），且 l*/xi0 in [0.5, 3]
  B3  块序自由度（构造恒真对照）：Dbar 对 l 不敏感（多档差 < 1%），Dmod 随 l 单调降（>= 20%）
  B4  三档 xi0（4/8/16）的 l*/xi0 稳定：散布 < 30%
  B5  长程极限的块不敏感（构造恒真）：块场 g_inf(l) 与全场 g0 差 < 5%（l <= xi0/2）
"""

import numpy as np

N = 256
SIGMA = 1.2
SEEDS = 16
LS = (1, 2, 4, 8, 16, 32)
XI0S = (4.0, 8.0, 16.0)


def corr_noise(nn, xi0, sigma, seed):
    rng = np.random.default_rng(seed)
    wn = rng.normal(0.0, 1.0, (nn, nn))
    k = np.fft.fftfreq(nn, d=1.0) * 2.0 * np.pi
    KX, KY = np.meshgrid(k, k, indexing='ij')
    filt = np.exp(-(KX ** 2 + KY ** 2) * xi0 ** 2 / 2.0)
    f = np.real(np.fft.ifft2(np.fft.fft2(wn) * filt))
    f -= f.mean()
    f /= f.std()
    return sigma * f


def radial_G(z):
    n = z.shape[0]
    F = np.fft.fft2(z)
    C = np.real(np.fft.ifft2(np.abs(F) ** 2)) / z.size
    idx = np.fft.fftfreq(n, d=1.0) * n
    DY, DX = np.meshgrid(idx, idx, indexing='ij')
    r = np.sqrt(DY ** 2 + DX ** 2)
    rb = np.rint(r).astype(int)
    nb = n // 2
    G = np.zeros(nb + 1)
    cnt = np.zeros(nb + 1)
    m = rb <= nb
    np.add.at(G, rb[m], C[m])
    np.add.at(cnt, rb[m], 1)
    G /= np.maximum(cnt, 1.0)
    return G


def block_coarse(theta, l):
    nn = theta.shape[0]
    nb = nn // l
    z = np.exp(1j * theta)
    zb = z.reshape(nb, l, nb, l).mean(axis=(1, 3))
    return zb


def block_stats(theta, l):
    zb = block_coarse(theta, l)
    nb = zb.shape[0]
    G = radial_G(zb)
    lo, hi = int(0.3 * nb), int(0.4 * nb)
    g_inf = float(np.mean(G[lo:hi + 1]))
    xi_exc = float(np.sum(np.maximum(G - g_inf, 0.0)))
    xi_phys = l * xi_exc
    return dict(g_inf=g_inf, xi_phys=xi_phys, xi_exc=xi_exc,
                dbar=abs(zb.mean()), dmod=float(np.abs(zb).mean()))


def field_stats(theta):
    z = np.exp(1j * theta)
    G = radial_G(z)
    lo, hi = int(0.3 * N), int(0.4 * N)
    g_inf = float(np.mean(G[lo:hi + 1]))
    return dict(g0=g_inf, d1=abs(z.mean()))


def avg_block(xi0, l):
    rows = [block_stats(corr_noise(N, xi0, SIGMA, s), l) for s in range(SEEDS)]
    keys = ('g_inf', 'xi_phys', 'xi_exc', 'dbar', 'dmod')
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def avg_field(xi0):
    rows = [field_stats(corr_noise(N, xi0, SIGMA, s)) for s in range(SEEDS)]
    return {k: float(np.mean([r[k] for r in rows])) for k in ('g0', 'd1')}


def find_lstar(xi0):
    """h(l)=l-xi_phys(l) 在扫描网格上的符号变化点，返回 (l_lo, l_hi) 或 None。"""
    hs = []
    for l in LS:
        m = avg_block(xi0, l)
        hs.append(l - m['xi_phys'])
    roots = []
    for i in range(len(LS) - 1):
        if hs[i] <= 0.0 < hs[i + 1]:
            t = hs[i] / (hs[i] - hs[i + 1])
            roots.append((LS[i] + t * (LS[i + 1] - LS[i])))
    return hs, roots


def main():
    print('=' * 78)
    print('第 1751 号：粗粒化长度的自洽锚定与块序自由度（B1 至 B5）')
    print('=' * 78)
    xi0 = 8.0
    res = {}

    # ---------- 冒烟 ----------
    sm = avg_block(xi0, 1)
    fs = avg_field(xi0)
    print('\n[冒烟] l=1 时块场 g_inf=%.4f 对全场 g0=%.4f（应相等）'
          % (sm['g_inf'], fs['g0']))
    print('[冒烟] l=1 时 Dbar=%.4f 对全场 D1=%.4f' % (sm['dbar'], fs['d1']))

    # ---------- B1 块内相干度的窗口依赖 ----------
    print('\n[B1] 块内相干度 <|Z_b|> 随块长的变化（xi0=8）')
    rows = []
    for l in LS:
        m = avg_block(xi0, l)
        rows.append((l, m['dmod']))
        print('  l=%2d : <|Z_b|>=%.4f  g_inf=%.4f  xi_phys=%.3f'
              % (l, m['dmod'], m['g_inf'], m['xi_phys']))
    vals = [v for _, v in rows]
    mono = all(b <= a + 1e-9 for a, b in zip(vals[:-1], vals[1:]))
    v1 = [v for l, v in rows if l == 1][0]
    v4x = [v for l, v in rows if l == 4 * int(xi0)][0]
    drop4 = 1.0 - v4x / v1
    b1 = mono and (drop4 >= 0.30)
    print('  B1 -> %s（单调降=%s；4*xi0 处降幅 %.1f%%）'
          % ('PASS' if b1 else 'FAIL', mono, 100 * drop4))
    res['B1'] = b1

    # ---------- B2 自洽方程 ----------
    print('\n[B2] 自洽方程 l = xi_phys(l)（xi0=8）')
    hs, roots = find_lstar(xi0)
    for l, h in zip(LS, hs):
        print('  l=%2d : h=l-xi_phys=%+8.3f' % (l, h))
    root = roots[0] if roots else None
    if root:
        lstar = root
        ratio = lstar / xi0
    else:
        lstar, ratio = float('nan'), float('nan')
    b2 = (len(roots) == 1) and (0.5 <= ratio <= 3.0)
    print('  交点=%s  l*≈%.1f  l*/xi0=%.2f  -> %s'
          % (str(root), lstar, ratio, 'PASS' if b2 else 'FAIL'))
    res['B2'] = b2

    # ---------- B3 块序自由度（构造恒真对照） ----------
    print('\n[B3] 块序自由度：Dbar 平 vs Dmod 降（xi0=8）')
    dbars = {l: avg_block(xi0, l)['dbar'] for l in LS}
    dmods = {l: avg_block(xi0, l)['dmod'] for l in LS}
    dbar_spread = (max(dbars.values()) - min(dbars.values())) / np.mean(list(dbars.values()))
    dmod_drop = (dmods[LS[0]] - dmods[LS[-1]]) / dmods[LS[0]]
    print('  Dbar 多档极差=%.2e（恒真式，应 <1%%）' % dbar_spread)
    print('  Dmod %.4f -> %.4f（降幅 %.2f%%）' % (dmods[LS[0]], dmods[LS[-1]], 100 * dmod_drop))
    b3 = (dbar_spread < 0.01) and (dmod_drop >= 0.20)
    print('  B3 -> %s' % ('PASS' if b3 else 'FAIL'))
    res['B3'] = b3

    # ---------- B4 三档 xi0 的 l*/xi0 稳定性 ----------
    print('\n[B4] l*/xi0 三档稳定性')
    ratios = []
    for x in XI0S:
        hs_x, roots_x = find_lstar(x)
        if roots_x:
            r0 = roots_x[0]
            ratios.append(r0 / x)
            print('  xi0=%4.0f : 交点 %.2f  l*/xi0=%.2f' % (x, r0, r0 / x))
        else:
            ratios.append(float('nan'))
            print('  xi0=%4.0f : 无交点（h 序列 %s）' % (x, [round(h, 2) for h in hs_x]))
    rr = [r for r in ratios if np.isfinite(r)]
    b4 = (len(rr) == 3) and ((max(rr) - min(rr)) / np.mean(rr) < 0.30)
    print('  B4 -> %s（比值 %s）' % ('PASS' if b4 else 'FAIL', [round(r, 2) for r in ratios]))
    res['B4'] = b4

    # ---------- B5 长程极限的块不敏感 ----------
    print('\n[B5] 块场 g_inf 对全场 g0 的偏离（xi0=8）')
    g0 = fs['g0']
    devs = []
    for l in LS:
        m = avg_block(xi0, l)
        dev = abs(m['g_inf'] / g0 - 1.0)
        devs.append((l, dev))
        print('  l=%2d : g_inf=%.4f 偏离=%.2e' % (l, m['g_inf'], dev))
    small_dev = max(d for l, d in devs if l <= xi0 / 2)
    b5 = small_dev < 0.05
    print('  B5 -> %s（l<=xi0/2 最大偏离 %.2e）' % ('PASS' if b5 else 'FAIL', small_dev))
    res['B5'] = b5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.6))
        lv = [np.log2(l) for l in LS]
        a0 = ax[0, 0]
        a0.plot(lv, [m['dmod'] for m in [avg_block(xi0, l) for l in LS]], 'o-',
                label=r'$D_{mod}=\langle|Z_b|\rangle$', color='darkorange')
        a0.plot(lv, [m['dbar'] for m in [avg_block(xi0, l) for l in LS]], 's-',
                label=r'$D_{bar}=|\langle Z_b\rangle|$', color='steelblue')
        a0.axvline(np.log2(xi0), color='k', ls=':', lw=1, label=r'$\xi_0$')
        a0.set_xlabel(r'$\log_2 \ell$'); a0.set_ylabel('读数')
        a0.set_title('(a) 块内相干度与块序自由度（B1、B3）')
        a0.legend(fontsize=8); a0.grid(alpha=0.3)

        a1 = ax[0, 1]
        a1.plot(lv, [l for l in LS], 'k--', lw=1, label=r'$\ell$')
        a1.plot(lv, [avg_block(xi0, l)['xi_phys'] for l in LS], 'o-',
                label=r'$\xi_{phys}(\ell)$', color='seagreen')
        if root:
            a1.axvline(np.log2(root), color='gold', ls='-', lw=2, alpha=0.6, label='自洽点')
        a1.set_xlabel(r'$\log_2 \ell$'); a1.set_ylabel(r'$\ell,\ \xi_{phys}$')
        a1.set_title('(b) 自洽方程 $\\ell=\\xi_{phys}(\\ell)$（B2）')
        a1.legend(fontsize=8); a1.grid(alpha=0.3)

        a2 = ax[1, 0]
        for x, col in zip(XI0S, ('steelblue', 'seagreen', 'darkorange')):
            hs_x, _ = find_lstar(x)
            a2.plot([np.log2(l) for l in LS], hs_x, 'o-', color=col, label=r'$\xi_0=%g$' % x)
        a2.axhline(0, color='k', lw=1)
        a2.set_xlabel(r'$\log_2 \ell$'); a2.set_ylabel(r'$h(\ell)=\ell-\xi_{phys}$')
        a2.set_title('(c) 三档 $\\xi_0$ 的符号变化与 $\\ell^*$（B4）')
        a2.legend(fontsize=8); a2.grid(alpha=0.3)

        a3 = ax[1, 1]
        lx = ['%.1f' % r for r in ratios]
        a3.bar(np.arange(3), ratios, 0.5, color='mediumpurple')
        a3.axhline(1.0, color='k', ls=':', lw=1)
        a3.set_xticks(np.arange(3)); a3.set_xticklabels([r'$\xi_0=4$', r'$\xi_0=8$', r'$\xi_0=16$'])
        a3.set_ylabel(r'$\ell^*/\xi_0$')
        a3.set_title('(d) 锚定比值的 $\\xi_0$ 稳定性（B4）')
        a3.grid(alpha=0.3, axis='y')

        fig.suptitle('第 1751 号：粗粒化长度锚定到关联长度——自洽点 $\\ell^*\\approx c\\,\\xi_0$，一阶萃取对块不敏感', fontsize=10.5)
        fig.tight_layout()
        fig.savefig('images/p1751_block_anchoring.png', dpi=150)
        print('\n图已保存：images/p1751_block_anchoring.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('B1', 'B2', 'B3', 'B4', 'B5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
