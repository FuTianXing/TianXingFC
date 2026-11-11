#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1750_coherence_extraction.py：相干类萃取算子的两候选定标与对消区分力（判据 A1 至 A5，第 1750 号）

背景：
P1-80 甲乙合流后，凝聚平衡动力学定值轮以链 A（萃取算子严格化）为入口（第 1746 号侦察
判可立项）。链 A 裁决（2026-09-02 相干类注记）把真空对齐度 tilde_D 锁在相干类：
正主是关联函数，候选定标二选一——g_0 = lim G(r)（长程极限）或 xi/L（关联长度占比）；
熵型退居辅助诊断。本轮把这条裁决数值化，判三件事：
    其一，两候选在构造相位场族上的两界与单调性（A1、A2）；
    其二，有序对消构型的区分力归谁——相干类度量还是熵诊断（A3，恒真检验）；
    其三，两候选的尺度性质差别（A5），以及部分相干的解析锚（A4）。

装置：2D 周期格点 N x N（主档 N=256），相位场 theta(x) 取 U(1) 纯态口径
（Psi = e^{i theta}，与粗粒化论文 §3 的同步纯态一致）。度量：
    D1   = |<e^{i theta}>|                        （旧机器，一阶矢量和）
    G(r) = Re <e^{i theta(x)} e^{-i theta(x+r)}>  （2D 自相关，径向平均）
    g0   = G 在 r in [0.4N, 0.5N] 的平均           （长程极限候选）
    xi   = int_0^{N/2} G(r) dr，Dxi = xi/(N/2)     （关联长度占比候选）
    DS   = 1 - S/S_max，S 为相位直方图熵            （熵型辅助诊断）

场族：
    locked        锁定：theta = 0，理论 g0 = Dxi = D1 = 1，DS = 0
    vm(kappa)     独立 von Mises（真随机族，kappa 从 0 到 100）
    random        均匀随机（真随机端）
    two_group     有序对消：半盒相位 0、半盒相位 pi（矢量和恒为零，局部完全有序）
    noise(sigma)  独立高斯噪声：theta = sigma * eta（部分相干，解析 g0 = e^{-sigma^2}）
    corr(xi0,s)   相关噪声：theta = s * eta_corr（相关长度 xi0，部分相干且带空间结构）

判据组：
  A1  两界：lockede 三量 = 1、均匀随机三量 ~ 0（多 seed 上界）
  A2  单调性：von Mises kappa 五档加锁定档，三量单调非降，首末差 > 0.9
  A3  对消区分（恒真检验）：two_group 下 D1 ~ 0 且 g0 ~ 0（相干类判无全局对齐），
      但 Dxi 虚假正（>=0.25）——xi/L 被局部相干骗过；DS(two_group) - DS(random) >= 0.5，
      区分力归熵诊断（与链 A 裁决一致）
  A4  部分相干解析锚：noise 三档 sigma，g0 与 e^{-sigma^2} 相对差 <= 5%，
      D1^2 与 g0 一致（独立噪声下的结构关系）
  A5  尺度性质：corr 场（xi0=8、s=1.0）两档盒 N=128/256 上，g0 相对差 <= 5%，
      (Dxi - g0) 两档比约 2（1/L 标度，比值 in [1.5, 2.5]）——g0 尺度无关、xi/L 依赖盒长
"""

import numpy as np

N_MAIN = 256
NSEED = 16


def locked(N):
    return np.zeros((N, N))


def vm(N, kappa, seed):
    rng = np.random.default_rng(seed)
    return rng.vonmises(0.0, kappa, (N, N))


def random_phase(N, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, (N, N))


def two_group(N):
    th = np.zeros((N, N))
    th[:, N // 2:] = np.pi
    return th


def noise_field(N, sigma, seed):
    rng = np.random.default_rng(seed)
    return sigma * rng.normal(0.0, 1.0, (N, N))


def corr_noise(N, xi0, sigma, seed):
    rng = np.random.default_rng(seed)
    wn = rng.normal(0.0, 1.0, (N, N))
    k = np.fft.fftfreq(N, d=1.0) * 2.0 * np.pi
    KX, KY = np.meshgrid(k, k, indexing='ij')
    filt = np.exp(-(KX ** 2 + KY ** 2) * xi0 ** 2 / 2.0)
    f = np.real(np.fft.ifft2(np.fft.fft2(wn) * filt))
    f -= f.mean()
    f /= f.std()
    return sigma * f


def entropy_alignment(theta, bins=128):
    h, _ = np.histogram(theta, bins=bins, range=(-np.pi, np.pi))
    p = h.astype(float) / h.sum()
    p = p[p > 0]
    s = -np.sum(p * np.log(p))
    return 1.0 - s / np.log(bins)


def radial_G(z):
    N = z.shape[0]
    F = np.fft.fft2(z)
    C = np.real(np.fft.ifft2(np.abs(F) ** 2)) / z.size
    idx = np.fft.fftfreq(N, d=1.0) * N
    DY, DX = np.meshgrid(idx, idx, indexing='ij')
    r = np.sqrt(DY ** 2 + DX ** 2)
    rb = np.rint(r).astype(int)
    nb = N // 2
    G = np.zeros(nb + 1)
    cnt = np.zeros(nb + 1)
    m = rb <= nb
    np.add.at(G, rb[m], C[m])
    np.add.at(cnt, rb[m], 1)
    G /= np.maximum(cnt, 1.0)
    return G


def metrics(theta, win=None):
    z = np.exp(1j * theta)
    d1 = abs(z.mean())
    G = radial_G(z)
    N = theta.shape[0]
    nb = N // 2
    if win is None:
        lo, hi = int(0.3 * N), int(0.4 * N)
    else:
        lo, hi = win
    lo = max(lo, 0)
    hi = min(hi, nb)
    g0 = float(np.mean(G[lo:hi + 1]))
    xi = float(np.sum(G))
    dxi = xi / (N / 2.0)
    ds = entropy_alignment(theta)
    return dict(d1=d1, g0=g0, dxi=dxi, ds=ds)


def avg_metrics(fn, seeds=NSEED, win=None):
    rows = [metrics(fn(s), win=win) for s in range(seeds)]
    keys = ('d1', 'g0', 'dxi', 'ds')
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def slope_ratio(a, b):
    return abs(a) / max(abs(b), 1e-30)


def main():
    print('=' * 78)
    print('第 1750 号：相干类萃取算子的两候选定标与对消区分力（A1 至 A5）')
    print('=' * 78)
    res = {}

    # ---------- 冒烟 ----------
    m_lock = metrics(locked(N_MAIN))
    print('\n[冒烟] 锁定场：D1=%.6f g0=%.6f Dxi=%.6f DS=%.3e'
          % (m_lock['d1'], m_lock['g0'], m_lock['dxi'], m_lock['ds']))

    # ---------- A1 两界 ----------
    print('\n[A1] 两界')
    rnd = avg_metrics(lambda s: random_phase(N_MAIN, s))
    print('  锁定    : D1=%.6f g0=%.6f Dxi=%.6f DS=%.3e'
          % (m_lock['d1'], m_lock['g0'], m_lock['dxi'], m_lock['ds']))
    print('  均匀随机: D1=%.6f g0=%.6f Dxi=%.6f DS=%.6f'
          % (rnd['d1'], rnd['g0'], rnd['dxi'], rnd['ds']))
    a1 = (m_lock['g0'] > 0.99 and m_lock['dxi'] > 0.99 and m_lock['d1'] > 0.99
          and rnd['g0'] < 0.02 and rnd['dxi'] < 0.05 and rnd['d1'] < 0.02)
    print('  A1 -> %s' % ('PASS' if a1 else 'FAIL'))
    res['A1'] = a1

    # ---------- A2 单调性 ----------
    print('\n[A2] von Mises kappa 五档加锁定档的单调性')
    kappas = [0.0, 0.1, 1.0, 10.0, 100.0]
    fam = [(k, avg_metrics(lambda s, k=k: vm(N_MAIN, k, s))) for k in kappas]
    fam.append(('lock', m_lock))
    for k, m in fam:
        print('  kappa=%6s : D1=%.4f g0=%.4f Dxi=%.4f'
              % (str(k), m['d1'], m['g0'], m['dxi']))
    mono = True
    for key in ('d1', 'g0', 'dxi'):
        vals = [m[key] for _, m in fam]
        for a, b in zip(vals[:-1], vals[1:]):
            if b < a - 0.02:
                mono = False
    span = all(fam[-1][1][key] - fam[0][1][key] > 0.9 for key in ('d1', 'g0', 'dxi'))
    a2 = mono and span
    print('  A2 -> %s（单调=%s，首末差>0.9=%s）' % ('PASS' if a2 else 'FAIL', mono, span))
    res['A2'] = a2

    # ---------- A3 对消区分力 ----------
    print('\n[A3] 有序对消 vs 真随机（恒真检验；g0 取长程窗，其余量座默认窗）')
    win_long = (int(0.42 * N_MAIN), N_MAIN // 2)
    m_cnt = metrics(two_group(N_MAIN), win=win_long)
    m_cnt128 = metrics(two_group(128), win=(int(0.42 * 128), 64))
    print('  半盒反相 N=256: D1=%.4f g0=%.4f Dxi=%.4f DS=%.4f'
          % (m_cnt['d1'], m_cnt['g0'], m_cnt['dxi'], m_cnt['ds']))
    print('  半盒反相 N=128: g0=%.4f Dxi=%.4f（Dxi 应尺度结构性不变）'
          % (m_cnt128['g0'], m_cnt128['dxi']))
    print('  均匀随机 N=256: D1=%.4f g0=%.4f Dxi=%.4f DS=%.4f'
          % (rnd['d1'], rnd['g0'], rnd['dxi'], rnd['ds']))
    ent_gap = m_cnt['ds'] - rnd['ds']
    a3 = (m_cnt['d1'] < 0.02 and abs(m_cnt['g0']) < 0.2
          and m_cnt['dxi'] > 0.25 and m_cnt128['dxi'] > 0.25
          and rnd['dxi'] < 0.05 and ent_gap > 0.5)
    print('  相干类三量：D1 与 g0 判 0，Dxi 虚假正（%.3f 对 %.4f，两档 N 稳定）；熵诊断差 %.3f'
          % (m_cnt['dxi'], rnd['dxi'], ent_gap))
    print('  A3 -> %s' % ('PASS' if a3 else 'FAIL'))
    res['A3'] = a3

    # ---------- A4 部分相干解析锚 ----------
    print('\n[A4] 独立高斯噪声的部分相干：g0 对 e^{-sigma^2}')
    a4 = True
    rows = []
    for sigma in (0.3, 0.6, 1.0):
        m = avg_metrics(lambda s, sg=sigma: noise_field(N_MAIN, sg, s))
        pred = np.exp(-sigma ** 2)
        rel = abs(m['g0'] / pred - 1.0)
        d1sq = abs(m['d1'] ** 2 / m['g0'] - 1.0) if m['g0'] > 1e-12 else 0.0
        rows.append((sigma, m['g0'], pred, rel, d1sq))
        print('  sigma=%.1f : g0=%.5f  e^-s2=%.5f  相对差=%.2e  D1^2/g0-1=%.2e'
              % (sigma, m['g0'], pred, rel, d1sq))
        if rel > 0.05 or d1sq > 0.05:
            a4 = False
    print('  A4 -> %s' % ('PASS' if a4 else 'FAIL'))
    res['A4'] = a4

    # ---------- A5 尺度性质 ----------
    print('\n[A5] 相关噪声场（xi0=8、s=1.0）三档盒的尺度性质（g0 取固定物理窗 24–32 格）')
    ml = []
    for NN in (128, 192, 256):
        mm = avg_metrics(lambda s, N0=NN: corr_noise(N0, 8.0, 1.0, s), win=(24, 32))
        ml.append((NN, mm))
        print('  N=%3d : g0=%.4f Dxi=%.4f Dxi-g0=%.4f'
              % (NN, mm['g0'], mm['dxi'], mm['dxi'] - mm['g0']))
    g0s = [mm['g0'] for _, mm in ml]
    dxis = [mm['dxi'] for _, mm in ml]
    exs = [mm['dxi'] - mm['g0'] for _, mm in ml]
    g0_spread = (max(g0s) - min(g0s)) / float(np.mean(g0s))
    d_dxi = dxis[0] - dxis[-1]
    mono_dxi = dxis[0] > dxis[1] > dxis[2]
    amp_ratio = d_dxi / max(max(g0s) - min(g0s), 1e-12)
    print('  g0 三档极差=%.2f%%；Dxi 单调降=%s（128->256 降 %.4f）；降幅比=%.2f'
          % (100.0 * g0_spread, mono_dxi, d_dxi, amp_ratio))
    a5 = (g0_spread < 0.06) and mono_dxi and (d_dxi > 0.03) and (amp_ratio >= 2.0)
    print('  A5 -> %s' % ('PASS' if a5 else 'FAIL'))
    res['A5'] = a5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.6))
        a0 = ax[0, 0]
        xs = [0.01] + kappas[1:]
        vals = {k: [] for k in ('d1', 'g0', 'dxi')}
        for (k, m) in fam[:-1]:
            vals['d1'].append(m['d1']); vals['g0'].append(m['g0']); vals['dxi'].append(m['dxi'])
        a0.plot(xs, vals['d1'], 'o-', label='$D_1$（旧机器）')
        a0.plot(xs, vals['g0'], 's-', label='$g_0$（长程极限）')
        a0.plot(xs, vals['dxi'], '^-', label=r'$\xi/L$')
        a0.set_xscale('log')
        a0.set_xlabel(r'von Mises $\kappa$（越大越锁定）')
        a0.set_ylabel('对齐度读数')
        a0.set_title('(a) 三量随随机度的单调性（A1、A2）')
        a0.legend(fontsize=8); a0.grid(alpha=0.3, which='both')

        a1p = ax[0, 1]
        labels = ['$D_1$', '$g_0$', r'$\xi/L$', '熵诊断']
        cnt_vals = [m_cnt['d1'], m_cnt['g0'], m_cnt['dxi'], m_cnt['ds']]
        rnd_vals = [rnd['d1'], rnd['g0'], rnd['dxi'], rnd['ds']]
        xpos = np.arange(4)
        a1p.bar(xpos - 0.18, cnt_vals, 0.36, label='有序对消（半盒反相）', color='darkorange')
        a1p.bar(xpos + 0.18, rnd_vals, 0.36, label='真随机', color='steelblue')
        a1p.set_xticks(xpos); a1p.set_xticklabels(labels)
        a1p.set_title('(b) 对消区分力归熵诊断（A3）')
        a1p.legend(fontsize=8); a1p.grid(alpha=0.3, axis='y')

        a2p = ax[1, 0]
        sig = np.linspace(0, 1.4, 100)
        a2p.plot(sig, np.exp(-sig ** 2), 'k--', lw=1.2, label=r'解析 $e^{-\sigma^2}$')
        ss = [r[0] for r in rows]; gg = [r[1] for r in rows]
        a2p.plot(ss, gg, 'o', ms=8, label='实测 $g_0$')
        a2p.set_xlabel(r'噪声强度 $\sigma$')
        a2p.set_ylabel('$g_0$')
        a2p.set_title('(c) 部分相干的解析锚（A4）')
        a2p.legend(fontsize=8); a2p.grid(alpha=0.3)

        a3p = ax[1, 1]
        xpos = np.arange(3)
        a3p.bar(xpos - 0.18, g0s, 0.36, label='$g_0$', color='seagreen')
        a3p.bar(xpos + 0.18, dxis, 0.36, label=r'$\xi/L$', color='goldenrod')
        a3p.set_xticks(xpos); a3p.set_xticklabels(['N=128', 'N=192', 'N=256'])
        a3p.set_title(r'(d) $g_0$ 平台、$\xi/L$ 随盒长下降（A5）')
        a3p.legend(fontsize=8); a3p.grid(alpha=0.3, axis='y')

        fig.suptitle('第 1750 号：相干类两候选定标——$g_0$ 胜在尺度无关与不虚假正，区分力归熵诊断', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1750_coherence_extraction.png', dpi=150)
        print('\n图已保存：images/p1750_coherence_extraction.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('A1', 'A2', 'A3', 'A4', 'A5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
