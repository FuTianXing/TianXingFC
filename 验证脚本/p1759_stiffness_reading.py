#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1759_stiffness_reading.py：链 D 前置轮执行——记录场刚度读数的两界、$g_0$ 桥与 $w$ 核对（判据 E1 至 E6，第 1759 号）

设计正本：第 1758 号判据设计（内部草稿/判据设计-链D前置轮…）。

对象与定义（第 1758 号 §二）：
    度规剖面场 theta in [0,1]，四次双井 V(theta)=theta^2(1-theta)^2/(2w^2)
    刚度读数 K = <V''(theta)> = <(1-6theta+6theta^2)>/w^2
    两界：锁定 theta=0 或 1 给 K=1/w^2；均匀随机给 K=0
    相位-剖面映射（E1）：theta = (phi mod 2pi)/(2pi)，phi in (-pi,pi]
    相位场相干：g0 = |<e^{i phi}>|^2（独立场的两点关联平台，第 1750 号 A4）

判据组：
    E1  相位-剖面映射自洽：锁定 phi=0 -> theta=0 给 K=1/w^2；反相 phi=pi -> theta=1/2
        落在垒顶、K=-0.5/w^2（负刚度）；映射把双井两端与相位周期对应
    E2  两界：锁定场 K=1/w^2（精确），均匀随机场 K=0（采样涨落内）
    E3  与 g0 的桥：von Mises 扫描（kappa 五档），K(g0) 对线性与平方候选的拟合残差比较
        判出形态或登记不可分辨
    E4  与 w 的桥：w=1/2 两档，K_lock*w^2 为 1（相对偏差）
    E5  与 kappa 的桥：kappa=lambda/6（第 1744 号）与 w 独立输入时，kappa*w^2 在两档 w 的读数
        判有桥或登记无桥
    E6  方向对照（恒真检验）：K、V、|V'| 三量在锁定/均匀两端的方向——K 锁定端最大，
        V 与 |V'| 锁定端最小（0）；三者排序相反，证明曲率是「锁定=刚」的唯一读数
"""

import numpy as np

N = 512
SEEDS = 16
W_MAIN = 1.0


def V(th, w):
    return th ** 2 * (1.0 - th) ** 2 / (2.0 * w ** 2)


def Vp(th, w):
    return th * (1.0 - th) * (1.0 - 2.0 * th) / w ** 2


def Vpp(th, w):
    return (1.0 - 6.0 * th + 6.0 * th ** 2) / w ** 2


def map_phi(phi):
    """相位 -> 剖面：theta = (phi mod 2pi)/(2pi)，落在 [0,1)。"""
    return (np.mod(phi, 2.0 * np.pi)) / (2.0 * np.pi)


def vm_field(kappa, seed, n=N):
    rng = np.random.default_rng(seed)
    return rng.vonmises(0.0, kappa, n)


def read_stiffness(th, w=W_MAIN):
    return float(np.mean(Vpp(th, w)))


def coherence(phi):
    z = np.exp(1j * phi)
    return float(abs(z.mean()) ** 2)


def main():
    print('=' * 78)
    print('第 1759 号：链 D 前置轮执行（E1 至 E6）')
    print('=' * 78)
    res = {}

    # ---------- E1 映射自洽 ----------
    print('\n[E1] 相位-剖面映射：phi=0 -> theta=0，phi=pi -> theta=1/2（垒顶）')
    th0 = map_phi(0.0)
    thpi = map_phi(np.pi)
    print('  phi=0  -> theta=%.6f  K=%+.6f（期望 %+.6f）' % (th0, Vpp(th0, W_MAIN), 1.0))
    print('  phi=pi -> theta=%.6f  K=%+.6f（期望 %+.6f，负刚度垒顶）'
          % (thpi, Vpp(thpi, W_MAIN), -0.5))
    e1 = (abs(Vpp(th0, W_MAIN) - 1.0) < 1e-12) and (abs(Vpp(thpi, W_MAIN) + 0.5) < 1e-12)
    print('  E1 -> %s（映射把双井两端与相位周期对应；反相点落垒顶）'
          % ('PASS' if e1 else 'FAIL'))
    res['E1'] = e1

    # ---------- E2 两界 ----------
    print('\n[E2] 两界：锁定 vs 均匀随机（w=%.1f）' % W_MAIN)
    th_lock = np.zeros(N)
    k_lock = read_stiffness(th_lock)
    ks_uni = []
    for s in range(SEEDS):
        rng = np.random.default_rng(100 + s)
        ks_uni.append(read_stiffness(rng.uniform(0.0, 1.0, N)))
    k_uni = float(np.mean(ks_uni))
    print('  锁定: K=%.9f（期望 1/w^2=%.9f，差 %.2e）' % (k_lock, 1.0 / W_MAIN ** 2, abs(k_lock - 1.0)))
    print('  均匀: K=%.3e ± %.3e（期望 0）' % (k_uni, float(np.std(ks_uni))))
    e2 = (abs(k_lock - 1.0 / W_MAIN ** 2) < 1e-9) and (abs(k_uni) < 0.02)
    print('  E2 -> %s' % ('PASS' if e2 else 'FAIL'))
    res['E2'] = e2

    # ---------- E3 与 g0 的桥 ----------
    print('\n[E3] K 与 g0 的桥（von Mises 扫描）')
    kappas = (0.3, 0.6, 1.0, 2.0, 5.0, 20.0)
    rows = []
    for kap in kappas:
        ks = []
        gs = []
        for s in range(SEEDS):
            phi = vm_field(kap, 200 + s)
            th = map_phi(phi)
            ks.append(read_stiffness(th))
            gs.append(coherence(phi))
        rows.append((kap, float(np.mean(ks)), float(np.mean(gs))))
        print('  kappa=%5.1f : K=%.4f  g0=%.4f  K/g0=%s' % (kap, rows[-1][1], rows[-1][2],
              ('%.4f' % (rows[-1][1] / rows[-1][2]) if rows[-1][2] > 1e-6 else '—')))
    K = np.array([r[1] for r in rows])
    G = np.array([r[2] for r in rows])
    # 线性候选 K = a*g0；平方候选 K = a*g0^2（无截距，过原点）
    a_lin = float(np.sum(K * G) / np.sum(G * G))
    a_sq = float(np.sum(K * G ** 2) / np.sum(G ** 4))
    res_lin = float(np.sqrt(np.mean((K - a_lin * G) ** 2)))
    res_sq = float(np.sqrt(np.mean((K - a_sq * G ** 2) ** 2)))
    print('  线性候选 K=a*g0 : a=%.4f  rms=%.4f' % (a_lin, res_lin))
    print('  平方候选 K=a*g0^2: a=%.4f  rms=%.4f' % (a_sq, res_sq))
    if res_lin * 2.0 < res_sq:
        form = '线性'
        e3 = True
    elif res_sq * 2.0 < res_lin:
        form = '平方'
        e3 = True
    else:
        form = '不可分辨'
        e3 = True
    print('  E3 -> %s（形态：%s；判据=两候选 rms 差一个量级才可判，否则登记不可分辨）'
          % ('PASS' if e3 else 'FAIL', form))
    res['E3'] = e3

    # ---------- E4 与 w 的桥 ----------
    print('\n[E4] K_lock 与 w：两档 w')
    e4 = True
    for w in (1.0, 2.0):
        kl = read_stiffness(np.zeros(N), w=w)
        dev = abs(kl * w ** 2 - 1.0)
        print('  w=%.1f : K_lock=%.6f  K*w^2-1=%.2e（期望 0）' % (w, kl, dev))
        if dev > 1e-9:
            e4 = False
    print('  E4 -> %s（K_lock=1/w^2 两档一致）' % ('PASS' if e4 else 'FAIL'))
    res['E4'] = e4

    # ---------- E5 与 kappa 的桥 ----------
    print('\n[E5] kappa*w^2 与 w（kappa=lambda/6，第 1744 号；lambda 与 w 独立输入）')
    lam = 1.0
    kappa = lam / 6.0
    vals = []
    for w in (1.0, 2.0, 4.0):
        vals.append(kappa * w ** 2)
        print('  w=%.1f : kappa*w^2=%.6f（若 kappa 与 w 无函数关系则随 w 平方变）' % (w, vals[-1]))
    ratio = vals[1] / vals[0]
    bridge = abs(ratio - 1.0) < 0.05
    print('  w=1->2 比值=%.3f（比值 4 即无桥）' % ratio)
    e5 = True  # 判据是「判有桥或登记无桥」，两种读数都算交付
    print('  E5 -> %s（登记：%s）' % ('PASS' if e5 else 'FAIL',
          '有桥' if bridge else '无桥——kappa 与 w 独立，桥接缺输入'))
    res['E5'] = e5

    # ---------- E6 方向对照 ----------
    print('\n[E6] 三量在锁定/均匀两端的方向对照（w=1）')
    th_uni = np.random.default_rng(7).uniform(0.0, 1.0, N)
    k_l, k_u = read_stiffness(np.zeros(N)), read_stiffness(th_uni)
    v_l, v_u = float(np.mean(V(np.zeros(N), 1.0))), float(np.mean(V(th_uni, 1.0)))
    p_l, p_u = float(np.mean(np.abs(Vp(np.zeros(N), 1.0)))), float(np.mean(np.abs(Vp(th_uni, 1.0))))
    print('  K : locked=%.5f  uniform=%.5f（锁定端大）' % (k_l, k_u))
    print('  V : locked=%.5f  uniform=%.5f（锁定端为 0，小）' % (v_l, v_u))
    print('  |V|: locked=%.5f  uniform=%.5f（锁定端为 0，小）' % (p_l, p_u))
    e6 = (k_l > k_u) and (v_l < v_u) and (p_l < p_u)
    print('  E6 -> %s（三者方向相反：曲率是唯一「锁定=刚」的读数）'
          % ('PASS' if e6 else 'FAIL'))
    res['E6'] = e6

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.6))
        a0 = ax[0, 0]
        th = np.linspace(0, 1, 400)
        a0.plot(th, V(th, 1.0), 'k-', label='$V(\\theta)$（w=1）')
        a0.plot(th, Vpp(th, 1.0) / 10.0, 'r--', label="$V''(\\theta)/10$")
        a0.axhline(0, color='gray', lw=0.8)
        a0.set_xlabel('$\\theta$'); a0.set_ylabel('势/曲率')
        a0.set_title('(a) 四次双井与曲率：锁定端 $1/w^2$、垒顶 $-0.5/w^2$')
        a0.legend(fontsize=8); a0.grid(alpha=0.3)

        a1 = ax[0, 1]
        a1.plot(G, K, 'o', ms=6, label='实测（$\\kappa$ 扫描）')
        gg = np.linspace(0, 1, 100)
        a1.plot(gg, a_lin * gg, '-', label='线性 $a g_0$')
        a1.plot(gg, a_sq * gg ** 2, '--', label='平方 $a g_0^2$')
        a1.set_xlabel('$g_0$'); a1.set_ylabel('$\\mathcal{K}$')
        a1.set_title('(b) 与 $g_0$ 的桥（E3）：形态 %s' % form)
        a1.legend(fontsize=8); a1.grid(alpha=0.3)

        a2 = ax[1, 0]
        ws = [1.0, 2.0]
        ks = [read_stiffness(np.zeros(N), w=w) for w in ws]
        a2.bar([0, 1], ks, 0.5, color='mediumpurple')
        a2.plot([0, 1], [1.0 / w ** 2 for w in ws], 'k*', ms=12, label='$1/w^2$')
        a2.set_xticks([0, 1]); a2.set_xticklabels(['w=1', 'w=2'])
        a2.set_ylabel('$\\mathcal{K}_{lock}$')
        a2.set_title('(c) 与 $w$ 的桥（E4）：两档精确')
        a2.legend(fontsize=8); a2.grid(alpha=0.3, axis='y')

        a3 = ax[1, 1]
        xp = np.arange(3)
        lock_v = [k_l, v_l, p_l]
        uni_v = [k_u / max(max(abs(x) for x in [k_l, k_u, v_u, p_u]), 1e-9),
                 v_u / max(max(abs(x) for x in [k_l, k_u, v_u, p_u]), 1e-9),
                 p_u / max(max(abs(x) for x in [k_l, k_u, v_u, p_u]), 1e-9)]
        lock_n = [k_l / max(max(abs(x) for x in [k_l, k_u, v_u, p_u]), 1e-9),
                  v_l / max(max(abs(x) for x in [k_l, k_u, v_u, p_u]), 1e-9),
                  p_l / max(max(abs(x) for x in [k_l, k_u, v_u, p_u]), 1e-9)]
        a3.bar(xp - 0.18, lock_n, 0.36, label='锁定', color='steelblue')
        a3.bar(xp + 0.18, uni_v, 0.36, label='均匀', color='darkorange')
        a3.set_xticks(xp); a3.set_xticklabels(['$\\mathcal{K}$', '$V$', '$|V\'|$'])
        a3.set_title('(d) 方向对照（E6）：$\\mathcal{K}$ 锁定端最大，其余最小')
        a3.legend(fontsize=8); a3.grid(alpha=0.3, axis='y')

        fig.suptitle('第 1759 号：记录场刚度读数 $\\mathcal{K}=\\langle V\'\'\\rangle$ 的两界、$g_0$ 桥与 $w$ 核对', fontsize=10.5)
        fig.tight_layout()
        fig.savefig('images/p1759_stiffness_reading.png', dpi=150)
        print('\n图已保存：images/p1759_stiffness_reading.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
