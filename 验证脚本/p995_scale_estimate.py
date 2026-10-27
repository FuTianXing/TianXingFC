# -*- coding: utf-8 -*-
"""第 995 号：锁定强度的能量标度估算。

判据 S1 至 S5。
体系能量标度下的 V/T 与 p = I1(V/T)/I0(V/T)。
p 与 1 的差用渐近式 1/(2x) 计算，避开浮点下溢。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

EV_PER_K = 1.16e-4 / 1e9  # 1 K = 8.617e-5 eV = 8.617e-14 GeV


def p_of_x(x):
    """Bessel 比，大 x 用渐近式。"""
    if x > 50:
        return 1.0 - 1.0 / (2.0 * x)
    from scipy.special import iv
    return float(iv(1, x) / iv(0, x))


def gap_of_x(x):
    """1 - p 的渐近裕度。"""
    return 1.0 / (2.0 * x)


SCALES = {
    'E_P': 1.22e19,
    'v': 246.0,
    'T_c': 6.5,
    'Lambda_QCD': 0.2,
    'm_e': 5.11e-4,
    'T_CMB': 2.725 * 8.617e-14,
}


def smoke():
    assert abs(p_of_x(1.0) - 0.4463899659) < 1e-6, '冒烟失败：p(1) 不等于 Bessel 比'
    assert abs(SCALES['T_CMB'] - 2.349e-13) / 2.349e-13 < 0.01, ('冒烟失败：CMB 换算', SCALES['T_CMB'])
    print('冒烟通过：p(1)=%.10f，T_CMB=%.3e GeV' % (p_of_x(1.0), SCALES['T_CMB']))


def S1():
    print('  S1 标度表（GeV）')
    for k, v in SCALES.items():
        print('    %-12s %.3e' % (k, v))
    ok = abs(SCALES['T_CMB'] - 2.349e-13) / 2.349e-13 < 0.01
    return ok, SCALES


def S2():
    Tc = SCALES['T_c']
    print('  S2 破缺时刻（T=T_c=%.1f GeV）' % Tc)
    rows = []
    for name in ('E_P', 'T_c', 'm_e'):
        V = SCALES[name]
        x = V / Tc
        p = p_of_x(x)
        rows.append((name, V, x, p))
        print('    V=%-6s V/T=%.3e  p=%.6f' % (name, x, p))
    ok = rows[0][3] > 0.99 and 0.3 < rows[1][3] < 0.6 and rows[2][3] < 1e-3
    return ok, rows


def S3():
    Tcmb = SCALES['T_CMB']
    print('  S3 今天（T=T_CMB=%.3e GeV）' % Tcmb)
    rows = []
    for name in ('E_P', 'T_c', 'm_e'):
        V = SCALES[name]
        x = V / Tcmb
        p = p_of_x(x)
        g = gap_of_x(x)
        rows.append((name, x, p, g))
        print('    V=%-6s V/T=%.3e  p=%.15f  1-p≈%.2e' % (name, x, p, g))
    ok = all(r[3] < 1e-9 for r in rows)
    return ok, rows


def S4(rows):
    gmin = min(r[3] for r in rows)
    which = [r[0] for r in rows if r[3] == gmin][0]
    print('  S4 最小饱和裕度 %.2e（V=%s 档）' % (gmin, which))
    return gmin < 1e-9, gmin


def S5():
    Tc = SCALES['T_c']
    V = 1e-3 * Tc
    p = p_of_x(V / Tc)
    print('  S5 区分力：V=1e-3 T_c 给 p=%.6f' % p)
    return p < 0.01, p


def make_figure(s2, s3):
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    xs = np.logspace(-2, 32, 400)
    ps = [p_of_x(x) for x in xs]
    ax.semilogx(xs, ps, color='#1f4e79', lw=1.8, label=r'$p=\mathrm{I}_1(x)/\mathrm{I}_0(x)$')
    for name, V, x, p in s2:
        ax.plot([x], [p], 'o', color='#c00000', ms=7)
        ax.annotate('破缺时 V=%s' % name, (x, p), textcoords='offset points',
                    xytext=(6, 8), fontsize=8, color='#c00000')
    for name, x, p, g in s3:
        ax.plot([x], [1.0], 's', color='#2e7d32', ms=6)
    ax.axhline(0.9, color='0.8', lw=0.8, ls='--')
    ax.set_xlabel('势垒温度比 $V/T$（对数）')
    ax.set_ylabel('锁定强度 $p$')
    ax.set_title('今天的锁定必然饱和；破缺时刻的 $p$ 由 $V$ 的量级决定（红点）')
    ax.legend(fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig('验证脚本/图-第995号-能量标度估算.png', dpi=150)
    print('图已保存：验证脚本/图-第995号-能量标度估算.png')


def main():
    print('第 995 号：锁定强度的能量标度估算\n')
    smoke()
    print('\nS1 标度表')
    ok1, _ = S1()
    print('\nS2 破缺时刻')
    ok2, s2 = S2()
    print('\nS3 今天')
    ok3, s3 = S3()
    print('\nS4 饱和裕度')
    ok4, _ = S4(s3)
    print('\nS5 区分力对照')
    ok5, _ = S5()
    make_figure(s2, s3)
    print('\n判据结果：S1 %s / S2 %s / S3 %s / S4 %s / S5 %s'
          % tuple('PASS' if x else 'FAIL' for x in (ok1, ok2, ok3, ok4, ok5)))
    print('结论：今天的完全单侧是自动的（V>T_CMB 即饱和），不构成对 V 的约束；'
          '破缺时刻的 p 由 V/T_c 决定，三个候选跨三个量级区，而 V 无微观来源。')


if __name__ == '__main__':
    main()
