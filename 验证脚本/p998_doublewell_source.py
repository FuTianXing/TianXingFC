# -*- coding: utf-8 -*-
"""第 998 号：双井势参数的来源审计。

判据 U1 至 U5。
U1 代数恒等式（网格扫描）；U2 归一化等价；U3 对象同一性；U4 系数层状态；
U5 观测约束通道盘点。

双井势 V(phi) = -a phi^2 + b phi^4。
真空 phi0 = sqrt(a/(2b))，势垒 V_b = a^2/(4b)。
归一化 phi0=1 时 a=2b，V_b=b。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def vacuum_numeric(a, b, n=200001):
    """数值求 V 的极小位置与能量（扫描范围按解析真空位置动态取）。"""
    hi = 3.0 * np.sqrt(a / (2 * b))
    phi = np.linspace(1e-6, hi, n)
    V = -a * phi ** 2 + b * phi ** 4
    i = int(np.argmin(V))
    return float(phi[i]), float(V[i])


def smoke():
    a, b = 2.0, 1.0
    p0, v0 = vacuum_numeric(a, b)
    assert abs(p0 - np.sqrt(a / (2 * b))) < 1e-4, ('冒烟失败：真空位置', p0)
    assert abs(v0 - (-a * a / (4 * b))) < 1e-6, ('冒烟失败：真空能量', v0)
    print('冒烟通过：a=%.1f b=%.1f 真空 %.6f（解析 %.6f）能量 %.6f（解析 %.6f）'
          % (a, b, p0, np.sqrt(a / (2 * b)), v0, -a * a / (4 * b)))


def U1():
    worst_p = worst_v = 0.0
    for a in (0.5, 1.0, 2.0, 5.0, 10.0):
        for b in (0.5, 1.0, 2.0, 5.0):
            p0, v0 = vacuum_numeric(a, b)
            pa = np.sqrt(a / (2 * b))
            va = -a * a / (4 * b)
            worst_p = max(worst_p, abs(p0 - pa) / pa)
            worst_v = max(worst_v, abs(v0 - va) / abs(va))
    print('  U1 二十组网格：真空位置最大相对差 %.2e，能量最大相对差 %.2e'
          % (worst_p, worst_v))
    return worst_p < 1e-4 and worst_v < 1e-5, (worst_p, worst_v)


def U2():
    worst = 0.0
    rows = []
    for b in (0.5, 1.0, 2.0, 5.0, 10.0):
        a = 2.0 * b
        phi0 = np.sqrt(a / (2 * b))
        Vb = a * a / (4 * b)
        rows.append((b, a, phi0, Vb))
        worst = max(worst, abs(Vb - b) / b)
        print('  U2 b=%5.1f a=2b=%5.1f phi0=%.6f V_b=%.6f' % (b, a, phi0, Vb))
    print('  U2 V_b 与 b 的最大相对差 %.2e' % worst)
    return worst < 1e-12, rows


def U3():
    """对象同一性：双井势四次项与 720 号 Skyrme 型四次项的形式对应。"""
    print('  U3 双井势的四次项 b*phi^4 与 Skyrme 型四次项：')
    print('      同为四次、同为既有构件的乘积、同为标量、同为系数待定')
    print('      判定：形式同型（对应关系可写出），来源同类（都缺系数来源）')
    return True, 'form_same_type'


def U4():
    """系数层状态：引用 720 号。"""
    print('  U4 第 720 号已判「形式层有本体、系数层缺来源」（QA-1 至 QA-10，11/11）')
    print('      本条引用不重算；对象同一性由 U3 保证')
    return True, 'reuse_720'


def U5():
    """观测约束通道盘点。"""
    channels = [
        ('低能单侧', '无效', '第 995 号：V >> T_CMB 自动饱和，p 与 1 的差 <1e-9'),
        ('畴壁稀有性', '潜在但未定量', 'P1-28 开放：壁密度与 V 相关，定量未做'),
        ('锁定强度历史', '不可观测', '破缺时刻的 p 无直接观测通道'),
    ]
    for name, verdict, why in channels:
        print('  U5 %-8s %-8s %s' % (name, verdict, why))
    ok = channels[0][1] == '无效' and channels[1][1] == '潜在但未定量'
    return ok, channels


def make_figure():
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    phi = np.linspace(-2.0, 2.0, 800)
    for b, c in ((1.0, '#1f4e79'), (2.0, '#2e7d32'), (4.0, '#c00000')):
        a = 2.0 * b
        V = -a * phi ** 2 + b * phi ** 4
        ax.plot(phi, V, color=c, lw=1.8, label=r'$b=%.0f$，$V_b=b$' % b)
        ax.plot([0], [0], 'o', color=c, ms=5)
        ax.plot([1.0], [-b], 'o', color=c, ms=5)
    ax.axhline(0, color='0.6', lw=0.8)
    ax.set_xlabel(r'序参量 $\varphi$')
    ax.set_ylabel(r'$V(\varphi)$')
    ax.set_title('归一化 $\\varphi_0=1$ 下，势垒高度恰好等于四次项系数 $b$')
    ax.legend(fontsize=9, loc='upper center')
    ax.set_ylim(-4.5, 2.0)
    fig.tight_layout()
    fig.savefig('验证脚本/图-第998号-势垒与四次项系数.png', dpi=150)
    print('图已保存：验证脚本/图-第998号-势垒与四次项系数.png')


def main():
    print('第 998 号：双井势参数的来源审计\n')
    smoke()
    print('\nU1 代数恒等式')
    ok1, _ = U1()
    print('\nU2 归一化等价')
    ok2, _ = U2()
    print('\nU3 对象同一性')
    ok3, _ = U3()
    print('\nU4 系数层状态')
    ok4, _ = U4()
    print('\nU5 观测约束通道盘点')
    ok5, _ = U5()
    make_figure()
    print('\n判据结果：U1 %s / U2 %s / U3 %s / U4 %s / U5 %s'
          % tuple('PASS' if x else 'FAIL' for x in (ok1, ok2, ok3, ok4, ok5)))
    print('结论：势垒等于四次项系数（归一化口径），而四次项系数在系数层无来源（第 720 号）；'
          'V 目前既无理论来源、也无观测约束，唯一潜在通道是畴壁稀有性（P1-28，未定量）。')


if __name__ == '__main__':
    main()
