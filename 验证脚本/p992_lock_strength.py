# -*- coding: utf-8 -*-
"""第 992 号：锁定强度的动力学来源——相位锁定的势垒温度比。

判据 R1 至 R5。
R1 解析式数值验证；R2 单调性与端点；R3 反解表；R4 与 987 的桥接；
R5 区分力对照。

模型：相位 phi 在余弦势阱 -V cos(phi) 中热平衡，锁定强度
p = <cos phi> = I1(V/T)/I0(V/T)。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

I2 = np.eye(2)
I4 = np.eye(4)
SZ = np.diag([1.0, -1.0])
T3 = np.kron(SZ, I4)
G5 = np.kron(I2, np.diag([1.0, 1.0, -1.0, -1.0]))


def p_numeric(x, n=40001):
    """热分布下的 <cos phi>。"""
    phi = np.linspace(-np.pi, np.pi, n)
    w = np.exp(x * np.cos(phi))
    return float(np.trapezoid(np.cos(phi) * w, phi) / np.trapezoid(w, phi))


def p_bessel(x):
    from scipy.special import iv
    return float(iv(1, x) / iv(0, x))


def invert(target, lo=1e-6, hi=200.0):
    """给定 p，二分求 V/T。"""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if p_bessel(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def psi_counter():
    p = np.zeros(8, dtype=complex)
    p[0] = 0.5
    p[1] = 0.5
    p[4] = 0.5
    p[5] = -0.5
    return p


def corr_rho(rho):
    return float(np.real(np.trace(rho @ (T3 @ G5))))


def smoke():
    a = p_numeric(1.0)
    b = p_bessel(1.0)
    assert abs(a - b) < 1e-8, ('冒烟失败：数值与解析不符', a, b)
    print('冒烟通过：x=1 数值 %.10f 解析 %.10f' % (a, b))


def R1():
    xs = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    worst = 0.0
    for x in xs:
        a, b = p_numeric(x), p_bessel(x)
        rel = abs(a - b) / max(b, 1e-12)
        worst = max(worst, rel)
        print('  R1 x=%5.1f 数值 %.10f 解析 %.10f 相对差 %.2e' % (x, a, b, rel))
    print('  R1 最大相对差 %.2e' % worst)
    return worst < 1e-6, worst


def R2():
    xs = np.linspace(0.0, 20.0, 16)
    ps = [p_bessel(x) for x in xs]
    mono = all(ps[i] < ps[i + 1] for i in range(len(ps) - 1))
    print('  R2 十六档 %s，p(0)=%.6f，p(20)=%.6f' % ('严格单调' if mono else '非单调', ps[0], ps[-1]))
    ok = mono and abs(ps[0]) < 1e-3 and abs(ps[-1] - 1.0) < 0.05
    return ok, ps


def R3():
    targets = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
    rows = []
    for t in targets:
        x = invert(t)
        back = p_bessel(x)
        rows.append((t, x, back))
        print('  R3 p=%.2f -> V/T=%.4f（代回 %.10f）' % (t, x, back))
    ok = all(abs(r[2] - r[0]) / r[0] < 1e-6 for r in rows)
    return ok, rows


def R4(rows):
    """把反解得到的 p 代入 987 的部分测量族，检验关联度 = p。"""
    v = psi_counter()
    r0 = np.outer(v, v.conj())
    proj0 = np.kron(np.array([[1.0, 0.0], [0.0, 0.0]]), I4)
    collapse = proj0 @ r0 @ proj0
    collapse = collapse / np.trace(collapse)
    worst = 0.0
    for t, x, _ in rows:
        p = t
        r = (1 - p) * r0 + p * collapse
        c = corr_rho(r)
        worst = max(worst, abs(c - p))
        print('  R4 p=%.2f（V/T=%.3f）关联度 %+.10f' % (p, x, c))
    print('  R4 最大偏差 %.2e' % worst)
    return worst < 1e-12, worst


def R5():
    lo = p_bessel(0.0)
    hi = p_bessel(60.0)
    print('  R5 V/T=0 给 p=%.6f；V/T=60 给 p=%.6f' % (lo, hi))
    return abs(lo) < 1e-12 and hi > 0.99, (lo, hi)


def make_figure(rows):
    xs = np.linspace(0, 20, 400)
    ps = [p_bessel(x) for x in xs]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(xs, ps, color='#1f4e79', lw=1.8, label=r'$p=\mathrm{I}_1(V/T)/\mathrm{I}_0(V/T)$')
    ax.plot([r[1] for r in rows], [r[0] for r in rows], 'o', color='#c00000',
            ms=6, label='反解点（给定 p 求 V/T）')
    ax.axhline(0.5, color='0.8', lw=0.8, ls='--')
    ax.axhline(0.9, color='0.8', lw=0.8, ls='--')
    ax.set_xlabel('势垒温度比 $V/T$')
    ax.set_ylabel('锁定强度 $p$')
    ax.set_title('锁定强度由势垒与涨落之比定标：$p=0.5$ 需 $V/T\\approx1.16$，$p=0.9$ 需 $\\approx5.30$')
    ax.legend(fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig('验证脚本/图-第992号-锁定强度的定标.png', dpi=150)
    print('图已保存：验证脚本/图-第992号-锁定强度的定标.png')


def main():
    print('第 992 号：锁定强度的动力学来源\n')
    smoke()
    print('\nR1 解析式数值验证')
    ok1, _ = R1()
    print('\nR2 单调性与端点')
    ok2, _ = R2()
    print('\nR3 反解表')
    ok3, rows = R3()
    print('\nR4 与 987 的桥接')
    ok4, _ = R4(rows)
    print('\nR5 区分力对照')
    ok5, _ = R5()
    make_figure(rows)
    print('\n判据结果：R1 %s / R2 %s / R3 %s / R4 %s / R5 %s'
          % tuple('PASS' if x else 'FAIL' for x in (ok1, ok2, ok3, ok4, ok5)))
    print('结论：锁定强度有动力学来源（势垒温度比），反解表给出定标；'
          '缺口下移为「势垒 V 的微观来源」。')


if __name__ == '__main__':
    main()
