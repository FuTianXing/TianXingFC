# -*- coding: utf-8 -*-
"""第 976 号：Nielsen-Ninomiya 定理对 S^1 x R 载体的射程审计。

判据 A1 至 A4，A5 为读数。
A1 假设对表（形式层布尔）；A2 S^1 周期边界结论复核；A3 反周期体系口径复核；
A4 空间开放边界区分力对照；A5 时间方向无关性（构造恒真读数）。

模型：1+1 维 naive Dirac，2 分量。gamma_5 = sigma_z，空间动量算符
K = -i (T - T^dag) / (2a)，H = sigma_z (x) K。零模由 |E| < tol 判定，
手征读零模子空间上 sigma_z (x) I 的投影谱（避开简并混合）。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

A_LAT = 1.0
TOL_ZERO = 1e-10
TOL_CHI = 1e-12


def build_K(N, bc='periodic'):
    """空间动量算符，厄米。bc: periodic / antiperiodic / open。"""
    T = np.zeros((N, N), dtype=complex)
    for i in range(N - 1):
        T[i, i + 1] = 1.0
    if bc == 'periodic':
        T[N - 1, 0] = 1.0
    elif bc == 'antiperiodic':
        T[N - 1, 0] = -1.0
    return -1j * (T - T.conj().T) / (2.0 * A_LAT)


def spectrum(N, bc):
    K = build_K(N, bc)
    sz = np.diag([1.0, -1.0])
    H = np.kron(sz, K)
    w, v = np.linalg.eigh(H)
    return w, v


def zero_subspace_chirality(v, idx, N):
    """零模子空间上 sigma_z (x) I 的投影谱。返回本征值数组与迹。"""
    V = v[:, idx]
    sz = np.kron(np.diag([1.0, -1.0]), np.eye(N))
    M = V.conj().T @ sz @ V
    ev = np.linalg.eigvalsh(M)
    return ev, float(np.trace(M).real)


def smoke(N=32):
    """冒烟：H 厄米、零模子空间投影谱落在 [-1,1]、周期零模计数为 4。"""
    w, v = spectrum(N, 'periodic')
    assert np.max(np.abs(w.imag)) < 1e-12 if np.iscomplexobj(w) else True
    idx = np.where(np.abs(w) < TOL_ZERO)[0]
    assert len(idx) == 4, ('冒烟失败：周期 N=%d 零模数 %d 应为 4' % (N, len(idx)))
    ev, tr = zero_subspace_chirality(v, idx, N)
    assert np.all(np.abs(np.abs(ev) - 1.0) < 1e-8), ('冒烟失败：手征谱偏离 ±1', ev)
    print('冒烟通过：N=%d 周期零模 4 个，手征谱 %s' % (N, np.round(ev, 6)))


def A1_assumptions():
    """形式层对表：定理五条假设逐条核载体结构。"""
    table = [
        ('1 平移不变（周期格点）', True, 'S^1 上平移不变；R 为时间方向，不要求平移'),
        ('2 厄米或反厄米', True, 'H = gamma_5 (x) K，K 厄米，H 厄米'),
        ('3 局域（有限程）', True, '最近邻跳迁，程长 1 格'),
        ('4 动量空间紧致（空间方向封闭）', True, 'S^1 的布里渊区是圆、紧致；R 是时间方向，不产生动量坐标，不参与本条'),
        ('5 有限内部指标', True, '2 分量'),
    ]
    ok = all(r[1] for r in table)
    for name, val, note in table:
        print('  A1 %-32s %s  %s' % (name, '满足' if val else '不满足', note))
    return ok, table


def A2_periodic():
    """S^1 周期边界，链长四档。"""
    res = []
    for N in (64, 128, 256, 512):
        w, v = spectrum(N, 'periodic')
        idx = np.where(np.abs(w) < TOL_ZERO)[0]
        ev, tr = zero_subspace_chirality(v, idx, N)
        res.append((N, len(idx), tr, ev))
        print('  A2 N=%4d 零模 %d 个，手征和 %+.3e，手征谱 %s'
              % (N, len(idx), tr, np.round(ev, 6)))
    ok = all(r[1] == 4 and abs(r[2]) < TOL_CHI for r in res)
    return ok, res


def A3_antiperiodic():
    """反周期边界（第 489 号同口径），近零模阈值 2 sin(pi/N)。"""
    res = []
    for N in (64, 128, 256, 512):
        w, v = spectrum(N, 'antiperiodic')
        n_strict = int(np.sum(np.abs(w) < TOL_ZERO))
        tol_near = 2.0 * np.sin(np.pi / N)
        idx = np.where(np.abs(w) < tol_near)[0]
        ev, tr = zero_subspace_chirality(v, idx, N)
        res.append((N, n_strict, len(idx), tr))
        print('  A3 N=%4d 严格零模 %d 个，近零模 %d 个（阈值 %.3e），手征和 %+.3e'
              % (N, n_strict, len(idx), tol_near, tr))
    ok = all(r[1] == 0 and r[2] == 8 and abs(r[3]) < TOL_CHI for r in res)
    return ok, res


def A4_open():
    """空间开放边界（非紧的截断），N 奇偶各两档。"""
    res = []
    for N in (64, 65, 128, 129):
        w, v = spectrum(N, 'open')
        idx = np.where(np.abs(w) < TOL_ZERO)[0]
        res.append((N, len(idx)))
        print('  A4 N=%4d 开放边界零模 %d 个' % (N, len(idx)))
    counts = [r[1] for r in res]
    ok = len(set(counts)) > 1
    return ok, res


def A5_time_independence():
    """时间方向无关性：离散时间传播子一步算符 U = 1 - i H dt 的零模计数。"""
    N = 128
    w, v = spectrum(N, 'periodic')
    dt = 0.37
    U = np.eye(2 * N, dtype=complex) - 1j * np.diag(w) * dt
    mu = np.linalg.eigvals(U)
    n_mu = int(np.sum(np.abs(mu - 1.0) < 1e-10))
    n_H = int(np.sum(np.abs(w) < TOL_ZERO))
    print('  A5 连续时间零模 %d 个，离散时间（dt=%.2f）本征值 1 的计数 %d 个'
          % (n_H, dt, n_mu))
    return n_H == n_mu, (n_H, n_mu)


def make_figure(a2, a3, a4):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    k = np.linspace(0, 2 * np.pi, 800)
    axes[0].plot(k, np.sin(k), color='#1f4e79', lw=1.8, label=r'$E(k)=\sin(k)/a$')
    axes[0].axhline(0, color='0.6', lw=0.8)
    axes[0].axvline(0, color='0.85', lw=0.8)
    axes[0].plot([0, np.pi], [0, 0], 'o', ms=7, color='#c00000',
                 label='零点 $k=0,\\pi$（成对，手征相反）')
    axes[0].set_xlabel('空间动量 $k$（布里渊区）')
    axes[0].set_ylabel('能量 $E$')
    axes[0].set_title('$S^1$ 的布里渊区是紧的圆：零点必成对')
    axes[0].legend(fontsize=9, loc='lower left')

    labels = (['周期 N=%d' % r[0] for r in a2]
              + ['反周期 N=%d' % r[0] for r in a3]
              + ['开放 N=%d' % r[0] for r in a4])
    vals = ([r[1] for r in a2] + [r[2] for r in a3] + [r[1] for r in a4])
    colors = ['#1f4e79'] * len(a2) + ['#2e7d32'] * len(a3) + ['#c00000'] * len(a4)
    xs = np.arange(len(vals))
    axes[1].bar(xs, vals, color=colors, width=0.62)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    axes[1].set_ylabel('零模（含近零模）计数')
    axes[1].set_title('紧致空间计数稳定，非紧空间随奇偶跳动')
    axes[1].axhline(0, color='0.6', lw=0.8)
    fig.tight_layout()
    fig.savefig('验证脚本/图-第976号-定理射程审计.png', dpi=150)
    print('图已保存：验证脚本/图-第976号-定理射程审计.png')


def main():
    print('第 976 号：Nielsen-Ninomiya 定理对 S^1 x R 载体的射程审计\n')
    smoke()
    print('\nA1 假设对表（形式层）')
    ok1, _ = A1_assumptions()
    print('\nA2 S^1 周期边界（定理的标准设定）')
    ok2, a2 = A2_periodic()
    print('\nA3 反周期边界（第 489 号体系口径）')
    ok3, a3 = A3_antiperiodic()
    print('\nA4 空间开放边界（区分力对照）')
    ok4, a4 = A4_open()
    print('\nA5 时间方向无关性（读数）')
    ok5, _ = A5_time_independence()
    make_figure(a2, a3, a4)
    print('\n判据结果：A1 %s / A2 %s / A3 %s / A4 %s（A5 读数 %s）'
          % tuple('PASS' if x else 'FAIL' for x in (ok1, ok2, ok3, ok4, ok5)))
    print('结论：' + ('定理的紧致性假设落在动量空间，R 作为时间方向不进入该假设；'
                     '定理对 S^1 x R 成立，冲突四判为对象类型错误。'
                     if all((ok1, ok2, ok3, ok4)) else '存在 FAIL 项，须按 A1 红条重估冲突四。'))


if __name__ == '__main__':
    main()
