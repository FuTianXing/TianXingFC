# -*- coding: utf-8 -*-
"""第 982 号：补法甲存在性审计——配对关联的作用通道归属。

判据 P1 至 P5。
P1 模态侧七种酉作用（第 663 号三类代表）；P2 时空侧 + 支内旋转；
P3 时空侧手征翻转（质量项型，核心问句）；P4 时空侧一般旋转（区分力对照）；
P5 完全关联态对照。

模型沿用第 707 号的 8 维载体：C^2_m (x) C^4_s，
T3 = sigma_z (x) I4，Gamma5 = I2 (x) diag(1,1,-1,-1)。
反例态 psi = 0.5|0,+1> + 0.5|0,+2> + 0.5|1,+1> - 0.5|1,+2>，模态约化 I/2。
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
SX = np.array([[0.0, 1.0], [1.0, 0.0]])
LJ = np.array([[0.0, 1.0], [-1.0, 0.0]])
LK = np.array([[0.0, 1j], [1j, 0.0]])
T3 = np.kron(SZ, I4)
G5 = np.kron(I2, np.diag([1.0, 1.0, -1.0, -1.0]))

TOL = 1e-12


def psi_counter():
    """第 707 号反例态。索引 i*4+j：模态 i，时空 j。"""
    p = np.zeros(8, dtype=complex)
    p[0] = 0.5      # |0,+1>
    p[1] = 0.5      # |0,+2>
    p[4] = 0.5      # |1,+1>
    p[5] = -0.5     # |1,+2>
    return p


def psi_full():
    """完全关联对照态 (|0,+1> + |1,-1>)/sqrt2。"""
    p = np.zeros(8, dtype=complex)
    p[0] = 1.0 / np.sqrt(2)
    p[6] = 1.0 / np.sqrt(2)
    return p


def corr(p):
    return float(np.real(p.conj() @ (T3 @ G5) @ p))


def modal(U):
    return np.kron(U, I4)


def spatial(U):
    return np.kron(I2, U)


def expi(M, theta):
    """exp(-i theta M)，M 厄米。"""
    w, v = np.linalg.eigh(M)
    return v @ np.diag(np.exp(-1j * theta * w)) @ v.conj().T


def smoke():
    """冒烟：反例态关联度 0、模态约化 I/2、完全关联态 1。"""
    p = psi_counter()
    assert abs(corr(p)) < TOL, '冒烟失败：反例态关联度非零'
    rho_m = np.zeros((2, 2), dtype=complex)
    for i in range(2):
        for k in range(2):
            rho_m[i, k] = np.sum(p[i * 4:(i + 1) * 4] * p[k * 4:(k + 1) * 4].conj())
    assert np.max(np.abs(rho_m - 0.5 * I2)) < TOL, ('冒烟失败：模态约化非 I/2', rho_m)
    assert abs(corr(psi_full()) - 1.0) < TOL, '冒烟失败：完全关联态关联度非 1'
    print('冒烟通过：反例态关联度 0、模态约化 I/2、完全关联态 1')


def P1_modal():
    p = psi_counter()
    ops = [
        ('I', I2),
        ('iI', 1j * I2),
        ('sigma_z', SZ),
        ('sigma_x', SX),
        ('L_j', LJ),
        ('L_k', LK),
        ('L_g(pi/2)', (I2 + LJ) / np.sqrt(2)),
    ]
    vals = []
    for name, U in ops:
        c = corr(modal(U) @ p)
        vals.append((name, c))
        print('  P1 %-10s 关联度 %+.3e' % (name, c))
    ok = all(abs(c) < TOL for _, c in vals)
    return ok, vals


def P2_plus(theta_list):
    p = psi_counter()
    vals = []
    for th in theta_list:
        c, s = np.cos(th), np.sin(th)
        U = np.eye(4, dtype=complex)
        U[0, 0], U[0, 1], U[1, 0], U[1, 1] = c, -s, s, c
        v = corr(spatial(U) @ p)
        vals.append((th, v))
        print('  P2 theta=%.3f 关联度 %+.3e' % (th, v))
    ok = all(abs(v) < TOL for _, v in vals)
    return ok, vals


def P3_chiral_flip(theta_list):
    """gamma_0 型：混合 (0,2) 与 (1,3)。"""
    p = psi_counter()
    g0 = np.zeros((4, 4))
    g0[0, 2] = g0[1, 3] = g0[2, 0] = g0[3, 1] = 1.0
    vals = []
    for th in theta_list:
        U = np.cos(th) * np.eye(4) - 1j * np.sin(th) * g0
        v = corr(spatial(U) @ p)
        vals.append((th, v))
        print('  P3 theta=%.3f 关联度 %+.3e' % (th, v))
    return True, vals


def P4_general(theta_list):
    """一般旋转：把 |+1> 与 |-1> 旋转成跨支叠加（非物理对照）。"""
    p = psi_counter()
    vals = []
    for th in theta_list:
        c, s = np.cos(th), np.sin(th)
        U = np.eye(4, dtype=complex)
        U[0, 0], U[0, 1] = c, -s
        U[2, 0], U[2, 1] = s, c
        v = corr(spatial(U) @ p)
        vals.append((th, v))
        print('  P4 theta=%.3f 关联度 %+.3e' % (th, v))
    ok = any(abs(v) > 1e-6 for _, v in vals)
    return ok, vals


def P5_control():
    p = psi_full()
    ops = [('I', I2), ('iI', 1j * I2), ('sigma_z', SZ), ('sigma_x', SX),
           ('L_j', LJ), ('L_k', LK), ('L_g(pi/2)', (I2 + LJ) / np.sqrt(2))]
    vals = []
    for name, U in ops:
        c = corr(modal(U) @ p)
        vals.append((name, c))
        print('  P5 完全关联态 %-10s 关联度 %+.6f' % (name, c))
    keep = [c for n, c in vals if n != 'L_g(pi/2)']
    mid = dict(vals)['L_g(pi/2)']
    ok = all(abs(abs(c) - 1.0) < TOL for c in keep) and abs(mid) < TOL
    return ok, vals


def make_figure(p2, p3, p4):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    th3 = [t for t, _ in p3]
    v3 = [v for _, v in p3]
    th4 = [t for t, _ in p4]
    v4 = [v for _, v in p4]
    axes[0].plot(th3, v3, 'o-', color='#c00000', lw=1.6, ms=5,
                 label='P3 手征翻转（质量项型）')
    axes[0].plot(th4, v4, 's--', color='#1f4e79', lw=1.6, ms=5,
                 label='P4 一般旋转（非物理对照）')
    axes[0].axhline(0, color='0.6', lw=0.8)
    axes[0].set_xlabel(r'作用参数 $\theta$')
    axes[0].set_ylabel(r'$\langle T_3\Gamma_5\rangle$')
    axes[0].set_title('物理型翻转给零，非物理旋转给非零')
    axes[0].legend(fontsize=9)

    names = [n for n, _ in p2]
    vals = [v for _, v in p2]
    xs = np.arange(len(vals))
    axes[1].bar(xs, vals, color='#2e7d32', width=0.55)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([r'$+\!_1$ 支内 $\theta=%.1f$' % t for t in names],
                            rotation=45, ha='right', fontsize=8)
    axes[1].set_ylabel(r'$\langle T_3\Gamma_5\rangle$')
    axes[1].set_ylim(-1e-12, 1e-12)
    axes[1].set_title('$+$ 支内旋转：恒为零（本征子空间不改变）')
    fig.tight_layout()
    fig.savefig('验证脚本/图-第982号-配对通道归属.png', dpi=150)
    print('图已保存：验证脚本/图-第982号-配对通道归属.png')


def main():
    print('第 982 号：补法甲存在性审计——配对关联的作用通道归属\n')
    smoke()
    thetas = [i * np.pi / 10 for i in range(11)]
    print('\nP1 模态侧七种酉作用（第 663 号三类代表）')
    ok1, p1 = P1_modal()
    print('\nP2 时空侧 + 支内旋转')
    ok2, p2 = P2_plus(thetas)
    print('\nP3 时空侧手征翻转（质量项型，核心问句）')
    ok3, p3 = P3_chiral_flip(thetas)
    print('\nP4 时空侧一般旋转（区分力对照）')
    ok4, p4 = P4_general(thetas)
    print('\nP5 完全关联态对照')
    ok5, p5 = P5_control()
    make_figure(p2, p3, p4)
    max3 = max(abs(v) for _, v in p3)
    max4 = max(abs(v) for _, v in p4)
    print('\n判据结果：P1 %s / P2 %s / P4 %s / P5 %s'
          % tuple('PASS' if x else 'FAIL' for x in (ok1, ok2, ok4, ok5)))
    print('P3 最大绝对值 %.3e（问句读数）；P4 最大绝对值 %.3e' % (max3, max4))
    if max3 < 1e-6 and max4 > 1e-6:
        print('结论：物理允许的单侧演化全无通道（模态侧零、+ 支内零、手征翻转零），'
              '只有非物理的一般旋转能产生配对；甲须走桥层新结构或非酉过程。')
    elif max3 > 1e-6:
        print('结论：手征翻转（质量项）即通道，甲可落在质量项与「质量=全纯反全纯混合」的既有定案上。')


if __name__ == '__main__':
    main()
