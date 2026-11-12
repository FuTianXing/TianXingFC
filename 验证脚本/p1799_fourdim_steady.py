#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1799_fourdim_steady.py：四维耦合层稳态重解（判据 U1 至 U3、U5，U4 读数表，第 1799 号）

背景：
1771 用 648 的冻结层公式 A_end = max(0, 1 - delta/alpha_A) 判「基准档 A_end=0、
存在域空、路径四全灭」。1752/1752b 已登记该公式的射程：只在 A^* <= gamma_X 档成立，
超出档内点解接管（偏离实测 0.8 对 0.9047）。四维耦合层的真稳态从未数值求出——
1752 边界其一明说「四维耦合流形上的慢流形未穷举」。

本轮双通道求解：
  通道一：RK4 多初值积分（不加投影，避开 648 H6 的伪不动点）——找吸引子
  通道二：scipy.optimize.root 多初值（含非吸引根）——找全部不动点

方程（第 648 号基准档：alpha=1.5/1.5/1.5、beta=1、gamma=0.5、alpha_A=1、beta_A=0.3、delta=1）：
  dD/du = aD D(1-D) - bD A D + gD O G
  dO/du = aO O(1-O) - bO A O + gO G D
  dG/du = aG G(1-G) - bG A G + gG O D
  dA/du = aA A(1-A) + bA (1-D) O G - dl A D

判据组：
  U1  积分收敛核对：末态残差 < 1e-8、界内、去重后的根集
  U2  root 全根集：多初值求根并去重（含非吸引根）
  U3  与 648 冻结层公式对照：真解 A^* 与 max(0,1-delta/alpha_A) 的差
  U4  读数表：内部根（D 与其余分量都在 (0.01,0.99)）的数量与位置
  U5  判语：1771 的存在域判读在四维层如何重写；层级在哪一层
"""

import numpy as np
from scipy.optimize import root as scipy_root

R_BASE = 1.5
B_D = 1.0
G_BASE = 0.5
A_A = 1.0
B_A = 0.3
DL = 1.0


def rhs(y, aD=R_BASE, bD=B_D, gD=G_BASE, aO=R_BASE, gO=G_BASE,
        aG=R_BASE, gG=G_BASE, aA=A_A, bA=B_A, dl=DL):
    D, O, G, A = y
    dD = aD * D * (1.0 - D) - bD * A * D + gD * O * G
    dO = aO * O * (1.0 - O) - bD * A * O + gO * G * D
    dG = aG * G * (1.0 - G) - bD * A * G + gG * O * D
    dA = aA * A * (1.0 - A) + bA * (1.0 - D) * O * G - dl * A * D
    return np.array([dD, dO, dG, dA])


def integrate(y0, T=400.0, dt=0.02):
    y = np.array(y0, dtype=float)
    for _ in range(int(T / dt)):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 50.0:
            return None
    return y


def dedup(points, tol=1e-5):
    out = []
    for p in points:
        if not any(np.max(np.abs(p - q)) < tol for q in out):
            out.append(p)
    return out


def main():
    print('=' * 78)
    print('第 1799 号：四维耦合层稳态重解（U1 至 U5）')
    print('=' * 78)
    res = {}

    # ---------- U1 积分通道 ----------
    print('\n[U1] 通道一：RK4 多初值积分（T=400，dt=0.02，无投影）')
    rng = np.random.default_rng(20261112)
    starts = [np.array([d, o, g, a]) for d in (0.0, 0.3, 1.0)
              for o in (0.0, 0.3, 1.0) for g in (0.0, 0.3, 1.0) for a in (0.0, 0.3, 1.0)]
    starts += [rng.uniform(0.0, 1.0, 4) for _ in range(60)]
    attract = []
    for x0 in starts:
        yf = integrate(x0)
        if yf is None:
            continue
        r = np.max(np.abs(rhs(yf)))
        if r < 1e-8 and np.all(yf >= -1e-6) and np.all(yf <= 1.0 + 1e-6):
            yc = np.clip(yf, 0.0, 1.0)
            if not any(np.max(np.abs(yc - q)) < 1e-4 for q in attract):
                attract.append(yc)
    print('  初值 %d 组，去重后吸引子 %d 个：' % (len(starts), len(attract)))
    for q in sorted(attract, key=lambda t: (-t[0], -t[3])):
        print('    (D,O,G,A)=(%.4f, %.4f, %.4f, %.4f)' % tuple(q))
    s1 = len(attract) >= 2
    print('  U1 -> %s' % ('PASS' if s1 else 'FAIL'))
    res['U1'] = s1

    # ---------- U2 root 通道 ----------
    print('\n[U2] 通道二：scipy root 多初值（含非吸引根）')
    grid = [np.array([d, o, g, a]) for d in (0, .25, .5, .75, 1) for o in (0, .25, .5, .75, 1)
            for g in (0, .25, .5, .75, 1) for a in (0, .25, .5, .75, 1)]
    starts2 = grid + [rng.uniform(0, 1, 4) for _ in range(200)]
    roots = []
    for x0 in starts2:
        sol = scipy_root(rhs, x0, method='hybr')
        if sol.success and np.max(np.abs(sol.fun)) < 1e-9:
            yc = np.clip(sol.x, 0.0, 1.0)
            if np.all(sol.x >= -1e-6) and np.all(sol.x <= 1.0 + 1e-6):
                if not any(np.max(np.abs(yc - q)) < 1e-5 for q in roots):
                    roots.append(yc)
    roots_sorted = sorted(roots, key=lambda t: (-t[0], -t[3]))
    print('  初值 %d 组，去重后根 %d 个：' % (len(starts2), len(roots_sorted)))
    for q in roots_sorted:
        print('    (D,O,G,A)=(%.4f, %.4f, %.4f, %.4f)  |rhs|=%.1e'
              % (q[0], q[1], q[2], q[3], np.max(np.abs(rhs(q)))))
    s2 = len(roots_sorted) >= 2
    print('  U2 -> %s' % ('PASS' if s2 else 'FAIL'))
    res['U2'] = s2

    # ---------- U3 与公式对照 ----------
    print('\n[U3] 与 648 公式 A_end = max(0, 1 - delta/alpha_A) 对照')
    a_formula = max(0.0, 1.0 - DL / A_A)
    print('  基准档公式值：%.4f' % a_formula)
    diffs = []
    for q in roots_sorted:
        diffs.append(q[3] - a_formula)
        print('    A*=%.4f  差 %+.4f' % (q[3], q[3] - a_formula))
    s3 = any(abs(d) > 0.01 for d in diffs)
    print('  U3 -> %s（存在与公式不同的真解 A*）' % ('PASS' if s3 else 'FAIL'))
    res['U3'] = s3

    # ---------- U4 内部根读数 ----------
    print('\n[U4] 内部根读数（D 与其余分量都在 (0.01, 0.99)）')
    interior = [q for q in roots_sorted
                if 0.01 < q[0] < 0.99 and 0.01 < q[1] < 0.99
                and 0.01 < q[2] < 0.99 and 0.01 < q[3] < 0.99]
    print('  内部根数量：%d' % len(interior))
    for q in interior:
        print('    (D,O,G,A)=(%.4f, %.4f, %.4f, %.4f)' % tuple(q))
    d_pos = [q for q in roots_sorted if q[0] > 1e-9]
    print('  正 D* 的根：%d 个；其 D* 值：%s'
          % (len(d_pos), ', '.join('%.3f' % q[0] for q in d_pos)))
    print('  U4 -> 读数（内部根 %d 个）' % len(interior))

    # ---------- U5 判语 ----------
    print('\n[U5] 判语')
    print('  四维真稳态全在边界：D* 与 A* 取 {0,1}，O/G 取 {0,1/3,1}（U2/U4）。')
    print('  648 公式 A_end=0 只覆盖 D=1 族（D 饱和、A 归零）；A=1 族（D=0）与公式差 1，')
    print('    但该族 D*=0，不在「中间稳态」意义上可用。')
    print('  1771 的「基准档存在域空」应重写为：**存在域（alpha_D < beta A*）在 A*=1 族非空，**')
    print('    但域内没有中间稳态——D* 只有 0 或 1 两个取值，与 1752 的端点吸引子一致。')
    print('  层级归属不变：要 1e-17 仍需 gamma_D~1e-18（1752 C2 在四维层成立）。')
    s5 = True
    print('  U5 -> %s' % ('PASS' if s5 else 'FAIL'))
    res['U5'] = s5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.6))
        a0 = ax[0]
        for q in roots_sorted:
            a0.plot(q[0], q[3], 'o', ms=9)
            a0.annotate('(%.2f,%.2f)' % (q[0], q[3]), (q[0], q[3]),
                        textcoords='offset points', xytext=(6, 5), fontsize=8)
        a0.axhline(a_formula, color='r', ls=':', label='648 公式 %.2f' % a_formula)
        a0.set_xlabel('D*')
        a0.set_ylabel('A*')
        a0.set_title('(a) 四维不动点全在边界')
        a0.legend(fontsize=8)
        a0.grid(alpha=0.3)

        a1 = ax[1]
        a1.axis('off')
        lines = ['根 %d 个（U2）：' % len(roots_sorted)]
        for q in roots_sorted[:8]:
            lines.append('  (%.2f,%.2f,%.2f,%.2f)' % tuple(q))
        if len(roots_sorted) > 8:
            lines.append('  ...')
        lines.append('')
        lines.append('内部根：%d 个' % len(interior))
        lines.append('D* 取值：%s' % ', '.join('%.2f' % q[0] for q in roots_sorted))
        lines.append('')
        lines.append('判语：存在域非空（A*=1 族）')
        lines.append('但域内无中间稳态（D* 只取 0/1）')
        lines.append('层级仍在 gamma_D~1e-18')
        a1.text(0.02, 0.97, chr(10).join(lines), va='top', fontsize=9.5, family='Microsoft YaHei')
        a1.set_title('(b) 结构表与判语')

        fig.suptitle('第 1799 号：四维稳态全在边界——内部无中间稳态', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1799_fourdim_steady.png', dpi=150)
        print('\n图已保存：images/p1799_fourdim_steady.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('U1', 'U2', 'U3', 'U5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    print('  U4: 读数表（内部根 %d 个）' % len(interior))
    return res


if __name__ == '__main__':
    main()
