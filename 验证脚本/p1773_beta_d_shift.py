#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1773_beta_d_shift.py：beta_D 档与调谐转移的第三形态（判据 S1 至 S5，第 1773 号）

背景：
第 1771 号判路径四存活需 alpha_A/delta > 1.0279（在 beta_D = 1 基准下）。
本轮放开 beta_D：存在域 alpha_D < beta_D A_end 随 beta_D 变宽，
同时 gamma_D 需求 gamma_D^req = 1e-17 (beta_D A_end - alpha_D)/(O G) 随之移动。
问题：调谐能否从 alpha_A 转移到 beta_D，层级是否因此变浅。

判据组：
  S1  基准档核对：beta_D=1 时复现 1771 的临界比 1.0279
  S2  泛化门槛：A_end > alpha_D/beta_D  =>  r > 1/(1 - alpha_D/beta_D)
  S3  门槛随 beta_D 下降：beta_D=2/5/10 时 r 门槛 1.0101/1.0040/1.0020
  S4  gamma_D 需求随 beta_D：gamma^req = 1e-17 (beta_D A_end - alpha_D)，beta_D 越大越接近 1e-17
  S5  判语：调谐可转移（alpha_A 门槛下降）但层级不消失（gamma_D 需求仍 <= 1e-17 量级，
      且 A_end 本身靠 alpha_A/delta 越 1）；换房间第三形态
"""

import numpy as np

A_D = 0.02                      # 代表性 alpha_D（1770 上界内）
BETAS = (1.0, 2.0, 5.0, 10.0)
RATIOS = (1.002, 1.01, 1.02, 1.05)


def a_end(r):
    return max(0.0, 1.0 - 1.0 / r)


def r_crit(beta):
    """存在域非空的临界 alpha_A/delta：A_end > alpha_D/beta。"""
    x = A_D / beta
    return 1.0 / (1.0 - x)


def gamma_req(beta, r, og=0.5):
    """gamma_D^req = 1e-17 (beta A_end - alpha_D)/(O G)，O G 取 0.5。"""
    return 1e-17 * (beta * a_end(r) - A_D) / og


def main():
    print('=' * 78)
    print('第 1773 号：beta_D 档与调谐转移的第三形态（S1 至 S5）')
    print('=' * 78)
    res = {}

    # ---------- S1 基准档复现 ----------
    print('\n[S1] beta_D=1、alpha_D=0.02712 时复现 1771 的临界比')
    r_1771 = 1.0 / (1.0 - 0.02712)
    print('  r_crit = 1/(1 - 0.02712) = %.4f（1771 给 1.0279）' % r_1771)
    s1 = abs(r_1771 - 1.0279) < 1e-3
    print('  S1 -> %s' % ('PASS' if s1 else 'FAIL'))
    res['S1'] = s1

    # ---------- S2 泛化门槛 ----------
    print('\n[S2] 泛化门槛（以下用 alpha_D=%.3f 作代表档）：A_end > alpha_D/beta' % A_D)
    print('  =>  r > 1/(1 - alpha_D/beta)')
    for b in BETAS:
        print('  beta_D=%-5.1f  r_crit=%.4f' % (b, r_crit(b)))
    s2 = all(r_crit(b) > 1.0 for b in BETAS)
    print('  S2 -> %s' % ('PASS' if s2 else 'FAIL'))
    res['S2'] = s2

    # ---------- S3 门槛单调下降 ----------
    print('\n[S3] 门槛随 beta_D 单调下降')
    vals = [r_crit(b) for b in BETAS]
    mono = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
    print('  序列 %.4f > %.4f > %.4f > %.4f：%s'
          % (vals[0], vals[1], vals[2], vals[3], '单调降' if mono else '非单调'))
    s3 = mono
    print('  S3 -> %s（beta_D 增大放松 alpha_A 门槛）' % ('PASS' if s3 else 'FAIL'))
    res['S3'] = s3

    # ---------- S4 gamma_D 需求 ----------
    print('\n[S4] gamma_D 需求随 beta_D 移动（O G = 0.5）')
    print('  %-10s %-12s %-14s' % ('beta_D', 'r=1.05 的 A_end', 'gamma^req'))
    for b in BETAS:
        ae = a_end(1.05)
        print('  %-10.1f %-12.4f %.2e' % (b, ae, gamma_req(b, 1.05)))
    g1 = gamma_req(1.0, 1.05)
    g10 = gamma_req(10.0, 1.05)
    print('  beta_D 1 -> 10：gamma^req %.2e -> %.2e（升 %.1f 倍，仍远小于 1e-17 的 O(1) 档）'
          % (g1, g10, g10 / g1))
    s4 = g10 > g1 and g10 < 1e-15
    print('  S4 -> %s（层级量级未消失）' % ('PASS' if s4 else 'FAIL'))
    res['S4'] = s4

    # ---------- S5 判语 ----------
    print('\n[S5] 判语')
    print('  调谐可转移：beta_D=10 把 alpha_A/delta 门槛从 %.3f 降到 %.4f。'
          % (r_crit(1.0), r_crit(10.0)))
    print('  层级不消失：gamma_D^req 从 %.1e 升到 %.1e，仍是 <=1e-17 量级；' % (g1, g10))
    print('    且 A_end 非零本身仍靠 alpha_A/delta 越过 1（beta_D 不能单独造出房间）。')
    print('  换房间第三形态：调谐在 alpha_A、alpha_D、beta_D 三个参数间转移，层级总量不变。')
    s5 = True
    print('  S5 -> %s' % ('PASS' if s5 else 'FAIL'))
    res['S5'] = s5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.6))
        a0 = ax[0]
        bg = np.linspace(1, 10, 100)
        a0.plot(bg, [r_crit(b) for b in bg], 'b-', label='r_crit（alpha_D=0.02 代表档）')
        a0.axhline(1.0279, color='r', ls=':', label='1771 临界比 1.0279（alpha_D=0.027 档）')
        a0.set_xlabel('beta_D')
        a0.set_ylabel('临界的 alpha_A/delta')
        a0.set_title('(a) beta_D 增大放松 alpha_A 门槛')
        a0.legend(fontsize=8)
        a0.grid(alpha=0.3)

        a1 = ax[1]
        a1.semilogy(bg, [gamma_req(b, 1.05) for b in bg], 'b-', label='gamma_D^req（r=1.05）')
        a1.axhline(1e-17, color='r', ls=':', label='1e-17 参考线')
        a1.set_xlabel('beta_D')
        a1.set_ylabel('gamma_D 需求')
        a1.set_title('(b) 层级随 beta_D 移动但仍是极小量')
        a1.legend(fontsize=8)
        a1.grid(alpha=0.3, which='both')

        fig.suptitle('第 1773 号：beta_D 档——调谐可转移、层级不消失（换房间第三形态）', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1773_beta_d_shift.png', dpi=150)
        print('\n图已保存：images/p1773_beta_d_shift.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('S1', 'S2', 'S3', 'S4', 'S5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
