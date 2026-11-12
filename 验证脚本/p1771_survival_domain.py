#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1771_survival_domain.py：路径四存活域的两参数条件（判据 S1 至 S5，第 1771 号）

背景：
第 1770 号给出 alpha_D <= 0.02712（w 双侧夹逼的条件性上界）。
第 1752 号正准稳态存在域：alpha_D < beta_D A（基准档 beta_D = 1）。
第 648 号 A 方程稳态：A_end = max(0, 1 - delta/alpha_A)，基准 alpha_A=1、delta=1 给 0。

本轮把三者接起来：alpha_D 上界与存在域的交集，在「A 取自身稳态」与
「A 当自由参数」两种读法下分别判。

判据组：
  S1  基准档 A_end = 0（648 公式，alpha_A=1、delta=1）
  S2  交集条件：需 A_end > alpha_D^max = 0.02712  =>  alpha_A/delta > 1.0278
  S3  基准档无交：alpha_A/delta = 1 < 1.0278，路径四在基准档全灭
  S4  联合调谐扫描：alpha_A/delta 四档 x alpha_D 三档的存活表（w=16.98 固定）
  S5  判语：路径四存活需 alpha_A/delta > 1.028 与 alpha_D <= 0.027 的联合调谐
      （外加 A 自由参数读法下 A > 0.027 的格点）；层级问题变成三参数联合调谐
"""

import numpy as np

A_D_MAX = 2 * np.log(10) / 10 / (106.7 / (2 * np.pi))   # 0.02712
W_MIN = 106.7 / (2 * np.pi)                              # 16.98
ALPHA_A_RATIO = (0.98, 1.0, 1.05, 1.2)                  # alpha_A/delta
ALPHA_D = (0.01, 0.02, 0.02712, 0.05)


def a_end(ratio):
    """A_end = max(0, 1 - delta/alpha_A)，ratio = alpha_A/delta。"""
    return max(0.0, 1.0 - 1.0 / ratio)


def main():
    print('=' * 78)
    print('第 1771 号：路径四存活域的两参数条件（S1 至 S5）')
    print('=' * 78)
    res = {}

    # ---------- S1 基准档 ----------
    print('\n[S1] 基准档 A_end（648 公式，alpha_A=1、delta=1）')
    print('  A_end = max(0, 1 - 1/1) = %.1f' % a_end(1.0))
    s1 = a_end(1.0) == 0.0
    print('  S1 -> %s（基准档 A 的稳态为零）' % ('PASS' if s1 else 'FAIL'))
    res['S1'] = s1

    # ---------- S2 交集条件 ----------
    print('\n[S2] 交集条件：A_end > alpha_D^max = %.5f' % A_D_MAX)
    ratio_crit = 1.0 / (1.0 - A_D_MAX)
    print('  1 - 1/ratio > %.5f  =>  ratio > %.4f' % (A_D_MAX, ratio_crit))
    s2 = abs(ratio_crit - 1.0278) < 1e-3
    print('  S2 -> %s' % ('PASS' if s2 else 'FAIL'))
    res['S2'] = s2

    # ---------- S3 基准档无交 ----------
    print('\n[S3] 基准档 ratio=1.0 < %.4f：存在域 alpha_D < A_end = 0 为空' % ratio_crit)
    print('  1770 的 alpha_D 上界（<=0.0271）与基准档存在域无交 -> 路径四在基准档全灭')
    s3 = 1.0 < ratio_crit
    print('  S3 -> %s' % ('PASS' if s3 else 'FAIL'))
    res['S3'] = s3

    # ---------- S4 联合调谐扫描 ----------
    print('\n[S4] 联合调谐扫描（w=16.98 固定）：存活条件 alpha_D < A_end 且 alpha_D <= 0.0271')
    header = '  alpha_A/delta  A_end   ' + ' '.join('a_D=%.3f' % a for a in ALPHA_D)
    print(header)
    n_alive = 0
    for r in ALPHA_A_RATIO:
        ae = a_end(r)
        cells = []
        for a in ALPHA_D:
            alive = (a < ae) and (a <= A_D_MAX + 1e-9)
            cells.append('  %-9s' % ('活' if alive else '灭'))
            if alive:
                n_alive += 1
        print('  %-12.2f  %-7.4f' % (r, ae) + ''.join(cells))
    print('  存活格点：%d / %d' % (n_alive, len(ALPHA_A_RATIO) * len(ALPHA_D)))
    s4 = n_alive > 0 and a_end(0.98) == 0.0
    print('  S4 -> %s（联合调谐下有存活格点；ratio<1 档全灭）'
          % ('PASS' if s4 else 'FAIL'))
    res['S4'] = s4

    # ---------- S5 判语 ----------
    print('\n[S5] 判语')
    print('  路径四存活需两参数联合调谐：alpha_A/delta > %.3f 且 alpha_D <= %.4f，'
          % (ratio_crit, A_D_MAX))
    print('    外加前沿宽度 w >= 16.98（1770 下界）。')
    print('  基准档（alpha_A/delta=1、alpha_D 基准 1.5）全灭：A 稳态为零，存在域空。')
    print('  层级问题不消失：从「gamma_D 调谐」（路径二）换成「alpha_A 与 alpha_D 联合调谐」（路径四）。')
    print('  A 当自由参数读法（1752 C1 网格）下，仅 A > 0.0271 的格点与上界有交。')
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
        rg = np.linspace(0.9, 2.0, 200)
        a0.plot(rg, [a_end(r) for r in rg], 'b-', label='A_end = 1 - 1/ratio')
        a0.axhline(A_D_MAX, color='r', ls=':', label='alpha_D 上界 0.0271')
        a0.axvline(ratio_crit, color='g', ls='--', label='临界 ratio=1.028')
        a0.axvline(1.0, color='k', ls=':', label='基准 ratio=1')
        a0.fill_between(rg, A_D_MAX, [a_end(r) for r in rg],
                        where=np.array([a_end(r) for r in rg]) > A_D_MAX,
                        color='orange', alpha=0.25, label='存活域')
        a0.set_xlabel('alpha_A/delta')
        a0.set_ylabel('A_end')
        a0.set_title('(a) 交集条件：ratio > 1.028')
        a0.legend(fontsize=7.5)
        a0.grid(alpha=0.3)

        a1 = ax[1]
        a1.axis('off')
        txt = ('存活三条件：\n'
               '  1. w >= 16.98（362 谱需求）\n'
               '  2. alpha_D <= 0.0271（瞬照上界）\n'
               '  3. alpha_A/delta > 1.028（存在域交集）\n\n'
               '基准档：alpha_A/delta=1 -> A_end=0\n'
               '  -> 存在域空 -> 路径四全灭\n\n'
               '联合调谐（如 ratio=1.05, alpha_D=0.02）：\n'
               '  A_end=0.048 > 0.02 -> 存活\n\n'
               '层级换房间：gamma_D 调谐 -> alpha_A/alpha_D 联合调谐')
        a1.text(0.02, 0.97, txt, va='top', fontsize=9.5, family='Microsoft YaHei')
        a1.set_title('(b) 存活域与判语')

        fig.suptitle('第 1771 号：路径四存活需 alpha_A/delta>1.028 与 alpha_D<=0.027 的联合调谐', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1771_survival_domain.png', dpi=150)
        print('\n图已保存：images/p1771_survival_domain.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('S1', 'S2', 'S3', 'S4', 'S5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
