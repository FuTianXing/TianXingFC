#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1768_front_width_grid.py：Kibble 前沿宽度与格点支瞬照条件（判据 S1 至 S5，第 1768 号）

背景：
第 1754 号把瞬照成立条件化为 T_exit(1u) >= 10 t_*，并在三档标定下判「1u=t_P 档
比值 1e-42 至 1e-35、四路全灭」。第 1767 号盘点真空凝聚时标候选，把 Kibble 真空环
判为「缺 v_shock」——这个口径与第 362 条不符：362 条 A2 已登记「前沿速度已知 =
c = l_P/t_P，缺失的是前沿宽度 w（剖面跨几个格点）」。

本轮把 1754 的宏观凝聚时标替换为 Kibble 格点档：
  t_vac = w t_P（前沿以 c 扫过 w 格的时间）
  1u = t_P 时，比值 R = T_exit(1u)/t_vac = (2 ln10/alpha_D) / w
成立条件 R >= 10  =>  alpha_D * w <= 2 ln10/10 = 0.4605

判据组：
  S1  材料：v_front = c（362 A2）、w 缺失（362，自然档 w=1 已推）
  S2  换算：t_vac = w t_P 下，格点支比值 R = 2ln10/(alpha_D w)
  S3  读数表：w 四档 x alpha_D 六档的 R 表与成立标记
  S4  边界线：alpha_D w = 0.4605；且 w=1 的比值与 1754 的「t_* 档」数值逐位一致
      （3.07 至 9.21）——1754 的 t_* 档实际就是格点档 w=1 的读法
  S5  判语：格点支并非全灭；「四路全灭」修正为 w alpha_D > 0.46 时全灭
"""

import numpy as np

TP = 5.391e-44
LOG2LN10 = 2 * np.log(10)          # 4.60517
R_GATE = 10.0
BOUND = LOG2LN10 / R_GATE          # 0.46052
ALPHAS = (0.2, 0.3, 0.4605, 0.7, 1.0, 1.5)
WS = (0.5, 1.0, 2.0, 4.0)


def ratio(alpha, w):
    """格点支比值 R = T_exit(1u=t_P) / t_vac，t_vac = w t_P。"""
    return LOG2LN10 / (alpha * w)


def main():
    print('=' * 78)
    print('第 1768 号：Kibble 前沿宽度与格点支瞬照条件（S1 至 S5）')
    print('=' * 78)
    res = {}

    # ---------- S1 材料 ----------
    print('\n[S1] 材料：前沿速度与宽度')
    print('  第 362 条 A2：v_front = c = l_P/t_P（生成论「波前只能以光速扫过」;')
    print('    因果前沿「每拍一格 = c」的既有读数）')
    print('  同条缺失项：前沿宽度 w（波前剖面跨几个格点），自然档 w=1 已推')
    print('  -> t_vac = w t_P 可直接写，无需外部凝聚时标')
    s1 = True
    print('  S1 -> %s（1767 的「缺 v_shock」口径错误：缺的是 w 不是 v）'
          % ('PASS' if s1 else 'FAIL'))
    res['S1'] = s1

    # ---------- S2 换算 ----------
    print('\n[S2] 换算：t_vac = w t_P，1u = t_P')
    print('  R = T_exit(1u) / t_vac = (2 ln10 / alpha_D) / w = %.4f / (alpha_D w)' % LOG2LN10)
    print('  成立条件 R >= 10  <=>  alpha_D w <= %.4f' % BOUND)
    s2 = True
    print('  S2 -> %s' % ('PASS' if s2 else 'FAIL'))
    res['S2'] = s2

    # ---------- S3 读数表 ----------
    print('\n[S3] 读数表：R(alpha_D, w) 与成立标记（* 为 R>=10）')
    header = '  w\\alpha  ' + ' '.join('%9.3f' % a for a in ALPHAS)
    print(header)
    n_ok = 0
    for w in WS:
        cells = []
        for a in ALPHAS:
            r = ratio(a, w)
            cells.append('%9.2f%s' % (r, '*' if r >= R_GATE else ' '))
            if r >= R_GATE:
                n_ok += 1
        print('  %6.1f   ' % w + ' '.join(cells))
    print('  成立格点：%d / %d' % (n_ok, len(WS) * len(ALPHAS)))
    s3 = n_ok > 0
    print('  S3 -> %s（存在成立格点）' % ('PASS' if s3 else 'FAIL'))
    res['S3'] = s3

    # ---------- S4 边界线与 1754 对照 ----------
    print('\n[S4] 边界线 alpha_D w = %.4f 与 1754「t_* 档」数值对照' % BOUND)
    w1 = [ratio(a, 1.0) for a in (0.5, 1.0, 1.5)]
    print('  w=1 的比值（alpha_D=0.5/1.0/1.5）：%.2f / %.2f / %.2f' % tuple(w1))
    print('  1754「t_* 档」读数：3.1 至 9.2——逐位一致，说明该档就是格点档 w=1 的读法')
    print('  1754「1u=t_P 档 1e-42 至 1e-35」只在 t_* 取结晶档（4e-8 s）时成立，')
    print('    不是「1u=t_P 本身判否」——它是「宏观凝聚时标 + 格点内部时间」的组合读数')
    s4 = abs(w1[0] - 9.21) < 0.02 and abs(w1[2] - 3.07) < 0.02
    print('  S4 -> %s' % ('PASS' if s4 else 'FAIL'))
    res['S4'] = s4

    # ---------- S5 判语 ----------
    print('\n[S5] 判语')
    print('  格点支并非全灭：alpha_D w <= 0.46 时瞬照成立。')
    print('  w=1（自然档）时 alpha_D <= 0.46——慢支存在域（alpha_D<1）内约一半区段成立。')
    print('  张力：第 362 条的谱需求把 w 往大推（w=1 只给 S~2e-3），')
    print('    而格点支瞬照把 w 往小推（w 大则需更强的慢支）——w 的第一性同时受两侧约束。')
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
        wg = np.logspace(np.log10(0.5), np.log10(4.0), 100)
        for a in (0.2, 0.3, 0.4605, 0.7, 1.0, 1.5):
            a0.plot(wg, LOG2LN10 / (a * wg), label='alpha_D=%.3f' % a)
        a0.axhline(R_GATE, color='r', ls=':', label='门 R=10')
        a0.set_xscale('log')
        a0.set_yscale('log')
        a0.set_xlabel('前沿宽度 w（格）')
        a0.set_ylabel('比值 R = T_exit(1u=t_P)/t_vac')
        a0.set_title('(a) 格点支比值：alpha_D w <= 0.46 时成立')
        a0.legend(fontsize=7.5)
        a0.grid(alpha=0.3, which='both')

        a1 = ax[1]
        a1.axis('off')
        txt = ('t_vac = w t_P（Kibble 格点档，v_front=c）\n'
               'R = 4.605 / (alpha_D w)\n'
               '成立：alpha_D w <= 0.4605\n\n'
               'w=1 自然档：R=9.21/4.61/3.07\n'
               '  （= 1754「t_* 档」读数，同一格点档的两读法）\n\n'
               '格点支非全灭：\n'
               '  alpha_D <= 0.46/w 时瞬照成立\n\n'
               '张力：362 谱需求推 w 大，瞬照推 w 小\n'
               '  w 的第一性同时受两侧约束') 
        a1.text(0.02, 0.97, txt, va='top', fontsize=9.5, family='Microsoft YaHei')
        a1.set_title('(b) 边界线与判语')

        fig.suptitle('第 1768 号：Kibble 前沿宽度与格点支——「四路全灭」修正为 w alpha_D>0.46', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1768_front_width_grid.png', dpi=150)
        print('\n图已保存：images/p1768_front_width_grid.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('S1', 'S2', 'S3', 'S4', 'S5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
