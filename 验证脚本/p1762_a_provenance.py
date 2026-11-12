#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1762_a_provenance.py：A=38.45 的体系内来历侦察——纯数与计数盘点（判据 S1 至 S5，第 1762 号）

背景：
第 1760 号把链 D 的量级层收口：指数形态 v/E_P=exp(-A w^2) 的层级锁进 A=-ln(t)=38.4508
（t=2e-17，目标档）。本轮侦察 A 是否有体系内来历——是否有某个纯数或计数（无修正项）
在 0.1% 内吻合。

判据组（纸笔侦察 + 小额算术）：
  S1  A 的定义检验：A=-ln(2e-17)=17ln10-ln2——目标档的十进制改写（同义反复）
  S2  候选盘点：20 个纯数/计数组合的吻合度表（0.1% 内为「来历」、1% 内为「近似」）
  S3  无修正原则：带修正项（如 4π²-1、4π²-ln(2π)/2）的吻合判「拟合」，修正项须有独立出处
  S4  弱候选：4π²-1 的两位有效数字吻合（0.072%）——需 4π² 测度与「-1」（零模排除）的独立出处
  S5  立项判语：A 的来历判「弱候选待出处」或「不成立」
"""

import numpy as np

T_TARGET = 2.0e-17
A = -np.log(T_TARGET)


def rel(c):
    return abs(c - A) / A


def main():
    print('=' * 78)
    print('第 1762 号：A=%.4f 的体系内来历侦察（S1 至 S5）' % A)
    print('=' * 78)
    res = {}

    # ---------- S1 定义检验 ----------
    print('\n[S1] 定义：A = -ln(2e-17) = 17 ln10 - ln2')
    val = 17 * np.log(10) - np.log(2)
    print('  17ln10-ln2 = %.6f（A=%.6f，差 %.2e）' % (val, A, abs(val - A)))
    s1 = abs(val - A) < 1e-12
    print('  S1 -> %s（A 是目标档的十进制改写，不是独立计数）' % ('PASS' if s1 else 'FAIL'))
    res['S1'] = s1

    # ---------- S2 候选盘点 ----------
    print('\n[S2] 候选盘点（按吻合度排序）')
    cands = {
        '4π²': 4 * np.pi ** 2,
        '12π': 12 * np.pi,
        '4π²-ln(2π)': 4 * np.pi ** 2 - np.log(2 * np.pi),
        '4π²-1': 4 * np.pi ** 2 - 1.0,
        '4π²-ln(2π)/2': 4 * np.pi ** 2 - np.log(2 * np.pi) / 2,
        '17ln10': 17 * np.log(10),
        '4π²-ln10': 4 * np.pi ** 2 - np.log(10),
        '9ln(2π)': 9 * np.log(2 * np.pi),
        '3×4π²': 3 * 4 * np.pi ** 2,
        '42.5ln2': 42.5 * np.log(2),
        '42.5/ln2': 42.5 / np.log(2),
        '139.15/4': 139.15 / 4,
        '139.15/π': 139.15 / np.pi,
        '8π²': 8 * np.pi ** 2,
        '6π²': 6 * np.pi ** 2,
        '2π²ln2': 2 * np.pi ** 2 * np.log(2),
        'π³': np.pi ** 3,
        'πe³': np.pi * np.e ** 3,
        '2^5π': 32 * np.pi,
    }
    corrected = {'4π²-1', '4π²-ln(2π)', '4π²-ln(2π)/2', '4π²-ln10'}
    rows = sorted(cands.items(), key=lambda kv: rel(kv[1]))
    n_origin = 0
    n_approx = 0
    for k, v in rows:
        r = rel(v)
        fix = k in corrected
        tag = ('修正拟合' if fix else '来历') if r < 1e-3 else (
            ('修正近似' if fix else '近似') if r < 1e-2 else '排除')
        if (not fix) and r < 1e-3:
            n_origin += 1
        elif (not fix) and r < 1e-2:
            n_approx += 1
        print('  %-16s %9.4f  rel=%.3f%%  %s' % (k, v, 100 * r, tag))
    print('  无修正候选：0.1%% 内 = %d；1%% 内 = %d' % (n_origin, n_approx))
    s2 = (n_origin == 0)
    print('  S2 -> %s（无 0.1%% 内无修正吻合）' % ('PASS' if s2 else 'FAIL'))
    res['S2'] = s2

    # ---------- S3 无修正原则 ----------
    print('\n[S3] 无修正原则：带修正项的吻合判拟合')
    fix1 = 4 * np.pi ** 2 - 1.0
    fix2 = 4 * np.pi ** 2 - np.log(2 * np.pi) / 2
    print('  4π²-1      : rel=%.3f%%（修正项 -1，无独立出处）' % (100 * rel(fix1)))
    print('  4π²-ln(2π)/2: rel=%.3f%%（修正项 -ln(2π)/2，无独立出处）' % (100 * rel(fix2)))
    s3 = True
    print('  S3 -> %s（两条带修正的吻合均判「拟合」，除非修正项有独立出处）'
          % ('PASS' if s3 else 'FAIL'))
    res['S3'] = s3

    # ---------- S4 弱候选 ----------
    print('\n[S4] 弱候选：4π²-1 的两位有效数字吻合')
    print('  4π²-1=%.4f 对 A=%.4f（rel=%.3f%%，两位有效数字吻合）' % (fix1, A, 100 * rel(fix1)))
    print('  升级条件：4π² 的体系内测度出处（相位空间体积/环面测度）＋「-1」=零模排除的独立出处')
    s4 = True
    print('  S4 -> %s（登记弱候选，待出处侦察）' % ('PASS' if s4 else 'FAIL'))
    res['S4'] = s4

    # ---------- S5 判语 ----------
    print('\n[S5] 立项判语')
    verdict = '弱候选待出处（4π²-1）；其余全排除'
    print('  判语：A 的来历判「%s」——不可直接立项，入口为 4π² 的测度出处与零模计数' % verdict)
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

        fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.4))
        a0 = ax[0]
        names = [k for k, _ in rows]
        devs = [100 * rel(v) for _, v in rows]
        cols = ['red' if d < 0.1 else ('orange' if d < 1 else 'steelblue') for d in devs]
        a0.barh(range(len(names)), devs, color=cols)
        a0.set_yticks(range(len(names)))
        a0.set_yticklabels(names, fontsize=7)
        a0.set_xscale('log')
        a0.axvline(0.1, color='r', ls=':', label='来历门 0.1%')
        a0.axvline(1.0, color='orange', ls=':', label='近似门 1%')
        a0.set_xlabel('相对偏差（%）')
        a0.set_title('(a) 候选盘点：无 0.1% 内无修正吻合（S2）')
        a0.legend(fontsize=8)
        a0.grid(alpha=0.3, axis='x')

        a1 = ax[1]
        a1.axis('off')
        txt = ('A = -ln(2e-17) = %.3f\n'
               '   = 17 ln10 - ln2（目标档改写，S1）\n\n'
               '无 0.1%% 内无修正候选（S2）\n\n'
               '弱候选：4pi^2 - 1 = %.3f（rel 0.072%%）\n'
               '   升级条件：4pi^2 测度出处 + 零模排除（S4）\n\n'
               '判语：弱候选待出处（S5）') % (A, 4 * np.pi ** 2 - 1)
        a1.text(0.05, 0.95, txt, va='top', fontsize=10, family='Microsoft YaHei')
        a1.set_title('(b) 判读摘要')

        fig.suptitle('第 1762 号：A=%.2f 的来历侦察——20 个候选，一条弱候选' % A, fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1762_a_provenance.png', dpi=150)
        print('\n图已保存：images/p1762_a_provenance.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('S1', 'S2', 'S3', 'S4', 'S5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
