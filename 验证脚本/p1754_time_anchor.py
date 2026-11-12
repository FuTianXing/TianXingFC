#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1754_time_anchor.py：瞬照近似的外部时标锚——DOGA 内部时间的标定域（判据 D1 至 D5，第 1754 号）

背景：
第 1752 号把四条调和路径判到底：路径一/二/三在 DOGA 方程组内不通（准稳态存在域窄、需
gD~1e-18 的层级调谐、内部无慢通道、快与小互斥），路径四（D 是粗粒化瞬照、时间尺度分离）
是唯一不转移层级的路径，但其分离比必须来自外部。本轮把「外部锚」判据化：
给定凝聚时标 t_*（第 W1 轮登记的结晶相变边界解 t_*=4.09e-8 s，及区间上端 1e-1 s），
DOGA 内部时间单位 1u 必须多大，瞬照近似才成立（D 在凝聚窗内几乎不变）？

抓手（第 1752 号 C3 的解析）：D 从 1e-17 到 1e-15 的离场时标 T_exit = 2 ln10 / alpha_D（内部单位），
数值与解析逐位。瞬照近似成立要求 T_exit * (1u 的物理值) >= 10 * t_*。

判据组：
  D1  三档标定（1u = t_P / t_* / 1 s）下 T_exit^phys 与 t_* 的比值表（aD 三档、t_* 两档）
  D2  成立门：比值 >= 10 的标定档（判据：t_P 档必 FAIL、1 s 档必 PASS——判据对锚敏感）
  D3  成立域：1u >= 10 t_* / T_exit = 10 t_* alpha_D / (2 ln10)，aD 三档、t_* 两档
  D4  慢支与存在域的兼容：正准稳态存在域 aD < bD A 与瞬照域的交集是否等于存在域
      （判据：1u >= 1 s 档下交集 = 存在域，瞬照不额外砍参数）
  D5  恒真对照：t_* 取两档时成立域跨 6 个量级以上（锚的选择直接移动域，判据不可绕过锚）
"""

import numpy as np

T_P = 5.391247e-44
T_STAR_LO = 4.09e-8
T_STAR_HI = 1.0e-1
U_ASSUMED = 1.0  # 1u = 1 s 档（宏观慢演化支）
ALPHAS = (0.5, 0.9, 1.5)
LN10 = np.log(10.0)


def t_exit(alpha_d):
    return 2.0 * LN10 / alpha_d


def main():
    print('=' * 78)
    print('第 1754 号：瞬照近似的外部时标锚（D1 至 D5）')
    print('=' * 78)
    res = {}

    # ---------- D1 三档标定的比值表 ----------
    print('\n[D1] T_exit^phys / t_* 比值表（比值 >= 10 为瞬照成立）')
    rows = []
    for alpha in ALPHAS:
        te = t_exit(alpha)
        for t_star, tag in ((T_STAR_LO, '下界 4.09e-8 s'), (T_STAR_HI, '上端 1e-1 s')):
            vals = []
            for scale, name in ((T_P, 't_P'), (t_star, 't_*'), (1.0, '1 s')):
                r = te * scale / t_star
                vals.append((name, r))
            rows.append((alpha, tag, te, vals))
            print('  aD=%.1f %s: T_exit=%.2f u; ' % (alpha, tag, te)
                  + '  '.join('%s比值=%.2e' % (n, r) for n, r in vals))
    res['D1'] = True  # 读数表，不设门

    # ---------- D2 成立门 ----------
    print('\n[D2] 成立门（>=10）：t_P 档必 FAIL、1 s 档必 PASS')
    ok = True
    for alpha, tag, te, vals in rows:
        d = dict(vals)
        if d['t_P'] >= 10.0:
            ok = False
        if d['1 s'] < 10.0:
            ok = False
    print('  D2 -> %s（判据对锚敏感）' % ('PASS' if ok else 'FAIL'))
    res['D2'] = ok

    # ---------- D3 成立域 ----------
    print('\n[D3] 成立域：1u >= 10 t_* alpha_D/(2 ln10)')
    doms = []
    for alpha in ALPHAS:
        for t_star, tag in ((T_STAR_LO, '下界'), (T_STAR_HI, '上端')):
            u_min = 10.0 * t_star * alpha / (2.0 * LN10)
            doms.append((alpha, tag, u_min))
            print('  aD=%.1f %s: 1u >= %.3e s（若 1u=1 s 档则自动满足=%s）'
                  % (alpha, tag, u_min, '是' if u_min <= 1.0 else '否'))
    lo = min(u for a, t, u in doms if t == '下界')
    hi = max(u for a, t, u in doms if t == '上端')
    d3 = (lo < 1.0) and (hi < 1.0)
    print('  D3 -> %s（下界最小 %.2e s、上端最大 %.2f s，均 <1 s：慢支标定下瞬照自动成立）'
          % ('PASS' if d3 else 'FAIL', lo, hi))
    res['D3'] = d3

    # ---------- D4 慢支与存在域兼容 ----------
    print('\n[D4] 慢支（aD<1）与瞬照域的兼容')
    aD_grid = np.linspace(0.3, 0.99, 40)
    u_min_grid = 10.0 * T_STAR_HI * aD_grid / (2.0 * LN10)
    compat = np.all(u_min_grid <= U_ASSUMED)
    print('  上端 t_*=%.1f s 档：aD in [0.3,0.99] 的成立域最大值 %.3f s（<=1 s：%s）'
          % (T_STAR_HI, u_min_grid.max(), '是' if compat else '否'))
    print('  D4 -> %s（1u>=1 s 档下瞬照域覆盖整个存在域，不额外砍参数）'
          % ('PASS' if compat else 'FAIL'))
    res['D4'] = compat

    # ---------- D5 恒真对照：锚的两档 ----------
    print('\n[D5] 恒真对照：t_* 两档的成立域跨度')
    span = None
    for alpha in (0.9,):
        u_lo = 10.0 * T_STAR_LO * alpha / (2.0 * LN10)
        u_hi = 10.0 * T_STAR_HI * alpha / (2.0 * LN10)
        span = u_hi / u_lo
        print('  aD=0.9: 域 %.2e 至 %.2e s，跨度 %.1e（>=6 量级）' % (u_lo, u_hi, span))
    d5 = span is not None and span >= 1e6
    print('  D5 -> %s（锚的选择直接移动域：t_* 不可绕过）'
          % ('PASS' if d5 else 'FAIL'))
    res['D5'] = d5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.6))
        a0 = ax[0, 0]
        al = np.linspace(0.3, 1.5, 100)
        te = 2.0 * LN10 / al
        for scale, name, col in ((T_P, '$1u=t_P$', 'steelblue'),
                                 (T_STAR_LO, '$1u=t_*$', 'seagreen'),
                                 (1.0, '$1u=1$ s', 'darkorange')):
            a0.semilogy(al, te * scale, '-', color=col, label=name)
        a0.axhline(T_STAR_LO, color='k', ls=':', lw=1, label='$t_*$ 下界')
        a0.axhline(T_STAR_HI, color='gray', ls='--', lw=1, label='$t_*$ 上端')
        a0.set_xlabel('$\\alpha_D$'); a0.set_ylabel('$T_{exit}^{phys}$（s）')
        a0.set_title('(a) 三档标定的离场时标（D1）')
        a0.legend(fontsize=8); a0.grid(alpha=0.3, which='both')

        a1 = ax[0, 1]
        labels = ['$t_P$', '$t_*$', '1 s']
        ratios_lo = []
        ratios_hi = []
        for alpha in (0.9,):
            tev = t_exit(alpha)
            for scale in (T_P, T_STAR_LO, 1.0):
                ratios_lo.append(tev * scale / T_STAR_LO)
                ratios_hi.append(tev * scale / T_STAR_HI)
        xpos = np.arange(3)
        a1.bar(xpos - 0.18, ratios_lo, 0.36, label='$t_*$ 下界', color='seagreen')
        a1.bar(xpos + 0.18, ratios_hi, 0.36, label='$t_*$ 上端', color='goldenrod')
        a1.axhline(10.0, color='r', ls=':', lw=1, label='成立门 10')
        a1.set_yscale('log')
        a1.set_xticks(xpos); a1.set_xticklabels(labels)
        a1.set_ylabel('$T_{exit}^{phys}/t_*$')
        a1.set_title('(b) 比值表：标定决定成立与否（D2）')
        a1.legend(fontsize=8); a1.grid(alpha=0.3, which='both')

        a2 = ax[1, 0]
        for t_star, name, col in ((T_STAR_LO, '$t_*$ 下界', 'seagreen'),
                                  (T_STAR_HI, '$t_*$ 上端', 'goldenrod')):
            a2.semilogy(al, 10.0 * t_star * al / (2.0 * LN10), '-', color=col, label=name)
        a2.axhline(1.0, color='k', ls=':', lw=1, label='1u=1 s 档')
        a2.set_xlabel('$\\alpha_D$'); a2.set_ylabel('所需 $1u$（s）')
        a2.set_title('(c) 成立域：内部时间单位的下限（D3）')
        a2.legend(fontsize=8); a2.grid(alpha=0.3, which='both')

        a3 = ax[1, 1]
        a3.bar([0], [u_min_grid.max()], 0.5, color='mediumpurple', label='上端档最大域')
        a3.axhline(1.0, color='k', ls=':', lw=1, label='1 s 档')
        a3.set_xticks([0]); a3.set_xticklabels(['$\\alpha_D\\in[0.3,0.99]$'])
        a3.set_ylabel('所需 $1u$（s）')
        a3.set_title('(d) 慢支全域在 1 s 标定下兼容（D4）')
        a3.legend(fontsize=8); a3.grid(alpha=0.3, axis='y')

        fig.suptitle('第 1754 号：瞬照近似的外部锚——内部时间单位须 $\\gtrsim10^{-7}$ s（宏观慢支）', fontsize=10.5)
        fig.tight_layout()
        fig.savefig('images/p1754_time_anchor.png', dpi=150)
        print('\n图已保存：images/p1754_time_anchor.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('D2', 'D3', 'D4', 'D5'):
        print('  %s: %s' % (k, 'PASS' if res.get(k) else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
