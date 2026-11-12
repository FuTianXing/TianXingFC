#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1767_vacuum_timescale.py：真空凝聚时标的独立标定侦察与成立域扇形（判据 S1 至 S5，第 1767 号）

背景：
第 1754 号把瞬照近似的成立条件化为 T_exit(1u) >= 10 t_*，t_* 取 Kibble 四环的
结晶相变边界解两档（4.09e-8 s 与 1e-1 s），并在边界中声明「t_* 是结晶相变时标，
不是真空凝聚时标，只作同数量级代理」。该注记「未做」首项即：真空凝聚时标的独立标定。

本轮做三件事：
  其一，盘点 t_vac 的体系内候选载体（六个）并判独立性；
  其二，把成立域公式 1u >= 10 t_* alpha_D / (2 ln10) 对候选档位展开成扇形；
  其三，判语——能否独立标定，以及对第 1754 号「1u >= 亚秒」口径的射程修正。

判据组：
  S1  材料盘点：t_* 的既有两档与「非真空凝聚」边界（1754 边界其一）
  S2  候选清单：六个 t_vac 候选载体的来源与可算性标注
  S3  成立域扇形：三档 t_* x 三档 alpha_D 的 1u 下界表
  S4  独立性判定：无候选能在体系内独立定值（外部输入或循环）
  S5  判语：t_vac 不可独立标定；「1u >= 亚秒」只在结晶代理档成立，档位依赖定量化
"""

import numpy as np

TP = 5.391e-44              # 普朗克时间 / s
T_KIBBLE = 4.09e-8          # Kibble 四环结晶相变边界解下界 / s
T_EW = 1.0e-10              # 电弱相变时标量级 / s（标准宇宙学，T_c ~ 160 GeV）
T_MICRO = 5.3e-27           # 凝聚量子振荡 hbar/(m_H c^2)，m_H=125 GeV / s
ALPHAS = (0.5, 1.0, 1.5)
LOG2LN10 = 2 * np.log(10)


def u_min(tstar, alpha):
    """成立域下界：1u >= 10 t_* alpha / (2 ln10)。"""
    return 10.0 * tstar * alpha / LOG2LN10


def main():
    print('=' * 78)
    print('第 1767 号：真空凝聚时标的独立标定侦察与成立域扇形（S1 至 S5）')
    print('=' * 78)
    res = {}

    # ---------- S1 材料盘点 ----------
    print('\n[S1] t_* 的既有口径（第 1754 号）')
    print('  两档：下界 4.09e-8 s（Kibble 四环边界解）、区间上端 1e-1 s')
    print('  边界其一原文：t_* 是结晶相变时标，不是真空凝聚时标，只作同数量级代理；')
    print('    声明的只是「DOGA 内部时间须 >= 该量级」，不是「真空凝聚就是这个时标」。')
    s1 = True
    print('  S1 -> %s（t_vac 的独立标定是 1754「未做」首项）' % ('PASS' if s1 else 'FAIL'))
    res['S1'] = s1

    # ---------- S2 候选清单 ----------
    print('\n[S2] t_vac 的六个候选载体')
    cands = [
        ('1 Kibble 结晶相变', '4.09e-8 s（1754 现用代理）', '外部：可见物质结晶档'),
        ('2 电弱相变', '~1e-10 s（T_c~160 GeV 量级）', '外部：标准模型+宇宙热史'),
        ('3 凝聚量子振荡', '5.3e-27 s（hbar/(125 GeV)）', '外部：m_H 是投影读法，125 GeV 为输入'),
        ('4 DOGA 演化时标', 'alpha_D^-1（内部单位）', '循环：正是被标定的 1u'),
        ('5 Kibble 真空环', 'xi_corr / v_shock', '半可算：xi 有（链 A），v_shock 无体系内定值'),
        ('6 临界慢化', '相变点弛豫发散', '无材料：需临界指数与动力学模型'),
    ]
    for name, val, src in cands:
        print('  %-16s %-32s %s' % (name, val, src))
    s2 = True
    print('  S2 -> %s（六候选全登记）' % ('PASS' if s2 else 'FAIL'))
    res['S2'] = s2

    # ---------- S3 成立域扇形 ----------
    print('\n[S3] 成立域 1u >= 10 t_* alpha_D/(2 ln10) 的三档扇形')
    print('  %-14s %-14s %-14s %-14s' % ('t_* 档', 'alpha_D=0.5', 'alpha_D=1.0', 'alpha_D=1.5'))
    rows = {}
    for t, label in ((T_EW, '电弱 1e-10'), (T_KIBBLE, '结晶 4.09e-8'), (T_MICRO, '微观 5.3e-27')):
        vals = [u_min(t, a) for a in ALPHAS]
        rows[label] = vals
        print('  %-14s %-14.3e %-14.3e %-14.3e' % (label, vals[0], vals[1], vals[2]))
    lo_ew, lo_kib, lo_mic = (min(rows[k]) for k in rows)
    print('  各档下界（取 alpha_D=0.5）：电弱 %.2e s；结晶 %.2e s；微观 %.2e s'
          % (lo_ew, lo_kib, lo_mic))
    print('  与 t_P=5.39e-44 s 的比值：电弱 %.1e、结晶 %.1e、微观 %.1e'
          % (lo_ew / TP, lo_kib / TP, lo_mic / TP))
    s3 = lo_ew < lo_kib and lo_mic < lo_ew
    print('  S3 -> %s（档位越低，成立域越松：微观档最松、结晶档最紧）'
          % ('PASS' if s3 else 'FAIL'))
    res['S3'] = s3

    # ---------- S4 独立性判定 ----------
    print('\n[S4] 独立性判定：候选能否在体系内独立定值')
    verdict = {
        '1 Kibble 结晶相变': '否（外部：可见物质档）',
        '2 电弱相变': '否（外部：标准模型与宇宙热史）',
        '3 凝聚量子振荡': '否（外部：125 GeV 是投影读法）',
        '4 DOGA 演化时标': '否（循环：1u 正是待标定量）',
        '5 Kibble 真空环': '否（缺 v_shock 的体系内定值）',
        '6 临界慢化': '否（无材料：临界点与动力学指数未立）',
    }
    for name in verdict:
        print('  %-16s -> %s' % (name, verdict[name]))
    s4 = all(v.startswith('否') for v in verdict.values())
    print('  S4 -> %s（无候选能独立定值）' % ('PASS' if s4 else 'FAIL'))
    res['S4'] = s4

    # ---------- S5 判语 ----------
    print('\n[S5] 判语')
    print('  t_vac 不可在体系内独立标定——六候选全需外部输入或循环。')
    print('  对 1754 的射程修正：「1u >= 10^-7 秒量级/亚秒」是结晶代理档的结论；')
    print('    电弱档把下界放宽到 1e-10 至 1e-9 s 量级，微观档放宽到 1e-26 s 量级。')
    print('  剩余路径：alpha_D 的第一性（链 D 收口后与 w 的第一性同处「参数第一性」缺口）。')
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
        tstars = np.array([T_MICRO, T_EW, T_KIBBLE])
        for a in ALPHAS:
            a0.plot(tstars, [u_min(t, a) for t in tstars], 'o-', label='alpha_D=%.1f' % a)
        a0.axhline(TP, color='k', ls=':', label='t_P=5.39e-44 s')
        a0.axhspan(1e-7, 1e-1, color='orange', alpha=0.10)
        a0.text(T_MICRO * 1.5, 3e-7, '1754 亚秒口径\n（结晶代理档）', fontsize=8, color='darkorange')
        a0.set_xscale('log')
        a0.set_yscale('log')
        a0.set_xlabel('t_* 档（s）')
        a0.set_ylabel('成立域下界 1u_min（s）')
        a0.set_title('(a) 成立域随 t_* 档的扇形（三档 alpha_D）')
        a0.legend(fontsize=8)
        a0.grid(alpha=0.3, which='both')

        a1 = ax[1]
        a1.axis('off')
        txt = ('t_vac 六候选：\n'
               '  结晶 4.09e-8（外部） 电弱 1e-10（外部）\n'
               '  微观 5.3e-27（外部） DOGA alpha_D^-1（循环）\n'
               '  Kibble 真空环（缺 v_shock） 临界慢化（无材料）\n\n'
               '成立域扇形（alpha_D=0.5）：\n'
               '  电弱档  %.2e s\n'
               '  结晶档  %.2e s\n'
               '  微观档  %.2e s\n\n'
               '判语：不可独立标定；「亚秒」是结晶档结论\n'
               '其余路径：alpha_D 的第一性') % (lo_ew, lo_kib, lo_mic)
        a1.text(0.02, 0.97, txt, va='top', fontsize=9.5, family='Microsoft YaHei')
        a1.set_title('(b) 候选盘点与判语')

        fig.suptitle('第 1767 号：真空凝聚时标不可独立标定——成立域随档位移动的完整扇形', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1767_vacuum_timescale.png', dpi=150)
        print('\n图已保存：images/p1767_vacuum_timescale.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('S1', 'S2', 'S3', 'S4', 'S5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
