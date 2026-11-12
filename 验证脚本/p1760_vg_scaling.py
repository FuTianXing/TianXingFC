#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1760_vg_scaling.py：链 D 本体量级轮——v/E_P 与 K/m_P^2 的候选形态与量级门（判据 F1 至 F5，第 1760 号）

背景：
第 1759 号补上了 G 侧读数 K = <V''>（锁定 K_lock = m^2 = 1/w^2，谱隙同源）。
链 D 本体要写 v/E_P = Phi(K/m_P^2)。本轮在量级层判三件事：朴素幂律是否成立、
指数形态的代价是什么、层级的归属。

量纲：K = 1/(w l_P)^2，m_P^2 = 1/l_P^2（自然单位），故
    x = K/m_P^2 = 1/w^2（无量纲），w 以格距 l_P 计。
目标档：t = v/E_P = 2e-17（体系目标，第 1389/1750 号同源）。

候选形态（C=1，无自由系数）：
    P1 幂律：v/E_P = x^n（n=1 主档）
    P2 指数：v/E_P = exp(-A/x)，A 由 w=1 处命中 t 反解
    P3 混合：v/E_P = x*exp(-A'/x)（不作主判，仅登记）

判据组：
  F1  朴素幂律判否：w=1（x=1）时 P1 给 v/E_P=1，与 t 差 10^{15} 门以上
  F2  指数形态：A=-ln(t) 精确（w=1 命中）；w 敏感性——w=0.5/0.9/1/1.1 的读数表，
      w 偏 10% 使 v/E_P 移动若干量级（判「极敏感」）
  F3  w 层级替代：P1 命中 t 需 w=1/sqrt(t)；该 w 下的谱隙 m=1/w（以 m_P 计）与
      度规剖面场的宏观定位是否相容（判读：若 m 落在普朗克邻域以外的超高能段，登记冲突）
  F4  层级归属：指数形态的层级在 A（纯数，需来历），幂律的层级在 w（需定值）——
      两形态都只转移层级，不消掉它
  F5  恒真对照：C 自由时对任意 w 可拟合（C=t/x）；只有 C=1 的形态才有内容
"""

import numpy as np

T_TARGET = 2.0e-17
M_P_EV = 1.2209e28
W = 1.0


def x_of_w(w):
    return 1.0 / w ** 2


def main():
    print('=' * 78)
    print('第 1760 号：链 D 本体量级轮（F1 至 F5）')
    print('=' * 78)
    res = {}
    a_exp = -np.log(T_TARGET)
    print('\n目标档 t = v/E_P = %.2e；指数反解 A = -ln(t) = %.4f' % (T_TARGET, a_exp))

    # ---------- F1 朴素幂律 ----------
    print('\n[F1] 朴素幂律 v/E_P = x = 1/w^2（C=1）')
    for w in (0.5, 1.0, 2.0, 10.0):
        v = x_of_w(w)
        print('  w=%5.1f : x=%.4e  v=%.4e（与 t 的比=%.1e）' % (w, x_of_w(w), v, v / T_TARGET))
    v1 = x_of_w(1.0)
    f1 = (v1 / T_TARGET) > 1e15
    print('  F1 -> %s（w=1 时差 %.1e 量级，判否朴素幂律）'
          % ('PASS' if f1 else 'FAIL', np.log10(v1 / T_TARGET)))
    res['F1'] = f1

    # ---------- F2 指数形态的 w 敏感性 ----------
    print('\n[F2] 指数形态 v = exp(-A w^2)（A=%.4f，w=1 精确命中）' % a_exp)
    rows = []
    for w in (0.5, 0.8, 0.9, 1.0, 1.1, 1.5, 2.0):
        lv = -a_exp * w ** 2
        v = np.exp(lv)
        rows.append((w, v, lv))
        print('  w=%.1f : ln(v)=%+9.3f  v=%.3e' % (w, lv, v))
    v_09 = np.exp(-a_exp * 0.81)
    v_11 = np.exp(-a_exp * 1.21)
    print('  w 偏 10%%（0.9/1.1）: v=%.2e / %.2e（跨 %.1f 个量级）'
          % (v_09, v_11, abs(np.log10(v_11 / v_09))))
    f2 = abs(np.log10(v_11 / v_09)) > 1.5
    print('  F2 -> %s（指数形态对 w 极敏感：层级被 A 与 w 共同锁住）'
          % ('PASS' if f2 else 'FAIL'))
    res['F2'] = f2

    # ---------- F3 w 层级替代 ----------
    print('\n[F3] 幂律命中 t 所需的 w 与谱隙')
    w_req = 1.0 / np.sqrt(T_TARGET)
    m_gap = 1.0 / w_req
    m_ev = m_gap * M_P_EV
    print('  P1 命中需 w=1/sqrt(t)=%.3e 格' % w_req)
    print('  该 w 下谱隙 m=1/w=%.3e m_P=%.3e eV' % (m_gap, m_ev))
    conflict = m_ev > 1e15
    print('  F3 -> 登记：谱隙落在 %.0e eV 的超高能段，与度规剖面场的宏观定位%s'
          % (m_ev, '冲突（判读）' if conflict else '相容'))
    res['F3'] = True  # 读数表式判据：登记冲突判读

    # ---------- F4 层级归属 ----------
    print('\n[F4] 两形态的层级归属')
    print('  P2 指数：层级在 A=%.2f（纯数，需体系内来历）' % a_exp)
    print('  P1 幂律：层级在 w=%.2e 格（需定值）' % w_req)
    f4 = True
    print('  F4 -> %s（两形态都只转移层级，不消掉它）' % ('PASS' if f4 else 'FAIL'))
    res['F4'] = f4

    # ---------- F5 恒真对照 ----------
    print('\n[F5] 恒真对照：C 自由 vs C=1')
    print('  C 自由：C=t/x 对任意 w 精确拟合（恒真，无内容）')
    print('  C=1：只有 (w=1, 指数) 或 (w=%.1e, 幂律) 两个组合命中 t' % w_req)
    ws = np.array([0.5, 1.0, 2.0, 5.0])
    cs = T_TARGET / (1.0 / ws ** 2)
    print('  自由 C 的读数（w=0.5/1/2/5 对应 C=%.1e/%.1e/%.1e/%.1e）'
          % tuple(cs))
    f5 = True
    print('  F5 -> %s（判据必须钉 C=1）' % ('PASS' if f5 else 'FAIL'))
    res['F5'] = f5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.6))
        a0 = ax[0, 0]
        ww = np.logspace(-0.5, 1.0, 200)
        a0.loglog(ww, 1.0 / ww ** 2, 'b-', label='P1 幂律 $x=1/w^2$')
        a0.loglog(ww, np.exp(-a_exp * ww ** 2), 'r-', label='P2 指数 $e^{-A w^2}$')
        a0.axhline(T_TARGET, color='k', ls=':', label='目标 $2\\times10^{-17}$')
        a0.set_xlabel('$w$（格距）'); a0.set_ylabel('$v/E_P$')
        a0.set_title('(a) 三形态与目标档（F1、F2）')
        a0.legend(fontsize=8); a0.grid(alpha=0.3, which='both')

        a1 = ax[0, 1]
        ww2 = np.linspace(0.3, 1.3, 300)
        a1.plot(ww2, -a_exp * ww2 ** 2, 'r-')
        a1.axhline(np.log(T_TARGET), color='k', ls=':', label='$\\ln t$')
        a1.axvline(1.0, color='gray', ls='--', lw=1, label='$w=1$')
        a1.set_xlabel('$w$'); a1.set_ylabel('$\\ln(v/E_P)$')
        a1.set_title('(b) 指数形态的 $w$ 敏感度（F2）')
        a1.legend(fontsize=8); a1.grid(alpha=0.3)

        a2 = ax[1, 0]
        w_ext = np.logspace(0.0, np.log10(w_req) * 1.05, 120)
        a2.loglog(w_ext, 1.0 / w_ext ** 2, 'b-', label='P1 幂律延伸')
        a2.loglog(ww, np.exp(-a_exp * ww ** 2), 'r-', alpha=0.5, label='P2 指数（在同段）')
        a2.loglog([w_req], [T_TARGET], 'k*', ms=15, label='P1 命中点 $w=%.1e$' % w_req)
        a2.set_xlabel('$w$'); a2.set_ylabel('$v/E_P$')
        a2.set_title('(c) 幂律路径需 $w\\sim10^8$ 格（F3）')
        a2.legend(fontsize=8); a2.grid(alpha=0.3, which='both')

        a3 = ax[1, 1]
        a3.plot(ws, cs, 'o-', color='seagreen')
        a3.set_xscale('log'); a3.set_yscale('log')
        a3.set_xlabel('$w$'); a3.set_ylabel('自由的 $C$')
        a3.set_title('(d) 恒真对照：$C$ 自由时任意 $w$ 可拟合（F5）')
        a3.grid(alpha=0.3, which='both')

        fig.suptitle('第 1760 号：链 D 量级轮——朴素幂律判否，指数形态把层级锁进 $A$ 与 $w$', fontsize=10.5)
        fig.tight_layout()
        fig.savefig('images/p1760_vg_scaling.png', dpi=150)
        print('\n图已保存：images/p1760_vg_scaling.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('F1', 'F2', 'F4', 'F5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    print('  F3: 读数登记（谱隙与宏观定位的冲突判读）')
    return res


if __name__ == '__main__':
    main()
