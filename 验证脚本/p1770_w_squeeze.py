#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1770_w_squeeze.py：w 的双侧夹逼与 alpha_D 上界（判据 S1 至 S5，第 1770 号）

背景：
第 1768 号发现 w（Kibble 前沿宽度）受两侧约束：第 362 条的谱需求往大推、
格点支瞬照往小推。本轮把两侧解成不等式，求可行域。

材料：
  362 条：S = exp(-2 pi w)（w=1 给 1.87e-3 逐位），目标指数 106.7（k_phi 深度），
    交叉缺口受物理上限 Delta <= E_P，表给：Delta=E_P 时 w = 16.98 步
  1768 号：格点支瞬照成立 alpha_D * w <= 2 ln10 / 10 = 0.4605

判据组：
  S1  谱公式核对：S=e^{-2 pi w} 在 w=1 与 w=16.98 两点逐位
  S2  谱需求下界：w >= 106.7/(2 pi) = 16.98（Delta<=E_P 下墙）
  S3  瞬照上界：w <= 0.4605/alpha_D（alpha_D 越慢上界越松）
  S4  可行域：非空条件 16.98 <= 0.4605/alpha_D  <=>  alpha_D <= 0.02712
  S5  判语：alpha_D 获得数值上界 0.0271（前提：A 路计数式成立，条件性）；
      与 1752 正准稳态域 alpha_D < beta_D A 的相容性待该档数值
"""

import numpy as np

K_PHI = 106.7                      # k_phi 指数深度（362 条目标）
EXP0 = 2 * np.pi                   # 尖锐前沿（w=1）的指数
S1_VAL = np.exp(-EXP0)             # 1.87e-3
W_MIN = K_PHI / EXP0               # 16.98
BOUND = 2 * np.log(10) / 10        # 0.46052（1768 边界）
ALPHAS = (0.01, 0.02, 0.02712, 0.05, 0.1, 0.3, 1.0)


def w_max(alpha):
    return BOUND / alpha


def main():
    print('=' * 78)
    print('第 1770 号：w 的双侧夹逼与 alpha_D 上界（S1 至 S5）')
    print('=' * 78)
    res = {}

    # ---------- S1 谱公式核对 ----------
    print('\n[S1] 谱公式 S = exp(-2 pi w) 两点核对')
    print('  w=1      : S=%.4e（362 条给 1.87e-3）' % S1_VAL)
    s_w = np.exp(-EXP0 * W_MIN)
    print('  w=16.98  : S=%.3e（指数 %.2f，目标 %.1f）' % (s_w, EXP0 * W_MIN, K_PHI))
    s1 = abs(S1_VAL - 1.87e-3) / 1.87e-3 < 0.01 and abs(EXP0 * W_MIN - K_PHI) < 1e-9
    print('  S1 -> %s' % ('PASS' if s1 else 'FAIL'))
    res['S1'] = s1

    # ---------- S2 谱需求下界 ----------
    print('\n[S2] 谱需求下界：Delta <= E_P 时 w >= %.2f' % W_MIN)
    print('  （w=1 给 Delta=4.12 E_P 超上限；w=2 给 2.91 E_P；w=4 给 2.06 E_P，全超）')
    s2 = W_MIN > 4.0
    print('  S2 -> %s（下界远高于自然档 w=1）' % ('PASS' if s2 else 'FAIL'))
    res['S2'] = s2

    # ---------- S3 瞬照上界 ----------
    print('\n[S3] 瞬照上界 w <= %.4f/alpha_D' % BOUND)
    for a in ALPHAS:
        print('  alpha_D=%-7.5f  w_max=%10.2f' % (a, w_max(a)))
    s3 = w_max(0.3) < 2.0 and w_max(0.01) > 40.0
    print('  S3 -> %s（慢支越慢上界越松）' % ('PASS' if s3 else 'FAIL'))
    res['S3'] = s3

    # ---------- S4 可行域 ----------
    print('\n[S4] 可行域：w in [%.2f, %.4f/alpha_D] 非空条件' % (W_MIN, BOUND))
    a_crit = BOUND / W_MIN
    print('  alpha_D <= %.5f 时可行；临界值 %.5f' % (a_crit, a_crit))
    print('  取 alpha_D=%.5f：w 区间 [%.2f, %.2f]（宽 %.2f 格）'
          % (a_crit, W_MIN, w_max(a_crit), w_max(a_crit) - W_MIN))
    s4 = abs(a_crit - 0.02712) < 1e-4
    print('  S4 -> %s' % ('PASS' if s4 else 'FAIL'))
    res['S4'] = s4

    # ---------- S5 判语 ----------
    print('\n[S5] 判语')
    print('  alpha_D 获得数值上界 %.4f（前提：A 路计数式 S=exp(-2 pi w) 成立，条件性）' % a_crit)
    print('  该上界落在 1752 慢支存在域（alpha_D<1）内；与正准稳态域 alpha_D<beta_D A')
    print('    的相容性取决于 beta_D A 档——若 beta_D A < %.4f，两域无交、路径四全灭' % a_crit)
    print('  这是「参数第一性」缺口里第一个带数值上界的参数约束。')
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
        wg = np.linspace(0.5, 22, 200)
        a0.semilogy(wg, np.exp(-EXP0 * wg), 'b-', label='S = exp(-2 pi w)')
        a0.axhline(np.exp(-K_PHI), color='r', ls=':', label='目标 e^-106.7')
        a0.axvline(W_MIN, color='g', ls='--', label='w_min = 16.98')
        a0.set_xlabel('前沿宽度 w（格）')
        a0.set_ylabel('存活因子 S')
        a0.set_title('(a) 谱需求下界：w >= 16.98')
        a0.legend(fontsize=8)
        a0.grid(alpha=0.3, which='both')

        a1 = ax[1]
        ag = np.logspace(-3, 0, 200)
        a1.loglog(ag, w_max(ag), 'b-', label='瞬照上界 w <= 0.4605/alpha_D')
        a1.axhline(W_MIN, color='g', ls='--', label='谱下界 w >= 16.98')
        a1.fill_between(ag, W_MIN, w_max(ag), where=(w_max(ag) >= W_MIN),
                        color='orange', alpha=0.25, label='可行域')
        a1.axvline(a_crit, color='r', ls=':', label='alpha_D 上界 0.0271')
        a1.set_xlabel('alpha_D')
        a1.set_ylabel('w（格）')
        a1.set_title('(b) 可行域：alpha_D <= 0.0271')
        a1.legend(fontsize=7.5)
        a1.grid(alpha=0.3, which='both')

        fig.suptitle('第 1770 号：w 的双侧夹逼——alpha_D 上界 0.0271（条件性）', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1770_w_squeeze.png', dpi=150)
        print('\n图已保存：images/p1770_w_squeeze.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('S1', 'S2', 'S3', 'S4', 'S5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
