# -*- coding: utf-8 -*-
"""第1359号判据轮：D3 预言侧检验口在核子档下重构

核对链条乘积与核子档靶值的相对位置、xi 与 t_* 两条精确闭合路径、
检验口性质（等值预言 vs 上界约束），以及"比值恰为 2"与前一轮口径比的自洽。
判据先于实现，见 验证脚本/判据设计-D3预言侧检验口在核子档下重构：上界满足与等值预言的区分、ξ与t_两修复路径（判据第1359号）.md

判据：Y1 至 Y3 脚本（Y4/Y5 纸笔形态判定）。
结果：_tools/_p1359_results.json
"""

import json
import os

# ---- 在案读数（第398条、第364条、第1351号）----
F_PROD = 1.8224e-65      # (l_P/xi)^3，xi = w_def
D_DIL = 1.17e-40         # 稀释因子，t_* = 4.093e-8 s
A_ANN = 1.0              # 湮灭因子（W1 边界读法）
F_CHAIN = F_PROD * D_DIL * A_ANN
XI_DEF = 3.80e21         # w_def，单位 l_P
T_STAR = 4.093e-8        # 秒
T_LO = 4.08e-8           # 第364条区间下界
T_HI = 1.0e-1            # 第364条区间上界
F_NUC = 1.0619e-105      # 第1351号核子档
F_VIS = 2.12e-105        # 可见物质档（第398条对照）

# ---- Y1：靶值与链条上界的相对位置 ----
ratio_t = F_CHAIN / F_NUC
Y1 = ratio_t > 1.0
# 与前一轮口径比的对照：核子档与可见物质档之比应为 2（M_vis = m_p/2）
ratio_cal = F_VIS / F_NUC
ratio_vs_2_dev = abs(ratio_cal / 2.0 - 1.0)

# ---- Y2：xi 修复路径 ----
XI_NEW = XI_DEF * ratio_t ** (1.0 / 3.0)
xi_over_wdef = XI_NEW / XI_DEF
Y2 = (XI_NEW > XI_DEF) and abs(xi_over_wdef - ratio_t ** (1.0 / 3.0)) < 1e-9

# ---- Y3：t_* 修复路径 ----
T_NEW = T_STAR * ratio_t ** (-2.0 / 3.0)
Y3 = T_NEW < T_LO     # 判"出界"
# 反向核对：若 t_* 取区间上界，D 放大多少
D_HI_over_D = (T_HI / T_STAR) ** 1.5

judges = [
    {'id': 'Y1', 'name': '靶值在上界内', 'value': ratio_t, 'pass': Y1},
    {'id': 'Y2', 'name': 'xi 修复路径可行（xi>w_def）', 'value': (XI_NEW, xi_over_wdef), 'pass': Y2},
    {'id': 'Y3', 'name': 't_* 修复路径出界', 'value': (T_NEW, T_LO), 'pass': Y3},
]
n_pass = sum(1 for j in judges if j['pass'])

results = {
    'judge_id': 1359,
    'inputs': {'f_prod': F_PROD, 'D': D_DIL, 'A': A_ANN, 'f_chain': F_CHAIN,
               'xi_def_lP': XI_DEF, 't_star_s': T_STAR, 't_range_s': [T_LO, T_HI],
               'f_nucleon': F_NUC, 'f_visible': F_VIS},
    'Y1_target_vs_upper': {'ratio': ratio_t, 'upper_satisfied': Y1,
                           'caliber_ratio_vis_over_nuc': ratio_cal, 'dev_vs_2': ratio_vs_2_dev},
    'Y2_xi_path': {'xi_new_lP': XI_NEW, 'over_wdef': xi_over_wdef},
    'Y3_tstar_path': {'t_new_s': T_NEW, 'below_lower_bound': Y3, 'D_amplification_at_upper_t': D_HI_over_D},
    'judges': judges,
    'n_pass': n_pass,
    'n_total': len(judges),
    'conclusion': ('链条乘积 2.1322e-105 是核子档靶值的 2.008 倍（该比值与口径比 2 的 0.4% 偏差即两档数值精度差）：'
                   '核子档落在上界之内，但不是等值吻合。精确闭合只能走 xi 路径（xi 增至 1.262 倍 = 4.80e21 l_P，'
                   '仍在 xi>=w_def 的允许侧但离开角点）；t_* 路径需降至 2.58e-8 秒，低于第364条下界，不可走。'
                   '检验口性质由等值型退为上界型：0.58% 吻合是「可见物质档≈角点上界」的产物，核子档下不再成立'),
}

os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1359_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print('链条乘积 = %.4e（f_prod %.4e × D %.3e × A %.0f）' % (F_CHAIN, F_PROD, D_DIL, A_ANN))
print('Y1 核子档 %.4e；乘积/靶值 = %.4f（>1 即上界满足）' % (F_NUC, ratio_t))
print('   口径比（可见/核子）= %.4f，与 2 的偏差 %.2f%%' % (ratio_cal, ratio_vs_2_dev * 100))
print('Y2 xi 路径：%.3e l_P = w_def 的 %.4f 倍' % (XI_NEW, xi_over_wdef))
print('Y3 t_* 路径：%.3e 秒，区间下界 %.2e 秒 → %s' % (T_NEW, T_LO, '出界' if Y3 else '在内'))
print('   （对照：t_* 取上界时 D 放大 %.2e 倍，不是修复方向）' % D_HI_over_D)
for j in judges:
    print('%s %-32s value=%s  %s' % (j['id'], j['name'], j['value'], 'PASS' if j['pass'] else 'FAIL'))
print('总判据：%d/%d' % (n_pass, len(judges)))
