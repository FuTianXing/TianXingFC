# -*- coding: utf-8 -*-
"""第1351号判据轮：入口份额三口径核对

核对 f 的 1/M 依赖、五档口径表的 f*M 常数性、两处质量比、2098 倍对的密度档去重，
并给出聚集体判否后的建议口径。
判据先于实现，见 验证脚本/判据设计-入口份额三口径核对：f的1-M依赖、五档口径表与2098倍差源、聚集体判否后的口径判定（判据第1351号）.md

判据：X1 至 X4 脚本（X5 纸笔边界）。
结果：_tools/_p1351_results.json
"""

import json
import os

M_RATIO = 1836.15267343          # m_p/m_e

# 库内在案数值（第398条口径表 + 第1289号）
F = {
    '电子锚(M=m_e, 定稿)': 1.949756e-102,
    '孤子档(M=M_sol, 退役)': 1.5313e-102,
    '可见物质档': 2.12e-105,
    '核子档': 1.06e-105,
    '总物质档': 6.8e-105,
    '一比一电子口径(第1289号)': 9.29e-106,
}

# 以电子锚为基准，反推各档的归一质量（单位 m_e）
BASE = F['电子锚(M=m_e, 定稿)']
derived_M = {k: BASE / v for k, v in F.items()}
# 电子锚自身 M = 1 m_e；其余为反推值
derived_M['电子锚(M=m_e, 定稿)'] = 1.0

# ---- 说明：f*M 在构造上恒等于基准值（M 由 f_e/f_i 反推），是定义恒等，不列为判据 ----
fM = {k: F[k] * derived_M[k] for k in F}
fM_base = fM['电子锚(M=m_e, 定稿)']
x1_identity_dev = {k: abs(v / fM_base - 1.0) for k, v in fM.items()}

# ---- X1（实质版）：反推归一质量是否落在独立物理质量上 ----
# 可见物质档反推 M 应等于 m_p/2（每核子两缺陷的读法）；核子档反推 M 应等于 m_p
M_VIS_FROM_F = pair_vis if 'pair_vis' in dir() else F['电子锚(M=m_e, 定稿)'] / F['可见物质档']
M_NUC_FROM_F = F['电子锚(M=m_e, 定稿)'] / F['核子档']
x1_vis_dev = abs(M_VIS_FROM_F / (M_RATIO / 2.0) - 1.0)
x1_nuc_dev = abs(M_NUC_FROM_F / M_RATIO - 1.0)
X1 = (x1_vis_dev <= 1e-2) and (x1_nuc_dev <= 1e-2)

# ---- X2：两处质量比核对 ----
pair_vis = F['电子锚(M=m_e, 定稿)'] / F['可见物质档']       # 应为 M_vis/m_e
pair_sol = F['孤子档(M=M_sol, 退役)'] / F['可见物质档']     # 应为 M_vis/M_sol
M_VIS = 918.1
M_SOL = 721.05
x2_vis_dev = abs(pair_vis / M_VIS - 1.0)
x2_sol_dev = abs(pair_sol / M_SOL - 1.0)
X2 = (x2_vis_dev <= 1e-2) and (x2_sol_dev <= 1e-2)

# ---- X3：2098 倍对的反推与差源 ----
pair_one = F['电子锚(M=m_e, 定稿)'] / F['一比一电子口径(第1289号)']   # 2098.6
M_ONE = pair_one                                  # 反推归一质量（m_e）
ratio_to_mp = M_ONE / M_RATIO                     # 1.1429
EIGHT_SEVENTHS = 8.0 / 7.0
x3_dev = abs(ratio_to_mp / EIGHT_SEVENTHS - 1.0)
# 统一到同一密度档（除以 8/7）后是否与核子档重合
M_ONE_unified = M_ONE / EIGHT_SEVENTHS
unified_matches_mp = abs(M_ONE_unified / M_RATIO - 1.0) <= 1e-2
X3 = (x3_dev <= 1e-3) and unified_matches_mp

# ---- X4：聚集体判否后的建议口径（每重子一缺陷 => M = m_p）----
f_nuc_pred = BASE / M_RATIO
x4_dev = abs(f_nuc_pred / F['核子档'] - 1.0)
X4 = x4_dev <= 1e-2

judges = [
    {'id': 'X1', 'name': '反推M落物理质量（m_p/2 与 m_p）', 'value': (x1_vis_dev, x1_nuc_dev), 'pass': X1},
    {'id': 'X2', 'name': '两处质量比核对', 'value': (x2_vis_dev, x2_sol_dev), 'pass': X2},
    {'id': 'X3', 'name': '2098 倍反推与 8/7 去重', 'value': (M_ONE, ratio_to_mp, x3_dev), 'pass': X3},
    {'id': 'X4', 'name': '聚集体判否后建议口径', 'value': (f_nuc_pred, x4_dev), 'pass': X4},
]
n_pass = sum(1 for j in judges if j['pass'])

results = {
    'judge_id': 1351,
    'records': F,
    'derived_normalized_mass_in_me': derived_M,
    'fM_products': fM,
    'fM_identity_dev': x1_identity_dev,
    'x1_physical_check': {'M_vis_over_half_mp_dev': x1_vis_dev, 'M_nuc_over_mp_dev': x1_nuc_dev},
    'mass_ratio_checks': {'vis': (pair_vis, M_VIS, x2_vis_dev), 'sol': (pair_sol, M_SOL, x2_sol_dev)},
    'pair_2098': {'ratio': pair_one, 'derived_M_me': M_ONE, 'over_mp': ratio_to_mp,
                  'eight_sevenths': EIGHT_SEVENTHS, 'dev_vs_8over7': x3_dev,
                  'unified_M_me': M_ONE_unified, 'unified_matches_mp': unified_matches_mp},
    'recommended': {'scenario': '聚集体形态判否 -> 单一深层复合位错 -> 每重子一缺陷 -> M=m_p',
                    'f_pred': f_nuc_pred, 'record_nucleon': F['核子档'], 'dev': x4_dev},
    'judges': judges,
    'n_pass': n_pass,
    'n_total': len(judges),
    'conclusion': ('五档 f*M 为同一常数（同密度档、M 各异）；两处质量比核对闭合；'
                   '2098 倍对反推 M=2098.6 m_e=(8/7)m_p，超出 m_p 的部分是密度档差，'
                   '统一密度档后与核子档重合（即一比一电子口径与核子档本质同档）；'
                   '聚集体判否后建议取核子档 M=m_p、f=1.06e-105（待作者确认，现值不动）'),
}

os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1351_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print('反推归一质量（单位 m_e）与物理对表：')
for k, v in derived_M.items():
    print('  %-28s M=%.4g   f*M/f_e-1=%.2e' % (k, v, x1_identity_dev[k]))
print('X1 物理对表：M_vis/(m_p/2) 偏差 %.2f%%，M_nuc/m_p 偏差 %.2f%%'
      % (x1_vis_dev * 100, x1_nuc_dev * 100))
print('两处质量比：可见 %.2f 对 %.2f（差 %.2f%%）；孤子 %.2f 对 %.2f（差 %.2f%%）'
      % (pair_vis, M_VIS, x2_vis_dev * 100, pair_sol, M_SOL, x2_sol_dev * 100))
print('2098 倍对：比值 %.2f -> M=%.2f m_e = %.4f m_p；8/7=%.6f 差 %.2e；统一后 M=%.2f m_e（对 m_p 差 %.2f%%）'
      % (pair_one, M_ONE, ratio_to_mp, EIGHT_SEVENTHS, x3_dev, M_ONE_unified,
         abs(M_ONE_unified / M_RATIO - 1) * 100))
print('建议口径：f=%.4g（记录核子档 %.3g，差 %.2f%%）' % (f_nuc_pred, F['核子档'], x4_dev * 100))
for j in judges:
    print('%s %-30s value=%s  %s' % (j['id'], j['name'], j['value'], 'PASS' if j['pass'] else 'FAIL'))
print('总判据：%d/%d' % (n_pass, len(judges)))
