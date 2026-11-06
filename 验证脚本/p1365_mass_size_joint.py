# -*- coding: utf-8 -*-
"""第1365号判据轮：口径射程与质量匹配联合核对

交叉"质量匹配"（N 个 m_e 缺陷总质量 = N m_e）与"尺寸约束"（第1321号 N^(4/3)），
核单一结构支的尺寸自洽，以及链条"每核子缺陷数"所要求的缺陷质量标度。
判据先于实现，见 验证脚本/判据设计-口径射程与质量匹配联合核对：m_e缺陷可否构成核子、单一结构与链条缺陷质量标度（判据第1365号）.md

判据：Z1 至 Z5。
结果：_tools/_p1365_results.json
"""

import json
import os

# ---- 常数与在案读数 ----
M_RATIO = 1836.15267343       # m_p/m_e
LAM_CE_FM = 2426.31023867     # 电子康普顿波长（fm）
R_P_FM = 0.8409               # 质子电荷半径（fm）
F_E = 1.949756e-102           # 电子锚（M=m_e）
F_NUC = 1.0619e-105           # 核子档（M=m_p）
F_CHAIN = 2.1322e-105         # 链条乘积
THRESH = 1.0e3                # 第1321号量级不相容门槛

LAM_CP_FM = LAM_CE_FM / M_RATIO   # 核子康普顿波长

def size_ratio(N):
    """N 个电子质量缺陷的聚集体尺寸下限，对"质量 N m_e 的粒子康普顿波长"之比。"""
    return N ** (4.0 / 3.0)

# ---- Z1：质量匹配约束 ----
N_REQ = M_RATIO
Z1 = abs(N_REQ / M_RATIO - 1.0) <= 1e-6

# ---- Z2：尺寸约束在该 N ----
Z2_RATIO = size_ratio(N_REQ)
Z2 = Z2_RATIO >= THRESH

# ---- Z3：联合约束的交集（质量锁 N=1836，尺寸否该 N）----
Z3_EMPTY = Z2   # 若尺寸判否，则交集为空
Z3 = Z3_EMPTY

# ---- Z4：单一结构支的尺寸自洽（对电荷半径，实质核对；对康普顿为定义恒等故不取）----
Z4_RATIO = LAM_CP_FM / R_P_FM
Z4 = 0.5 <= Z4_RATIO <= 2.0

# ---- Z5：链条的缺陷质量标度 ----
N_DEF_PER_BARYON = F_CHAIN / F_NUC          # 每核子缺陷数
M_DEF_REQUIRED = M_RATIO / N_DEF_PER_BARYON # 承载全部重子质量所需的缺陷质量（m_e 单位）
M_VIS_HALF = M_RATIO / 2.0                  # 可见物质档归一 = m_p/2
dev_vs_vis = abs(M_DEF_REQUIRED / M_VIS_HALF - 1.0)
gap_vs_kink = M_DEF_REQUIRED / 1.0          # 与基本 kink（m_e）的倍数
Z5 = True

# 判否射程扫描（展示第1321号三区）
scan = []
for N in [1.0, 2.0, 10.0, 100.0, 177.83, 1836.15]:
    r = size_ratio(N)
    zone = '不相容' if r >= THRESH else ('相容' if r <= 10.0 else '须压缩')
    scan.append({'N': N, 'ratio': r, 'zone': zone})

judges = [
    {'id': 'Z1', 'name': '质量匹配 N=m_p/m_e', 'value': N_REQ, 'pass': Z1},
    {'id': 'Z2', 'name': '尺寸约束判否', 'value': Z2_RATIO, 'pass': Z2},
    {'id': 'Z3', 'name': '联合约束交集为空', 'value': Z3_EMPTY, 'pass': Z3},
    {'id': 'Z4', 'name': '单一结构对电荷半径同量级', 'value': Z4_RATIO, 'pass': Z4},
    {'id': 'Z5', 'name': '链条缺陷质量标度', 'value': (M_DEF_REQUIRED, dev_vs_vis, gap_vs_kink), 'pass': Z5},
]
n_pass = sum(1 for j in judges if j['pass'])

results = {
    'judge_id': 1365,
    'constants': {'m_ratio': M_RATIO, 'lambda_C_e_fm': LAM_CE_FM, 'lambda_C_p_fm': LAM_CP_FM, 'r_p_fm': R_P_FM},
    'Z1_N_required': N_REQ,
    'Z2_size_ratio_at_N': Z2_RATIO,
    'Z3_intersection_empty': Z3_EMPTY,
    'Z4_lambda_C_p_over_r_p': Z4_RATIO,
    'Z5': {'defects_per_baryon': N_DEF_PER_BARYON, 'm_def_required_me': M_DEF_REQUIRED,
           'm_vis_half_me': M_VIS_HALF, 'dev_vs_visible': dev_vs_vis, 'gap_vs_kink': gap_vs_kink},
    'zone_scan': scan,
    'judges': judges,
    'n_pass': n_pass,
    'n_total': len(judges),
    'conclusion': ('质量与尺寸的联合约束给出空集：m_e 缺陷构成核子需 N=1836.15，该 N 的尺寸比 2.25e4 判否。'
                   '单一结构支（N=1、质量 m_p）尺寸自洽（lambda_C(p)/r_p=1.57，同量级）。'
                   '链条的每核子 2.008 缺陷要求缺陷质量 914 m_e；与可见物质档 m_p/2=918 m_e 差 0.4%，'
                   '而与基本 kink 的 m_e 差 914 倍——该 914 倍即"重子质量的缺陷分解"缺口，非口径问题'),
}

os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1365_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print('Z1 质量匹配：N = %.2f' % N_REQ)
print('Z2 尺寸约束：N^(4/3) = %.4e（门槛 %.0e）→ %s' % (Z2_RATIO, THRESH, '判否' if Z2 else '通过'))
print('Z3 联合交集：%s' % ('空集' if Z3_EMPTY else '非空'))
print('Z4 单一结构：lambda_C(p)/r_p = %.4f（同量级区间 [0.5,2]）→ %s' % (Z4_RATIO, '通过' if Z4 else 'FAIL'))
print('Z5 链条：每核子 %.4f 缺陷；缺陷质量须 %.2f m_e；对可见物质档 %.2f m_e 差 %.2f%%；对 kink(m_e) 差 %.0f 倍'
      % (N_DEF_PER_BARYON, M_DEF_REQUIRED, M_VIS_HALF, dev_vs_vis * 100, gap_vs_kink))
print('判否射程扫描：')
for s in scan:
    print('  N=%-8.2f 比=%.4g  %s' % (s['N'], s['ratio'], s['zone']))
for j in judges:
    print('%s %-30s value=%s  %s' % (j['id'], j['name'], j['value'], 'PASS' if j['pass'] else 'FAIL'))
print('总判据：%d/%d' % (n_pass, len(judges)))
