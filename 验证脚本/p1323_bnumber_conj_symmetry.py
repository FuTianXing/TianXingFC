# -*- coding: utf-8 -*-
"""第1323号判据轮：P1-73 S1d B反号通道

变换表补绕数行：Z2^3 上穷举三变换对 (w, eps, sigma) 的作用，CPT 约束两组解、
第1282号排除唯一化，并与第1287号 epsilon-sigma 七行表逐行对表。
判据先于实现，见 验证脚本/判据设计-重子数载体S1dB反号通道：变换表补绕数行、三候选反号形态与C定义扩展的条件裁决（判据第1323号）.md

判据：O2a 枚举齐、O2b 两组解、O2c 唯一化、O3 七行对表、O4 第1282号独立复核。
结果：_tools/_p1323_results.json
"""

import itertools
import json
import os

# ---- O1 对象分层：标签域 (w 整数, eps 二元, sigma 二元)；变换为 Z2^3 元素 ----
# 变换用元组 (s_w, s_eps, s_sigma) 表示，各分量为 +1（不翻）或 -1（翻）

C_DEF = (-1, +1, +1)      # 第1287号定义：C = 绕数反号，不触 eps 与 sigma
EPS_P = -1                # 第1282号：P 下 eps 翻（赝标性）
EPS_T = +1                # 第1282号：T 下 eps 不翻（T 像对象缺位）
EPS_C = +1                # 第1287号：C 下 eps 不翻
SIGMA_ALL = +1            # 第1287号：sigma 在 P/C/T 下均不变

def comp(*ops):
    """复合变换：各分量相乘（Z2^3）。"""
    out = [1, 1, 1]
    for op in ops:
        for k in range(3):
            out[k] *= op[k]
    return tuple(out)

def par(x):
    """+1 偶、-1 奇。"""
    return '偶' if x > 0 else '奇'

# ---- O2 枚举 (s_w^P, s_w^T) 四组 ----
candidates = []
for swp, swt in itertools.product([+1, -1], repeat=2):
    P = (swp, EPS_P, SIGMA_ALL)
    T = (swt, EPS_T, SIGMA_ALL)
    CPT = comp(C_DEF, P, T)
    candidates.append({
        's_w_P': swp, 's_w_T': swt,
        'C': C_DEF, 'P': P, 'T': T, 'CPT': CPT,
        'CPT_flips_w': CPT[0] == -1,
        'CPT_flips_eps': CPT[1] == -1,
    })

O2a = len(candidates) == 4
# 约束一：CPT 把粒子映为反粒子 = 翻 w（第1287号K3 定律层 CPT 保持 + CPT 定理）
sat_cpt = [c for c in candidates if c['CPT_flips_w']]
O2b = len(sat_cpt) == 2
# 约束二：第1282号——P 像是宇称像而非反粒子，故 P 不翻 w
sat_1282 = [c for c in sat_cpt if c['s_w_P'] == +1]
O2c = len(sat_1282) == 1
uniq = sat_1282[0] if sat_1282 else None

# ---- O4 第1282号独立复核：唯一解下 P 不翻 w ----
O4 = uniq is not None and uniq['s_w_P'] == +1 and uniq['CPT_flips_w'] is True

# ---- O3 epsilon-sigma 七行对表（第1287号 K2） ----
EXPECT = {
    'P': '奇', 'C': '偶', 'T': '偶',
    'CP': '奇', 'CT': '偶', 'PT': '奇', 'CPT': '奇',
}
rows = {}
if uniq:
    C, P, T = uniq['C'], uniq['P'], uniq['T']
    ops = {
        'P': comp(P), 'C': comp(C), 'T': comp(T),
        'CP': comp(C, P), 'CT': comp(C, T), 'PT': comp(P, T),
        'CPT': comp(C, P, T),
    }
    for name, op in ops.items():
        # epsilon-sigma 项（eps 一次、sigma 一次）的符号 = s_eps * s_sigma
        rows[name] = {'op': op, 'eps_sigma_sign': op[1] * op[2], 'parity': par(op[1] * op[2])}
    O3 = all(rows[n]['parity'] == EXPECT[n] for n in EXPECT)
else:
    O3 = False

# ---- 反事实档：检验 O2c 非恒真 ----
# 档 A：撤去第1282号约束（允许 P 翻 w）→ 应退回两组、不唯一
counter_no1282 = len(sat_cpt)
NOT_TAUT_1 = counter_no1282 == 2
# 档 B：把 CPT 目标改为不翻 w（不反粒子）→ 解集应换为另两组
sat_cpt_w_plus = [c for c in candidates if not c['CPT_flips_w']]
NOT_TAUT_2 = len(sat_cpt_w_plus) == 2 and all(c not in sat_cpt for c in sat_cpt_w_plus)

judges = [
    {'id': 'O2a', 'name': '四组枚举齐备', 'value': len(candidates), 'pass': O2a},
    {'id': 'O2b', 'name': 'CPT 约束后两组解', 'value': len(sat_cpt), 'pass': O2b},
    {'id': 'O2c', 'name': '第1282号排除后唯一', 'value': len(sat_1282), 'pass': O2c},
    {'id': 'O3', 'name': 'eps-sigma 七行对表', 'value': len(rows), 'pass': O3},
    {'id': 'O4', 'name': '第1282号独立复核', 'value': uniq['s_w_P'] if uniq else None, 'pass': O4},
]
n_pass = sum(1 for j in judges if j['pass'])

results = {
    'judge_id': 1323,
    'label_domain': {'w': 'Z (整数)', 'eps': '±1', 'sigma': '±1'},
    'C': C_DEF,
    'enumerated': candidates,
    'solutions_after_CPT': sat_cpt,
    'unique_solution': uniq,
    'eps_sigma_rows': rows,
    'expected_1287': EXPECT,
    'judges': judges,
    'n_pass': n_pass,
    'n_total': len(judges),
    'counterfactual': {
        'drop_1282_constraint_gives_n': counter_no1282,
        'not_tautology_1': NOT_TAUT_1,
        'flip_CPT_target_gives_n': len(sat_cpt_w_plus),
        'not_tautology_2': NOT_TAUT_2,
    },
}

os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1323_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print('C 定义（w, eps, sigma）=', C_DEF)
print('四组枚举：')
for c in candidates:
    print('  P.w=%+d T.w=%+d -> CPT=(%+d,%+d,%+d)  翻w=%s'
          % (c['s_w_P'], c['s_w_T'], c['CPT'][0], c['CPT'][1], c['CPT'][2], c['CPT_flips_w']))
print('CPT 约束后：%d 组；第1282号排除后：%d 组' % (len(sat_cpt), len(sat_1282)))
if uniq:
    print('唯一解：P=(%+d,%+d,%+d)  T=(%+d,%+d,%+d)  CPT=(%+d,%+d,%+d)'
          % (uniq['P'] + uniq['T'] + uniq['CPT']))
print('eps-sigma 七行对表：')
for n in ['P', 'C', 'T', 'CP', 'CT', 'PT', 'CPT']:
    print('  %-4s 期望%s 实测%s %s' % (n, EXPECT[n], rows[n]['parity'],
                                     'OK' if rows[n]['parity'] == EXPECT[n] else 'FAIL'))
print('反事实：撤1282约束→%d组（非恒真=%s）；翻CPT目标→%d组（非恒真=%s）'
      % (counter_no1282, NOT_TAUT_1, len(sat_cpt_w_plus), NOT_TAUT_2))
for j in judges:
    print('%s %-22s value=%s  %s' % (j['id'], j['name'], j['value'], 'PASS' if j['pass'] else 'FAIL'))
print('总判据：%d/%d' % (n_pass, len(judges)))
