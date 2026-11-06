# -*- coding: utf-8 -*-
"""第1346号判据轮：候选B守恒性 triality 色单态核账

枚举 SU(3) 表示的中心荷（triality），验证「色单态 => t=0 mod 3」，核质子衰变通道，
判正反重子区分力，并以「取模与否」做恒真检验。
判据先于实现，见 验证脚本/判据设计-候选B守恒性triality色单态核账：mod 3荷对色单态恒零、质子衰变通道允许与D1改判（判据第1346号）.md

判据：U1 至 U5（U6 为裁决项，纸笔）。
结果：_tools/_p1346_results.json
"""

import json
import os

MOD = 3

# ---- U1 表示中心荷（triality）：群论标准结果 ----
REPS = {
    '3': 1,        # 夸克
    '3bar': 2,     # 反夸克（= -1 mod 3）
    '8': 0,        # 胶子（伴随表示）
    '6': 2,        # 双夸克对称表示
    '10': 1,       # 三夸克完全对称表示
    '15': 1,       # 四夸克混合
    '27': 0,       # 可单态化的高阶表示
}

def t_of(*reps):
    """组合表示的中心荷（mod 3 加法）。"""
    return sum(REPS[r] for r in reps) % MOD

# U1a：加法规则自检（对全部二元组合封闭）
u1_closed = all(t_of(a, b) == (REPS[a] + REPS[b]) % MOD for a in REPS for b in REPS)
# U1b：3bar 是 3 的负（2 = -1 mod 3）
u1_conj = REPS['3bar'] == (-REPS['3']) % MOD
U1 = u1_closed and u1_conj

# ---- U2 色单态枚举（六档 + 非单态对照） ----
cases = [
    ('重子 qqq', ('3', '3', '3'), 0),
    ('反重子 q̄q̄q̄', ('3bar', '3bar', '3bar'), 0),
    ('介子 qq̄', ('3', '3bar'), 0),
    ('轻子（色单态）', (), 0),
    ('胶子', ('8',), 0),
    ('四夸克 qqq̄q̄', ('3', '3', '3bar', '3bar'), 0),
    ('五夸克 qqqqq̄', ('3', '3', '3', '3', '3bar'), 0),
    ('双夸克 qq（非单态对照）', ('3', '3'), 2),
    ('单夸克 q（非单态对照）', ('3',), 1),
]
u2_rows = []
for name, reps, expect in cases:
    got = t_of(*reps) if reps else 0
    u2_rows.append({'name': name, 'reps': reps, 'triality': got, 'expect': expect, 'ok': got == expect})
U2 = all(r['ok'] for r in u2_rows)

# ---- U3 质子衰变通道 triality 核账 ----
# p(qqq) -> e+ + pi0(qqbar)；pi0 再 -> 2 gamma
p_t = t_of('3', '3', '3')
e_t = 0                      # 轻子
pi0_t = t_of('3', '3bar')
gamma_t = 0                  # 光子（色单态）
init = p_t
fin1 = (e_t + pi0_t) % MOD
fin2 = (e_t + gamma_t + gamma_t) % MOD
U3_ALLOWED = (init == fin1) and (init == fin2)
U3 = U3_ALLOWED

# ---- U4 正反重子区分力 ----
pbar_t = t_of('3bar', '3bar', '3bar')
U4_NODIST = (p_t == pbar_t)   # 相同 => 不能区分
U4 = U4_NODIST

# ---- U5 恒真检验：取模前后结论相反 ----
# 取模前用夸克数（可区分 p 与 e+）；取模后同为 0（不可区分）
quark_number = {'p': 3, 'e+': 0, 'pbar': -3}
raw_dist = quark_number['p'] != quark_number['e+']          # True：可区分
mod_dist = (quark_number['p'] % MOD) != (quark_number['e+'] % MOD)  # False：不可区分
U5 = raw_dist and (not mod_dist)

judges = [
    {'id': 'U1', 'name': '中心荷加法规则', 'value': '闭合+共轭', 'pass': U1},
    {'id': 'U2', 'name': '色单态t恒零枚举', 'value': sum(1 for r in u2_rows if r['ok']), 'pass': U2},
    {'id': 'U3', 'name': '质子衰变通道允许', 'value': (init, fin1, fin2), 'pass': U3},
    {'id': 'U4', 'name': '正反重子不可区分', 'value': (p_t, pbar_t), 'pass': U4},
    {'id': 'U5', 'name': '取模敏感度（非恒真）', 'value': (raw_dist, mod_dist), 'pass': U5},
]
n_pass = sum(1 for j in judges if j['pass'])

results = {
    'judge_id': 1346,
    'reps_triality': REPS,
    'u2_rows': u2_rows,
    'proton_decay': {'p': p_t, 'e+': e_t, 'pi0': pi0_t, 'gamma': gamma_t,
                     'init': init, 'final_epi0': fin1, 'final_egammagamma': fin2,
                     'allowed': U3_ALLOWED},
    'baryon_antibaryon': {'p': p_t, 'pbar': pbar_t, 'distinguishable': not U4_NODIST},
    'tautology_check': {'raw_distinguishable': raw_dist, 'mod_distinguishable': mod_dist},
    'judges': judges,
    'n_pass': n_pass,
    'n_total': len(judges),
    'conclusion': ('triality 对一切色单态恒为 0：不能区分重子与轻子、不能区分正反重子，'
                   '质子衰变通道在其下完全允许；故 triality 不承载 B 整值守恒，验收标准一判否'),
}

os.makedirs('_tools', exist_ok=True)
with open('_tools/_p1346_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print('中心荷表：', REPS)
print('色单态枚举：')
for r in u2_rows:
    print('  %-22s t=%d 期望%d %s' % (r['name'], r['triality'], r['expect'], 'OK' if r['ok'] else 'FAIL'))
print('质子衰变核账：p(t=%d) -> e+(%d)+pi0(%d) 末态 t=%d；-> e+ + 2gamma 末态 t=%d'
      % (p_t, e_t, pi0_t, fin1, fin2))
print('正反重子：p t=%d, pbar t=%d，可区分=%s' % (p_t, pbar_t, not U4_NODIST))
print('取模敏感度：取模前可区分=%s，取模后不可区分=%s' % (raw_dist, not mod_dist))
for j in judges:
    print('%s %-22s value=%s  %s' % (j['id'], j['name'], j['value'], 'PASS' if j['pass'] else 'FAIL'))
print('总判据：%d/%d' % (n_pass, len(judges)))
print('结论：', results['conclusion'])
