# -*- coding: utf-8 -*-
"""第1321号判据轮：P1-73 S1c 候选C三尺度自洽

判据对象：候选 C「可辨认缺陷聚集体」形态的尺寸下限 vs 核子尺寸。
判据先于实现，见 验证脚本/判据设计-重子数载体S1c三尺度自洽：聚集体尺寸下限对核子尺寸的N^4-3不相容（判据第1321号）.md

判据：C1 前提引用、C2 主判据、C3 恒真检验、C4 多档扫描、C5 参照档稳健、C6 压缩门槛（登记不判）。
结果：_tools/_p1321_results.json；图：images/p1321_baryon_three_scale.png
"""

import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ---- 输入常量（CODATA 2018/2022，六位以上有效）----
C_LIGHT = 2.99792458e8            # m/s（精确）
H_PLANCK = 6.62607015e-34         # J s（精确）
HC_EV_M = 1.239841984e-6          # eV m
M_E_KG = 9.1093837015e-31         # kg
M_E_C2_EV = 5.10998950e5          # eV
M_P_C2_EV = 9.3827208816e8        # eV
M_RATIO = 1836.15267343           # m_p/m_e（CODATA）
R_P_FM = 0.8409                   # 质子电荷半径（fm）
FM = 1.0e-15

# ---- 冒烟检查：实现层前置（反解公式两条独立路径）----
lam_ce_m = H_PLANCK / (M_E_KG * C_LIGHT)      # 路径 A：SI 基本常数
lam_ce_ev = HC_EV_M / M_E_C2_EV               # 路径 B：eV 制
smoke_rel = abs(lam_ce_m / lam_ce_ev - 1.0)
assert lam_ce_m > 0 and lam_ce_ev > 0 and M_RATIO > 1.0 and R_P_FM > 0
assert smoke_rel < 1.0e-6, '两条独立路径算 lambda_C(e) 不一致: %.3e' % smoke_rel

lam_ce_fm = lam_ce_m / FM                      # 电子康普顿波长（fm）
lam_cp_fm = lam_ce_fm / M_RATIO                # 核子康普顿波长（fm）
lam_cp_bar_fm = lam_cp_fm / (2.0 * math.pi)    # 核子约化康普顿波长（fm）

# ---- C1 前提引用：kink 宽度 = 1 lambda_C（第1036号 R-2 实测 0.99999795）----
XI_OVER_LAM = 0.99999795
c1_dev = abs(XI_OVER_LAM - 1.0)
C1_PASS = c1_dev <= 1.0e-4

# ---- C2 主判据 ----
THRESH = 1.0e3

def ratio(N, L_N_fm):
    """N 个缺陷的聚集体尺寸下限，对固定参照长度 L_N 的比值。"""
    return (N ** (1.0 / 3.0)) * lam_ce_fm * XI_OVER_LAM / L_N_fm

def ratio_vs_mass(N):
    """对「质量 = N m_e 的粒子的康普顿波长」的比值：解析上等于 N^(4/3)。"""
    return ratio(N, lam_ce_fm / N)

r_comp = ratio(M_RATIO, lam_cp_fm)     # 参照 = lambda_C(p)（物理核子康普顿波长）
r_charge = ratio(M_RATIO, R_P_FM)      # 参照 = r_p
r_bar = ratio(M_RATIO, lam_cp_bar_fm)  # 参照 = 约化 Compton

def verdict(x):
    if x >= THRESH:
        return '量级不相容'
    if x <= 10.0:
        return '相容'
    return '须机制压缩'

C2_PASS = r_comp >= THRESH

# ---- C3 恒真检验：N=1 对照 ----
r_one = ratio_vs_mass(1.0)   # 质量参照随 N 退化到单缺陷自身尺度，比值应为 1
C3_PASS = abs(r_one - 1.0) <= 0.01

# ---- C4 多档扫描与翻转点 ----
N_SCAN = [1.0, 10.0, 100.0, M_RATIO, 1.0e4, 1.0e6]
scan = [{'N': N, 'ratio': ratio_vs_mass(N), 'verdict': verdict(ratio_vs_mass(N))}
        for N in N_SCAN]
mono = all(scan[i + 1]['ratio'] > scan[i]['ratio'] for i in range(len(scan) - 1))
N_STAR_ANALYTIC = THRESH ** 0.75          # 10^(9/4)，解析

# 数值二分找判据量首次越过门槛的 N（独立于解析式，避免定义重言）
lo, hi = 1.0, 1.0e6
assert ratio_vs_mass(lo) < THRESH < ratio_vs_mass(hi), '二分区间未夹住门槛'
for _ in range(200):
    mid = math.sqrt(lo * hi)
    if ratio_vs_mass(mid) < THRESH:
        lo = mid
    else:
        hi = mid
N_STAR_NUMERIC = math.sqrt(lo * hi)
C4_PASS = mono and abs(N_STAR_NUMERIC - N_STAR_ANALYTIC) / N_STAR_ANALYTIC <= 0.01

# ---- C5 参照档稳健性 ----
refs = [
    {'ref': 'lambda_C(p)', 'value_fm': lam_cp_fm, 'ratio': r_comp, 'verdict': verdict(r_comp)},
    {'ref': 'r_p', 'value_fm': R_P_FM, 'ratio': r_charge, 'verdict': verdict(r_charge)},
    {'ref': 'bar_lambda_C(p)', 'value_fm': lam_cp_bar_fm, 'ratio': r_bar, 'verdict': verdict(r_bar)},
]
C5_PASS = all(x['ratio'] >= THRESH for x in refs)
spread = max(x['ratio'] for x in refs) / min(x['ratio'] for x in refs)

# ---- C6 压缩门槛（登记不判）----
S_MAX = M_RATIO ** (-4.0 / 3.0)

judges = [
    {'id': 'C1', 'name': '单缺陷尺度前提引用', 'value': XI_OVER_LAM, 'pass': C1_PASS},
    {'id': 'C2', 'name': '聚集体尺寸下限比', 'value': r_comp, 'pass': C2_PASS},
    {'id': 'C3', 'name': '恒真检验(N=1)', 'value': r_one, 'pass': C3_PASS},
    {'id': 'C4', 'name': '多档扫描与翻转点', 'value': N_STAR_NUMERIC, 'pass': C4_PASS},
    {'id': 'C5', 'name': '参照档稳健性', 'value': spread, 'pass': C5_PASS},
]

results = {
    'judge_id': 1321,
    'constants': {
        'lambda_C_e_fm': lam_ce_fm,
        'lambda_C_p_fm': lam_cp_fm,
        'lambda_C_p_bar_fm': lam_cp_bar_fm,
        'm_p_over_m_e': M_RATIO,
        'r_p_fm': R_P_FM,
        'smoke_rel_two_paths': smoke_rel,
    },
    'judges': judges,
    'n_pass': sum(1 for j in judges if j['pass']),
    'n_total': len(judges),
    'main_ratio_lambda_cp': r_comp,
    'main_ratio_rp': r_charge,
    'main_ratio_bar': r_bar,
    'verdict': verdict(r_comp),
    'scan': scan,
    'N_star_threshold': N_STAR_ANALYTIC,
    'compression_needed_s_max': S_MAX,
    'unit_checks': {'xi_over_lambda_C': XI_OVER_LAM, 'dev_vs_1': c1_dev},
}

os.makedirs('_tools', exist_ok=True)
os.makedirs('images', exist_ok=True)
with open('_tools/_p1321_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# ---- 出图 ----
Ns = [10 ** (k / 40.0) for k in range(0, 241)]   # 1 .. 1e6
y_comp = [ratio_vs_mass(N) for N in Ns]
y_rp = [ratio_vs_mass(N) * (lam_cp_fm / R_P_FM) for N in Ns]

fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=150)
ax.loglog(Ns, y_comp, lw=2.0, label='参照 $\\lambda_C^{(p)}$：比值 $=N^{4/3}$')
ax.loglog(Ns, y_rp, lw=1.6, ls='--', label='参照 $r_p$：比值 $=1.57\\,N^{4/3}$')
ax.axhline(THRESH, color='crimson', lw=1.2, ls=':', label='量级不相容门槛 $10^3$')
ax.axvline(N_STAR_ANALYTIC, color='gray', lw=1.0, ls='-.', label='翻转点 $N_*=%.1f$' % N_STAR_ANALYTIC)
ax.axvline(M_RATIO, color='navy', lw=1.4, ls='-', label='物理档 $N=1836.15$')
ax.plot([M_RATIO], [r_comp], 'o', ms=7, color='navy')
ax.annotate('$2.25\\times10^{4}$', xy=(M_RATIO, r_comp), xytext=(M_RATIO * 1.6, r_comp * 2.2),
            fontsize=10, color='navy',
            arrowprops=dict(arrowstyle='->', color='navy', lw=1.0))
ax.set_xlabel('聚集体内缺陷数 $N$（电子质量缺陷）')
ax.set_ylabel('聚集体尺寸下限 / 核子尺寸参照')
ax.set_title('第1321号：可辨认聚集体形态的尺寸不相容（$N^{4/3}$ 标度）')
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=9, loc='upper left')
fig.tight_layout()
fig.savefig('images/p1321_baryon_three_scale.png')
plt.close(fig)

print('冒烟：两条独立路径算 lambda_C(e) 相对差 %.2e' % smoke_rel)
print('lambda_C(e) = %.4f fm, lambda_C(p) = %.6f fm, r_p = %.4f fm' % (lam_ce_fm, lam_cp_fm, R_P_FM))
for j in judges:
    print('%s %-22s value=%.6g  %s' % (j['id'], j['name'], j['value'], 'PASS' if j['pass'] else 'FAIL'))
print('判定：%s（主判据量 %.4g，r_p 档 %.4g，约化档 %.4g）' % (verdict(r_comp), r_comp, r_charge, r_bar))
print('翻转点 N* = %.2f；压缩门槛 s_max = %.4g' % (N_STAR_ANALYTIC, S_MAX))
print('多档扫描：' + ', '.join('N=%.0f→%.3g' % (x['N'], x['ratio']) for x in scan))
print('C6（登记不判）：聚集体复活所需剖面压缩比 %.4g' % S_MAX)
print('图：images/p1321_baryon_three_scale.png；结果：_tools/_p1321_results.json')
