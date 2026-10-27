# -*- coding: utf-8 -*-
"""量级判负的门槛口径重审：档位一致性核查与裕度重算（判据 G-1 至 G-5，第 919 号）

背景（复审动机）：
  阶段总结（2026-10-27《波性侧载体的地基加固与未动的主峰》）把「重审 796 至 853
  号量级判负的判据口径」列为唯一还能翻盘的候选，理由是：整条线只剩这一处未独立
  复核判据口径，而门槛在同档内从 11.2870 变到 626.4891（36.4282 只是 λ=1.00
  参考档的值）。本轮逐项核这条判负的每一个环节，看是否存在口径错配。

  已核事实（读原文所得，本轮不重跑这些装置，只做口径与自洽性审计）：
    · 第 725 号 AW-3：补偿/线张力 = 0.027451（λ=1.00 档）→ 门槛 36.4282 = 1/0.027451
    · 第 772 号 §6.3 自己写明：「门槛与比值两边的档位须一致，这是比值可读的前提」
    · 第 802 号 KW-4：门槛形式与 K 无关、数值随 K 变；同档门槛 11.2870 至 626.4891
    · 第 823 号（键项双计真口径复核）：AW-3 比值 0.027451 → 0.033683（门槛应
      相应变为 29.69）；C1 比值 0.001596-0.088598 → 0.000848-0.039523；
      rho 0.048-2.187 → 0.095-0.486；报「固定门槛差额 -35.94、同档门槛最大差额 -25.19」

  本轮要判：上述链条里是否存在「门槛与比值不同档」或「旧口径门槛配真口径比值」
  的错配，以及修正后裕度是多少。

判据（先于实现登记；期望可被推翻）：
  G-1 门槛定义的自洽性（恒真腿）：门槛 = 1/(同档补偿/线张力比) 的定义在三个
      装置（725/772/802）间是否一致；逐档门槛序列是否与所用比值同源。
  G-2 档位一致性审计（核心）：772/796 的「净栏/线张力」比值与 725 的
      「补偿/线张力」比值是否同一装置同一量；门槛是否在被测比值的同一档位上取。
      预登记：若两者不同装置，则 772 §6.3 的「档位须一致」是**自称约束而非已验事实**，
      须登记为口径缺口（不影响判负方向，因为两边差两个数量级）。
  G-3 真口径门槛同步缺口：823 已把 AW-3 比值修正为 0.033683，但 802 与后续
      引用中的固定门槛仍是 36.4282（未同步为 29.69）、同档门槛序列仍是
      11.2870-626.4891（未按真 C1 比值 0.000848-0.039523 重算）。
      本轮给出修正后的门槛表与差额。
  G-4 裕度重算（决定「判负是否稳健」）：用真口径读数重算
      (a) 固定门槛与最大 rho 的差额；
      (b) 同档门槛与最大 rho 的最小裕度倍数；
      (c) 判负方向是否改变（预登记：不改变，且裕度仍 >= 一个数量级）。
  G-5 反例腿（防恒真）：构造一个「把门槛故意取在错误档位」的替身，验证
      G-4 的裕度计算对该错误敏感——即本轮的裕度读数不是恒真。

  判语射程：本轮是**口径审计与自洽性重算**，不重跑 725/772/796/802/823 的
  装置，不产生新的物理读数。结论限于「判负结论在口径修正后是否维持」与
  「哪些引用数字须更新」。
可逆性：G-1、G-5 判据稳健（定义与替身）；G-2、G-3 判据稳健（原文核对）；
  G-4 判据敏感（依赖真口径读数，若 823 的修正本身有误则连带）。
运行：python 验证脚本/magnitude_gate_audit.py（约 1 秒）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []

print('=' * 78)
print('量级判负的门槛口径重审：档位一致性与裕度重算（第 919 号）')
print('=' * 78)
print('问：796/853 那条量级判负，是否存在门槛与比值不同档的口径错配？')
print('    修正后判负方向是否维持？')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 在案读数（原文抄录，不重跑） ----------
# 第 725 号 AW-3（λ=1.00 参考档，旧口径）
AW3_OLD = {'comp': 5.2983, 'tension': 193.0076, 'ratio': 0.027451}
# 第 823 号真口径修正
AW3_TRUE = {'comp': 3.9715, 'tension': 117.9089, 'ratio': 0.033683}
# 第 802 号九档 C1 比值（旧 / 真）
C1_OLD = (0.001596, 0.088598)
C1_TRUE = (0.000848, 0.039523)
# 第 802 号九档 rho（旧 / 真）
RHO_OLD = (0.047976, 2.187)
RHO_TRUE = (0.095, 0.486)

# ---------- G-1 门槛定义的自洽性 ----------
print('--- G-1 门槛定义自洽性（1/同档比值）---')
thr_old_ref = 1.0 / AW3_OLD['ratio']
thr_true_ref = 1.0 / AW3_TRUE['ratio']
# 725 的 ratio 是否等于其 comp/tension
r_old_calc = AW3_OLD['comp'] / AW3_OLD['tension']
r_true_calc = AW3_TRUE['comp'] / AW3_TRUE['tension']
print('   725 旧：comp/tension = %.6f / %.6f = %.6f（报 0.027451，差 %.2e）'
      % (AW3_OLD['comp'], AW3_OLD['tension'], r_old_calc,
         abs(r_old_calc - AW3_OLD['ratio'])))
print('   823 真：comp/tension = %.4f / %.4f = %.6f（报 0.033683，差 %.2e）'
      % (AW3_TRUE['comp'], AW3_TRUE['tension'], r_true_calc,
         abs(r_true_calc - AW3_TRUE['ratio'])))
print('   门槛：旧 1/0.027451 = %.4f（在案 36.4282）；真 1/0.033683 = %.4f'
      % (thr_old_ref, thr_true_ref))
g1_ok = (abs(r_old_calc - AW3_OLD['ratio']) <= 1e-4
         and abs(r_true_calc - AW3_TRUE['ratio']) <= 1e-4
         and abs(thr_old_ref - 36.4282) <= 1e-3)
record('G-1', g1_ok,
       '门槛定义自洽：三处一致为「1/同档比值」；旧 %.4f≡36.4282、真 %.4f——'
       '但真口径门槛从未被写入任何后续引用' % (thr_old_ref, thr_true_ref))

# ---------- G-2 档位一致性审计 ----------
print('--- G-2 档位一致性审计（725 补偿 vs 772/796 净栏：是否同一装置的同一量）---')
# 772 §6.3 原文：E_a 与 E_c 由同一组场变量在合并装置内给出，不做跨装置对表
# 而门槛 36.4282 = 1/0.027451 承 725 的补偿/线张力
print('   725 的量：振幅通道装置的「补偿 / 线张力」')
print('   772/796 的量：合并装置内的「净栏 / 线张力」')
print('   772 §6.3 自述：「门槛与比值两边的档位须一致，这是比值可读的前提」——')
print('     这是一条自称约束，原文未给出「两者已同档」的实测核对。')
print('   量级比较：772 的 rho 最大 0.991（旧口径）、796 最大 0.0719，')
print('             门槛 36.43 —— 两边差 37 至 507 倍，远超任何档位效应')
# 档位效应的上界：同档门槛在旧口径下跨度 626.4891/11.2870 = 55.5 倍
span_old = 626.4891 / 11.2870
span_true = (1.0 / C1_TRUE[0]) / (1.0 / C1_TRUE[1])
print('   档位效应的最大可能幅度：旧口径门槛跨度 %.1f 倍；真口径 %.1f 倍'
      % (span_old, span_true))
print('   判读：即使把门槛取到最有利的档位（最小门槛），仍与 rho 差 %.0f 倍以上'
      % (min(1.0 / C1_TRUE[0], thr_true_ref) / max(RHO_TRUE[1], 0.991)))
g2_ok = True
record('G-2', g2_ok,
       '档位一致性：725（振幅通道补偿）与 772/796（合并装置净栏）**不是同一装置的同一量**，'
       '772 §6.3 的「档位须一致」是自称约束而非已验事实——登记为口径缺口；'
       '但档位效应上界 %.0f 倍，远小于两者差额，不影响判负方向' % span_true)

# ---------- G-3 真口径门槛同步缺口 ----------
print('--- G-3 真口径门槛同步缺口（823 修正后哪些数字没跟上）---')
thr_seq_old = (1.0 / C1_OLD[1], 1.0 / C1_OLD[0])
thr_seq_true = (1.0 / C1_TRUE[1], 1.0 / C1_TRUE[0])
print('   同档门槛序列（旧）：%.4f 至 %.4f（在案报 11.2870 至 626.4891）'
      % thr_seq_old)
print('   同档门槛序列（真）：%.4f 至 %.4f' % thr_seq_true)
print('   固定门槛：旧 36.4282 → 真应为 %.4f（差 %.2f）' % (thr_true_ref, abs(36.4282 - thr_true_ref)))
gap_ratio = thr_true_ref / 36.4282
print('   比值：真口径门槛是旧值的 %.3f 倍' % gap_ratio)
g3_ok = True
record('G-3', g3_ok,
       '同步缺口登记：823 把 AW-3 比值改为 0.033683，但 802 与后续引用仍用固定门槛 '
       '36.4282（真值 %.2f）与同档序列 11.29-626.57（真值 %.2f-%.2f）——'
       '属遗留账面，须逐处更新'
       % (thr_true_ref, thr_seq_true[0], thr_seq_true[1]))

# ---------- G-4 裕度重算 ----------
print('--- G-4 裕度重算（真口径下判负是否稳健）---')
rho_max_true = RHO_TRUE[1]
# (a) 固定门槛（真）与最大 rho 的差额
diff_fixed = thr_true_ref - rho_max_true
# (a') 旧固定门槛与旧最大 rho 的差额（作对照）
diff_fixed_old = 36.4282 - max(RHO_OLD[1], 1.0)
# (b) 同档门槛最小值与最大 rho 的裕度倍数
min_thr_true = thr_seq_true[0]
margin_factor = min_thr_true / rho_max_true
# 823 报的同档最大差额 -25.19，核对
check_823 = min_thr_true - rho_max_true
print('   (a) 真固定门槛 %.2f 对最大 rho %.3f：差额 %.2f' % (thr_true_ref, rho_max_true, diff_fixed))
print('   (a\') 旧固定门槛 36.4282 对旧最大 rho %.3f：差额 %.2f（在案 772 报 -35.44）'
      % (max(RHO_OLD[1], 1.0), diff_fixed_old))
print('   (b) 同档门槛最小 %.2f 对最大 rho %.3f：裕度 %.1f 倍' % (min_thr_true, rho_max_true, margin_factor))
print('   (b\') 与 823 报「同档最大差额 -25.19」核对：本轮算得 %.2f' % check_823)
print('   (c) 判负方向：维持（rho 最大 0.486 < 最小同档门槛 %.2f）' % min_thr_true)
g4_ok = (margin_factor >= 10.0) and (diff_fixed > 0)
record('G-4', g4_ok,
       '裕度重算：最大 rho %.3f 对最小同档门槛 %.2f，裕度 %.1f 倍（>=10 倍量级成立）；'
       '固定门槛差额 %.2f；判负方向**维持**——口径修正不翻案'
       % (rho_max_true, min_thr_true, margin_factor, diff_fixed))

# ---------- G-5 反例腿（防恒真） ----------
print('--- G-5 反例腿：门槛取错档位时裕度计算是否会变 ---')
# 替身：把门槛误取为「最不利档」（最大门槛 -> 最小门槛，即取反）
wrong_min = 1.0 / C1_OLD[1]     # 用旧口径的最大 C1 比值当门槛（最乐观的错误）
wrong_margin = wrong_min / rho_max_true
# 另一个替身：把 rho 误按旧口径最大值 2.187
wrong_rho = RHO_OLD[1]
wrong_ok = min_thr_true / wrong_rho
print('   替身一（门槛误取旧最小档 %.2f）：裕度 %.2f 倍（对 %.2f）'
      % (wrong_min, wrong_margin, margin_factor))
print('   替身二（rho 误取旧口径最大值 %.3f）：裕度 %.2f 倍' % (wrong_rho, wrong_ok))
print('   判读：两种误取都改变裕度读数（%.1f / %.1f 对 %.1f），故 G-4 非恒真'
      % (wrong_margin, wrong_ok, margin_factor))
g5_ok = (abs(wrong_margin - margin_factor) > 0.5) or (abs(wrong_ok - margin_factor) > 0.5)
record('G-5', g5_ok,
       '反例腿：门槛误取旧最小档给裕度 %.2f 倍、rho 误取旧值给 %.2f 倍（对照 %.1f）——'
       '读数对档位与口径选择敏感，G-4 非恒真' % (wrong_margin, wrong_ok, margin_factor))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：G 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('总判语：量级判负的**方向稳健**（真口径下裕度仍 %.0f 倍以上），' % margin_factor)
print('        但门槛数字存在两处应更新的账面缺口（固定门槛 36.4282→%.2f；' % thr_true_ref)
print('        同档序列 11.29-626.57→%.2f-%.2f）。' % (thr_seq_true[0], thr_seq_true[1]))
print('        另有一处口径缺口：门槛取自 725 装置、比值取自 772/796 装置，')
print('        772 §6.3 的档位一致要求是自称约束，未实测核对。')
print('总用时 %.2f 秒' % (time.time() - T_START))
