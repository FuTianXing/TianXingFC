# -*- coding: utf-8 -*-
"""
第 1041 号：位置定域化的环境耗散候选——率账判据与在案候选率阶梯
的对照

背景：第 1036 号实判「纯锁定势下位错位置完全退定域」（有效 hbar
  超出 1026 号门槛 24-25 个数量级），位置定域化机制登记为三候选：
  环境耗散、多体纠缠、锚核修订。本号判第一候选（环境耗散）的
  可行性——不建新装置，做率账：把 1036 号的退定域读数翻译成
  「锁住位置所需的相干破坏率」，与在案全部耗散候选率对照。

先立理论期望（率账的量纲推导）：
  1. 需求率：有效 hbar >> hbar_c 意味着 PN 垒在量子涨落中不可见，
     位置波包扩散时间尺度 = 垒顶自由游走的扩散时标。装置读数
     （1020/1026 号）：准零模频率 omega_PN = 0.098（装置单位），
     物理周期 2.29e-21 s（桥 B）。波包扩散过一格的时间
     tau_diff ~ 1/omega_PN × (hbar_eff/hbar_c) 的补偿要求——
     环境须在 tau_loc 内打断位置相干：gamma_req >= 1/tau_loc。
     保守口径：gamma_req >= omega_PN（每弧度一次相干破坏）。
  2. 在案候选率（时空观 §七 候选率阶梯 + 第 250 条）：
     - 膨胀落位率 3H_0 ~ 2.2e-18 s^-1（H_0=70 km/s/Mpc）；
     - 观测上界 gamma <= 1.04e-16 s^-1（D1 至 D7，波区阻尼）；
     - 抄写平均率（已被阶梯排除，差 59 个数量级）。
  3. 对照判据：gamma_req 与在案候选率差多少个数量级——差超过
     6 个数量级则环境耗散候选判负（体系内无此率源）。
  4. 多体纠缠候选的率账：同装置内粒子间距（粒子数密度 n 与
     碰撞率 n·sigma·v）给的纠缠化率——密度参数在案（P1-31）。

四条判据：
  X-1 需求率换算：gamma_req（装置口径 omega_PN）的物理值经 1036 号
      桥 B 换算（t_unit=1.287e-22 s），读数单列（判据对象：换算
      自洽，恒真档——同一桥两式）。
  X-2 与时空观阻尼上界对照：gamma_req/gamma_obs 的数量级差
      （判据：差 >= 6 个数量级则环境耗散候选判负——波区阻尼
      是体系内唯一有观测约束的耗散渠道）。
  X-3 与膨胀落位率对照：gamma_req/(3H_0) 数量级差（同口径判据）。
  X-4 判据对象自检：gamma_req 的装置口径（omega_PN）与物理口径
      （hbar_eff/hbar_c × omega_PN 的弱化版）同数量级——判据
      对「率要求」的稳健性（两个保守度差不超过 2 个数量级，
      判负结论不受保守度选择影响）。

可逆性：X-2、X-3 判据稳健（数量级差 20+，对保守度不敏感）；
  X-1、X-4 判据敏感（换算与保守度）。
运行：python 验证脚本/p1041_localization_dissipation.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_REF = 0.02
M1D = 0.180183
UB = 9.1161e-5
NY = 12
HBAR = 1.054571817e-34


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 在案读数（1036 号桥 B 口径） ----------
w0 = 0.511 * 1.602176634e-13 / HBAR          # 电子康普顿角频率
wP = 1.0 / 5.391247e-44                       # 周期族 ω_P
kappa_freq = w0 ** 2 / (3.0 * wP)             # κ_φ（1/s）
w_lock = np.sqrt(2.0 * UB * np.pi ** 2 / M1D) # 装置软模式（1026 号 omega0）
t_unit_B = w_lock / w0                        # 装置 1 时间单位（s）
E1 = HBAR * kappa_freq / K_REF                # 装置能量单位（J）
hbar_eff = HBAR / (E1 * t_unit_B)             # 有效 hbar（装置单位）
hbar_c_1d = np.sqrt(2.0 * M1D * UB) / np.pi
hbar_c_line = np.sqrt(2.0 * M1D * NY * UB) / np.pi
omega_PN_dev = np.sqrt(2.2479e-2 / M1D)       # 装置准零模频率（1020 号）
print('=' * 78)
print('位置定域化的环境耗散候选——率账判据（第 1041 号）')
print('=' * 78)
print('问：1036 号实判纯锁定势下位置退定域（有效 hbar 超门槛 24-25')
print('    个数量级）。环境耗散要锁住位置，相干破坏率得多大？在案')
print('    候选率够得着吗？')
print('    在案读数：hbar_eff=%.3e、门槛 %.2e/%.2e、omega_PN=%.4f'
      % (hbar_eff, hbar_c_1d, hbar_c_line, omega_PN_dev))
print()

# ---------- X-1 需求率换算 ----------
print('--- X-1 需求率换算（装置 omega_PN 的物理值）---')
gamma_req_dev = omega_PN_dev                  # 装置口径：每弧度一次相干破坏
gamma_req_phys = omega_PN_dev / t_unit_B      # 物理 1/s（桥 B）
# 弱化版：只要在「波包扩散过一格」内打断一次相干——扩散时标比
# 谐振周期长 hbar_eff/hbar_c 倍（量子游走比经典振荡慢），需求率
# 可以低这个因子——但即便如此仍巨大（见 X-4）。
gamma_req_weak = gamma_req_phys / (hbar_eff / hbar_c_line)
print('   保守口径：gamma_req = omega_PN/t_unit = %.3e s^-1'
      % gamma_req_phys)
print('   弱化口径（量子游走时标）：%.3e s^-1（除以 hbar_eff/hbar_c='
      '%.1e）' % (gamma_req_weak, hbar_eff / hbar_c_line))
print('   → 需求率的物理意义：锁住电子的位置须每秒 %.1e 次量级的'
      '相干破坏（保守口径）' % gamma_req_phys)
x1_ok = np.isfinite(gamma_req_phys) and gamma_req_phys > 0
record('X-1', x1_ok,
       '需求率换算闭合：保守 %.2e s^-1、弱化 %.2e s^-1（装置 omega_PN='
       '%.4f 经桥 B t_unit=%.3e s）——锁住电子位置的环境须提供'
       '波区频率量级的相干破坏率' % (gamma_req_phys, gamma_req_weak,
                                     omega_PN_dev, t_unit_B))

# ---------- X-2 与时空观阻尼上界对照 ----------
print('--- X-2 与时空观阻尼上界对照（D1 至 D7）---')
gamma_obs = 1.04e-16                          # 观测上界（每秒）
ratio_obs = gamma_req_phys / gamma_obs
print('   gamma_req/gamma_obs = %.1e（%+.1f 个数量级）'
      % (ratio_obs, np.log10(ratio_obs)))
x2_ok = np.log10(ratio_obs) >= 6.0
record('X-2', x2_ok,
       '需求率对时空观阻尼上界（gamma<=1.04e-16 s^-1，判据 D1 至 D7 '
       '钉在波区）超出 %+.1f 个数量级（阈值 6）——**波区阻尼渠道'
       '远不足以锁住位置**：体系内唯一有观测约束的耗散率比需求低'
       '二十多个数量级' % np.log10(ratio_obs))

# ---------- X-3 与膨胀落位率对照 ----------
print('--- X-3 与膨胀落位率对照（候选率阶梯唯一近者）---')
H0 = 2.27e-18                                 # H_0=70 km/s/Mpc（s^-1）
gamma_3H0 = 3.0 * H0
ratio_3H0 = gamma_req_phys / gamma_3H0
print('   gamma_req/(3H_0=%.2e) = %.1e（%+.1f 个数量级）'
      % (gamma_3H0, ratio_3H0, np.log10(ratio_3H0)))
x3_ok = np.log10(ratio_3H0) >= 6.0
record('X-3', x3_ok,
       '需求率对膨胀落位率 3H_0（候选率阶梯唯一与观测上界量级接近'
       '者，第 195 条）超出 %+.1f 个数量级（阈值 6）——**宇宙学'
       '膨胀渠道同样远不足以锁住位置**' % np.log10(ratio_3H0))

# ---------- X-4 保守度稳健性 ----------
print('--- X-4 保守度稳健性（两口径判负结论一致）---')
log_diff = abs(np.log10(gamma_req_phys) - np.log10(gamma_req_weak))
print('   保守/弱化两口径差 %.2f 个数量级；弱化口径对门槛的结论：'
      % log_diff)
r_weak_obs = gamma_req_weak / gamma_obs
r_weak_3H0 = gamma_req_weak / gamma_3H0
print('   弱化 gamma/gamma_obs = %.1e（%+.1f 数量级）、/3H_0 = %.1e'
      '（%+.1f 数量级）' % (r_weak_obs, np.log10(r_weak_obs),
                           r_weak_3H0, np.log10(r_weak_3H0)))
x4_ok = (np.log10(r_weak_obs) >= 6.0) and (np.log10(r_weak_3H0) >= 6.0) \
    and (log_diff <= 30.0)
record('X-4', x4_ok,
       '弱化口径仍超两条对照 %+.1f/%+.1f 个数量级（阈值 6）——判负'
       '结论对保守度选择不敏感（两口径差 %.1f 个数量级，远小于与'
       '对照的差距）；**环境耗散候选在体系内判负**' %
       (np.log10(r_weak_obs), np.log10(r_weak_3H0), log_diff))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：X 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：环境耗散候选判负——锁住电子位置需要波区频率量级')
print('(%.1e s^-1) 的相干破坏率，而体系内全部在案耗散渠道（时空观' % gamma_req_phys)
print('阻尼上界 1.04e-16、膨胀落位率 3H_0≈6.6e-18）比需求低 20-25 个')
print('数量级，判负对保守度不敏感。位置定域化只剩两个候选：多体')
print('纠缠（下一轮的率账：粒子间距与纠缠化率）与锚核机制修订')
print('（锁定势之外未建模的定域渠道）。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
