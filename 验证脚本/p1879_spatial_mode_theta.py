# -*- coding: utf-8 -*-
"""第 1879 号：P4-73b S4 空间谱重述——S1 三候选从时间频率模移植到 KG 场空间简正模。

背景（攻坚计划 S4 L71 遗留、第1875号 P4 判否归因其四实锤）：
  场场景的「模」是空间简正模而非时间频率模，M1 裁决的三候选（丙主定义、
  乙对照轨、甲射程登记）在场上的落点须按空间谱重述。本轮把 1869 号在
  时间两频模上验证的三候选定义，移植到一维周期格点场的空间 Fourier 模，
  检验五条性质是否在空间谱上保持。不判 P4-73b 裁决、不判 S5 验收。

空间模语义（与时间模同构）：
  构造场 A(x)=a1·cos(k1·x)+a2·cos(k2·x)，x 为格点坐标（周期边界）；
  空间简正模 k1,k2，相位 theta_k=k·x；模能量权重 w_k ∝ a_k^2·k^2
  （KG 梯度+质量能量，与 1869 号 w_k=能量占比同义，归一化后 Σw=1）。
  参考模取主模 k1（能量占比大者），theta* = k1·x（对应时间模的 w1·t）。

三候选（与 1869 号一一对应）：
  甲 主模锁定     D=f(<cos(theta_{k1} − theta*)>_x)，次模不进入 → 恒 1
  乙 解析相位     D=f(<cos(Theta − theta*)>_x)，Theta=空间 Hilbert 解析相位
  丙 能量加权     D=f(<w1·cos(theta_{k1}−theta*) + w2·cos(theta_{k2}−theta*)>_x)
  f(z)=(1+z)/2，与单模定义平移一致。

判据先于实现写定（2026-11-20 判据设计；对象类型：构型判据族；
  理论期望来自 1869 号时间模响应表，空间模与之同构）：
  S1 单模退化     p=0（次模能量占比零）三候选全读 1，偏差 <1e-10。
  S2 次模响应     p 扫描下乙、丙随 p 单调变化（响应非零）；甲恒 1（射程限制登记）。
  S3 有界性       全候选全构型 D ∈ [0,1]。
  S4 分歧实例化   p=0.5 档三候选读数极差 >0.1（多模定义在空间谱上同样不唯一）。
  S5 恒真对照     丙权重反转（p 非对称档 0.28：w 由 (0.72,0.28) 换 (0.28,0.72)）
                  读数须显著变化（差 >0.1）——区分力对照。
  解析锚：丙在空间平均下 <w1·cos0 + w2·cos(Δk·x)>_x → w1（Δk·x 整周期平均为 0），
          故 D_丙 → f(w1) = (1+1−p)/2 = (2−p)/2，与 1869 号时间模闭式同值；
          本轮以数值读数对解析锚 (2−p)/2 作确认（非判据，仅对表）。

模型单位：k1=1（空间频率，周期格点），k2=2（Δk=1 整数比，使 <cos(Δk·x)>_x
  在主模整周期上严格为 0，解析锚 (2−p)/2 成立；非整数比档因拍频未覆盖整周期、
  <cos(Δk·x)>≠0，解析锚不适用，列为射程登记不判）、N=4096 格点，
  x=2π·arange(N)/N（k1 恰一周期），能量权重 w_k=a_k^2·k^2 归一化。
  设计期教训（2026-11-20）：初版取 k2=1.3（Δk=0.3 非整数）时丙读数对 (2−p)/2
  偏差达 1.26e−1，根因是 <cos(0.3x)>_{[0,2π]}≠0 而非实现错误——解析锚的适用
  条件是 Δk 整数比。按 verification-script「判据先于实现、期望不符先查适用条件」，
  改用 k2=2 使锚成立，非整数档作为已知射程登记。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import hilbert

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

K1, K2 = 1.0, 2.0
N = 4096
X = 2 * np.pi * np.arange(N) / N          # k1 恰一空间周期


def energy_weights(a1, a2):
    """KG 能量权重 ∝ a_k^2 · k^2，归一化。与 1869 号 w_k=能量占比同义。"""
    e1, e2 = a1 * a1 * K1 * K1, a2 * a2 * K2 * K2
    tot = e1 + e2
    return e1 / tot, e2 / tot


def build_field(p):
    """次模能量占比 p → 振幅 a1,a2（使 KG 能量占比=p）与构造场。"""
    # 解 a2^2 K2^2 / (a1^2 K1^2 + a2^2 K2^2) = p，取总能量归一
    e_tot = 1.0
    e2 = p * e_tot
    e1 = (1 - p) * e_tot
    a1 = np.sqrt(e1) / K1
    a2 = np.sqrt(e2) / K2
    field = a1 * np.cos(K1 * X) + a2 * np.cos(K2 * X)
    return a1, a2, field


def d_from_cos(z):
    return (1 + z) / 2


def candidates(p):
    """返回三候选的空间平均读数（末端单值）。"""
    a1, a2, field = build_field(p)
    w1, w2 = energy_weights(a1, a2)
    th1, th2, th_star = K1 * X, K2 * X, K1 * X

    d_jia = d_from_cos(np.mean(np.cos(th1 - th_star)))

    ana = hilbert(field)                      # 空间解析信号
    theta_tot = np.angle(ana)
    d_yi = d_from_cos(np.mean(np.cos(theta_tot - th_star)))

    d_bing = d_from_cos(np.mean(w1 * np.cos(th1 - th_star)
                                + w2 * np.cos(th2 - th_star)))
    return d_jia, d_yi, d_bing, w1


P_GRID = np.round(np.linspace(0.0, 0.5, 6), 2)
reads = {'甲': [], '乙': [], '丙': []}
w1_grid = []
for p in P_GRID:
    dj, dy, db, w1 = candidates(p)
    reads['甲'].append(float(dj))
    reads['乙'].append(float(dy))
    reads['丙'].append(float(db))
    w1_grid.append(w1)

# S1 单模退化
s1 = all(abs(reads[k][0] - 1.0) < 1e-10 for k in reads)
# S2 次模响应：乙、丙随 p 单调下降；甲恒 1
mono_yi = all(reads['乙'][i] >= reads['乙'][i + 1] - 1e-12 for i in range(len(P_GRID) - 1))
mono_bing = all(reads['丙'][i] >= reads['丙'][i + 1] - 1e-12 for i in range(len(P_GRID) - 1))
blind_jia = all(abs(v - 1.0) < 1e-10 for v in reads['甲'])
s2 = mono_yi and mono_bing and blind_jia
# S3 有界性
all_vals = [v for k in reads for v in reads[k]]
s3 = all(0.0 <= v <= 1.0 for v in all_vals)
# S4 分歧实例化：p=0.5 档极差 >0.1
spread = max(reads[k][-1] for k in reads) - min(reads[k][-1] for k in reads)
s4 = spread > 0.1
# S5 恒真对照：丙权重反转（非对称档 p=0.28）
p_rev = 0.28
a1r, a2r, _ = build_field(p_rev)


def bing_from_swap(swap):
    aa1, aa2 = (a2r, a1r) if swap else (a1r, a2r)
    ww1, ww2 = energy_weights(aa1, aa2)
    # 权重反转：能量占比随振幅交换而变，theta 绑定各自的模
    th1, th2 = K1 * X, K2 * X
    return d_from_cos(np.mean(ww1 * np.cos(th1 - K1 * X)
                              + ww2 * np.cos(th2 - K1 * X)))


d_fwd = bing_from_swap(False)
d_rev = bing_from_swap(True)
s5 = abs(d_rev - d_fwd) > 0.1

# 解析锚对表（非判据）：丙读数 vs (2−p)/2
anchor_err = max(abs(reads['丙'][i] - (2 - P_GRID[i]) / 2) for i in range(len(P_GRID)))

verdicts = [
    ('S1 单模退化', s1, f"p=0 三候选 {reads['甲'][0]:.6f}/{reads['乙'][0]:.6f}/{reads['丙'][0]:.6f}"),
    ('S2 次模响应', s2, f"乙 {reads['乙'][0]:.3f}→{reads['乙'][-1]:.3f}、丙 {reads['丙'][0]:.3f}→{reads['丙'][-1]:.3f} 单调；甲恒 1"),
    ('S3 有界性', s3, f"全候选全档 ∈[{min(all_vals):.3f},{max(all_vals):.3f}]"),
    ('S4 分歧实例化', s4, f"p=0.5 三候选 {reads['甲'][-1]:.3f}/{reads['乙'][-1]:.3f}/{reads['丙'][-1]:.3f}，极差 {spread:.3f}"),
    ('S5 恒真对照', s5, f"p=0.28 丙正向 {d_fwd:.3f} 对权重反转 {d_rev:.3f}，差 {abs(d_rev-d_fwd):.3f}"),
]
n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}")
print(f"解析锚对表（非判据）：丙最大偏差 {anchor_err:.2e}（对 (2−p)/2）")

# ---- 出图 ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(P_GRID, reads['甲'], 'o-', label='甲 主模锁定')
ax[0].plot(P_GRID, reads['乙'], 's-', label='乙 解析相位')
ax[0].plot(P_GRID, reads['丙'], '^-', label='丙 能量加权')
ax[0].plot(P_GRID, [(2 - p) / 2 for p in P_GRID], 'k--', lw=1, label='解析锚 (2−p)/2')
ax[0].set_xlabel('次模能量占比 p'); ax[0].set_ylabel('D（空间平均）')
ax[0].set_title('三候选在空间简正模上的响应表'); ax[0].legend(fontsize=8)
colors = ['#2ca02c' if ok else '#d62728' for _, ok, _ in verdicts]
ax[1].bar([v[0].split()[0] for v in verdicts], [1] * 5, color=colors)
ax[1].set_ylim(0, 1.3); ax[1].set_title('判据状态（绿=PASS 红=FAIL）')
for i, (name, _, _) in enumerate(verdicts):
    ax[1].text(i, 1.03, name.split()[0], ha='center', fontsize=9)
fig.suptitle('第 1879 号：S1 三候选的空间谱重述（P4-73b S4）', fontsize=12)
fig.tight_layout()
out_png = "images/图-第1879号-空间谱重述三候选响应.png"
fig.savefig(out_png, dpi=130)
print("出图:", out_png)
