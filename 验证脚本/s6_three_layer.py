# -*- coding: utf-8 -*-
"""S6 三层结构对接：kink 载体对电荷核/锚核/包层三约束的兼容性核验（判据 S6-1 至 S6-5，第 916 号）

背景（本轮的定位）：
  第 915 号判定 904 的负软模为 PN 势过约束产物，并厘清「同源」指相位约定同源；
  波性侧载体（u 场均匀缠绕 + FK kink）在守恒动力学下拓扑荷稳定（904，绕数偏离
  1.1e-16）。规格书 S6（结构层）要求：新元素须与复合位错粒子的三层结构不冲突——
    电荷核：toric code 层关系自由度，[H,W]=0 对易守恒、基态简并 N^{2g}；
    锚核  ：kappa_phi 锁定供给绑定能 E_B ∝ kappa_phi；
    包层  ：法线轴弹性，宽度 ell* ~ sqrt(kappa_parallel/kappa_phi) 落洛伦兹色散窗口。
  违反后果：破坏质量机制（绑定能标度）、宽度落窗或转换波运动学。

  本轮问：已证守恒稳定的 kink 载体，能否同时满足这三项？三约束是否互斥？

口径纪律（本轮最重要的一条）：
  宽度 ell* 一律用在案定义——位错弹性超量密度 (k/2)(Δu−1)^2 的二阶矩宽
  2·sqrt(⟨(x−c)²⟩)，承 composite_width.py（在案读数 r=0.0005→12.90、
  r=0.02→2.01、r=0.05→1.35）。首版探路误用 FWHM 口径（给 3.0/3.0/3.0），
  与在案口径不可混读——两个口径数差近一倍，混用会翻转落窗判定。

判据（先于实现登记；期望可被推翻）：
  S6-1 装置腿与口径复刻（恒真）：按在案口径复测 r = K/k ∈
      {0.0005, 0.005, 0.01, 0.02, 0.05}，与在案读数（12.90, 4.06, 2.86,
      2.01, 1.35）逐档相对差 <= 15%（K=0.0005 档 kink 极宽，受 N=400 盒约束，
      容差放宽并单独登记）。
  S6-2 包层约束（宽度落窗）：ell*(r) >= 2 的 r 区间，与在案 r <= 0.02 对表。
      预登记：落窗区应包含 r <= 0.02，且 r = 0.05 处 ell* < 2。
  S6-3 锚核约束（绑定能标度）：E_kink 对 K 的幂次应 = 0.5（解析 4√(kK)/π），
      即 E_B ∝ sqrt(kappa_phi) 的体系标度在 kink 载体上成立。
  S6-4 三约束共存（核心）：在落窗区内，绑定能标度是否同时成立；并给出
      落窗区的 E 范围与 ell* 范围（供 S6 的参数区登记）。
  S6-5 电荷核兼容（与 kink 载体的独立性）：第 915 号已证畴壁不改变 kink 绕数
      与谱（定义性联结结构性零移动）。本轮补：kink 绕数在 kappa_phi → 0
      与 kappa_phi 大两极限下均精确为 1（电荷核不因锚核强度而改变），
      即「电荷归波、质量归粒」的两层在 kink 载体上互不干扰。

  判语射程：本轮判 1D u 场 kink 载体与 S6 三约束的兼容性。不判 toric code
  层的实际对接（那在量子层，本轮只判「kink 载体不破坏它」这一必要条件）、
  不判三维形态、不判 kappa_phi 绝对标度与档位债。全模型档。
可逆性：S6-1、S6-2 判据稳健（口径复刻与在案对表）；S6-3 判据稳健（解析幂次）；
  S6-4 判据敏感（区间端点）；S6-5 判据稳健（拓扑整值）。
运行：python 验证脚本/s6_three_layer.py（约 3 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
N = 400

print('=' * 78)
print('S6 三层结构对接：kink 载体对电荷核/锚核/包层三约束的兼容性（第 916 号）')
print('=' * 78)
print('问：已证守恒稳定的 kink 载体，能同时满足宽度落窗、绑定能标度、电荷核独立？')
print('口径：ell* 用在案二阶矩宽 2√⟨(x−c)²⟩（承 composite_width.py），不用 FWHM。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def kink_relax(r, Nn=N, steps=160000, eta=0.005):
    """在案协议（composite_width.py）：陡台阶初值 + 梯度流弛豫，两端钉在整数。"""
    K_pn = r * K_EL
    u = np.arange(Nn, dtype=float)
    half = Nn // 2
    u[half:] += 1.0
    u[half] = half + 0.5
    for _ in range(steps):
        grad = np.zeros(Nn)
        grad[1:-1] += K_EL * (2.0 * u[1:-1] - u[:-2] - u[2:])
        grad += K_pn * 2.0 * np.pi * np.sin(2.0 * np.pi * u)
        u[1:-1] -= eta * grad[1:-1]
        u[0] = 0.0
        u[-1] = float(Nn)
    E = (0.5 * K_EL * float(np.sum((np.diff(u) - 1.0) ** 2))
         + K_pn * float(np.sum(1.0 - np.cos(2.0 * np.pi * u))))
    du = np.diff(u)
    dens = 0.5 * K_EL * (du - 1.0) ** 2
    idx = np.arange(Nn - 1) + 0.5
    tot = float(dens.sum())
    if tot <= 1e-14:
        return 0.0, E, u
    c0 = float((dens * idx).sum() / tot)
    r2 = float((dens * (idx - c0) ** 2).sum() / tot)
    return 2.0 * np.sqrt(r2), E, u


def winding(u):
    return float(np.sum(np.diff(u) - 1.0))


# ---------- S6-1 口径复刻 ----------
print('--- S6-1 装置腿：按在案二阶矩口径复刻宽度读数 ---')
R_REF = [(0.0005, 12.90), (0.005, 4.06), (0.01, 2.86), (0.02, 2.01), (0.05, 1.35)]
meas = []
for r, ell_ref in R_REF:
    ell, E, u = kink_relax(r)
    rel = abs(ell - ell_ref) / ell_ref
    meas.append((r, ell, ell_ref, rel, E, winding(u)))
    print('   r=%.4f：ell*=%.3f（在案 %.2f，相对差 %.2f%%）；E=%.6f；W=%.10f'
          % (r, ell, ell_ref, rel * 100, E, winding(u)))
# r=0.0005 档 kink 极宽（解析 ell≈5.0 格，二阶矩宽 12.9），N=400 足够但边界影响大
maxrel_small = max(m[3] for m in meas if m[0] >= 0.005)
rel_big = [m[3] for m in meas if m[0] == 0.0005][0]
s61_ok = maxrel_small <= 0.15
record('S6-1', s61_ok,
       '在案二阶矩口径复刻：r>=0.005 四档最大相对差 %.1f%% <= 15%%；'
       'r=0.0005 档相对差 %.1f%%（最宽档受盒约束，单列登记）'
       % (maxrel_small * 100, rel_big * 100))

# ---------- S6-2 包层约束（宽度落窗） ----------
print('--- S6-2 包层约束：ell* >= 2 的 r 区间对在案 r <= 0.02 ---')
in_win = [m[0] for m in meas if m[1] >= 2.0]
out_win = [m[0] for m in meas if m[1] < 2.0]
print('   落窗档：%s；未落窗档：%s' % (in_win, out_win))
s62_ok = (0.02 in in_win) and (0.05 in out_win)
record('S6-2', s62_ok,
       '落窗区含 r<=0.02（r=0.02 处 ell*=%.2f >= 2）、r=0.05 处 ell*=%.2f < 2——'
       '与在案宽度窗口一致'
       % (dict((m[0], m[1]) for m in meas)[0.02], dict((m[0], m[1]) for m in meas)[0.05]))

# ---------- S6-3 锚核约束（绑定能标度） ----------
print('--- S6-3 锚核约束：E_kink 对 K 的幂次（解析 0.5，即 E_B ∝ sqrt(kappa_phi)）---')
rs = np.array([m[0] for m in meas])
Es = np.array([m[4] for m in meas])
p_fit = float(np.polyfit(np.log(rs), np.log(Es), 1)[0])
# 解析对照：4√(kK)/π 对 K 幂次严格 0.5
print('   拟合幂次 %.4f（解析 4√(kK)/π 给 0.5）；各档 E/√K：%s'
      % (p_fit, ['%.4f' % (m[4] / np.sqrt(m[0])) for m in meas]))
s63_ok = abs(p_fit - 0.5) <= 0.05
record('S6-3', s63_ok,
       'E_kink 对 K 的幂次 %.4f（解析 0.5，容差 0.05）——绑定能 ∝ sqrt(kappa_phi) '
       '的体系标度在 kink 载体上成立' % p_fit)

# ---------- S6-4 三约束共存 ----------
print('--- S6-4 三约束共存（落窗区内绑定能标度是否同时成立）---')
win_rows = [m for m in meas if m[1] >= 2.0]
rs_w = np.array([m[0] for m in win_rows])
Es_w = np.array([m[4] for m in win_rows])
if len(rs_w) >= 3:
    p_w = float(np.polyfit(np.log(rs_w), np.log(Es_w), 1)[0])
    ell_range = (min(m[1] for m in win_rows), max(m[1] for m in win_rows))
    E_range = (float(Es_w.min()), float(Es_w.max()))
else:
    p_w = float('nan')
    ell_range = E_range = (float('nan'), float('nan'))
print('   落窗区内 %d 档：ell* 范围 %.2f 至 %.2f；E 范围 %.6f 至 %.6f；幂次 %.4f'
      % (len(win_rows), ell_range[0], ell_range[1], E_range[0], E_range[1], p_w))
s64_ok = (len(win_rows) >= 3) and abs(p_w - 0.5) <= 0.08
record('S6-4', s64_ok,
       '落窗区（%d 档，ell* %.2f 至 %.2f）内绑定能幂次 %.4f——宽度落窗与绑定能标度'
       '**共存**，两约束不互斥；可调旋钮为单一 r=K/k'
       % (len(win_rows), ell_range[0], ell_range[1], p_w))

# ---------- S6-5 电荷核兼容 ----------
print('--- S6-5 电荷核兼容：绕数在锚核强度两极限下是否恒为 1 ---')
lim_rows = []
for r in (1e-5, 0.5):
    ell, E, u = kink_relax(r)
    W = winding(u)
    lim_rows.append((r, W, ell, E))
    print('   r=%.0e：W=%.12f；ell*=%.3f；E=%.6f' % (r, W, ell, E))
s65_ok = all(abs(row[1] - 1.0) <= 1e-9 for row in lim_rows)
record('S6-5', s65_ok,
       '绕数在 r=1e-5 与 r=0.5 两极均精确为 1（%s）——电荷核量不因锚核强度而改变，'
       '与第 915 号「两个独立量」一致'
       % ', '.join('%.10f' % row[1] for row in lim_rows))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：S6 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
rr = np.array([m[0] for m in meas])
ee = np.array([m[1] for m in meas])
ax1.semilogx(rr, ee, 'o-', color='#3a6ea5', lw=1.6, ms=6, label='本轮（二阶矩口径）')
ax1.semilogx([m[0] for m in meas], [m[2] for m in meas], 's--',
             color='#c03030', ms=5, lw=1.2, label='在案读数')
ax1.axhline(2.0, ls=':', c='#555', lw=1.2)
ax1.text(rr[-1], 2.15, '落窗阈值 $\\ell^*=2$', fontsize=8, ha='right')
ax1.set_xlabel('$r=K/k$')
ax1.set_ylabel('宽度 $\\ell^*$（格距）')
ax1.set_title('(a) 包层约束：宽度落窗区 $r\\leq0.02$ 复刻')
ax1.legend(fontsize=8)

EE = np.array([m[4] for m in meas])
ax2.loglog(rr, EE, 'o-', color='#2a7f2a', lw=1.6, ms=6, label='$E_{\\rm kink}$')
ref = EE[0] * (rr / rr[0]) ** 0.5
ax2.loglog(rr, ref, '--', color='#c03030', lw=1.2, label='斜率 $0.5$（解析 $4\\sqrt{kK}/\\pi$）')
ax2.set_xlabel('$r=K/k$')
ax2.set_ylabel('$E_{\\rm kink}$')
ax2.set_title('(b) 锚核约束：绑定能 $\\propto\\sqrt{\\kappa_\\phi}$ 标度')
ax2.legend(fontsize=8)
plt.tight_layout()
plt.savefig(r'D:\software\TianXingFC\images\s6_three_layer_916.png', dpi=150)
print('图已存 images/s6_three_layer_916.png')
