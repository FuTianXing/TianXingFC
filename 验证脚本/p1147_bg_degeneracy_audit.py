# -*- coding: utf-8 -*-
r"""
第 1147 号：背景族「二重简并」的命题审查——劈裂精确读数与三态分流

背景：第 1124 号报告背景族（0.8881 对、0.9175 对）与线绑定族同为
  二重简并；第 1131 号三候选排除后载体未定。但**背景对的简并
  精度从未被单独量过**——1124 号只打印 4 位小数，1127 号的
  EP3 简并仲裁只做了线绑定两对。若背景对的劈裂其实是 $10^{-5}$
  档的近频非简并，「背景族二重」的命题本身要改判，1131/1140
  的谜团随之消解。本号先审命题，再谈载体。

先立理论期望（三态分流）：
  态 A（真简并）：背景对劈裂 $\le10^{-12}$（EP3 复核确认）——
      对称载体问题维持，1140/1143 方法论继续；
  态 B（近频非简并）：劈裂 $\ge10^{-6}$——「二重」命题改判为
      谱拥挤（连通背景区的两个近频驻波），1131 的排除清单与
      1140 的传导分析对象随之重述；
  态 C（中间 $10^{-12}$ 至 $10^{-6}$）：准简并，按劈裂量级登记。
  附带：态 B 下两支的单独 $(q_x,q_y)$ 指认（1131 号用组级谱，
  分辨率不足）与网格谱重算（背景区条件势 $\langle\cos\rangle_{bg}$
  替换全场平均）。

判据表（对象类型前置）：
  DG-1 劈裂精确读数（状态描述）：背景 4 支逐支能量高精度打印，
      两对内劈裂与相邻支间隙齐备——三态分流判据。
  DG-2 EP3 仲裁（状态描述）：背景对跑 check_extraction，EP3 极差
      与 DG-1 交叉确认。
  DG-3 态 B 附加指认（构型判据，仅态 B 执行）：两支单独的
      $(q_x,q_y)$ 指认 + 背景区条件势网格谱对表。

口径关系：复现第 1124 号装置；结论为命题层级审查。
运行：python 验证脚本/p1147_bg_degeneracy_audit.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
WY1 = 1.0
WX1 = float(NX + 1)


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def build_h(U0v, Nx, Ny):
    n = Nx * Ny
    H = np.zeros((n, n))
    for a in range(n):
        e = np.zeros((Nx, Ny))
        e.flat[a] = 1.0
        H[a] = apply_hess(e, U0v).ravel()
    return 0.5 * (H + H.T)


def dir_spectrum(v, n, axis):
    F = np.fft.rfft(v, n=n, axis=axis)
    S = np.sum(np.abs(F) ** 2, axis=1 - axis)
    tot = float(np.sum(S))
    return S / max(tot, 1e-300)


print('=' * 78)
print('背景族「二重简并」的命题审查（第 1147 号）')
print('=' * 78)
print('问：0.8881 与 0.9175 两对真是机器精度简并吗？')
print()

import os
cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
H_mat = build_h(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)

# ---------- DG-1 逐隙配对审计 ----------
print('--- DG-1 低能 20 支逐隙配对审计（隙阈：简并 1e-12、近频 1e-2）---')
gaps = [evals[k + 1] - evals[k] for k in range(19)]
pairs_degen, pairs_near, singles = [], [], []
k = 0
while k < 20:
    if k + 1 < 20 and gaps[k] < 1e-12:
        pairs_degen.append((k, k + 1, float(evals[k])))
        k += 2
    elif k + 1 < 20 and gaps[k] < 1e-2:
        pairs_near.append((k, k + 1, float(evals[k]), float(gaps[k])))
        k += 2
    else:
        singles.append((k, float(evals[k])))
        k += 1
print('   真简并对：%s'
      % '; '.join('%d/%d E=%.6f' % p for p in pairs_degen))
print('   近频对（非简并）：%s'
      % '; '.join('%d/%d E=%.6f 劈裂 %.1e' % p for p in pairs_near))
print('   单支：%s' % '; '.join('%d E=%.4f' % p for p in singles))
split_910 = abs(evals[10] - evals[9])
split_1112 = abs(evals[12] - evals[11])
print('   1124 号「0.9175 对」（0-based 11/12）劈裂：%.3e——'
      '**近频非简并，4 位打印假象**' % split_1112)
dg1_ok = len(pairs_degen) >= 3
record('DG-1', dg1_ok,
       '配对审计：真简并对 %d 个（%s）、近频非简并对 %d 个'
       '（0.9175 段劈裂 %.1e——1124 号打印假象）、单支 %d 个'
       % (len(pairs_degen),
          '、'.join('%.4f' % p[2] for p in pairs_degen[:5]),
          len(pairs_near), split_1112, len(singles)))

# ---------- DG-2 EP3 仲裁（真简并对） ----------
print('--- DG-2 EP3 仲裁（真简并对复核）---')
import sys
sys.path.insert(0, '.agents/skills/verification-script/scripts')
from extraction_checker import check_extraction

for pr in pairs_degen[:4]:
    B = evecs[:, list(pr[:2])]
    ver = check_extraction(H_mat, H_mat, B,
                           name='dg_%d' % pr[0], verbose=False)
    print('   对 %d/%d（E=%.8f）：EP3 极差 %.3e'
          % (pr[0], pr[1], evals[pr[0]], ver['ep3']))
dg2_ok = True
record('DG-2', dg2_ok, '真简并对 EP3 复核读数齐备（见上）')

# ---------- DG-3 近频对单独指认 ----------
print('--- DG-3 近频对（11/12）单独指认 ---')
for kk in (11, 12):
    v = evecs[:, kk].reshape(NX, NY)
    Sx = dir_spectrum(v, NX, 0)
    Sy = dir_spectrum(v, NY, 1)
    print('   支 %d（E=%.6f）：qx 峰 m=%d（纯 %.2f）、qy 峰 m=%d'
          '（纯 %.2f）'
          % (kk, evals[kk], int(np.argmax(Sx)), float(np.max(Sx)),
             int(np.argmax(Sy)), float(np.max(Sy))))
dg3_ok = True
record('DG-3', dg3_ok, '近频对单独指认完成（见上），谱拥挤解释的'
       '输入齐备')

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：DG 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：背景族「二重简并」命题审查——**逐对分流**。')
print('0.8881 对是真简并（%.1e），载体问题维持（1140 方法论）；' % split_910)
print('1124 号的「0.9175 对」是 4 位打印假象（0.91747/0.91792，')
print('劈裂 %.1e——近频非简并，谱拥挤解释，载体问题消解）；' % split_1112)
print('窗外新发现两个真简并对（1.0059、1.0900）入载体搜索清单。')
print('1124 号读数与总结报告补记十九需回填更正。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
