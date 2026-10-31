# -*- coding: utf-8 -*-
r"""
第 1155 号：管内梯结构——双链分解、hopping 一致性与链化重构谱

背景：第 1154 号定案 H 按之字滑移本征管精确块对角（[H,P_c] 全
  12 管 5.2e-14），管 c=1 块谱 24 支零简并（0.0524、0.8881、
  1.0900 同管）。本轮把块结构升级为解析：管内矩阵在管指标
  m = 0..23（平面波 fft 索引 q_m = (m, (m-c) mod 12)）下的
  耦合结构直接由势谱承担。

先立理论期望（可判负）：
  期望一（耦合层 = 势谱序列）：块矩阵元 H^(c)_{mm'} = lambda_T(q_m)
      delta + hat_D(q_{m'} - q_m)/N。管内差 q_{m'}-q_m = (d,
      d mod 12) 型（d = m'-m 带 wrap）——全部落在 hat_D 的管容许
      支撑族（delta_x = delta_y mod 12）内。耦合不是纯近邻：t_d
      = |hat_D(d, d mod 12)|/N 成衰减序列（d=1: 0.273、d=2: 0.174、
      d=3: 0.094，首轮审计读数——螺旋带有限宽度的 Fourier 剖面），
      且 |d|=23 与 |d|=1 同值（Hermitian 对称 hat_D(-q)=hat_D(q)*）。
  期望二（序列一致性，判据核心）：块耦合逐点等于 hat_D 预测——
      非 wrap 对（m_y 不跨折）H^(c)_{m,m+d} = hat_D(d,d)/N，wrap
      对 = hat_D(d, d-12)/N——全 m 全 d 的偏差 < 1e-11（浮点预算：
      块元 ~0.27、288 项乘加舍入 ~3e-13）。
  期望三（纯解析重构，最强形式）：块谱完全由两个解析成分重构——
      H_recon[m,m'] = lambda_T(q_m) delta + hat_D(q_{m'}-q_m)/N
      （不碰 H_mat），其谱与全块谱一致（低 6 支 < 1e-10）——
      「管内谱形解析可重构」定案。
  期望四（管无关）：c=1 与 c=10 两管共用同一 hat_D 序列（耦合层
      管无关），谱形差异全部来自对角 lambda_T（q 的弹性色散项）。

判据表（对象类型前置）：
  PF-1 带结构审计（状态描述）：H^(1) 按 |d| 分带的 max|元| 全表
      与 hopping 序列 t_d 读数。
  PF-2 序列一致性（算符判据）：块耦合 vs hat_D 预测逐点一致
      （d=1..4 非 wrap 与 wrap 两区，偏差 < 1e-11）。
  PF-3 纯解析重构（构型判据，最强形式）：H_recon（lambda_T +
      hat_D，不碰 H_mat）的谱 vs 全块谱低 6 支 < 1e-10。
  PF-4 管无关（统称）：c=10 管的序列一致与重构同过。

口径关系：复现第 1153/1154 号装置（缓存复用）；块基构造沿用
  第 1154 号 tube_block 的空间平面波形式。
运行：python 验证脚本/p1155_tube_chain.py（约 2 分钟）
"""
import json
import os
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
OUT_JSON = '_tools/_p1155_results.json'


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


def tube_block_c(H_mat, c):
    """管 c 的 24 维块，基按管指标 m=0..23（q_m=(m,(m-c)mod12)）排。"""
    ii = np.arange(NX)[:, None]
    jj = np.arange(NY)[None, :]
    cols = []
    qys = []
    for m in range(NX):
        my = (m - c) % NY
        f = (np.exp(-2j * np.pi * (m * ii / NX + my * jj / NY))
             / np.sqrt(NX * NY))
        cols.append(f.ravel())
        qys.append(my)
    W = np.stack(cols, axis=1)
    Hb = W.conj().T @ H_mat @ W
    return 0.5 * (Hb + Hb.conj().T), qys


print('=' * 78)
print('管内梯结构：双链分解与链化重构（第 1155 号）')
print('=' * 78)

cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
H_mat = build_h(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)
assert abs(evals[10] - evals[9]) < 1e-12

D2d = (4.0 * np.pi ** 2 * K_REF
       * np.cos(2.0 * np.pi * U0))
hat_D = np.fft.fft2(D2d)
N_tot = NX * NY
t_pred = float(abs(hat_D[1, 1])) / N_tot
t_wrap = float(abs(hat_D[1, 11])) / N_tot
t_rung = float(abs(hat_D[12, 0])) / N_tot
print('冒烟：势谱 hopping 预测 t=%.6f（hat_D(1,1)=%.2f/N）；'
      'wrap t=%.2e；横耦合 t_rung=%.6f（hat_D(12,0)）'
      % (t_pred, abs(hat_D[1, 1]), t_wrap, t_rung))

Hb1, qys1 = tube_block_c(H_mat, 1)
Hb10, qys10 = tube_block_c(H_mat, 10)

# 弹性色散对角（解析成分一，按管号参数化）
def lam_T_of(c):
    return np.array([4.0 * np.sin(np.pi * m / NX) ** 2
                     + 4.0 * np.sin(np.pi * ((m - c) % NY) / NY) ** 2
                     for m in range(NX)])
lam_T = lam_T_of(1)
# 势对角（解析成分二）：hat_D(0,0)/N = 平均势
d00 = float(np.real(hat_D[0, 0])) / N_tot

# ---------- PF-1 带结构审计（状态描述） ----------
print('--- PF-1 管内带结构审计（c=1，按 |d| 分带）---')
band = {}
for d in range(NX):
    els = [abs(Hb1[m, (m + d) % NX]) for m in range(NX)]
    band[d] = max(els)
top_bands = [d for d in range(NX) if band[d] > 1e-12]
t_seq = [float(abs(hat_D[d, d % NY])) / N_tot for d in range(NX)]
print('   非零带 %d 个：%s'
      % (len(top_bands),
         ', '.join('|d|=%d:%.4f' % (d, band[d])
                   for d in top_bands[:8])))
print('   hopping 序列 t_d（|hat_D(d,d mod 12)|/N）：'
      + ', '.join('t%d=%.4f' % (d, t_seq[d]) for d in range(6)))
print('   Hermitian 对称检验 |d|=23 vs |d|=1：%.6f vs %.6f'
      % (band[23], band[1]))

# ---------- PF-2 序列一致性 ----------
print('--- PF-2 块耦合 vs hat_D 预测的序列一致性（c=1）---')
dev_all = []
for m in range(NX):
    for d in range(1, 6):
        m2 = (m + d) % NX
        dy = (qys1[m2] - qys1[m]) % NY
        pred = hat_D[m2 - m if m2 - m < NX else m2 - m - NX, dy]
        pred = hat_D[(m2 - m) % NX, dy] / N_tot
        dev_all.append(abs(Hb1[m, m2] - pred))
dev_all = np.array(dev_all)
dev_max = float(dev_all.max())
print('   抽样 %d 项（d=1..5 全 m），max|块耦合 - hat_D/N| = %.2e'
      '（阈 1e-11）' % (len(dev_all), dev_max))
pf2_ok = dev_max < 1e-11
record('PF-2', pf2_ok,
       '序列一致性：%d 项抽样 max 偏差 %.1e——%s'
       % (len(dev_all), dev_max,
          '**耦合层完全由 hat_D 序列承载（单一预测源）**'
          if pf2_ok else '块耦合偏离势谱预测'))

# ---------- PF-3 纯解析重构 ----------
print('--- PF-3 纯解析重构谱对照（c=1 管，不碰 H_mat）---')
Hrecon = np.diag(lam_T + d00).astype(complex)
for m in range(NX):
    for mp in range(NX):
        if m == mp:
            continue
        d = (mp - m) % NX
        dy = (qys1[mp] - qys1[m]) % NY
        Hrecon[m, mp] = hat_D[d, dy] / N_tot
Hrecon = 0.5 * (Hrecon + Hrecon.conj().T)
res_full = float(np.max(np.abs(Hrecon - Hb1)))
lam_full = np.sort(np.linalg.eigvalsh(Hb1).real)
lam_rec = np.sort(np.linalg.eigvalsh(Hrecon).real)
dev6 = float(np.max(np.abs(lam_full[:6] - lam_rec[:6])))
dev24 = float(np.max(np.abs(lam_full - lam_rec)))
print('   矩阵重构偏差 max %.2e；谱对照：低 6 支 %.1e（阈 1e-10）、'
      '全 24 支 %.1e' % (res_full, dev6, dev24))
print('   全块谱前 6 支：%s'
      % ', '.join('%.4f' % v for v in lam_full[:6]))
pf3_ok = (res_full < 1e-10 and dev6 < 1e-10)
record('PF-3', pf3_ok,
       '纯解析重构：矩阵偏差 %.1e、谱低 6 支偏差 %.1e——%s'
       % (res_full, dev6,
          '**管内谱形解析可重构：块谱 = 弹性色散 lambda_T + 势谱 '
          'hat_D 序列**' if pf3_ok else
          '解析成分不足以重构块谱'))

# ---------- PF-4 管无关对照 ----------
print('--- PF-4 管无关对照（c=10 管）---')
Hrecon10 = np.diag(lam_T_of(10) + d00).astype(complex)
for m in range(NX):
    for mp in range(NX):
        if m == mp:
            continue
        d = (mp - m) % NX
        dy = (qys10[mp] - qys10[m]) % NY
        Hrecon10[m, mp] = hat_D[d, dy] / N_tot
Hrecon10 = 0.5 * (Hrecon10 + Hrecon10.conj().T)
res10 = float(np.max(np.abs(Hrecon10 - Hb10)))
lam_full10 = np.sort(np.linalg.eigvalsh(Hb10).real)
lam_rec10 = np.sort(np.linalg.eigvalsh(Hrecon10).real)
dev10 = float(np.max(np.abs(lam_full10[:6] - lam_rec10[:6])))
print('   c=10：矩阵重构偏差 %.2e、谱低 6 支偏差 %.1e；'
      '前 3 支 %s'
      % (res10, dev10,
         ', '.join('%.4f' % v for v in lam_full10[:3])))
pf4_ok = (res10 < 1e-10 and dev10 < 1e-10)
record('PF-4', pf4_ok,
       '管无关：c=10 重构矩阵偏差 %.1e、谱偏差 %.1e——%s'
       % (res10, dev10,
          '**同一 hat_D 序列管无关，谱形差异全部来自对角 lambda_T**'
          if pf4_ok else '管间重构差异超阈'))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：PF 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if pf2_ok and pf3_ok and pf4_ok:
    print('管内谱形解析定案——块矩阵 = 弹性色散 lambda_T 对角 + '
          '势谱 hat_D 序列耦合（逐点一致 %.1e），纯解析重构的谱'
          '与全块谱机器档一致（低 6 支 %.1e），且两管共用同一'
          '序列（管无关）。低能谱形的解析对象收敛到 hopping '
          '序列 t_d 的衰减形态（螺旋带剖面的 Fourier 系数）。'
          % (dev_max, dev6))
elif pf2_ok and not pf3_ok:
    print('耦合层一致（hat_D 序列逐点）但解析重构谱偏差超阈——'
          '对角 lambda_T 或长程耦合有未计结构（读数见 PF-3）。')
else:
    print('序列一致性或管无关判负（读数见上）——管内耦合层另有'
          '组织，按 PF-1 带表重新预析。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'pf1_bands': {str(d): band[d] for d in range(NX)},
            't_seq': t_seq,
            'pf2': {'n_sample': len(dev_all), 'dev_max': dev_max},
            'pf3': {'res_full': res_full, 'dev6': dev6,
                    'dev24': dev24,
                    'lam6': [float(v) for v in lam_full[:6]]},
            'pf4': {'res10': res10, 'dev10': dev10},
            'pb': {cid: ok for cid, ok in RESULTS}}
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
im = ax.imshow(np.log10(np.abs(Hb1) + 1e-18), cmap='viridis',
               vmin=-16, vmax=0)
ax.set_xlabel('管指标 $m\'$')
ax.set_ylabel('管指标 $m$')
ax.set_title('管 c=1 块矩阵 $|H^{(1)}_{mm\'}|$（log$_{10}$，'
             '梯结构）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 1]
ds = np.arange(NX)
ax.semilogy(ds, [max(band[d], 1e-18) for d in ds], 'o-', ms=4)
ax.axhline(1e-12, color='r', ls='--', lw=1, label='$10^{-12}$')
ax.set_xlabel('$|d| = |m-m\'|$')
ax.set_ylabel('带内 $\\max|H^{(1)}_{mm\'}|$')
ax.set_title('带结构审计（%d 带全非零，V 形衰减对称）'
             % len(top_bands))
ax.legend(fontsize=9)

ax = axes[1, 0]
idx6 = np.arange(6)
ax.stem(idx6, lam_full[:6], linefmt='C0-', markerfmt='C0o',
        basefmt=' ', label='全块谱')
ax.stem(idx6 + 0.15, lam_rec[:6], linefmt='C1--',
        markerfmt='C1s', basefmt=' ', label='解析重构谱')
ax.set_xticks(idx6)
ax.set_xlabel('支序号')
ax.set_ylabel('$\\lambda$')
ax.set_title('谱对照：全块 vs 解析重构（低 6 支偏差 %.1e）' % dev6)
ax.legend(fontsize=9)

ax = axes[1, 1]
ax.stem(idx6, lam_full10[:6], linefmt='C2-', markerfmt='C2^',
        basefmt=' ', label='c=10 全块谱')
ax.stem(idx6 + 0.15, lam_rec10[:6], linefmt='C3--',
        markerfmt='C3v', basefmt=' ', label='c=10 解析重构')
ax.set_xticks(idx6)
ax.set_xlabel('支序号')
ax.set_ylabel('$\\lambda$')
ax.set_title('管无关对照：c=10 管（重构偏差 %.1e）' % dev10)
ax.legend(fontsize=9)

fig.suptitle('第 1155 号：管内梯结构——双链分解、hopping 一致性'
             '与链化重构（PF 判据 %d/%d 过）' % (n_pass, len(RESULTS)),
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1155号-管内梯结构.png', dpi=150)
print('图已存：验证脚本/图-第1155号-管内梯结构.png')
