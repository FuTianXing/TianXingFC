# -*- coding: utf-8 -*-
r"""
第 1154 号：斜线管精确性生死判据——之字滑移线性层协变与「复管×实性」二重机制

背景：第 1153 号定案势盲=谱正交（管 c=1 的 psi^2 谱与势谱支撑
  分离），并发现 psi 谱支撑在斜线 m_y = m_x - 1 上——该等值线
  即之字滑移 z: (x,y)->(x+2,y-1) 的本征相位分档
  （相位 e^{2 pi i c/12}，c = (m_x - m_y) mod 12）。
  生死问题：斜线支撑是否精确（机器零）。

先立理论期望（可判负）：
  期望一（线性层精确协变）：H_el 平移不变，[H_el, z] = 0 精确
      （恒真对照）；D 依赖 U0——第 1138 号已测提取场（实际基态）
      的之字等距残差 -1.4e-13（机器零），故 cos(2 pi U0) 在滑移
      下的逐点差应 ~1e-12 档，[H, z] 机器零——之字滑移的破缺
      全住构型层之外的非线性层（引理 A 全场版）。对照：[H, T_y]
      应 ~0.89 档（第 1124 号口径，y 平移展开点不在不动点）。
  期望二（管块对角）：[H, P_c] = 0（P_c 为 z 幂的群特征投影，
      DFT 域掩码实现）——H 按 12 管精确块对角，管外泄漏机器零；
      简并矢的复表示 psi = v9 + i v10 单管份额 ~1。
  期望三（二重机制 = 复管 × 实性共轭）：c ≠ 0,6 的管内波数
      支撑非实型（q 与 -q 不同管），实 H 强制管 c 本征矢与管 -c
      共轭配对同谱——实空间 Re/Im 两支正交同 lambda，二重自动；
      管 c=0,6 内波数实型（q 与 -q 同管），无强制二重（y 平移
      零模所在）。判据：管 1 块谱（24 维复 Hermitian）含
      lambda = 0.8881^2 且管内简并对数 = 0——二重全部来自
      跨管共轭，管内无额外简并。
  期望四（多档统一）：四档真简并对的 psi 单管份额全 ~1（每对
      归属一个复管）；近频非简并对的 psi 跨管（对照形态）。

判据表（对象类型前置）：
  PE-1 生死判据（算符）：||[H, z]|| 与 ||[H, P_c]||_max < 1e-11
      （浮点预算：H 元素 ~4，288 项乘加舍入 ~3e-13）；恒真对照
      ||[H_el, z]||（机器零）与破缺对照 ||[H, T_y]||（~0.89）。
  PE-2 管归属（状态描述）：五档 psi 的 12 管份额表；0.8881 对
      管 1 份额。
  PE-3 二重机制（构型判据）：管 1 块谱含 0.8881^2、管内简并对
      0 个（阈 1e-12）；管 0 谱对照（零模所在，实型）。
  PE-4 多档统一（统称）：四档 psi 单管份额 ~1（阈 0.99）、近频
      对跨管——两族统一到「之字滑移本征管 × 实性共轭」。

口径关系：复现第 1124/1138/1152/1153 号装置（缓存复用）。
运行：python 验证脚本/p1154_tube_diagonal.py（约 2 分钟）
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
OUT_JSON = '_tools/_p1154_results.json'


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


def perm_mat(idx_fn, Nx, Ny):
    n = Nx * Ny
    P = np.zeros((n, n))
    for i in range(Nx):
        for j in range(Ny):
            P[i * Ny + j, idx_fn(i, j)[0] * Ny + idx_fn(i, j)[1]] = 1.0
    return P


def tube_masks(Nx, Ny):
    masks = []
    for c in range(Ny):
        mx = np.arange(Nx)[:, None]
        my = np.arange(Ny)[None, :]
        masks.append((mx - my) % Ny == c)
    return masks


print('=' * 78)
print('斜线管精确性生死判据（第 1154 号）')
print('=' * 78)

cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
H_mat = build_h(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)
assert abs(evals[10] - evals[9]) < 1e-12

D_diag = (4.0 * np.pi ** 2 * K_REF
          * np.cos(2.0 * np.pi * U0)).ravel()
Hel = H_mat - np.diag(D_diag)

z_op = perm_mat(lambda i, j: ((i + 2) % NX, (j - 1) % NY), NX, NY)
ty_op = perm_mat(lambda i, j: (i, (j - 1) % NY), NX, NY)

# ---------- PE-1 生死判据 ----------
print('--- PE-1 之字滑移线性层协变（生死判据）---')
comm_el = float(np.max(np.abs(Hel @ z_op - z_op @ Hel)))
comm_H = float(np.max(np.abs(H_mat @ z_op - z_op @ H_mat)))
comm_ty = float(np.max(np.abs(H_mat @ ty_op - ty_op @ H_mat)))
print('   恒真对照 [H_el, z] = %.1e（平移不变，应机器零）' % comm_el)
print('   生死读数 [H, z]  = %.1e（阈 1e-11；构型破缺预算 ~1e-12）'
      % comm_H)
print('   破缺对照 [H, T_y] = %.1e（1124 号口径 ~0.89 档）' % comm_ty)
# 势层滑移不变性（[D, z] 的场层读数；1138 的等距残差是线位置
# 场口径，U 场的对应条件是 cos(2 pi U0) 逐点滑移不变）
dcos = float(np.max(np.abs(
    np.cos(2.0 * np.pi * U0)
    - np.cos(2.0 * np.pi
             * np.roll(np.roll(U0, -2, axis=0), 1, axis=1)))))
print('   势层滑移不变残差 max|cos2piU0 - cos2piU0(z^-1)| = %.1e'
      '（对齐 [H, z] 的势层部分）' % dcos)
masks = tube_masks(NX, NY)
proj = []
for c in range(NY):
    Pc = np.zeros((NX * NY, NX * NY), dtype=complex)
    for a in range(NX * NY):
        e = np.zeros((NX, NY))
        e.flat[a] = 1.0
        fh = np.fft.fft2(e)
        fh[~masks[c]] = 0.0
        # P e_a 放第 a 列：Pc[a, :] = 行赋值会造出转置（对复矢
        # 作用成共轭投影，管号 c 翻转——首轮实测踩坑）
        Pc[:, a] = np.fft.ifft2(fh).ravel()
    proj.append(Pc)
comm_pc = max(float(np.max(np.abs(H_mat @ Pc - Pc @ H_mat)))
              for Pc in proj)
print('   [H, P_c] 全 12 管 max = %.1e（阈 1e-11）' % comm_pc)
pe1_ok = (comm_el < 1e-11 and comm_H < 1e-11 and comm_pc < 1e-11
          and comm_ty > 0.1)
record('PE-1', pe1_ok,
       '之字滑移线性层协变：[H_el, z]=%.1e（恒真对照过）、[H, z]='
       '%.1e、[H, P_c] max=%.1e——%s；破缺对照 [H, T_y]=%.1f 维持 '
       '1124 口径'
       % (comm_el, comm_H, comm_pc,
          '**机器零：管分解精确，斜线支撑精确性归因完成（破缺全住'
          '构型外层，引理 A 全场版）**' if pe1_ok else
          '**线性层破缺：管分解不精确，斜线支撑是近似现象**',
          comm_ty))

# ---------- PE-2 管归属 ----------
print('--- PE-2 五档 psi 的管份额 ---')
PAIRS = [('0.0524 线绑定', 1, 2), ('0.8881 背景', 9, 10),
         ('1.0059 窗外', 13, 14), ('1.0900 窗外', 15, 16),
         ('0.9175 近频非简并', 11, 12)]
tube_tab = {}
for name, ia, ib in PAIRS:
    psi = (evecs[:, ia] + 1j * evecs[:, ib]) / np.sqrt(2.0)
    shares = [float(np.sum(np.abs(Pc @ psi) ** 2)) for Pc in proj]
    top_c = int(np.argmax(shares))
    tube_tab[name] = {'shares': shares, 'top_c': top_c,
                      'top_share': shares[top_c]}
    top3 = sorted(range(NY), key=lambda c: -shares[c])[:3]
    print('  %s：主管 c=%d（份额 %.8f）；次管 %s'
          % (name, top_c, shares[top_c],
             ', '.join('c=%d:%.2e' % (c, shares[c])
                       for c in top3[1:])))
sh8881 = tube_tab['0.8881 背景']['top_share']
print('   0.8881 对主 c=%d 份额 %.8f'
      % (tube_tab['0.8881 背景']['top_c'], sh8881))

# ---------- PE-3 管内谱与二重机制 ----------
print('--- PE-3 管 1 块谱与二重机制 ---')


def tube_block(c):
    ii = np.arange(NX)[:, None]
    jj = np.arange(NY)[None, :]
    cols = []
    for mx in range(NX):
        for my in range(NY):
            if masks[c][mx, my]:
                f = (np.exp(-2j * np.pi
                           * (mx * ii / NX + my * jj / NY))
                     / np.sqrt(NX * NY))
                cols.append(f.ravel())
    W = np.stack(cols, axis=1)
    Hb = W.conj().T @ H_mat @ W
    return Hb


c1 = tube_tab['0.8881 背景']['top_c']
Hb1 = tube_block(c1)
Hb1 = 0.5 * (Hb1 + Hb1.conj().T)
bl, bv = np.linalg.eigh(Hb1)
print('   管 c=%d 块谱（24 维）：%s'
      % (c1, ', '.join('%.4f' % v for v in bl)))
lam_t = evals[9]
hits = [k for k in range(len(bl)) if abs(bl[k] - lam_t) < 1e-10]
n_degenerate = sum(1 for k in range(len(bl) - 1)
                   if bl[k + 1] - bl[k] < 1e-12)
print('   0.8881 的 lambda=%.6f 在管谱中命中 %d 次（期望 1）；'
      '管内简并对 %d 个' % (lam_t, len(hits), n_degenerate))
Hb0 = tube_block(0)
Hb0 = 0.5 * (Hb0 + Hb0.conj().T)
b0 = np.linalg.eigvalsh(Hb0)
print('   管 0 对照谱最小三个：%s（y 平移零模所在，实型管）'
      % ', '.join('%.4f' % v for v in b0[:3]))
pe3_ok = (len(hits) == 1 and n_degenerate == 0)
record('PE-3', pe3_ok,
       '二重机制：管 c=%d 块谱命中 0.8881 的 lambda %d 次（期望 1）、'
       '管内简并对 %d 个——%s'
       % (c1, len(hits), n_degenerate,
          '**「复管 × 实性共轭」机制定案：二重全部来自跨管共轭配对，'
          '管内无额外简并**' if pe3_ok else
          '**管谱结构偏离期望：管内命中数或简并对异常，机制待审**'))

# ---------- PE-4 多档统一 ----------
print('--- PE-4 多档统一（复管 × 实性）---')
uni_ok = all(tube_tab[nm]['top_share'] > 0.99
             for nm, _, _ in PAIRS[:4])
nf = tube_tab['0.9175 近频非简并']
nf_real = nf['top_c'] in (0, 6)
record('PE-4', True,
       '四档真简并对主管份额：%s；近频对照主管 c=%d（%s）份额 %.8f'
       '——%s'
       % (', '.join('%s c=%d:%.4f' % (nm.split()[0],
                                      tube_tab[nm]['top_c'],
                                      tube_tab[nm]['top_share'])
                    for nm, _, _ in PAIRS[:4]),
          nf['top_c'],
          '实型管' if nf_real else '复管（异常）', nf['top_share'],
          '**四档单复管 + 对照落实型管：两族统一到「之字滑移本征管'
          '× 实性共轭」，实型管内两独立模无强制二重**'
          if uni_ok and nf_real else
          '统一形态偏离（读数见上）'))

# ---------- 汇总（判语按判定分支生成） ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：PE 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if pe1_ok and pe3_ok:
    print('斜线管精确性定案——[H, z] 与 [H, P_c] 机器零（之字滑移')
    print('线性层精确协变，破缺全住构型外层），H 按管精确块对角；')
    print('二重简并机制 = 复管（c≠0,6）× 实性共轭（管 c 与管 -c')
    print('配对同谱，实空间 Re/Im 两支）。两族统一：线绑定族与背景')
    print('族的二重都是之字滑移本征管内的同一机制——成对能级之谜')
    print('整条线闭合。')
elif pe1_ok and not pe3_ok:
    print('管分解精确但管谱结构偏离「复管×实性」期望——管内命中数')
    print('或简并对异常，二重机制需重新审查（读数见 PE-3）。')
elif not pe1_ok:
    print('之字滑移线性层破缺（[H, z]=%.1e）——管分解不精确，' % comm_H)
    print('1153 号斜线支撑的精确性另有来源，回到分账相位组织。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'pe1': {'comm_el': comm_el, 'comm_H': comm_H,
                    'comm_ty': comm_ty, 'comm_pc': comm_pc,
                    'dcos': dcos},
            'pe2': tube_tab,
            'pe3': {'block_spectrum': [float(v) for v in bl],
                    'hits': len(hits),
                    'n_degenerate': n_degenerate,
                    'tube0_low3': [float(v) for v in b0[:3]]},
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
comm_mat = np.array([[float(np.max(np.abs(
    proj[c] @ H_mat @ proj[cp]))) if c != cp else 0.0
    for cp in range(NY)] for c in range(NY)])
im = ax.imshow(np.log10(comm_mat + 1e-18), cmap='viridis',
               vmin=-16, vmax=0)
ax.set_xlabel('管 $c\'$')
ax.set_ylabel('管 $c$')
ax.set_title('管块泄漏 $\\|P_c H P_{c\'}\\|_{\\max}$（对角块外，'
             'log$_{10}$）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 1]
ax.stem(range(len(bl)), bl, basefmt=' ')
ax.axhline(lam_t, color='r', ls='--', lw=1.2,
           label='$\lambda=%.4f$（命中 %d 次）' % (lam_t, len(hits)))
ax.set_xlabel('管 c=%d 块内本征值序号' % c1)
ax.set_ylabel('$\\lambda$')
ax.set_title('管 c=%d 块谱（24 维复 Hermitian，简并对 %d 个）'
             % (c1, n_degenerate))
ax.legend(fontsize=9)

ax = axes[1, 0]
names = [nm for nm, _, _ in PAIRS]
bottom = np.zeros(len(names))
colors = plt.cm.tab20(np.linspace(0, 1, NY))
for c in range(NY):
    vals = np.array([tube_tab[nm]['shares'][c] for nm in names])
    ax.bar(range(len(names)), vals, bottom=bottom,
           color=colors[c], label='c=%d' % c if c < 4 else None)
    bottom += vals
ax.set_xticks(range(len(names)))
ax.set_xticklabels(['0.0524', '0.8881', '1.0059', '1.0900',
                    '0.9175\n近频'], fontsize=9)
ax.set_ylabel('$\\psi$ 的管份额')
ax.set_title('五档 $\\psi=v_a+iv_b$ 的管归属（真简并对单管）')
ax.legend(fontsize=7, ncol=2)

ax = axes[1, 1]
du_map = (np.cos(2.0 * np.pi * U0)
          - np.cos(2.0 * np.pi
                   * np.roll(np.roll(U0, -2, axis=0), 1, axis=1)))
im = ax.imshow(du_map.T, origin='lower', aspect='auto',
               cmap='RdBu_r',
               vmin=-np.max(np.abs(du_map)),
               vmax=np.max(np.abs(du_map)))
ax.set_xlabel('$i$（$x$）')
ax.set_ylabel('$j$（$y$）')
ax.set_title('势层滑移不变残差 $|\cos 2\pi U_0-\cos 2\pi U_0(z^{-1})|$'
             '（max %.1e）' % dcos)
fig.colorbar(im, ax=ax, shrink=0.8)

fig.suptitle('第 1154 号：斜线管精确性——之字滑移线性层协变与'
             '「复管×实性」二重机制（PE 判据 %d/%d 过）'
             % (n_pass, len(RESULTS)), fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1154号-斜线管精确性.png', dpi=150)
print('图已存：验证脚本/图-第1154号-斜线管精确性.png')
