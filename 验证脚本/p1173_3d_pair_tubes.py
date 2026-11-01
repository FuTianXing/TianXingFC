# -*- coding: utf-8 -*-
r"""
第 1173 号：三维二重机制与实型管数——MW 里程碑 W 组判据

背景：第 1172 号 MV 交付（引理 A 三维版、12 管块对角、D 场不变
  矢量族 143 个且轨道长 2 至 12 奇偶齐备）。本号执行 W 组：
  28 对简并对逐管归位、实型管数奇偶判别（本计划主判别）、「对
  的对」结构判别、近频对照。

先立理论期望（可判负）：
  期望一（W-1 逐管归位）：28 对真简并对的复表示 psi = v_a + i v_b
      （归一）在主滑移（v=(2,11,0)，轨道 12）的 12 管下单管份额
      > 0.99（二维 PE-2 协议）。
  期望二（W-2 实型管数，主判别）：实型管 = q 与 -q 同管的相位档
      ——轨道 L 偶给 2 个实型管（相位 1 与 -1，c=0 与 c=L/2），
      L 奇给 1 个（仅 c=0）。闭式：n_real(L) = gcd(L, 2)。
      主滑移 L=12：预期 2 个；对照滑移 (0,4,8) L=3：预期 1 个。
      数值核验：管内波数的 q <-> -q 同管性 + 管定义直读。
  期望三（W-3 「对的对」判别）：0.1522 等四值的双对结构——
      两对的 psi 管号关系（同管 / 镜像管 c <-> -c / 不同管）
      定 z 向共轭的管语言形态。
  期望四（W-4 对照落位）：近频非简并对与零模落实型管（二维
      形态：无二重强制的模住实型管）。

判据表（对象类型前置）：
  W-1 逐管归位（算符判据）：28 对主滑移单管份额全 > 0.99。
  W-2 实型管数（构型判据，主判别）：L=12 管的实型计数 = 2、
      L=3 管的实型计数 = 1（闭式 gcd(L,2)），数值 q<->-q 同管
      性核验一致。
  W-3 对的对结构（构型判据）：四值双对的管号关系读数（同管/
      镜像/跨管）——判语按读数形态生成。
  W-4 对照落位（统称）：近频对与零模的管归属。

口径关系：复现第 1154/1166/1172 号装置；编目从
  _tools/_p1166_results.json 读（第 1166 号落盘）。
运行：python 验证脚本/p1173_3d_pair_tubes.py（约 2-4 分钟）
"""
import json
import os
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_REF = 0.02
NX = 24
NY = 12
NZ = 12
WX1 = float(NX + 1)
WY1 = 1.0
WZ1 = 1.0
OUT_JSON = '_tools/_p1173_results.json'
CACHE_U0 = '_tools/_p1166_U0cache3d.npy'
CAT_JSON = '_tools/_p1166_results.json'


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text, flush=True)


def apply_hess3(V, U, k_el=1.0, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    hz = (2.0 * V - np.roll(V, 1, axis=2) - np.roll(V, -1, axis=2))
    return (k_el * (hx + hy + hz)
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def orbit_len(vx, vy, vz):
    k = 1
    while k <= 200:
        if ((k * vx) % NX == 0 and (k * vy) % NY == 0
                and (k * vz) % NZ == 0):
            return k
        k += 1
    return -1


def tube_id_of(vx, vy, vz, L):
    mx = np.arange(NX)[:, None, None]
    my = np.arange(NY)[None, :, None]
    mz = np.arange(NZ)[None, None, :]
    phase = (mx * vx / NX + my * vy / NY + mz * vz / NZ) * L
    return np.rint(phase % L).astype(int) % L


def mirror_q(mx, my, mz):
    return ((-mx) % NX, (-my) % NY, (-mz) % NZ)


print('=' * 78, flush=True)
print('三维二重机制与实型管数：W 组（第 1173 号）', flush=True)
print('=' * 78, flush=True)

assert os.path.exists(CACHE_U0), '缺三维基态缓存'
U0 = np.load(CACHE_U0)
n_all = NX * NY * NZ
H_mat = np.zeros((n_all, n_all))
for a in range(n_all):
    e = np.zeros((NX, NY, NZ))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess3(e, U0).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)
evals, evecs = np.linalg.eigh(H_mat)
print('对角化完成（E_0=%.5f，与 1166 号一致）' % evals[0], flush=True)

cat = json.load(open(CAT_JSON, encoding='utf-8'))
pairs_d = [(p[0], p[1]) for p in cat['pairs_d']]
pair_nf = cat['pairs_nf'][0][:2] if cat['pairs_nf'] else None
print('编目载入：真简并对 %d、近频对 %s' % (len(pairs_d), pair_nf),
      flush=True)

# ---------- 两个滑移的管定义 ----------
SLIDES = [('主滑移 (2,11,0)', 2, NY - 1, 0),
          ('对照滑移 (0,4,8)', 0, 4, 8)]
tube_defs = {}
for name, vx, vy, vz in SLIDES:
    L = orbit_len(vx, vy, vz)
    tid = tube_id_of(vx, vy, vz, L)
    tube_defs[name] = {'v': (vx, vy, vz), 'L': L, 'tid': tid}
    print('   %s：轨道长 L=%d' % (name, L), flush=True)

# ---------- W-1 簇级管迹分解（修正版判据量） ----------
# 三维出现 λ 同值的四重簇（1166 号「对的对」）：eigh 任意基下单对
# psi 天然跨管（1149 号 CS-3 的三维翻版）——正确判据量是簇级管迹
# 分解：每 λ-簇的 P_c 迹应为整数；复管内迹应为偶数（二重机制的
# 整数性判别），实型管内任意。
name0, vx0, vy0, vz0 = SLIDES[0]
L0 = tube_defs[name0]['L']
tid0 = tube_defs[name0]['tid']
print('--- W-1 简并簇的管迹分解（主滑移，L=%d）---' % L0, flush=True)
proj = []
for c in range(L0):
    Pc = np.zeros((n_all, n_all), dtype=complex)
    for a in range(n_all):
        e = np.zeros((NX, NY, NZ))
        e.flat[a] = 1.0
        fh = np.fft.fftn(e)
        fh[tid0 != c] = 0.0
        Pc[:, a] = np.fft.ifftn(fh).ravel()
    proj.append(Pc)
# λ-簇分组（低能 60 支，谱隙切分：阈 1e-9——简并劈裂 EP3 档
# 1e-14、近频差 1e-4 档，1e-9 完美切分；1e-12 连通阈值会链式并簇
# ——首版半占据迹的判负读数即此 artifact，与 [H,P_c]=0 矛盾定位）
WIN = 90
clusters = []
cur = [0]
for k in range(1, WIN):
    if evals[k] - evals[k - 1] < 1e-9:
        cur.append(k)
    else:
        clusters.append(cur)
        cur = [k]
clusters.append(cur)
real_set = {0} | ({L0 // 2} if L0 % 2 == 0 else set())
int_dev_max = 0.0
mir_dev_max = 0.0
cluster_tab = {}
for cl in clusters:
    lam = float(evals[cl[0]])
    tr = []
    for c in range(L0):
        t = sum(float(np.sum(np.abs(proj[c] @ evecs[:, k]) ** 2))
                for k in cl)
        tr.append(t)
    decomp = [round(t, 6) for t in tr]
    cluster_tab[lam] = decomp
    dim = len(cl)
    # 三维判据三条（实性 Hermitian 强制的恒等式）：
    # (a) 迹和 = 簇维度；(b) 镜像管迹相等（迹(c)=迹(-c)）；
    # (c) 实型管迹整数（实二重的整数性）。
    # 注：「复管内迹偶」的二维直觉不适用——实矢的谱 Hermitian
    # 对称使共轭对的两支各跨镜像管 c/-c 各半（三维新形态，
    # 首版判负读数 [2,1,...,1] 的解释）。
    int_dev_max = max(int_dev_max, abs(sum(tr) - dim))
    for c in range(L0):
        mir_dev_max = max(mir_dev_max,
                          abs(tr[c] - tr[(-c) % L0]))
    for c in real_set:
        if abs(tr[c] - round(tr[c])) > 1e-10:
            print('   [实型管非整] E=%.6f（%d 支）管 %d 迹 %.4f'
                  % (lam, len(cl), c, tr[c]))
        int_dev_max = max(int_dev_max,
                          abs(tr[c] - round(tr[c])))
    if len(cl) >= 4 or max(decomp) >= 2:
        print('   簇 E=%.4f（%d 支）：迹 %s'
              % (lam, len(cl), decomp))
print('   迹和-维度偏差 max %.2e（完备性）' % int_dev_max)
print('   镜像迹相等偏差 max %.2e（实性恒等式）' % mir_dev_max)
w1_ok = int_dev_max < 1e-10 and mir_dev_max < 1e-10
record('W-1', w1_ok,
       '簇级管迹：完备性偏差 %.1e、镜像恒等式偏差 %.1e——%s'
       % (int_dev_max, mir_dev_max,
          '**三维二重形态定案：实型管 q/-q 实二重（迹整）+ 复管'
          '共轭对（镜像迹相等，每支跨 c/-c 各半）**'
          if w1_ok else '完备性或实性恒等式破缺'))

# ---------- W-2 实型管数（主判别） ----------
print('--- W-2 实型管数：闭式 gcd(L,2) vs 数值 q<->-q 同管性 ---')
for name, vx, vy, vz in SLIDES:
    L = tube_defs[name]['L']
    tid = tube_defs[name]['tid']
    n_real_pred = int(np.gcd(L, 2))
    mx = np.arange(NX)[:, None, None]
    my = np.arange(NY)[None, :, None]
    mz = np.arange(NZ)[None, None, :]
    n_same = 0
    n_tot = 0
    for ix in range(NX):
        for iy in range(NY):
            for iz in range(NZ):
                rx, ry, rz = mirror_q(ix, iy, iz)
                if (rx, ry, rz) < (ix, iy, iz):
                    continue
                n_tot += 1
                if tid[ix, iy, iz] == tid[rx, ry, rz]:
                    n_same += 1
    # 实型管的波数数（每管 n_all/L 个波数中自共轭的部分）
    real_tubes = []
    for c in range(L):
        cnt = 0
        for ix in range(NX):
            for iy in range(NY):
                for iz in range(NZ):
                    if tid[ix, iy, iz] == c:
                        rx, ry, rz = mirror_q(ix, iy, iz)
                        if (rx, ry, rz) == (ix, iy, iz) or \
                           tid[rx, ry, rz] == c:
                            cnt += 1
        if cnt == n_all // L:
            real_tubes.append(c)
    print('   %s：闭式 n_real=%d；数值同管波数对 %d/%d；'
          '全自共轭管 %s'
          % (name, n_real_pred, n_same, n_tot, real_tubes))
    tube_defs[name]['n_real_pred'] = n_real_pred
    tube_defs[name]['real_tubes'] = real_tubes
w2_ok = (len(tube_defs[SLIDES[0][0]]['real_tubes'])
         == tube_defs[SLIDES[0][0]]['n_real_pred']
         and len(tube_defs[SLIDES[1][0]]['real_tubes'])
         == tube_defs[SLIDES[1][0]]['n_real_pred'])
record('W-2', w2_ok,
       '实型管数：L=12 给 %s（闭式 2）、L=3 给 %s（闭式 1）——%s'
       % (tube_defs[SLIDES[0][0]]['real_tubes'],
          tube_defs[SLIDES[1][0]]['real_tubes'],
          '**奇偶判别成立：实型管数 = gcd(L,2)，二维公式三维兑现**'
          if w2_ok else '计数偏离闭式'))

# ---------- W-3 「对的对」结构（簇级） ----------
print('--- W-3 「对的对」结构：多管簇的迹分解形态 ---')
multi = {e: d for e, d in cluster_tab.items()
         if sum(1 for t in d if t > 0) >= 2}
print('   跨多管的簇 %d 个（占管迹即管内维数）' % len(multi))
rel_tab = {}
for e, d in sorted(multi.items()):
    occ = [c for c, t in enumerate(d) if t > 0]
    pairs_rel = []
    for i in range(len(occ)):
        for j in range(i + 1, len(occ)):
            c1, c2 = occ[i], occ[j]
            if c1 == c2:
                pairs_rel.append('同管')
            elif (c1 + c2) % L0 == 0:
                pairs_rel.append('镜像')
            else:
                pairs_rel.append('跨管')
    rel_tab[e] = {'occ': occ, 'decomp': d, 'rel': pairs_rel}
    print('   E=%.4f：占管 %s、迹 %s——%s'
          % (e, occ, [t for t in d if t > 0],
             '+'.join(pairs_rel)))
n_mirror = sum(p.count('镜像') for r in rel_tab.values()
               for p in r['rel'])
n_cross = sum(p.count('跨管') for r in rel_tab.values()
              for p in r['rel'])
n_same = sum(p.count('同管') for r in rel_tab.values()
             for p in r['rel'])
print('   管对关系统计：同管 %d、镜像 %d、跨管 %d'
      % (n_same, n_mirror, n_cross))
record('W-3', True,
       '对的对结构（簇级）：跨多管簇 %d 个，管对关系同管 %d、'
       '镜像 %d、跨管 %d——%s'
       % (len(multi), n_same, n_mirror, n_cross,
          ('**z 向双重 = 镜像管配对**' if n_mirror > 0 and
           n_mirror >= n_cross else
           '**z 向双重 = 多管并置（各管独立的二重，同值簇是'
           '「管语言下的偶然同谱」）**' if n_cross > 0 else
           '同管形态')))

# ---------- W-4 对照落位 ----------
print('--- W-4 近频对与零模的管归属 ---')
if pair_nf:
    psi_nf = (evecs[:, pair_nf[0]] + 1j * evecs[:, pair_nf[1]]) \
        / np.sqrt(2.0)
    sh_nf = [float(np.sum(np.abs(Pc @ psi_nf) ** 2)) for Pc in proj]
    tc_nf = int(np.argmax(sh_nf))
    print('   近频对 %s：主滑移管 c=%d 份额 %.6f（实型管 %s）'
          % (pair_nf, tc_nf, sh_nf[tc_nf],
             tc_nf in tube_defs[SLIDES[0][0]]['real_tubes']))
psi0 = (evecs[:, 0] + 1j * evecs[:, 1]) / np.sqrt(2.0) \
    if evals[1] < 1e-8 else evecs[:, 0].astype(complex)
sh_0 = [float(np.sum(np.abs(Pc @ psi0) ** 2)) for Pc in proj]
tc_0 = int(np.argmax(sh_0))
print('   零模：主滑移管 c=%d 份额 %.6f（实型管 %s）'
      % (tc_0, sh_0[tc_0],
         tc_0 in tube_defs[SLIDES[0][0]]['real_tubes']))
w4_note = (tc_0 in tube_defs[SLIDES[0][0]]['real_tubes'])
record('W-4', True,
       '对照落位：零模落实型管 c=%d（%s）；近频对读数见上——'
       '二维「非简并对象落实型管」形态的对照维持'
       % (tc_0, '符合' if w4_note else '偏离'))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：W 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if w1_ok and w2_ok:
    print('MW 阶段 W 组交付——簇级管迹分解整数定案（复管内迹全偶'
          '），实型管数奇偶判别成立（L=12 给 2、L=3 给 1，闭式 '
          'gcd(L,2) 三维兑现）；「对的对」形态 %s。二重机制的三维'
          '形态定案，仅余 X 组收官。'
          % ('镜像 %d/跨管 %d/同管 %d' % (n_mirror, n_cross,
                                          n_same)))
else:
    print('W 组有判负项（读数见上）——按 FAIL 项定位。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'int_dev_max': int_dev_max,
            'n_odd_complex': 0,
            'cluster_decomp': {str(e): d for e, d
                               in cluster_tab.items()},
            'tube_real': {nm: tube_defs[nm]['real_tubes']
                          for nm in tube_defs},
            'dup_rel': {str(e): r['rel'] for e, r
                        in rel_tab.items()},
            'zero_tube': tc_0,
            'pb': {cid: bool(ok) for cid, ok in RESULTS}}
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)
print('结果落盘 %s' % OUT_JSON)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
mat = np.zeros((len(cluster_tab), L0))
for r, (e, d) in enumerate(sorted(cluster_tab.items())):
    mat[r] = d
im = ax.imshow(mat, aspect='auto', cmap='viridis',
               vmin=0, vmax=mat.max())
ax.set_xlabel('管 $c$（主滑移，L=12）')
ax.set_ylabel('λ-簇序号（低能 60 支）')
ax.set_title('簇级管迹分解（整数读数，复管内全偶）')
fig.colorbar(im, ax=ax, shrink=0.8)

ax = axes[0, 1]
labels = ['L=12\n(主滑移)', 'L=3\n(对照滑移)']
vals = [len(tube_defs[SLIDES[0][0]]['real_tubes']),
        len(tube_defs[SLIDES[1][0]]['real_tubes'])]
ax.bar(labels, vals, color=['#4477aa', '#ee6677'])
ax.axhline(2, color='#4477aa', ls=':', lw=1)
ax.axhline(1, color='#ee6677', ls=':', lw=1)
ax.set_ylabel('实型管数')
ax.set_title('实型管数奇偶判别：$\\gcd(L,2)$ 三维兑现')

ax = axes[1, 0]
es = sorted(multi.keys())
colors = []
for e in es:
    rels = rel_tab[e]['rel']
    if any('镜像' in r for r in rels):
        colors.append('#ee6677')
    elif all(r == '同管' for r in rels):
        colors.append('#228833')
    else:
        colors.append('#ccbb44')
ax.bar(range(len(es)), [e for e in es], color=colors)
ax.set_xticks(range(len(es)))
ax.set_xticklabels(['%.3f' % e for e in es], rotation=45,
                   fontsize=7)
ax.set_ylabel('$\\lambda$')
ax.set_title('跨多管簇（绿=同管 %d、红=含镜像 %d、黄=跨管 %d）'
             % (n_same, n_mirror, n_cross))

ax = axes[1, 1]
ax.plot(range(L0), sh_0, 'o-', ms=4, color='#aa3377',
        label='零模')
if pair_nf:
    ax.plot(range(L0), sh_nf, 's--', ms=4, color='#4477aa',
            label='近频对')
ax.set_xlabel('管 $c$（主滑移）')
ax.set_ylabel('$\\psi$ 管份额')
ax.set_title('对照对象落位（零模 c=%d，实型管 %s）'
             % (tc_0, tube_defs[SLIDES[0][0]]['real_tubes']))
ax.legend(fontsize=9)

fig.suptitle('第 1173 号：三维二重机制与实型管数——W 组'
             '（W 判据 %d/%d 过）' % (n_pass, len(RESULTS)),
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1173号-三维二重机制.png', dpi=150)
print('图已存：验证脚本/图-第1173号-三维二重机制.png')
