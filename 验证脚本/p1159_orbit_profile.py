# -*- coding: utf-8 -*-
r"""
第 1159 号：轨道剖面闭式——t_d 序列的纸笔来源与管内谱从头可算

背景：第 1155 号定案管内块 = 弹性色散对角 + 势谱序列耦合（纯解
  析重构机器档重合），剩余纸笔对象为 t_d 序列的闭式。本轮完成
  它，并顺带把管内物理改写成轨道表象。

纸笔推导（先于判据，三层）：
  引理（之字不变性，解析前提=提取场等距，第 1138 号判据级）：
    D = cos(2 pi U0) 满足 D(i+2, j-1) = D(i, j)（第 1154 号势层
    滑移不变 2.6e-13 的场层前提）。
  定理 A（支撑族）：D 之字不变 ⟹ D = g(sigma)，轨道不变量
    sigma = (i + 2j) mod 24（z-轨道：z^k = (i+2k, j-k)，sigma 不
    变；24 轨道 x 12 点 = 288）。代入 DFT：
    hat_D(dx, dy) = hat_g(dx) * S((dx-dy)/12)，
    S(x) = sum_j exp(-2 pi i j x) = 12 * 1[x 整数]。
    故支撑 subset {dx = dy mod 12}，且支撑内 hat_D = 12*hat_g(dx)
    ——第 1153 号势谱斜线支撑的纸笔证明（一行）。
  定理 B（耦合闭式）：块耦合 = hat_D(q_m' - q_m)/N = hat_g(d)/24
    （d = (m'-m) mod 24），只依赖 d——势部分是循环阵
    circ(hat_g/24)；t_d = |hat_g(d)|/24。
  定理 C（势谱闭式）：circ 阵本征值 = DFT of 首行 = g(-k mod 24)
    ——势部分在轨道表象（m 的 DFT 基）对角，本征值 = 轨道剖面
    g 本身。管内物理 = 24 条之字轨道上的一维问题：势 = 轨道剖
    面 g(sigma)，弹性 = lambda_T 的轨道表象卷积。互补表象：m 表
    象下 D 循环/T 对角，sigma 表象下 D 对角/T 卷积。

判据组（对象类型前置）：
  PG-1 轨道剖面一致性（构型判据）：24 轨道各 12 点的 D 值极差
      < 1e-12（之字不变性的剖面层读数）。
  PG-2 t_d 闭式（算符判据）：|hat_g(d)|/24 vs |hat_D(d, d mod
      12)|/N 全 24 个 d 逐点（< 1e-12）。
  PG-3 循环重构（构型判据）：块的非对角 = circ(hat_g/24) 逐元
      （< 1e-12）；对角 = lambda_T + hat_g(0)/24。
  PG-4 势谱闭式（算符判据）：circ 部分本征值 vs {g(-k mod 24)}
      （< 1e-12）——管内势谱 = 轨道剖面，从头可算。
  PG-5 多管对照（统称）：c=10 管的 PG-1/PG-2 同过。

口径关系：复现第 1153/1154/1155 号装置（缓存复用）。
运行：python 验证脚本/p1159_orbit_profile.py（约 2 分钟）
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
OUT_JSON = '_tools/_p1159_results.json'


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


print('=' * 78)
print('轨道剖面闭式：t_d 序列的纸笔来源（第 1159 号）')
print('=' * 78)

cache = '_tools/_p1124_U0cache.npy'
if not os.path.exists(cache):
    raise SystemExit('缺基态缓存')
U0 = np.load(cache)
D2d = 4.0 * np.pi ** 2 * K_REF * np.cos(2.0 * np.pi * U0)
N_tot = NX * NY

# ---------- PG-1 轨道剖面一致性 ----------
print('--- PG-1 轨道剖面 g(sigma)（24 轨道 x 12 点）---')
ii = np.arange(NX)[:, None]
jj = np.arange(NY)[None, :]
sigma = (ii + 2 * jj) % NX          # (24,12) 轨道指标
# 按 sigma 收集每轨道的 12 点
g_prof = np.zeros((NX, NY))         # 每轨道 12 点值
spread = 0.0
for s in range(NX):
    pts = D2d[sigma == s]
    g_prof[s, :len(pts)] = pts
    spread = max(spread, float(pts.max() - pts.min()))
g_mean = g_prof.mean(axis=1)        # 轨道剖面（12 点均值）
print('   24 轨道 12 点极差 max = %.2e（阈 1e-12）' % spread)
print('   剖面 g(sigma) 范围 [%.4f, %.4f]；最深轨道 sigma=%d'
      '（%.4f）、最浅 sigma=%d（%.4f）'
      % (g_mean.min(), g_mean.max(), int(np.argmin(g_mean)),
         g_mean.min(), int(np.argmax(g_mean)), g_mean.max()))
pg1_ok = spread < 1e-12
record('PG-1', pg1_ok,
       '轨道剖面一致性：24 轨道极差 max %.1e——%s'
       % (spread, '**D = g(sigma) 之字不变性剖面层定案**'
          if pg1_ok else '轨道内取值不一致'))

# ---------- PG-2 t_d 闭式 ----------
print('--- PG-2 t_d 闭式：|hat_g(d)|/24 vs |hat_D(d, d mod 12)|/N'
      ' ---')
hat_g = np.fft.fft(g_mean)          # 24 点剖面 DFT
hat_D = np.fft.fft2(D2d)
td_pred = np.array([abs(hat_g[d]) / NX for d in range(NX)])
td_num = np.array([abs(hat_D[d, d % NY]) / N_tot for d in range(NX)])
dev_td = float(np.max(np.abs(td_pred - td_num)))
print('   t_d 对照（d=0..8）：闭式 %s'
      % ', '.join('%.4f' % v for v in td_pred[:9]))
print('   数值 %s'
      % ', '.join('%.4f' % v for v in td_num[:9]))
print('   全 24 d max 偏差 %.2e（阈 1e-12）' % dev_td)
pg2_ok = dev_td < 1e-12
record('PG-2', pg2_ok,
       't_d 闭式：全 24 d 偏差 %.1e——%s'
       % (dev_td, '**t_d = |hat_g(d)|/24 定案：耦合序列 = 轨道剖'
                  '面 Fourier 系数**' if pg2_ok else '闭式不成立'))

def apply_hess(V, U, k_el=1.0, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


H_mat = np.zeros((N_tot, N_tot))
for a in range(N_tot):
    e = np.zeros((NX, NY))
    e.flat[a] = 1.0
    H_mat[a] = apply_hess(e, U0).ravel()
H_mat = 0.5 * (H_mat + H_mat.T)


def tube_block(H_mat_full, c):
    cols = []
    qys = []
    for m in range(NX):
        my = (m - c) % NY
        f = (np.exp(-2j * np.pi
                    * (m * ii / NX + my * jj / NY))
             / np.sqrt(N_tot))
        cols.append(f.ravel())
        qys.append(my)
    W = np.stack(cols, axis=1)
    Hb = W.conj().T @ H_mat_full @ W
    return 0.5 * (Hb + Hb.conj().T), qys

# ---------- PG-3 循环重构 ----------
print('--- PG-3 管内块的循环重构（c=1 管）---')


def lam_T_of(c):
    return np.array([4.0 * np.sin(np.pi * m / NX) ** 2
                     + 4.0 * np.sin(np.pi * ((m - c) % NY) / NY) ** 2
                     for m in range(NX)])


Hb1, qys1 = tube_block(H_mat, 1)
d00 = float(np.real(hat_g[0])) / NX   # = 平均势 g 均值
Hcirc = np.zeros((NX, NX), dtype=complex)
for m in range(NX):
    for mp in range(NX):
        Hcirc[m, mp] = hat_g[(mp - m) % NX] / NX
off = lambda A: A - np.diag(np.diag(A))
res_nn = float(np.max(np.abs(off(Hb1) - off(Hcirc))))
# 对角部分对照：diag(Hb1) = lambda_T + hat_g(0)/24
diag_dev = float(np.max(np.abs(
    np.real(np.diag(Hb1)) - (lam_T_of(1) + d00))))
print('   非对角 vs circ(hat_g/24)：max %.2e（阈 1e-12）'
      % res_nn)
print('   对角 vs lambda_T + g 均值：max %.2e' % diag_dev)
pg3_ok = res_nn < 1e-12 and diag_dev < 1e-12
record('PG-3', pg3_ok,
       '循环重构：非对角 %.1e、对角 %.1e——%s'
       % (res_nn, diag_dev,
          '**管内势部分 = circ(hat_g/24) 循环阵定案**'
          if pg3_ok else '重构偏差超阈'))

# ---------- PG-4 势谱闭式 ----------
print('--- PG-4 势谱闭式：circ 本征值 vs 轨道剖面 ---')
mu = np.sort(np.linalg.eigvalsh(Hcirc).real)
g_sorted = np.sort(g_mean)
dev_mu = float(np.max(np.abs(mu - g_sorted)))
print('   circ 本征值（前 6）：%s'
      % ', '.join('%.4f' % v for v in mu[:6]))
print('   剖面 g 排序（前 6）：%s'
      % ', '.join('%.4f' % v for v in g_sorted[:6]))
print('   全 24 支 max 偏差 %.2e（阈 1e-12）' % dev_mu)
pg4_ok = dev_mu < 1e-12
record('PG-4', pg4_ok,
       '势谱闭式：偏差 %.1e——%s'
       % (dev_mu, '**管内势谱 = 轨道剖面 g（定理 C 定案）：'
                  '管内 = 24 条之字轨道上的一维问题**'
          if pg4_ok else '势谱偏离剖面'))

# ---------- PG-5 多管对照 ----------
print('--- PG-5 多管对照（c=10 管）---')
Hb10, qys10 = tube_block(H_mat, 10)
Hcirc10 = np.zeros((NX, NX), dtype=complex)
for m in range(NX):
    for mp in range(NX):
        Hcirc10[m, mp] = hat_g[(mp - m) % NX] / NX
res10 = float(np.max(np.abs(off(Hb10) - off(Hcirc10))))
diag_dev10 = float(np.max(np.abs(
    np.real(np.diag(Hb10)) - (lam_T_of(10) + d00))))
print('   c=10：非对角 %.2e、对角 %.2e' % (res10, diag_dev10))
pg5_ok = res10 < 1e-12 and diag_dev10 < 1e-12
record('PG-5', pg5_ok,
       '多管对照：c=10 非对角 %.1e、对角 %.1e——%s'
       % (res10, diag_dev10,
          '**同一轨道剖面管无关**' if pg5_ok else '管间有差异'))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：PG 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：', end='')
if pg1_ok and pg2_ok and pg3_ok and pg4_ok:
    print('t_d 闭式收官——D = g(sigma)（sigma=(i+2j) mod 24，之字')
    print('轨道剖面），t_d = |hat_g(d)|/24，管内势部分 = circ(hat_g')
    print('/24) 循环阵、其谱 = 轨道剖面 g 本身。管内物理 = 24 条')
    print('之字轨道上的一维问题（势 = 剖面、弹性 = lambda_T 卷积），')
    print('低能谱从头可算：g 由基态剖面直读，谱形问题的解析层闭合。')
else:
    print('闭式链有环节未过（读数见上）——按 FAIL 项定位。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

json_out = {'pg1_spread': spread,
            'g_mean': [float(v) for v in g_mean],
            'td_pred': [float(v) for v in td_pred],
            'td_num': [float(v) for v in td_num],
            'pg2_dev': dev_td, 'pg3_res': res_nn,
            'pg3_diag': diag_dev, 'pg4_dev': dev_mu,
            'pg5_res': res10, 'pg5_diag': diag_dev10,
            'pb': {cid: ok for cid, ok in RESULTS}}
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(json_out, f, ensure_ascii=False, indent=1)

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

ax = axes[0, 0]
ax.plot(range(NX), g_mean, 'o-', ms=4, color='#4477aa')
ax.set_xlabel('轨道指标 $\\sigma=(i+2j)\\ \\mathrm{mod}\\ 24$')
ax.set_ylabel('$g(\\sigma)$')
ax.set_title('轨道剖面：$D$ 在之字轨道上的值（24 点）')

ax = axes[0, 1]
dd = np.arange(1, NX)
ax.semilogy(dd, td_pred[1:], 'o-', ms=4, color='#ee6677',
            label='闭式 $|\\hat g(d)|/24$')
ax.semilogy(dd, td_num[1:], 's--', ms=4, color='#228833',
            label='数值 $|\\hat D|/N$')
ax.set_xlabel('$d$')
ax.set_ylabel('$t_d$')
ax.set_title('$t_d$ 闭式对照（全 24 d 偏差 %.1e）' % dev_td)
ax.legend(fontsize=9)

ax = axes[1, 0]
ax.plot(range(NX), mu, 's', ms=5, color='#ccbb44',
        label='circ 势部分本征值')
ax.plot(range(NX), g_sorted, 'o', ms=3, color='k', alpha=0.5,
        label='轨道剖面 $g$ 排序')
ax.set_xlabel('支序号')
ax.set_ylabel('势能')
ax.set_title('势谱闭式：管内势谱 = 轨道剖面（偏差 %.1e）'
             % dev_mu)
ax.legend(fontsize=9)

ax = axes[1, 1]
ax.plot(range(NX), np.sort(lam_T_of(1) + d00), 'o-', ms=4,
        color='#4477aa', label='$\\lambda_T^{(1)}+\\bar g$（对角成分）')
ax.plot(range(NX), np.sort(np.linalg.eigvalsh(Hb1).real), 's--',
        ms=4, color='#ee6677', label='管 c=1 全块谱')
ax.set_xlabel('支序号')
ax.set_ylabel('$\\lambda$')
ax.set_title('对角成分与全块谱：势耦合的谱形修饰')
ax.legend(fontsize=9)

fig.suptitle('第 1159 号：轨道剖面闭式——管内谱从头可算'
             '（PG 判据 %d/%d 过）' % (n_pass, len(RESULTS)),
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('验证脚本/图-第1159号-轨道剖面闭式.png', dpi=150)
print('图已存：验证脚本/图-第1159号-轨道剖面闭式.png')
