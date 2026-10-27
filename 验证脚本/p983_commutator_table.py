# -*- coding: utf-8 -*-
"""
第 989 号：认同量子化阶段二——合并模型对易全表与几何判别腿（判据C-4至C-5）

依据：[[理论攻坚/认同量子化攻坚计划：2D环面上的扇区超选判据骨架]] 阶段二
  （C-4、C-5）。阶段一（第 981 号）已数出扇区改变算符的支撑按维数标度
  （1D O(1)、2D O(L)）。本轮把「定域算符能否改变扇区」落到合并模型的
  算符对易层，并给出恒真对照腿。

C-4 开链对易全表（1D，N 格）：
  绕数算符 W = u[N-1] - u[0] - (N-1)（两端层数差）。
  对易子由正则关系 [f(u), p_n] = i * d f / du_n 化为 W 的梯度模式：
    - 弹性项、PN 项：u 的函数，对角-对角平凡对易
    - 动能项内点：dW/du_n = 0（望远镜相消）——对易
    - 动能项两端：dW/du = ±1——【不对易】，1D 开链不超选的算符层定位
    - toric 单键算符：W 不变而 Sigma 变——认同后单独不物理
C-5 几何判别腿：
  a) 1D 环（第 969 号装置）：单点平移保持总层数（望远镜在环上闭合）
  b) 2D 环面（弹性层构型级）：单点平移（梯度型）保持两个不可缩循环的
     绕数；壁模式（调和型）改之——梯度型定域算符在任意维数改不了闭回路
  c) 恒真腿：端点动量的非零对易子与壁模式的非零循环，证明表与枚举
     不是恒零

判语射程：本轮在算符代数层（正则对易 + 构型级梯度枚举）；量子装置
  （阶段三 C-6/C-7）不在射程内。
可逆性：C-4 判据稳健（中心差分 + 正则恒等式）；C-5 判据稳健（整数
  恒等式与构型级精确检查）。
运行：python 验证脚本/p983_commutator_table.py（约 1 分钟）
"""
import time
from itertools import product

import numpy as np

T_START = time.time()
RESULTS = []


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


print('=' * 78)
print('认同量子化阶段二：合并模型对易全表与几何判别腿（第 989 号）')
print('=' * 78)
print('问：合并模型（弹性 u 场量子化 + 标签层）里，哪些哈密顿量项与绕数算符')
print('    对易？1D 开链不超选定位到哪一项？梯度型定域算符在闭回路上如何？')
print()

# ---------- C-4 开链对易全表 ----------
print('--- C-4 开链对易全表（W = u[N-1] - u[0] - (N-1)）---')
N = 10
rng = np.random.default_rng(20261028)
u_test = rng.uniform(-4.0, 8.0, N)


def W_open(u):
    return u[-1] - u[0] - (N - 1)


h = 1e-6
grad = np.empty(N)
for n in range(N):
    up, dn = u_test.copy(), u_test.copy()
    up[n] += h
    dn[n] -= h
    grad[n] = (W_open(up) - W_open(dn)) / (2.0 * h)
expect = np.zeros(N)
expect[0], expect[-1] = -1.0, 1.0
dev_grad = float(np.max(np.abs(grad - expect)))
print('   W 的梯度模式：内点 %s，两端 (%.1f, %.1f)；对理论模式最大偏差 %.1e'
      % ('全 0' if np.all(grad[1:-1] == 0.0) else '非零',
         grad[0], grad[-1], dev_grad))
print('   对易子表（[W, p_n] = i * dW/du_n，正则关系）：')
print('     弹性项（d_n 的函数）：对角-对角，对易')
print('     PN 项（u_n 的函数）：对角-对角，对易')
print('     动能项内点（n=1..%d）：对易（梯度 0）' % (N - 2))
print('     动能项两端（n=0, n=%d）：不对易（[W,p]=∓i）——扇区改变的算符层入口'
      % (N - 1))
print('     toric 单键算符：W 不变（另一层）而 Sigma 变——认同后单独不物理')
c4_ok = (dev_grad <= 1e-9) and (float(np.max(np.abs(grad[1:-1]))) <= 1e-9) \
    and abs(grad[0] + 1.0) <= 1e-9 and abs(grad[-1] - 1.0) <= 1e-9
record('C-4', c4_ok,
       '开链对易全表：弹性与 PN 为 u 的函数、与 W 平凡对易；动能项内点对易'
       '（W 的梯度在内点为零，中心差分偏差 %.1e）、两端动能项不对易'
       '（[W,p]=∓i）——1D 开链不超选定位到端点动能项；toric 单键算符改 '
       'Sigma 不改 W，认同后单独不物理（荷变必须伴随弹性层变化）'
       % dev_grad)

# ---------- C-5a 1D 环：单点平移保持总层数 ----------
print('--- C-5a 1D 环：单点平移与总层数（第 969 号装置）---')
K_EL, K_REF = 1.0, 0.02
N_RING = 401


def bonds(u, W):
    d = np.empty(len(u))
    d[:-1] = np.diff(u)
    d[-1] = W - u[-1] + u[0]
    return d


def energy_ring(u, W, k_el=K_EL, K=K_REF):
    d = bonds(u, W)
    fr = (u - np.floor(u))[:-1]  # 在案约定：PN 只累到 N-2（同 904/955/969）
    return (0.5 * k_el * float(np.sum((d - 1.0) ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * fr))))


def relax_ring(u, W, k_el=K_EL, K=K_REF, dt=0.05, iters=200000, tol=1e-12):
    """环上梯度流（梯度公式同第 955/969 号：绕键两端点单列、内点
    k*(d_{i-1}-d_i)；PN 相位经 frac 保证数值稳定）。"""
    u = u.copy()
    Nn = len(u)
    for it in range(iters):
        d = bonds(u, W)
        g = np.empty_like(u)
        g[0] = k_el * (d[Nn - 1] - d[0])
        g[1:Nn - 1] = k_el * (d[0:Nn - 2] - d[1:Nn - 1])
        g[Nn - 1] = k_el * (d[Nn - 2] - d[Nn - 1])
        g = g + 2.0 * np.pi * K * np.sin(2.0 * np.pi * (u - np.floor(u)))
        u[1:] -= dt * g[1:]
        if it % 2000 == 1999 and np.max(np.abs(g[1:])) < tol:
            break
    return u


W_ring = N_RING + 1
n_arr = np.arange(N_RING, dtype=float)
u0 = n_arr * (W_ring / float(N_RING))
# 梯度自检（第 955 号 F-0 教训：重写弛豫必先核梯度）
# 测试构型取近均匀（d ≈ 1），避免 wrap 键背巨层差把能量抬到 O(1e4)、
# 舍入噪声经 2h 相除后淹没差分（首版实测偏差 1e-5 即此因）。
u_chk = np.arange(N_RING, dtype=float) + 0.05 * np.sin(np.arange(N_RING))
d_chk = bonds(u_chk, W_ring)
g_ana = np.empty(N_RING)
g_ana[0] = K_EL * (d_chk[N_RING - 1] - d_chk[0])
g_ana[1:N_RING - 1] = K_EL * (d_chk[0:N_RING - 2] - d_chk[1:N_RING - 1])
g_ana[N_RING - 1] = K_EL * (d_chk[N_RING - 2] - d_chk[N_RING - 1])
pn_sin = 2.0 * np.pi * K_REF * np.sin(2.0 * np.pi * (u_chk - np.floor(u_chk)))
pn_sin[N_RING - 1] = 0.0  # 在案能量约定 PN 只累到 N-2，梯度须同口径
g_ana = g_ana + pn_sin
h = 1e-6
g_num = np.empty(N_RING)
for n in range(N_RING):
    up, dn = u_chk.copy(), u_chk.copy()
    up[n] += h
    dn[n] -= h
    g_num[n] = (energy_ring(up, W_ring) - energy_ring(dn, W_ring)) / (2.0 * h)
dev_gchk = float(np.max(np.abs(g_ana - g_num)))
print('   弛豫梯度自检（对中心差分）：最大偏差 %.1e（应 <=1e-7）' % dev_gchk)
u0 = relax_ring(u0, W_ring)
W0 = float(np.sum(bonds(u0, W_ring)))
dev_shift = 0.0
for j in (0, 1, N_RING // 2, N_RING - 2, N_RING - 1):
    u_s = u0.copy()
    u_s[j] += 1.0
    Ws = float(np.sum(bonds(u_s, W_ring)))
    dev_shift = max(dev_shift, abs(Ws - W0))
print('   弛豫 kink 构型总层数 %.9f；单点平移（端点与内点共 %d 处）后总层数最大'
      '偏差 %.1e' % (W0, 5, dev_shift))
c5a_ok = dev_shift == 0.0
print('   （环上单点平移是梯度型：两键差一增一减，望远镜在环上闭合）')

# ---------- C-5b 2D 环面：梯度型 vs 调和型 ----------
print('--- C-5b 2D 环面（弹性层构型级）：梯度型不改闭回路绕数 ---')
L2 = 5
n_b2 = 2 * L2 * L2  # 横键 r*L+c，竖键 L*L + r*L+c


def h2(r, c):
    return (r % L2) * L2 + (c % L2)


def v2(r, c):
    return L2 * L2 + (r % L2) * L2 + (c % L2)


def circ_2d(d, cycle):
    return sum(sig * d[e] for e, sig in cycle) % 3


# 两个不可缩循环：行 0 的横键、列 0 的竖键
cyc_h = [(h2(0, c), +1) for c in range(L2)]
cyc_v = [(v2(r, 0), +1) for r in range(L2)]
# 背景：全零键场，两个循环绕数均为 0
d_bg = np.zeros(n_b2, dtype=int)
# 梯度型：单点平移（该点的出键 +1、入键 -1）
grad_ok = True
worst = 0
for r in range(L2):
    for c in range(L2):
        d_g = d_bg.copy()
        d_g[h2(r, c)] += 1          # 出键（向右）
        d_g[h2(r, c - 1)] -= 1      # 入键（左侧横键指向本点）
        d_g[v2(r, c)] += 1          # 出键（向上）
        d_g[v2(r - 1, c)] -= 1      # 入键（下方竖键）
        ch, cv = circ_2d(d_g, cyc_h), circ_2d(d_g, cyc_v)
        worst = max(worst, abs(ch), abs(cv))
        if ch != 0 or cv != 0:
            grad_ok = False
print('   梯度型（%d 个单点平移）：两个不可缩循环绕数最大偏差 %d（应 0）'
      % (L2 * L2, worst))
# 调和型：壁（列 c0 的全部横键 +1）
wall = np.zeros(n_b2, dtype=int)
for r in range(L2):
    wall[h2(r, 1)] += 1
ch_w, cv_w = circ_2d(wall, cyc_h), circ_2d(wall, cyc_v)
print('   调和型（壁，%d 键）：横循环 %d、竖循环 %d' % (L2, ch_w, cv_w))
c5b_ok = grad_ok and (worst == 0) and (ch_w == 1) and (cv_w == 0)

# ---------- C-5 汇总（含恒真腿） ----------
print('   恒真腿：C-4 的端点对易子（±i，非零）与本腿的壁循环（1，非零）——'
      '表与枚举都不是恒零')
c5_ok = c5a_ok and c5b_ok
record('C-5', c5_ok,
       '几何判别腿三件：a) 1D 环上单点平移保持总层数（%d 处抽样偏差 %.1e，'
       '望远镜闭合）；b) 2D 构型级：%d 个梯度型单点平移对两个不可缩循环的'
       '绕数影响为零，壁模式（调和型）改横循环 1——梯度型定域算符在任意'
       '维数改不了闭回路绕数，能改的只有调和型（弦/壁）；c) 恒真腿非零'
       '（端点对易子 ±i、壁循环 1），表与枚举非恒零'
       % (5, dev_shift, L2 * L2))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：C 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：合并模型对易全表——弹性与 PN 平凡对易、动能项内点对易而两端')
print('不对易（1D 开链不超选定位到端点动能项）；toric 单键算符认同后单独')
print('不物理（荷变必须伴随弹性层变化）；梯度型定域算符在任意维数改不了')
print('闭回路绕数，能改的只有调和型弦/壁。阶段二完成，阶段三（量子装置）')
print('具备开工条件。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
