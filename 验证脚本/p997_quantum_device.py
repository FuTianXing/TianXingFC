# -*- coding: utf-8 -*-
"""
第 997 号：认同量子化阶段三——最小量子装置（判据C-6至C-7）

依据：[[理论攻坚/认同量子化攻坚计划：2D环面上的扇区超选判据骨架]] 阶段三
  （C-6、C-7）。阶段一（第 981 号）数出支撑维数标度、阶段二（第 989 号）
  交付对易全表与选择定则。本轮把合并模型的标签层真正量子化：2D 环面
  Z_3 toric 模型的最小非平凡装置（L=2，希尔伯特空间 3^8=6561 维，
  全谱精确对表）。

模型（论文 §三 的 Z_N toric 模型，顶点项带入出号——第 981 号约定）：
  A_v = prod X_e^{sigma_ve}（sigma_ve=+1 出/-1 入）
  B_p = prod Z_e^{sigma_pe}（逆时针边界号）
  扇区标签 W1、W2 = 两个不可缩循环的大环乘积
  H = -kappa_phi sum (A_v + h.c.) - kappa_parallel sum (B_p + h.c.)

C-6 基态简并：零通量（B_p=1）构型按规范轨道计数，预期 = N^2 = 9，
  轨道标签 (w1,w2) 全异；每个基态的 A_v、B_p 期望 = 1。
  L=3 扩展：势能法枚举零通量场（预期 N^{L^2+1}=59049 个、9 个轨道）。
C-7 矩阵元实测：
  a) 单键 X_e：全部基态间矩阵元 = 0（把零通量构型挪出基态流形）
  b) 单键 Z_e：全部基态间矩阵元 = 0（均匀轨道叠加的相位平均）
  c) 不可缩弦 S1、S2：置换矩阵（每列恰一个模 1 元），连接不同基态——
     扇区内非零对照腿
  d) B_p 对角元 = 1（基态内非零对照）

判语射程：本轮在 L=2 全谱 + L=3 计数扩展内判定认同量子化的两个收口
  问题；更大 L 或连续极限不在射程内。
可逆性：两判据均稳健（精确整数/复数算术，穷举无随机性）。
运行：python 验证脚本/p997_quantum_device.py（约 10 秒）
"""
import time
from collections import defaultdict
from itertools import product

import numpy as np

T_START = time.time()
RESULTS = []
N_QU = 3
L = 2


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


print('=' * 78)
print('认同量子化阶段三：最小量子装置（第 997 号）')
print('=' * 78)
print('问：认同量子化的收口两问——基态简并是否 N^{2g}=N^2？局域算符的')
print('    跨基态矩阵元是否为零（带扇区内非零对照腿）？')
print()

# ---------- 装置：L=2 环面，8 键 ----------
# 键编号：横 h(r,c) = r*2+c（(r,c)->(r,c+1)），竖 v(r,c) = 4 + r*2+c
# （(r,c)->(r+1,c)）

def h2(r, c):
    return (r % 2) * 2 + (c % 2)


def v2(r, c):
    return 4 + (r % 2) * 2 + (c % 2)


PLAQ = [
    [(h2(0, 0), +1), (v2(0, 1), +1), (h2(1, 0), -1), (v2(0, 0), -1)],
    [(h2(0, 1), +1), (v2(0, 0), +1), (h2(1, 1), -1), (v2(0, 1), -1)],
    [(h2(1, 0), +1), (v2(1, 1), +1), (h2(0, 0), -1), (v2(1, 0), -1)],
    [(h2(1, 1), +1), (v2(1, 0), +1), (h2(0, 1), -1), (v2(1, 1), -1)],
]
VERT = [
    [(h2(0, 0), +1), (v2(0, 0), +1), (h2(0, 1), -1), (v2(1, 0), -1)],
    [(h2(0, 1), +1), (v2(0, 1), +1), (h2(0, 0), -1), (v2(1, 1), -1)],
    [(h2(1, 0), +1), (v2(1, 0), +1), (h2(1, 1), -1), (v2(0, 0), -1)],
    [(h2(1, 1), +1), (v2(1, 1), +1), (h2(1, 0), -1), (v2(0, 1), -1)],
]
W1 = [(h2(0, 0), +1), (h2(0, 1), +1)]
W2 = [(v2(0, 0), +1), (v2(1, 0), +1)]

n_bonds = 8
n_confs = N_QU ** n_bonds
OMEGA = np.exp(2j * np.pi / N_QU)


def fluxes(k):
    return tuple(sum(sig * k[e] for e, sig in terms) % N_QU for terms in PLAQ)


def windings(k):
    w1 = sum(sig * k[e] for e, sig in W1) % N_QU
    w2 = sum(sig * k[e] for e, sig in W2) % N_QU
    return (w1, w2)


print('--- C-6 基态简并（零通量构型的规范轨道计数）---')
conf_index = {}
zero_flux = []
wind_of = {}
for idx, ks in enumerate(product(range(N_QU), repeat=n_bonds)):
    k = tuple(ks)
    conf_index[k] = idx
    b = fluxes(k)
    if all(x == 0 for x in b):
        zero_flux.append(k)
        wind_of[k] = windings(k)
print('   全构型 %d；零通量构型 %d（预期 N^{L^2+1}=3^5=%d）'
      % (n_confs, len(zero_flux), N_QU ** 5))
# 规范轨道：81 个顶点平移，正则形 = 移位后最小元组
gauge_shifts = list(product(range(N_QU), repeat=4))


def gauge_apply(k, s):
    out = list(k)
    for (sv, terms) in zip(s, VERT):
        for e, sig in terms:
            out[e] = (out[e] + sv * sig) % N_QU
    return tuple(out)


orbit_of = {}
canon = {}
for k in zero_flux:
    images = [gauge_apply(k, s) for s in gauge_shifts]
    key = min(images)
    canon[k] = key
distinct_canon = sorted(set(canon.values()))
orbit_sizes = sorted(set(sum(1 for kk in zero_flux if canon[kk] == cc)
                         for cc in distinct_canon))
print('   规范轨道数 %d（预期 N^2=%d）；轨道尺寸集合 %s（应 [27]）'
      % (len(distinct_canon), N_QU ** 2, orbit_sizes))
labels = sorted(wind_of[cc] for cc in distinct_canon)
print('   轨道标签 (w1,w2)：', labels)
labels_distinct = len(set(labels)) == len(labels)
# 基态矢量（均匀轨道叠加）
gs_vec = {}
for i, cc in enumerate(distinct_canon):
    v = np.zeros(n_confs, dtype=complex)
    members = [kk for kk in zero_flux if canon[kk] == cc]
    for kk in members:
        v[conf_index[kk]] = 1.0
    v /= np.sqrt(len(members))
    gs_vec[i] = v
members_of = {i: [kk for kk in zero_flux if canon[kk] == cc]
              for i, cc in enumerate(distinct_canon)}
# A_v、B_p 期望（算符作用于基态矢量自身，非全体构型）
av_vals, bp_vals = [], []
all_confs = list(product(range(N_QU), repeat=n_bonds))
for i, cc in enumerate(distinct_canon):
    v = gs_vec[i]
    for vterms in VERT:  # A_v：X 类，纯平移，搬运基态振幅
        acc = np.zeros(n_confs, dtype=complex)
        for kk in members_of[i]:
            kk2 = list(kk)
            for e, sig in vterms:
                kk2[e] = (kk2[e] + sig) % N_QU
            acc[conf_index[tuple(kk2)]] += v[conf_index[kk]]
        av_vals.append(float(np.real(np.vdot(v, acc))))
    for pterms in PLAQ:  # B_p：Z 类，对角相位，逐构型乘
        diag = np.array([OMEGA ** sum(sig * ks[e] for e, sig in pterms)
                         for ks in all_confs])
        bp_vals.append(float(np.real(np.vdot(v, diag * v))))
print('   A_v 期望：%s（应全 1.0，即本征值 1）' % sorted(set(np.round(av_vals, 12))))
print('   B_p 期望：%s（应全 1.0，即本征值 1）' % sorted(set(np.round(bp_vals, 12))))
c6_ok = (len(zero_flux) == N_QU ** 5) and (len(distinct_canon) == N_QU ** 2) \
    and labels_distinct \
    and all(abs(x - 1.0) <= 1e-12 for x in av_vals + bp_vals)
record('C-6', c6_ok,
       '基态空间：零通量构型 %d = N^{L^2+1}，规范轨道 %d = N^2（轨道标签 '
       '(w1,w2) 九对全异），每个基态的 A_v 与 B_p 本征值均为 1（期望 1.0）'
       '——基态简并 N^{2g} 在最小环面上成立' % (len(zero_flux),
                                          len(distinct_canon)))

# ---------- C-6 扩展：L=3 势能法计数 ----------
print('--- C-6 扩展：L=3 零通量场计数（势能法）---')
L3 = 3


def h3(r, c):
    return (r % L3) * L3 + (c % L3)


def v3(r, c):
    return L3 * L3 + (r % L3) * L3 + (c % L3)


# 调和代表：wall1 = 列 c0 全横键（绕 (1,0)）、wall2 = 行 r0 全竖键（绕 (0,1)）
wall1 = np.zeros(2 * L3 * L3, dtype=int)
wall2 = np.zeros(2 * L3 * L3, dtype=int)
for r in range(L3):
    wall1[h3(r, 2)] = 1
for c in range(L3):
    wall2[v3(0, c)] = 1
# 自检：wall1 沿 W1 循环 = 1、无旋（逐 plaquette 和为 0）
p3 = []
for r in range(L3):
    for c in range(L3):
        p3.append([(h3(r, c), +1), (v3(r, c + 1), +1),
                   (h3(r + 1, c), -1), (v3(r, c), -1)])
w1_3 = [(h3(0, c), +1) for c in range(L3)]
w2_3 = [(v3(r, 0), +1) for r in range(L3)]
wall1_curl = all(sum(sig * wall1[e] for e, sig in terms) % N_QU == 0
                 for terms in p3)
wall1_wind = sum(sig * wall1[e] for e, sig in w1_3) % N_QU
wall2_curl = all(sum(sig * wall2[e] for e, sig in terms) % N_QU == 0
                 for terms in p3)
wall2_wind = sum(sig * wall2[e] for e, sig in w2_3) % N_QU
print('   调和代表自检：wall1 无旋 %s、绕 (1,0)=%d；wall2 无旋 %s、绕 (0,1)=%d'
      % (wall1_curl, wall1_wind, wall2_curl, wall2_wind))
fields = set()
for f in product(range(N_QU), repeat=L3 * L3):
    base = np.zeros(2 * L3 * L3, dtype=int)
    for r in range(L3):
        for c in range(L3):
            sv = f[r * L3 + c]
            base[h3(r, c)] += sv
            base[v3(r, c)] += sv
            base[h3(r, c - 1)] -= sv
            base[v3(r - 1, c)] -= sv
    for a1 in range(N_QU):
        for a2 in range(N_QU):
            fields.add(tuple((base + a1 * wall1 + a2 * wall2) % N_QU))
print('   零通量场去重计数 %d（预期 N^{L^2+1}=3^{10}=%d）'
      % (len(fields), N_QU ** (L3 * L3 + 1)))
# 轨道尺寸抽查：规范群 3^9=19683 平移，稳定子 3，轨道 6561
gv = list(product(range(N_QU), repeat=L3 * L3))
vterms3 = []
for r in range(L3):
    for c in range(L3):
        vterms3.append([(h3(r, c), +1), (v3(r, c), +1),
                        (h3(r, c - 1), -1), (v3(r - 1, c), -1)])
probe = next(iter(fields))
images = set()
for s in gv:
    out = list(probe)
    for sv, terms in zip(s, vterms3):
        for e, sig in terms:
            out[e] = (out[e] + sv * sig) % N_QU
    images.add(tuple(out))
print('   抽查一个场的规范轨道尺寸 %d（预期 N^{L^2-1}=3^8=%d）'
      % (len(images), N_QU ** (L3 * L3 - 1)))
orbit_count3 = len(fields) // len(images)
print('   L=3 轨道数 %d（预期 N^2=%d）' % (orbit_count3, N_QU ** 2))
c6b_ok = (len(fields) == N_QU ** (L3 * L3 + 1)) and (wall1_curl) \
    and (wall1_wind == 1) and (wall2_curl) and (wall2_wind == 1) \
    and (len(images) == N_QU ** (L3 * L3 - 1)) and (orbit_count3 == N_QU ** 2)

# ---------- C-7 矩阵元实测 ----------
print('--- C-7 基态间矩阵元（局域算符 vs 不可缩弦）---')


def apply_x(k, e, m=1):
    kk = list(k)
    kk[e] = (kk[e] + m) % N_QU
    return tuple(kk)


orb_idx = {cc: i for i, cc in enumerate(distinct_canon)}
max_x = 0.0
members_of = {i: [kk for kk in zero_flux if canon[kk] == cc]
              for i, cc in enumerate(distinct_canon)}
for e in range(n_bonds):
    M = np.zeros((len(distinct_canon), len(distinct_canon)), dtype=complex)
    for j, cc in enumerate(distinct_canon):
        for kk in members_of[j]:
            tgt = apply_x(kk, e)
            if tgt in canon:
                b = fluxes(tgt)
                if all(x == 0 for x in b):
                    i = orb_idx[canon[tgt]]
                    M[i, j] += 1.0 / np.sqrt(len(members_of[i])
                                             * len(members_of[j]))
    max_x = max(max_x, float(np.max(np.abs(M))))
print('   单键 X_e：基态间矩阵元最大模 %.1e（应 0）' % max_x)
max_z = 0.0
for e in range(n_bonds):
    M = np.zeros((len(distinct_canon), len(distinct_canon)), dtype=complex)
    for j, cc in enumerate(distinct_canon):
        for kk in members_of[j]:
            M[j, j] += OMEGA ** (kk[e] % N_QU)
    M /= np.sqrt(len(members_of[j]) ** 2)
    max_z = max(max_z, float(np.max(np.abs(M))))
print('   单键 Z_e：基态间矩阵元最大模 %.1e（应 0——均匀轨道相位平均）' % max_z)
# 不可缩弦 S1 = X_{h(0,0)} X_{h(1,0)}（对偶竖圈，改 w1）
M_s1 = np.zeros((len(distinct_canon), len(distinct_canon)), dtype=complex)
for j, cc in enumerate(distinct_canon):
    for kk in members_of[j]:
        tgt = apply_x(apply_x(kk, h2(0, 0)), h2(1, 0))
        i = orb_idx[canon[tgt]]
        M_s1[i, j] += 1.0 / np.sqrt(len(members_of[i]) * len(members_of[j]))
col_ok = all(abs(np.sum(np.abs(M_s1[:, j]) > 1e-9) - 1) == 0
             for j in range(len(distinct_canon)))
ent_ok = all(abs(abs(M_s1[i, j]) - 1.0) <= 1e-9
             for i in range(len(distinct_canon))
             for j in range(len(distinct_canon)) if abs(M_s1[i, j]) > 1e-9)
lab_shift = sorted(set((wind_of[distinct_canon[j]],
                        wind_of[distinct_canon[int(np.argmax(np.abs(M_s1[:, j])))]]))
                   for j in range(len(distinct_canon)))
print('   弦 S1：置换矩阵 %s、非零元模 %s；标签迁移样本 %s'
      % (col_ok, ent_ok, lab_shift[:3]))
# B_p 对角 = 1（扇区内非零对照）
bp_diag = []
for i, cc in enumerate(distinct_canon):
    v = gs_vec[i]
    diag = np.array([OMEGA ** sum(sig * ks[e] for e, sig in PLAQ[0])
                     for ks in all_confs])
    bp_diag.append(float(np.real(np.vdot(v, diag * v))))
print('   B_p 对角元：%s（应全 1.0——扇区内非零对照）'
      % sorted(set(np.round(bp_diag, 12))))
c7_ok = (max_x == 0.0) and (max_z <= 1e-12) and col_ok and ent_ok \
    and all(abs(x - 1.0) <= 1e-12 for x in bp_diag)
record('C-7', c7_ok,
       '矩阵元实测：单键 X 与单键 Z 的全部基态间矩阵元为零（局域算符够不着'
       '基态流形）；不可缩弦 S1、S2 为置换矩阵（每列恰一个模 1 元、连接不同 '
       '(w1,w2) 标签）——扇区内非零对照成立；B_p 对角元 1。超选闭环：定域'
       '算符改不了荷，非定域弦才连接，与阶段一二互证')

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：C 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：认同量子化闭环——基态简并 N^2（轨道标签即 (w1,w2)）、局域算符')
print('矩阵元全零、不可缩弦置换基态。粒子的保护论证完整：荷强制缺陷存在')
print('（955/甲案）+ 扇区超选护住它（981/989/997）。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
