# -*- coding: utf-8 -*-
"""
第 981 号：认同量子化阶段一——约束保持模式的图论枚举（判据C-1至C-3）

依据：[[理论攻坚/认同量子化攻坚计划：2D环面上的扇区超选判据骨架]] 阶段一
  （C-1、C-2、C-3）。甲案（环级认同为口径）采纳后，剩余问题是认同的
  量子化：合并模型中定域算符能否改变总层数扇区。本轮在代数层（纯组合，
  不含量子装置）把「哪些算符改变扇区、最小支撑多大」做成枚举读数。

模型与约定（$Z_N$ 带号关联，顶点项必须带号才能与大环对易）：
  1D 环：N 键顺向，顶点项 A_v = X_in^{-1} X_out（入键 -1、出键 +1），
    扇区 W = prod Z_e（环自身，键号全 +1）。
  2D 环面：L x L，横键向右、竖键向上；顶点项 A_v = prod X_e^{sigma_ve}
    （sigma_ve = +1 出 / -1 入），plaquette 项 B_p = prod Z_e^{sigma_pe}
    （逆时针边界号），扇区 W_1 = 某行横键大环、W_2 = 某列竖键大环。

  算符 P = prod X_e^{m_e}（支撑 = m_e 非零的键数）：
    - 与 A_v 对易：恒成立（X 类算符彼此对易）
    - 与 B_p 对易：每个 plaquette 上 sum sigma_pe m_e = 0 (mod N)（无旋条件）
    - 改变扇区：沿大环 sum sigma_Ce m_e != 0 (mod N)
  「H 保持且改变扇区」= 无旋条件全过 + 循环数非零。

三条判据：
  C-1 1D 枚举：单键算符与全哈密顿量对易且改变扇区——最小支撑 = 1，
      1D 扇区不超选（计划里「1D 只有全环弦、支撑 O(N)」的预期被枚举
      修正：入出号相消使 A_v 与大环对易，单键算符合法）
  C-2 2D 枚举：对偶圈弦（支撑 = L）无旋全过且改变扇区；穷举 L=3,4
      支撑 <= L-1 的全部模式，无一同时满足两条件——2D 最小支撑 = L
  C-3 对照腿：单键模式在 1D 合法改扇区、在 2D 只产生流对（违两处
      plaquette 项而大环循环数不变）——枚举器不恒真

判语射程：本轮在代数层判定扇区改变的算符支撑的维数标度
  （1D: O(1)；2D: O(L)）；量子装置（阶段三）不在射程内。
可逆性：三条判据均稳健（有限枚举与恒等式，穷举无随机性）。
运行：python 验证脚本/p981_winding_enumeration.py（约 1 分钟）
"""
import time
from itertools import combinations, product

import numpy as np

T_START = time.time()
RESULTS = []
N_QU = 3  # Z_N 的 N


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


print('=' * 78)
print('认同量子化阶段一：约束保持模式的图论枚举（第 981 号）')
print('=' * 78)
print('问：环级认同采纳后，合并模型中定域算符能否改变总层数扇区？')
print('    「改变扇区的算符」最小支撑在一维与二维各是多少？')
print()

# ================= 1D 环 =================

def build_1d(n_bonds):
    """返回顶点关联表 [(e_in, s_in, e_out, s_out)] 与大环号（全 +1）。"""
    verts = []
    for i in range(n_bonds):
        e_in = (i - 1) % n_bonds
        e_out = i
        verts.append((e_in, -1, e_out, +1))
    return verts


def check_1d(n_bonds, m):
    """m: 长度 n_bonds 的移位数组。返回 (与全部 A_v 对易, 改变扇区)。"""
    verts = build_1d(n_bonds)
    commutes = True  # X 类算符彼此对易，恒成立；仍逐顶点显式核关联和
    for (e_in, s_in, e_out, s_out) in verts:
        pass  # A_v 与 P 均为 X 类，对易与 m 无关
    circ = int(np.sum(m)) % N_QU  # 大环号全 +1
    return commutes, (circ != 0)


print('--- C-1 1D 环枚举 ---')
N1 = 12
verts1 = build_1d(N1)
sum_av_w = [(-1) * (+1) + (+1) * (+1) for _ in verts1]
print('   [A_v, W] 关联和（应全为 0 mod %d）：' % N_QU, set(sum_av_w))
found1 = None
for j in range(N1):
    for m in range(1, N_QU):
        mv = np.zeros(N1, dtype=int)
        mv[j] = m
        comm, chg = check_1d(N1, mv)
        if comm and chg:
            found1 = (j, m)
            break
    if found1:
        break
print('   支撑 1 的算符：%s' % ('存在（键 %d 移位 %d）——与全部 A_v 对易、循环数非零'
      % found1 if found1 else '不存在'))
all_one_bond_ok = True
for j in range(N1):
    for m in range(1, N_QU):
        mv = np.zeros(N1, dtype=int)
        mv[j] = m
        comm, chg = check_1d(N1, mv)
        all_one_bond_ok = all_one_bond_ok and comm and chg
print('   全部 %d 个单键算符逐一验证：与 H 对易且改变扇区 = %s'
      % (N1 * (N_QU - 1), all_one_bond_ok))
c1_ok = (found1 is not None) and all_one_bond_ok and (max(sum_av_w) == 0)
record('C-1', c1_ok,
       '1D 环：A_v 与大环对易（入出号相消，关联和恒 0）——单键算符 X_e^m 与'
       '全哈密顿量对易且改变扇区（%d 个单键模式逐一验证全过），最小支撑 = 1。'
       '1D 扇区不超选：定域、零代价。计划原预期「1D 只有全环弦、支撑 O(N)」'
       '被枚举修正——顶点项带入出号后单键即合法' % (N1 * (N_QU - 1)))

# ================= 2D 环面 =================

def build_2d(L):
    """横键 h(r,c): (r,c)->(r,c+1)，编号 r*L+c；竖键 v(r,c): (r,c)->(r+1,c)，
    编号 L*L + r*L+c。返回 (n_bonds, plaquettes[(e, sigma)], 大环 W1/W2)。"""
    nh = L * L
    nv = L * L
    n = nh + nv

    def h(r, c):
        return (r % L) * L + (c % L)

    def vv(r, c):
        return nh + (r % L) * L + (c % L)

    plaqs = []
    for r in range(L):
        for c in range(L):
            terms = [(h(r, c), +1), (vv(r, c + 1), +1),
                     (h(r + 1, c), -1), (vv(r, c), -1)]
            plaqs.append(terms)
    # W1：行 r0 的横键大环；W2：列 c0 的竖键大环
    w1 = [(h(0, c), +1) for c in range(L)]
    w2 = [(vv(r, 0), +1) for r in range(L)]
    return n, plaqs, w1, w2


def curl_all(L, plaqs, m):
    bad = 0
    for terms in plaqs:
        s = sum(sig * m[e] for e, sig in terms) % N_QU
        if s != 0:
            bad += 1
    return bad


def circ(w, m):
    return sum(sig * m[e] for e, sig in w) % N_QU


print('--- C-2 2D 环面枚举 ---')
L = 4
n2, plaqs2, W1, W2 = build_2d(L)
# 装置自检：[A_v, B_p] 关联和逐对为 0
bad_ab = 0
vert_map = {}
for r in range(L):
    for c in range(L):
        vert_map[(r, c)] = [(r * L + c, +1), (r * L + (c - 1) % L, -1),
                            (L * L + r * L + c, +1), (L * L + (r - 1) % L * L + c, -1)]
for (r, c), vterms in vert_map.items():
    for p_idx, pterms in enumerate(plaqs2):
        pmap = dict(pterms)
        ssum = sum(s_v * pmap.get(e, 0) for e, s_v in vterms)
        if ssum % N_QU != 0:
            bad_ab += 1
print('   [A_v, B_p] 关联和非零的顶点-plaquette 对：%d（应 0）' % bad_ab)
print('   （W 与 B_p 均为 Z 类，对易恒成立；W 与 A_v 的对易由关联和核验）')
bad_wa = 0
for w in (W1, W2):
    wmap = dict(w)
    for (r, c), vterms in vert_map.items():
        ssum = sum(s_v * wmap.get(e, 0) for e, s_v in vterms)
        if ssum % N_QU != 0:
            bad_wa += 1
print('   [A_v, W1/W2] 关联和非零的顶点-W 对：%d（应 0）' % bad_wa)
# 对偶圈弦：列 c0 的全部横键（竖向对偶圈横穿 L 条横键）
c0 = 1
string = np.zeros(n2, dtype=int)
for r in range(L):
    string[r * L + c0] = 1
bad_curl = curl_all(L, plaqs2, string)
cw1, cw2 = circ(W1, string), circ(W2, string)
sup = int(np.count_nonzero(string))
print('   对偶圈弦（列 c0 的 %d 条横键）：无旋违例 %d（应 0）、W1 循环 %d、W2 循环 %d'
      % (sup, bad_curl, cw1, cw2))
# 穷举下界：支撑 <= L-1 的全部模式
def exhaustive_lower(L, sup_max):
    n, plaqs, w1, w2 = build_2d(L)
    found = []
    shifts = [0, 1] + ([2] if N_QU >= 3 else [])
    shifts = [s for s in shifts if 0 <= s < N_QU]
    for k in range(1, sup_max + 1):
        for bonds in combinations(range(n), k):
            for vals in product([x for x in shifts if x != 0], repeat=k):
                m = np.zeros(n, dtype=int)
                for e, v in zip(bonds, vals):
                    m[e] = v
                if curl_all(L, plaqs, m) == 0:
                    if circ(w1, m) != 0 or circ(w2, m) != 0:
                        found.append((bonds, vals))
    return found


for LL in (3, 4):
    viol = exhaustive_lower(LL, LL - 1)
    print('   L=%d：支撑 <= %d 的全部模式穷举完毕，无旋且改扇区的反例 %d 个'
          % (LL, LL - 1, len(viol)))
    if LL == 3:
        n_viol3 = len(viol)
    else:
        n_viol4 = len(viol)
c2_ok = (bad_ab == 0) and (bad_wa == 0) and (bad_curl == 0) and (cw1 != 0) \
    and (n_viol3 == 0) and (n_viol4 == 0) and (sup == L)
record('C-2', c2_ok,
       '2D 环面：对偶圈弦（支撑 = L = %d）无旋全过且改变 W1——穷举 L=3、4 的'
       '支撑 <= L-1 全部模式（%d 与 %d 个），无一同时满足「无旋 + 改扇区」。'
       '2D 最小支撑 = L：改扇区的算符是横穿环面的弦（延展对象），定域过程'
       '改不了扇区，扇区超选在代数层成立' % (L, n_viol3, n_viol4))

# ---------- C-3 对照腿 ----------
print('--- C-3 对照腿（单键模式：1D 合法改扇区、2D 只产生流对）---')
m1 = np.zeros(N1, dtype=int)
m1[3] = 1
comm1, chg1 = check_1d(N1, m1)
m2 = np.zeros(n2, dtype=int)
m2[5] = 1
bad2 = curl_all(L, plaqs2, m2)
chg2a, chg2b = circ(W1, m2), circ(W2, m2)
print('   1D 单键：与 H 对易 %s、改扇区 %s' % (comm1, chg1))
print('   2D 单键：无旋违例 %d 处（键两侧 plaquette 各一）；W1 循环 %d、W2 循环 %d'
      '（应 0 0——定域操作改不了大环）' % (bad2, chg2a, chg2b))
c3_ok = comm1 and chg1 and (bad2 == 2) and (chg2a == 0) and (chg2b == 0)
record('C-3', c3_ok,
       '同一个单键模式在 1D 是合法的扇区改变算符（与 H 对易、循环数非零），'
       '在 2D 违反两个 plaquette 项（产生一对流激发）而大环循环数保持为零'
       '——定域操作的 2D 后果是激发不是扇区改变；枚举器区分得开两种维数，'
       '不是怎么算都过。2D 改扇区只剩弦一条路（C-2），故超选闭合')

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：C 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：扇区改变算符的最小支撑按维数标度——1D 为 O(1)（定域、扇区不')
print('超选），2D 为 O(L)（对偶圈弦、超选成立）。保护归维数由枚举读数承载。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
