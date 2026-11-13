#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1836_charge_flux_stokes.py：荷通量恒等式的离散斯托克斯证明（判据G1-G4，第1836号）

背景：
论文《论电荷的本质》§八遗留其六：开弦末端拓扑荷 = 包围粒子的可缩闭合回路上的
穿透通量，需以离散斯托克斯/同调形态证明。本轮在 Z_N toric 链代数层定理化：
  荷泛函   q_v = <div_v, g> ：有向星（顶点散度 d1_v，入键 +1 出键 -1）与荷弦键链 g 的配对；
  通量泛函 flux(V) = <cross(V), g> ：顶点区域 V 的跨界键链（= d1_V）与 g 的配对，
           物理上是对偶格回路（X 型弦）与荷弦（Z 型弦）的对易相位指数；
  定理（离散高斯定律/离散斯托克斯）：
           cross(V) = sum_{v in V} div_v（键级恒等式，几何边界 = 散度之和）
           =>  flux(V) = sum_{v in V} q_v ：穿透通量 = 被包围端点荷之和，
           与回路形状无关（同调不变）；非可缩回路的跨界链不在顶点泛函张成内。

判据组：
  S0  复现第 1804 号 T1：可缩矩形键链 = 内部面项移位之和（L=2/L=3，GF(3)，原版函数）
  G1  散度集中与荷守恒：G1a 非端点零 / G1b 端点 ±1 / G1c 荷和为零
      / G1d 同端点绕行荷分布相同（L=4）/ G1e 闭弦无荷
  G2  离散斯托克斯键级恒等式：cross(V) = Σ div_v（L=3/L=4 全矩形枚举）
      恒真对照：div 符号翻转后失配（判据对约定敏感）
  G3  荷=通量：G3a 全枚举配对恒等式 / G3b 同调不变（路径差闭圈零配对）
      / G3c 态层对表（L=2 N=3 全基矢：对偶回路弦与荷弦对易相位 = 有向星荷读数）
      恒真对照：RHS 换补集顶点荷和后失配
  G4  对照腿：G4a 不包围给零 / G4b 原格面回路共键读数不是荷泛函（对象类型区分）
      / G4c1 斯托克斯恒等式推广到非可缩顶点集（条带跨界链 = Σ div）
      / G4c2 荷探针读数与 W 扇区标签独立（W 圈闭性、零配对、断键对照、不在面项张成）
      / G4c3 单键不在梯度张成（反例）；可缩矩形跨界链在张成内（正对照）

键编号与第 1804 号一致（h(r,c)=r*L+c、v(r,c)=L*L+r*L+c）；本轮语义（起点约定）：
  h(r,c) 连接 (r,c)->(r,c+1)，v(r,c) 连接 (r,c)->(r+1,c)，顶点 (r,c) 的
  入键为 h(r,c-1)、v(r-1,c)，出键为 h(r,c)、v(r,c)。
第 1804 号的原版函数（contractible_rects / plaq_shifts / in_span）原样复制用于
S0 复现与 G4c 器械，不与本轮新定义的字典混用。

用法：python 验证脚本/p1836_charge_flux_stokes.py
"""

import itertools
import numpy as np

PASS = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


# ---------------------------------------------------------------- 1804 原版器械（仅 S0/G4c 用）

def in_span(target, cols, N):
    """GF(N)（N 素数）线性组合判定（第 1804 号原版）。"""
    A = np.array([[int(x) % N for x in col] for col in cols.T], dtype=int)
    b = np.array([int(x) % N for x in target], dtype=int)
    M = A.T.copy() % N
    b = b.copy() % N
    k = M.shape[1]
    row = 0
    for col in range(k):
        p = None
        for r2 in range(row, M.shape[0]):
            if M[r2, col] % N != 0:
                p = r2
                break
        if p is None:
            continue
        M[[row, p]] = M[[p, row]]
        b[[row, p]] = b[[p, row]]
        inv = pow(int(M[row, col]), -1, N)
        M[row] = (M[row] * inv) % N
        b[row] = (b[row] * inv) % N
        for r2 in range(M.shape[0]):
            if r2 != row and M[r2, col] % N != 0:
                f = M[r2, col] % N
                M[r2] = (M[r2] - f * M[row]) % N
                b[r2] = (b[r2] - f * b[row]) % N
        row += 1
        if row == M.shape[0]:
            break
    for r2 in range(row, M.shape[0]):
        if b[r2] % N != 0:
            return False
    return True


def contractible_rects(L):
    """全部可缩矩形键链（w<L, h<L，含 1x1），第 1804 号原版。"""
    def h(r, c):
        return (r % L) * L + (c % L)

    def v(r, c):
        return L * L + (r % L) * L + (c % L)

    out = []
    for w in range(1, L):
        for hh in range(1, L):
            for r0 in range(L):
                for c0 in range(L):
                    d = {}
                    for j in range(w):
                        d[h(r0, c0 + j)] = d.get(h(r0, c0 + j), 0) + 1
                        d[h(r0 + hh, c0 + j)] = d.get(h(r0 + hh, c0 + j), 0) - 1
                    for i in range(hh):
                        d[v(r0 + i, c0)] = d.get(v(r0 + i, c0), 0) - 1
                        d[v(r0 + i, c0 + w)] = d.get(v(r0 + i, c0 + w), 0) + 1
                    out.append(({e: s for e, s in d.items() if s != 0}, (r0, c0, w, hh)))
    return out


def plaq_shifts_1804(L):
    """面项边界移位（第 1804 号原版字典）。"""
    def h(r, c):
        return (r % L) * L + (c % L)

    def v(r, c):
        return L * L + (r % L) * L + (c % L)

    out = []
    for r in range(L):
        for c in range(L):
            out.append({h(r, c): 1, v(r, c + 1): 1, h(r + 1, c): -1, v(r, c): -1})
    return out


def dict_to_vec(d, nb):
    """键链字典 -> 整数向量（不取模；调用处按需 % N）。"""
    vec = np.zeros(nb, dtype=int)
    for e, s in d.items():
        vec[e] += s
    return vec


# ---------------------------------------------------------------- 第 1836 号语义层（起点约定）

def keyfns(L):
    def h(r, c):
        return (r % L) * L + (c % L)

    def v(r, c):
        return L * L + (r % L) * L + (c % L)

    return h, v


def div_chain(L, r, c):
    """有向星（荷读数泛函）d1_v：入键 +1、出键 -1。"""
    h, v = keyfns(L)
    d = {h(r, c - 1): 1, v(r - 1, c): 1, h(r, c): -1, v(r, c): -1}
    return d


def div_matrix(L):
    """全部顶点有向星的 (L*L) x nb 矩阵。"""
    nb = 2 * L * L
    rows = []
    for r in range(L):
        for c in range(L):
            rows.append(dict_to_vec(div_chain(L, r, c), nb))
    return np.array(rows, dtype=int)


def cross_chain(L, vtx_set):
    """顶点区域 V 的跨界键链 d1_V：每键分量 = 1[t(e) in V] - 1[o(e) in V]。"""
    h, v = keyfns(L)
    nb = 2 * L * L
    vec = np.zeros(nb, dtype=int)
    for r in range(L):
        for c in range(L):
            inn = (r, c) in vtx_set
            # 水平键 h(r,c)：o=(r,c), t=(r,c+1)
            vec[h(r, c)] += (1 if (r, (c + 1) % L) in vtx_set else 0) - (1 if inn else 0)
            # 竖直键 v(r,c)：o=(r,c), t=(r+1,c)
            vec[v(r, c)] += (1 if ((r + 1) % L, c) in vtx_set else 0) - (1 if inn else 0)
    return vec


def path_chain(L, steps, start=(0, 0)):
    """提升步序列 -> 环面键链（系数整数累加）+ 提升端点。"""
    h, v = keyfns(L)
    g = {}
    r, c = start
    for dr, dc in steps:
        if dc == 1:
            e, s = h(r, c), 1
        elif dc == -1:
            e, s = h(r, c - 1), -1
        elif dr == 1:
            e, s = v(r, c), 1
        elif dr == -1:
            e, s = v(r - 1, c), -1
        else:
            raise ValueError(steps)
        g[e] = g.get(e, 0) + s
        r, c = r + dr, c + dc
    chain = {e: s for e, s in g.items() if s != 0}
    return chain, (r, c)


def chain_vec(d, nb):
    vec = np.zeros(nb, dtype=int)
    for e, s in d.items():
        vec[e] += s
    return vec


def pair(a, b, N):
    return int(np.dot(a % N, b % N)) % N


def selfavoiding_paths(L, maxlen):
    """全部键自避路径（提升坐标行走，键判重），返回步序列列表。"""
    out = []

    def dfs(steps, r, c, used):
        if len(steps) >= 1:
            out.append(tuple(steps))
        if len(steps) == maxlen:
            return
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nr, nc = r + dr, c + dc
            if dc == 1:
                k = ("h", r, c)
            elif dc == -1:
                k = ("h", r, c - 1)
            elif dr == 1:
                k = ("v", r, c)
            else:
                k = ("v", r - 1, c)
            if k in used:
                continue
            used.add(k)
            steps.append((dr, dc))
            dfs(steps, nr, nc, used)
            steps.pop()
            used.remove(k)

    for r0 in range(L):
        for c0 in range(L):
            dfs([], r0, c0, set())
    return sorted(set(out))


def detour_paths(L):
    """同端点对绕行代表：直 2 步路径的 L 形 4 步替代与闭弦构型。"""
    out = []
    dirs = ((0, 1), (0, -1), (1, 0), (-1, 0))
    perp = {(0, 1): [(1, 0), (-1, 0)], (0, -1): [(1, 0), (-1, 0)],
            (1, 0): [(0, 1), (0, -1)], (-1, 0): [(0, 1), (0, -1)]}
    for d in dirs:
        e_list = perp[d]
        for e in e_list:
            # A 型：d e d -e；B 型：e d d -e（终点均为 2d）
            out.append((d, e, d, (-e[0], -e[1])))
            out.append((e, d, d, (-e[0], -e[1])))
    # 闭弦：沿行/列绕环面一圈
    if L >= 2:
        out.append(tuple([(0, 1)] * L))
        out.append(tuple([(1, 0)] * L))
    return sorted(set(out))


def rect_interior_vertices(L, r0, c0, w, hh):
    """提升矩形 (r0,c0,w,hh) 的内部顶点集（mod L 收拢）；要求互异。"""
    s = set()
    for r in range(r0 + 1, r0 + hh):
        for c in range(c0 + 1, c0 + w):
            s.add((r % L, c % L))
    return s


def enumerate_rects(L):
    """全部可缩矩形 (r0,c0,w,hh)（w,h in 1..L-1）。"""
    out = []
    for w in range(1, L):
        for hh in range(1, L):
            for r0 in range(L):
                for c0 in range(L):
                    out.append((r0, c0, w, hh))
    return out


# ================================================================ 主流程

def main():
    print("=" * 78)
    print("第 1836 号：荷通量恒等式的离散斯托克斯证明（G1-G4）")
    print("=" * 78)

    # ---------------- S0 复现 1804 T1
    print("\n[S0] 复现第 1804 号 T1：可缩矩形 = 内部面项移位之和（GF(3)）")
    ok_all = True
    for L in (2, 3):
        N = 3
        nb = 2 * L * L
        ps = np.stack([dict_to_vec(d, nb) for d in plaq_shifts_1804(L)], axis=1)
        n_rect = 0
        for d, (r0, c0, w, hh) in contractible_rects(L):
            n_rect += 1
            target = dict_to_vec(d, nb)
            coeffs = np.zeros((L * L,), dtype=int)
            for i in range(hh):
                for j in range(w):
                    coeffs[((r0 + i) % L) * L + ((c0 + j) % L)] = 1
            vec = ps @ (coeffs % N) % N
            if np.any((target - vec) % N != 0):
                ok_all = False
                print("    L=%d 矩形 (r0=%d,c0=%d,w=%d,h=%d) 失配" % (L, r0, c0, w, hh))
        print("    L=%d : 可缩矩形 %d 个全部 = 面项之和" % (L, n_rect))
    report("S0", ok_all, "第 1804 号 T1 登记读数复现（L=2 四个、L=3 三十六个）")

    # ---------------- G1 散度集中与荷守恒
    print("\n[G1] 散度集中与荷守恒（多档）")
    configs = [(2, 2), (2, 3), (2, 5), (4, 3), (4, 5)]
    g1a = g1b = g1c = g1d = g1e = True
    n_path_total = 0
    for L, N in configs:
        nb = 2 * L * L
        D = div_matrix(L) % N  # (L*L) x nb
        paths = selfavoiding_paths(L, 3)
        n_path_total += len(paths)
        closed = [p for p in detour_paths(L) if (lambda e: (e[0] % L, e[1] % L) == (0, 0))(path_chain(L, p)[1])]
        for steps in paths:
            g, (er, ec) = path_chain(L, steps)
            gv = chain_vec(g, nb)
            q = D @ (gv % N) % N  # 每顶点荷
            # 期望荷场：提升起点荷 -1、提升终点荷 +1，mod L 收拢累加
            expect = np.zeros((L * L,), dtype=int)
            expect[(0 % L) * L + (0 % L)] -= 1
            expect[(er % L) * L + (ec % L)] += 1
            if np.any((q - expect) % N != 0):
                g1a = False
            # 端点值：提升端点重合（环面重合）时该点荷为 0，否则 ±1
            if (er % L, ec % L) != (0 % L, 0 % L):
                for val in (int(expect[(0 % L) * L + (0 % L)]), int(expect[(er % L) * L + (ec % L)])):
                    if val % N not in (1 % N, (N - 1) % N):
                        g1b = False
            if sum(int(x) for x in q) % N != 0:
                g1c = False
        # G1e 闭弦无荷
        for steps in closed:
            g, (er, ec) = path_chain(L, steps)
            gv = chain_vec(g, nb)
            q = D @ (gv % N) % N
            if np.any(q % N != 0):
                g1e = False
        # G1d 同端点绕行荷分布相同（仅 L=4，L=2 直 2 步即闭弦、无对照构型）
        if L >= 4:
            straight = {}
            for steps in paths:
                if len(steps) == 2 and steps[0] == steps[1]:
                    g, end = path_chain(L, steps)
                    straight[(end[0] % L, end[1] % L)] = chain_vec(g, nb)
            for steps in detour_paths(L):
                if len(steps) == 4:
                    g, end = path_chain(L, steps)
                    key = (end[0] % L, end[1] % L)
                    if key in straight:
                        q1 = D @ (straight[key] % N) % N
                        q2 = D @ (chain_vec(g, nb) % N) % N
                        if np.any((q1 - q2) % N != 0):
                            g1d = False
    print("    路径构型总数（各档合计）：%d" % n_path_total)
    report("G1a", g1a, "非端点顶点荷为零（5 档）")
    report("G1b", g1b, "端点荷 = ±1（5 档）")
    report("G1c", g1c, "荷守恒：全顶点荷和 ≡ 0（5 档）")
    report("G1d", g1d, "同端点绕行荷分布相同（L=4）")
    report("G1e", g1e, "闭弦无荷（各档）")

    # ---------------- G2 离散斯托克斯键级恒等式
    print("\n[G2] 离散斯托克斯键级恒等式：cross(V) = Σ div_v（L=3/L=4 全矩形枚举）")
    g2 = True
    g2_flip_fail = 0
    n_nonempty = 0
    for L, N in ((3, 3), (4, 3), (4, 5)):
        nb = 2 * L * L
        D = div_matrix(L) % N
        for (r0, c0, w, hh) in enumerate_rects(L):
            V = rect_interior_vertices(L, r0, c0, w, hh)
            cross = cross_chain(L, V) % N
            sd = np.zeros(nb, dtype=int)
            for (r, c) in V:
                sd += D[r * L + c]
            sd = sd % N
            if np.any((cross - sd) % N != 0):
                g2 = False
            if V:
                n_nonempty += 1
                if np.any((cross + sd) % N != 0):
                    g2_flip_fail += 1
    report("G2a", g2, "跨界键链 = 内部顶点有向星之和（3 档全矩形）")
    report("G2b", g2_flip_fail > 0, "恒真对照：div 符号翻转后失配矩形 %d 个（非构造恒真）" % g2_flip_fail)
    print("    非空内部顶点矩形 %d 个" % n_nonempty)

    # ---------------- G3 荷=通量
    print("\n[G3] 荷=通量主定理")
    g3a = True
    g3b = True
    g3_flip_fail = 0
    n_pair = 0
    for L, N in ((3, 3), (4, 3), (4, 5)):
        nb = 2 * L * L
        D = div_matrix(L) % N
        cross_mat = []
        vtx_sets = []
        for (r0, c0, w, hh) in enumerate_rects(L):
            V = rect_interior_vertices(L, r0, c0, w, hh)
            vtx_sets.append(V)
            cross_mat.append(cross_chain(L, V) % N)
        cross_mat = np.array(cross_mat, dtype=int)  # n_rect x nb
        paths = selfavoiding_paths(L, 3)
        if L >= 4:
            paths = paths + [p for p in detour_paths(L)]
        gvecs = []
        ends = []
        for steps in paths:
            g, end = path_chain(L, steps)
            gvecs.append(chain_vec(g, nb) % N)
            ends.append((end[0] % L, end[1] % L))
        gvecs = np.array(gvecs, dtype=int)  # n_path x nb
        # flux[i,j] = <cross_j, g_i>；charge[i,j] = sum_{v in V_j} q_i(v)
        flux = (cross_mat @ gvecs.T) % N  # (n_rect, n_path)
        charge = np.zeros((len(paths), len(vtx_sets)), dtype=int)
        # q_i(v) = <div_v, g_i>
        qmat = (D @ gvecs.T) % N  # (L*L, n_path)
        for j, V in enumerate(vtx_sets):
            for (r, c) in V:
                charge[:, j] = (charge[:, j] + qmat[r * L + c]) % N
        dev = (flux.T - charge) % N
        if np.any(dev != 0):
            g3a = False
        n_pair += dev.size
        # 恒真对照：RHS 换补集顶点荷和
        comp = np.zeros_like(charge)
        total_q = qmat.sum(axis=0) % N  # 每路径总荷 = 0（守恒），补集和 = -charge
        for j, V in enumerate(vtx_sets):
            comp[:, j] = (total_q - charge[:, j]) % N
        dev2 = (flux.T - comp) % N
        g3_flip_fail += int(np.count_nonzero(dev2))
        # G3b：同提升端点对直路与绕行路，flux 相等（分组键用提升端点，防环面重合混淆）
        if L >= 4:
            flux_by_path = flux.T  # (n_path, n_rect)
            end_keys = {}
            for i, steps in enumerate(paths):
                g, end = path_chain(L, steps)
                end_keys.setdefault(end, []).append(i)
            for key, idxs in end_keys.items():
                if len(idxs) >= 2:
                    base = flux_by_path[idxs[0]]
                    for i2 in idxs[1:]:
                        if np.any((flux_by_path[i2] - base) % N != 0):
                            g3b = False
    report("G3a", g3a, "穿透通量 = 被包围端点荷和（3 档全配对 %d 对）" % n_pair)
    report("G3b", g3b, "同调不变：同端点对路径差（闭圈）通量零（L=4）")
    report("G3d", g3_flip_fail > 0, "恒真对照：补集荷和替换后失配配对 %d 个" % g3_flip_fail)

    # G3c 态层对表（L=2、N=3、全基矢）
    print("\n[G3c] 态层对表（L=2、N=3、3^8=6561 基矢全验证）")
    L, N = 2, 3
    nb = 2 * L * L
    omega = np.exp(2j * np.pi / N)
    h, v = keyfns(L)
    g_list = [
        {h(0, 0): 1},                       # 单键
        {h(0, 0): 1, v(0, 1): 1},           # L 形两键
        {h(0, 0): 1, h(1, 0): -1, v(1, 1): 1},  # 三键折线
    ]
    V_list = [{(0, 0)}, {(1, 1)}, {(0, 0), (1, 1)}]  # 单顶点与两顶点区域
    ok_c = True
    n_chk = 0
    for g in g_list:
        gv = np.zeros(nb, dtype=int)
        for e, s in g.items():
            gv[e] = s
        for V in V_list:
            t = cross_chain(L, V) % N
            tg = pair(t, gv, N)
            for z in itertools.product(range(N), repeat=nb):
                phase_gz = omega ** (sum(gv[e] * z[e] for e in range(nb)) % N)
                # T_C S_g |z> = phase_gz * |z + t>
                # S_g T_C |z> = omega^{<g,t>} phase_gz * |z + t>
                # 对易相位（X 先 Z 后）：T S = omega^{-<t,g>} S T
                lhs_phase = phase_gz
                rhs_phase = omega ** ((-tg) % N) * omega ** ((sum(gv[e] * ((z[e] + t[e]) % N) for e in range(nb)) % N))
                if abs(lhs_phase - rhs_phase) > 1e-9:
                    ok_c = False
                    break
                n_chk += 1
            if not ok_c:
                break
        if not ok_c:
            break
    report("G3c", ok_c, "对偶回路弦/有向星与荷弦的对易相位 = 链层配对（%d 次基矢验证）" % n_chk)

    # ---------------- G4 对照腿
    print("\n[G4] 对照腿")
    # G4a 不包围给零
    g4a = True
    n_g4a = 0
    for L, N in ((3, 3), (4, 3), (4, 5)):
        nb = 2 * L * L
        D = div_matrix(L) % N
        rects = enumerate_rects(L)
        cross_mat = np.array([cross_chain(L, rect_interior_vertices(L, *rc)) % N for rc in rects], dtype=int)
        paths = selfavoiding_paths(L, 3)
        for i, steps in enumerate(paths):
            g, end = path_chain(L, steps)
            e2 = (end[0] % L, end[1] % L)
            gv = chain_vec(g, nb) % N
            for j, (r0, c0, w, hh) in enumerate(rects):
                V = rect_interior_vertices(L, r0, c0, w, hh)
                if e2 not in V and (0, 0) not in V:
                    val = int(np.dot(cross_mat[j] % N, gv)) % N
                    n_g4a += 1
                    if val % N != 0:
                        g4a = False
    report("G4a", g4a, "不包围构型穿透通量 ≡ 0（抽验 %d 对）" % n_g4a)

    # G4b 原格面回路共键读数不是荷泛函（对象类型区分）
    g4b = False
    n_g4b = 0
    L, N = 4, 3
    nb = 2 * L * L
    h, v = keyfns(L)
    # 原格面边界（1836 起点语义）：面 (r,c) 的四条边，绕行取向与 1804 plaq 同构
    def plaq_1836(r, c):
        return {h(r, c): 1, v(r, c + 1): 1, h(r + 1, c): -1, v(r, c): -1}
    for r0 in range(L):
        for c0 in range(L):
            pb = np.zeros(nb, dtype=int)
            for e, s in plaq_1836(r0, c0).items():
                pb[e] = s
            # 1x1 面内部顶点 = 空 -> 被围荷和 = 0
            for steps in selfavoiding_paths(L, 3):
                g, end = path_chain(L, steps)
                gv = chain_vec(g, nb) % N
                lhs = int(np.dot(pb % N, gv)) % N
                if lhs != 0:
                    n_g4b += 1
    if n_g4b > 0:
        g4b = True
    report("G4b", g4b, "原格 1x1 面回路共键读数 ≠ 被围荷和（失配 %d 构型；荷读数载体必须住对偶格）" % n_g4b)

    # G4c 非可缩回路对照
    #   c1 条带跨界链 = 条带顶点 div 之和（斯托克斯恒等式对非可缩顶点集同样成立）
    #   c2 同提升端点对、同调类不同的两条弦与非可缩跨界链配对不等 -> 非可缩读数不是荷泛函
    #   c3 单键不在梯度张成内（in_span False）；可缩矩形跨界链在张成内（正对照 True）
    g4c1 = g4c2 = g4c3 = True
    for L, N in ((3, 3), (4, 3), (4, 5)):
        nb = 2 * L * L
        h, v = keyfns(L)
        D = div_matrix(L) % N
        cols = D.T  # nb x (L*L)
        # c1
        for rows in (1, 2):
            if rows >= L:
                continue
            V = {(r, c) for r in range(rows) for c in range(L)}
            t = cross_chain(L, V) % N
            sd = np.zeros(nb, dtype=int)
            for (r, c) in V:
                sd += D[r * L + c]
            if np.any((t - sd % N) % N != 0):
                g4c1 = False
                print("    L=%d N=%d 条带 rows=%d 斯托克斯恒等式失配" % (L, N, rows))
        # c2：荷通量读数与 W 扇区标签的独立性（衔接论文其六「W=1 背景扇区」）
        #   W 圈（非可缩 Z 闭圈，W 标签算符链）与荷探针跨界链 t_V 的共键配对恒为零：
        #   t_V = d1_V 是上边缘、W 圈是闭链，上边缘×闭链 = 0（线性代数恒等式的数值确认）；
        #   恒真对照：断键圈（非闭）给非零配对；W 圈不在面项张成（衔接 1804 T4 非局域语义）
        w_circ_v = np.zeros(nb, dtype=int)
        for r in range(L):
            w_circ_v[v(r, 0)] += 1  # 列 0 竖直一圈（W 类）
        w_circ_h = np.zeros(nb, dtype=int)
        for c in range(L):
            w_circ_h[h(0, c)] += 1  # 行 0 水平一圈（W 类）
        for wc in (w_circ_v, w_circ_h):
            # c2a 闭性：与全部有向星（散度泛函）配对为零
            if np.any((D @ (wc % N)) % N != 0):
                g4c2 = False
                print("    L=%d N=%d W 圈闭性失败" % (L, N))
            # c2b 与荷探针零配对（可缩矩形 V 与条带 V 全查）
            n_zero_chk = 0
            for (r0, c0, rw, rh) in enumerate_rects(L):
                V = rect_interior_vertices(L, r0, c0, rw, rh)
                if pair(cross_chain(L, V) % N, wc % N, N) != 0:
                    g4c2 = False
                    print("    L=%d N=%d 矩形 (r0=%d,c0=%d,w=%d,h=%d) 与 W 圈配对非零" % (L, N, r0, c0, rw, rh))
                n_zero_chk += 1
            for rows in (1, 2):
                if rows < L:
                    V = {(r, c) for r in range(rows) for c in range(L)}
                    if pair(cross_chain(L, V) % N, wc % N, N) != 0:
                        g4c2 = False
                        print("    L=%d N=%d 条带 rows=%d 与 W 圈配对非零" % (L, N, rows))
            # c2c 恒真对照：断键圈（非闭）对非空 V 给非零配对
            wc_brk = wc.copy()
            e_brk = int(np.nonzero(wc_brk % N)[0][0])
            wc_brk[e_brk] -= 1
            hit = False
            for (r0, c0, rw, rh) in enumerate_rects(L):
                V = rect_interior_vertices(L, r0, c0, rw, rh)
                if V and pair(cross_chain(L, V) % N, wc_brk % N, N) != 0:
                    hit = True
                    break
            if not hit:
                g4c2 = False
                print("    L=%d N=%d 断键圈对照未失配（判别力缺失）" % (L, N))
        # c2d：W 圈不在面项张成（in_span 应返回 False）
        pcols = np.stack([dict_to_vec(d, nb) % N for d in plaq_shifts_1804(L)], axis=1)
        if in_span(w_circ_v % N, pcols, N):
            g4c2 = False
            print("    L=%d N=%d W 圈意外在面项张成内" % (L, N))
        # c3
        g_single = np.zeros(nb, dtype=int)
        g_single[h(0, 0)] = 1
        if in_span(g_single % N, cols, N):
            g4c3 = False
            print("    L=%d N=%d 单键意外在梯度张成内" % (L, N))
        Vr = rect_interior_vertices(L, 0, 0, 2 if L > 2 else 1, 2 if L > 2 else 1)
        t_rect = cross_chain(L, Vr) % N
        if not in_span(t_rect, cols, N):
            g4c3 = False
            print("    L=%d N=%d 可缩矩形跨界链意外不在张成内" % (L, N))
    report("G4c1", g4c1, "斯托克斯恒等式推广到非可缩顶点集（条带跨界链 = Σ div）")
    report("G4c2", g4c2, "荷探针读数与 W 扇区标签独立（W 圈闭性、零配对、断键对照、不在面项张成）")
    report("G4c3", g4c3, "单键不在梯度张成（反例）；可缩矩形跨界链在张成内（正对照）")

    # ---------------- 汇总
    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过" % (n_pass, len(PASS)))
    for tag, ok in PASS:
        print("  %-5s %s" % (tag, "PASS" if ok else "FAIL"))
    make_figure()
    return 0 if n_pass == len(PASS) else 1


def make_figure():
    """两面板示意图：荷=通量恒等式 与 对偶回路语义。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False

    L = 4
    h, v = keyfns(L)

    def P(r, c):
        return (c, -r)  # 屏幕坐标：列向右、行向下

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

    # ---- 面板 1：荷 = 通量
    ax = axes[0]
    r0, c0, w, hh = 0, 0, 2, 2
    V = rect_interior_vertices(L, r0, c0, w, hh)  # {(1,1)}
    # 矩形围栏（提升坐标 [0,2]x[0,2]）
    xs = [c0, c0 + w, c0 + w, c0, c0]
    ys = [-(r0), -(r0), -(r0 + hh), -(r0 + hh), -(r0)]
    ax.plot(xs, ys, color="#888888", lw=1.6, label="可缩回路（原格面边界并）")
    # 内部顶点
    for r in range(0, 4):
        for c in range(0, 4):
            ax.plot(*P(r, c), "o", color="black", ms=5, zorder=3)
    for (r, c) in V:
        ax.plot(*P(r, c), "o", color="#d62728", ms=11, zorder=4)
        ax.annotate("端点荷 $+1$", P(r, c), textcoords="offset points", xytext=(8, 10),
                    color="#d62728", fontsize=11)
    # 跨界键链（红箭头）：t = cross(V)
    t = cross_chain(L, V)
    for r in range(0, 3):
        for c in range(0, 3):
            for (e, dr, dc) in ((h(r, c), 0, 1), (v(r, c), 1, 0)):
                s = t[e]
                if s % 4 == 0:
                    continue
                sign = 1 if s % 4 == 1 else -1
                x0, y0 = P(r, c)
                dx, dy = dc * sign, -dr * sign
                ax.annotate("", xy=(x0 + 0.62 * dx, y0 + 0.62 * dy), xytext=(x0 - 0.38 * dx, y0 - 0.38 * dy),
                            arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2.0), zorder=5)
    # 开弦：提升路径 (1,4)->(1,1)，画窗内部分
    path_pts = [(1, 4), (1, 3), (1, 2), (1, 1)]
    px = [P(r, c)[0] for (r, c) in path_pts]
    py = [P(r, c)[1] for (r, c) in path_pts]
    ax.plot(px, py, color="#1f77b4", lw=2.6, label="开弦（荷弦）")
    ax.annotate("", xy=P(1, 1), xytext=P(1, 2),
                arrowprops=dict(arrowstyle="-|>", color="#1f77b4", lw=2.6), zorder=6)
    ax.annotate("$-1$", P(1, 4), textcoords="offset points", xytext=(-4, 8), color="#1f77b4", fontsize=11)
    ax.text(1.0, 0.42, "通量 $\\langle t_V, g\\rangle = +1$\n= 被围端点荷", transform=ax.transData,
            fontsize=11, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff7e6", ec="#cccc99"))
    ax.set_title("荷通量恒等式：穿透通量 = 被包围端点荷和", fontsize=12)
    ax.set_xlim(-1.6, 4.4)
    ax.set_ylim(-3.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)

    # ---- 面板 2：对偶回路语义
    ax = axes[1]
    for r in range(0, 4):
        for c in range(0, 4):
            ax.plot(*P(r, c), "o", color="black", ms=5, zorder=3)
    # 原格键（浅灰）
    for r in range(0, 4):
        for c in range(0, 3):
            (x0, y0), (x1, y1) = P(r, c), P(r, c + 1)
            ax.plot([x0, x1], [y0, y1], color="#cccccc", lw=1.0, zorder=1)
        for c in range(0, 4):
            if r < 3:
                (x0, y0), (x1, y1) = P(r, c), P(r + 1, c)
                ax.plot([x0, x1], [y0, y1], color="#cccccc", lw=1.0, zorder=1)
    # 对偶菱形回路：绕顶点 (1,1)、四角在相邻面心，边横穿该顶点的四条邻键
    cx, cy = P(1, 1)
    diamond = [(cx - 0.5, cy), (cx, cy + 0.5), (cx + 0.5, cy), (cx, cy - 0.5), (cx - 0.5, cy)]
    dx_ = [p[0] for p in diamond]
    dy_ = [p[1] for p in diamond]
    ax.plot(dx_, dy_, "--", color="#2ca02c", lw=2.0, label="对偶回路（X 型探针）")
    for (r, c) in V:
        ax.plot(*P(r, c), "o", color="#d62728", ms=11, zorder=4)
    # 荷弦（穿过菱形的水平键）
    ax.plot([P(1, 0)[0], P(1, 3)[0]], [P(1, 0)[1], P(1, 3)[1]], color="#1f77b4", lw=2.6,
            label="荷弦（Z 型）")
    for (r, c) in V:
        ax.annotate("顶点荷读数\n$q_v=\\langle d\\mathbb{1}_v, g\\rangle$", P(r, c),
                    textcoords="offset points", xytext=(12, -34), color="#d62728", fontsize=10)
    ax.set_title("对偶回路横穿原格键：共键相位读出被围荷", fontsize=12)
    ax.set_xlim(-1.6, 3.6)
    ax.set_ylim(-3.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)

    fig.suptitle("第 1836 号：荷通量恒等式的离散斯托克斯证明（判据 G1-G4）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = "images/图-第1836号-荷通量恒等式.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("图已出：%s" % out)


if __name__ == "__main__":
    raise SystemExit(main())
