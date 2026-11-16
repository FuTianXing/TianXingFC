#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1845_gauge_redundancy.py：规范冗余的链代数核对（判据G1至G4，第1845号）

背景：
论文《论电荷的本质》§5.5 的推论链条为「先验纠缠（本体）生环拓扑类（电荷），
环拓扑类生描述冗余（规范对称性），描述冗余即校准动力学」，§八其四把
「从先验纠缠构造 U(1) 冗余的端到端推导」登记为遗留。本轮把链条中段
（拓扑类→描述冗余）在链代数层精确化并核对：
  冗余的离散形态一：顶点相位重设 g -> g + dφ（绝对相位不可观测）；
  冗余的离散形态二：闭合回路代表在同调类内的选择（相位差只依赖同调类）。
命题：闭合回路绕数 W(C) = <C,g> 在相位重设下不变（C 闭 ⇒ <C,dφ> = 0，离散斯托克斯），
      且只依赖 C 的同调类；端点荷 q_v = <d1_v,g> 不做此不变性（属对偶侧读数），
      但荷通量恒等式 <t_V,g> = sum_{v in V} q_v 在重拨下形式不变（两边同步改变）。

判据组：
  G1  绕数在顶点相位重设下不变（全闭链枚举：可缩矩形边 + 两条非可缩圈，多档随机 φ）
  G1b 恒真对照：非梯度随机链使绕数改变（判据不平凡）
  G2  端点荷不做此不变性（改变的顶点比例 > 0；对象区分，非缺陷）
  G3  荷通量恒等式在重拨下形式不变（两边同步改变，差为零）

键编号与起点语义同第 1836 号（h(r,c)=r*L+c、v(r,c)=L*L+r*L+c；
h 连接 (r,c)->(r,c+1)、v 连接 (r,c)->(r+1,c)）。

用法：python 验证脚本/p1845_gauge_redundancy.py
"""

import numpy as np

PASS = []


def report(tag, ok, msg=""):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def keyfns(L):
    def h(r, c):
        return (r % L) * L + (c % L)

    def v(r, c):
        return L * L + (r % L) * L + (c % L)

    return h, v


def d_phi(L, phi, N):
    """顶点相位 phi -> 键链 dφ（梯度）：dφ[h(r,c)]=phi[r,c+1]-phi[r,c] 等。"""
    h, v = keyfns(L)
    nb = 2 * L * L
    out = np.zeros(nb, dtype=int)
    for r in range(L):
        for c in range(L):
            out[h(r, c)] = int(phi[((r) % L) * L + (c + 1) % L]) - int(phi[r * L + c])
            out[v(r, c)] = int(phi[((r + 1) % L) * L + c]) - int(phi[r * L + c])
    return out % N


def closed_chains(L):
    """全部闭链（键链向量 + 名称）：可缩矩形边界 + 两条非可缩圈。"""
    h, v = keyfns(L)
    nb = 2 * L * L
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
                    vec = np.zeros(nb, dtype=int)
                    for e, s in d.items():
                        vec[e] += s
                    out.append(("rect(%d,%d,%d,%d)" % (r0, c0, w, hh), vec))
    w1 = np.zeros(nb, dtype=int)
    w2 = np.zeros(nb, dtype=int)
    for c in range(L):
        w1[h(0, c)] += 1
    for r in range(L):
        w2[v(r, 0)] += 1
    out.append(("W_h", w1))
    out.append(("W_v", w2))
    return out


def div_star(L, r, c):
    """有向星（第 1836 号）：入键 +1、出键 -1。"""
    h, v = keyfns(L)
    return {h(r, c - 1): 1, v(r - 1, c): 1, h(r, c): -1, v(r, c): -1}


def cross_chain(L, vtx_set):
    """顶点区域 V 的跨界键链 d1_V（第 1836 号）。"""
    h, v = keyfns(L)
    nb = 2 * L * L
    vec = np.zeros(nb, dtype=int)
    for r in range(L):
        for c in range(L):
            inn = (r, c) in vtx_set
            vec[h(r, c)] += (1 if (r, (c + 1) % L) in vtx_set else 0) - (1 if inn else 0)
            vec[v(r, c)] += (1 if ((r + 1) % L, c) in vtx_set else 0) - (1 if inn else 0)
    return vec


def rect_interior(L, r0, c0, w, hh):
    return {(r % L, c % L) for r in range(r0 + 1, r0 + hh) for c in range(c0 + 1, c0 + w)}


def rand_chain(L, rng, scale=2):
    nb = 2 * L * L
    return rng.integers(-scale, scale + 1, nb)


def main():
    print("=" * 78)
    print("第 1845 号：规范冗余的链代数核对（G1-G3）")
    print("=" * 78)

    g1 = g1b = g2 = g3 = True
    n_closed = 0
    n_phi = 0
    n_changed_frac = []
    n_identity_pairs = 0
    configs = [(4, 3, 200), (3, 5, 200), (4, 2, 100)]
    for L, N, trials in configs:
        h, v = keyfns(L)
        nb = 2 * L * L
        chains = closed_chains(L)
        n_closed = max(n_closed, len(chains))
        rng = np.random.default_rng(1845 + L * 10 + N)
        for t in range(trials):
            g = rand_chain(L, rng)
            phi = rng.integers(0, N, L * L)
            dphi = d_phi(L, phi, N)
            gp = (g + dphi) % N
            n_phi += 1
            # G1：全部闭链上绕数不变
            for name, C in chains:
                w0 = int(np.dot(C, g)) % N
                w1 = int(np.dot(C, gp)) % N
                if w0 != w1:
                    g1 = False
                    print("    L=%d N=%d %s 绕数改变 %d->%d" % (L, N, name, w0, w1))
            # G1b 恒真对照：非梯度链使某个闭链绕数改变
            psi = rand_chain(L, rng, scale=N - 1)
            gp_bad = (g + psi) % N
            hit = False
            for name, C in chains:
                if (int(np.dot(C, g)) - int(np.dot(C, gp_bad))) % N != 0:
                    hit = True
                    break
            if not hit:
                g1b = False
            # G2：端点荷改变（对象区分）
            changed = 0
            for r in range(L):
                for c in range(L):
                    d = div_star(L, r, c)
                    q0 = sum(s * int(g[e]) for e, s in d.items()) % N
                    q1 = sum(s * int(gp[e]) for e, s in d.items()) % N
                    if q0 != q1:
                        changed += 1
            n_changed_frac.append(changed / (L * L))
            if changed == 0:
                g2 = False
            # G3：荷通量恒等式在重拨下形式不变（两边同步）
            for w_, hh_ in ((1, 1), (2, 1), (2, 2), (1, 2)):
                if w_ >= L or hh_ >= L:
                    continue
                for r0 in range(L):
                    for c0 in range(L):
                        V = rect_interior(L, r0, c0, w_, hh_)
                        tV = cross_chain(L, V) % N
                        lhs0 = int(np.dot(tV, g)) % N
                        rhs0 = 0
                        for (r, c) in V:
                            d = div_star(L, r, c)
                            rhs0 = (rhs0 + sum(s * int(g[e]) for e, s in d.items())) % N
                        lhs1 = int(np.dot(tV, gp)) % N
                        rhs1 = 0
                        for (r, c) in V:
                            d = div_star(L, r, c)
                            rhs1 = (rhs1 + sum(s * int(gp[e]) for e, s in d.items())) % N
                        n_identity_pairs += 1
                        if not (lhs0 == rhs0 and lhs1 == rhs1):
                            g3 = False
    print("    闭链数（最大档）：%d；随机重设次数：%d" % (n_closed, n_phi))
    report("G1", g1, "绕数在顶点相位重设下不变（全闭链枚举，3 档 %d 次重设）" % n_phi)
    report("G1b", g1b, "恒真对照：非梯度链使绕数改变（判据不平凡）")
    report("G2", g2, "端点荷不做此不变性（平均改变顶点比例 %.2f；对象区分非缺陷）"
           % (sum(n_changed_frac) / len(n_changed_frac)))
    report("G3", g3, "荷通量恒等式在重拨下形式不变（%d 组配对两边同步）" % n_identity_pairs)

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok in PASS if ok)
    print("汇总：%d/%d 过" % (n_pass, len(PASS)))
    for tag, ok in PASS:
        print("  %-4s %s" % (tag, "PASS" if ok else "FAIL"))
    return 0 if n_pass == len(PASS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
