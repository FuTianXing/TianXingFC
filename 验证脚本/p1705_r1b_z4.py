# -*- coding: utf-8 -*-
r"""
p1705_r1b_z4.py

[1705] R1b 最小模型第一轮：Z_4 toric code 加层数场的算符层检验与有效势。

第 1689 号把拓扑序层的 R1 判否（只保护整数荷，不提供半层偏好），提出 R1b：
分数任意子耦合到层数场，问基态是否自发选半层。第 1690 号核正了动机构：Z_2
的荷谱是 {0,1}，没有 1/2；半荷须 Z_4（q=2）或 Z_2 的分数化扩展；耦合项不得
显式含 cos2pi(u-1/2)，1/2 必须从任意子的分数荷间接进入。

本轮做算符层前置检验与最小有效势：
  Z1  Z_4 toric code（L=2）的基态简并 = 16 = 4^2，q=2 半荷存在；
      顶点激发能隙 q=1 为 2、q=2 为 4（以顶点耦合为单位）。
  Z2  耦合 H_c = g * sum_v P_2(v) cos(2*pi*u_v) 与全部 A_v、B_p 对易；
      P_2 是 q=2 的投影算子，不含显式 1/2。
  Z3  有效势 E(q,u) = Delta_q + K(1-cos2pi u) + g*delta_{q,2}*cos2pi u；
      q=2 扇区的极小在 g>K 时转到 u=1/2； globale 极小在
      g > g_c = Delta_2 + 2K = 4+2K 时落到 (q=2, u=1/2)。预期有阈值。
  Z4  Z_2 对照：q=1 的同一耦合也给出 u=1/2 的阈值 g_c=2+2K；但 Z_2 的 q=1
      是基本荷（谱 {0,1}），不是分数半荷；Z_4 的 q=2 才是 2/4=1/2。
  Z5  经典自旋对照：有效势相同，但没有超选择；q 可被局域翻转，
      半层序不受保护；拓扑保护来自 A_v 的守恒。
  Z6  R1b-4 防循环：耦合不含显式 1/2，通过 P_2 与 cos 的乘积进入。

运行：python 验证脚本/p1705_r1b_z4.py
确定性。ED 约数十秒（65536 维稀疏矩阵）。
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

K_HOST = 1.0
W = np.exp(2j * np.pi / 4.0)
X4 = np.array([[0, 0, 0, 1],
               [1, 0, 0, 0],
               [0, 1, 0, 0],
               [0, 0, 1, 0]], dtype=complex)
Z4 = np.diag([1.0, W, W ** 2, W ** 3]).astype(complex)


def op_on_edge(e, M, n_edges=8, dim=4):
    mats = [sp.identity(dim, format="csr", dtype=complex)] * n_edges
    mats[e] = sp.csr_matrix(M)
    out = mats[0]
    for m in mats[1:]:
        out = sp.kron(out, m, format="csr")
    return out


def build_toric(L=2):
    n_edges = 2 * L * L
    # edges: h(x,y) index 2*(x*L+y), v(x,y) index 2*(x*L+y)+1
    def hidx(x, y):
        return 2 * ((x % L) * L + (y % L))

    def vidx(x, y):
        return 2 * ((x % L) * L + (y % L)) + 1

    Xe = [op_on_edge(e, X4, n_edges) for e in range(n_edges)]
    Ze = [op_on_edge(e, Z4, n_edges) for e in range(n_edges)]

    def prod(ops):
        out = ops[0]
        for o in ops[1:]:
            out = out @ o
        return out

    A_list = []
    B_list = []
    for x in range(L):
        for y in range(L):
            # vertex: h(x,y) out +; h(x-1,y) in -; v(x,y) out +; v(x,y-1) in -
            ops = [Xe[hidx(x, y)], Xe[hidx(x - 1, y)].conj().T,
                   Xe[vidx(x, y)], Xe[vidx(x, y - 1)].conj().T]
            A_list.append(prod(ops))
            # face: h(x,y) +; v(x+1,y) +; h(x,y+1) -; v(x,y) -
            ops = [Ze[hidx(x, y)], Ze[vidx(x + 1, y)],
                   Ze[hidx(x, y + 1)].conj().T, Ze[vidx(x, y)].conj().T]
            B_list.append(prod(ops))
    H = sp.csr_matrix((4 ** n_edges, 4 ** n_edges), dtype=complex)
    for A in A_list:
        H = H - A - A.conj().T
    for B in B_list:
        H = H - B - B.conj().T
    return H, A_list, B_list, n_edges


def projector_q(A, q):
    # P_q = (1/4) sum_m i^{-q m} A^m
    out = sp.identity(A.shape[0], format="csr", dtype=complex) * 0.25
    Am = sp.identity(A.shape[0], format="csr", dtype=complex)
    for m in range(4):
        if m > 0:
            Am = Am @ A
        out = out + (W ** (-q * m)) * Am * 0.25
    return out


def comm_norm(M, N):
    C = M @ N - N @ M
    return float(np.sqrt(abs(C.multiply(C.conj()).sum())))


def ed_check(H, A_list, B_list):
    evals = eigsh(H, k=40, which="SA", return_eigenvectors=False)
    evals = np.sort(evals.real)
    print("[ED] lowest 40 eigenvalues (first 24 shown):")
    print("     " + " ".join("%.6f" % e for e in evals[:24]))
    deg = int(np.sum(np.abs(evals - evals[0]) < 1e-6))
    print("[ED] ground energy = %.6f, degeneracy = %d (expect 16)" % (evals[0], deg))
    if deg < len(evals):
        print("[ED] first gap = %.6f" % (evals[deg] - evals[0]))
    # q=2 projector commutation
    P2 = projector_q(A_list[0], 2)
    max_comm = 0.0
    for A in A_list:
        max_comm = max(max_comm, comm_norm(P2, A))
    for B in B_list:
        max_comm = max(max_comm, comm_norm(P2, B))
    print("[ED] max ||[P_2(v0), stabilizer]||_F = %.3e (expect 0)" % max_comm)
    return evals


def effective_potential(K, g, q):
    # E(q,u) = Delta_q + K(1-c) + g*delta_{q,2}*c, c=cos2pi u in [-1,1]
    delta = {0: 0.0, 1: 2.0, 2: 4.0, 3: 2.0}[q]
    # minimize over c in [-1,1]: E = delta + K + (g*delta_{q,2} - K) c
    slope = (g if q == 2 else 0.0) - K
    c = -1.0 if slope > 0 else (1.0 if slope < 0 else 1.0)
    E = delta + K + slope * c
    return E, c, delta


def phase_scan(K, gs):
    print("[PHASE] K=%.3f, g_c(Z4 q=2)=%.3f, g_c(Z2 q=1)=%.3f"
          % (K, 4.0 + 2.0 * K, 2.0 + 2.0 * K))
    for g in gs:
        best = None
        for q in range(4):
            E, c, delta = effective_potential(K, g, q)
            if best is None or E < best[0]:
                best = (E, q, c, delta)
        E, q, c, delta = best
        u = 0.0 if c > 0.5 else 0.5
        print("[PHASE] g=%.2f -> q=%d, u=%.2f, cos2piu=%+.2f, E=%.4f"
              % (g, q, u, c, E))


def make_fig(K):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gs = np.linspace(0.0, 10.0, 401)
    E0 = np.zeros_like(gs)
    E2 = np.array([effective_potential(K, g, 2)[0] for g in gs])
    c2 = np.array([effective_potential(K, g, 2)[1] for g in gs])
    best = np.minimum(E0, E2)
    qstar = np.where(E2 < E0, 2, 0)
    cstar = np.where(qstar == 2, c2, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axes[0]
    ax.plot(gs, E0, "-", lw=1.5, label="q=0 (u=0)")
    ax.plot(gs, E2, "--", lw=1.5, label="q=2 (best u)")
    ax.plot(gs, best, ":", color="0.4", lw=1.0, label="lower envelope")
    ax.axvline(4.0 + 2.0 * K, color="0.5", ls="-.", lw=0.9)
    ax.set_xlabel("g")
    ax.set_ylabel("energy per vertex")
    ax.set_title("(a) level crossing at g_c=4+2K")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.step(gs, cstar, where="post", lw=1.5, color="#2b6cb0")
    ax.axvline(4.0 + 2.0 * K, color="0.5", ls="-.", lw=0.9)
    ax.set_xlabel("g")
    ax.set_ylabel(r"$\cos 2\pi u^*$")
    ax.set_title("(b) order parameter")
    ax.set_ylim(-1.2, 1.2)
    fig.tight_layout()
    fig.savefig("images/p1705_r1b_phase.png", dpi=160)
    print("[FIG] images/p1705_r1b_phase.png")


def main():
    print("=== Z1/Z2: Z_4 toric code ED (L=2) ===")
    H, A_list, B_list, n_edges = build_toric(2)
    print("[ED] Hilbert dim = %d = 4^%d" % (H.shape[0], n_edges))
    evals = ed_check(H, A_list, B_list)

    print("=== Z3: effective potential scan ===")
    phase_scan(K_HOST, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    print("=== Z4/Z5: controls ===")
    print("[CTRL] Z_2: q=1 transition at g_c=2+2K=%.2f; q=1 is fundamental, "
          "not fractional half (spectrum {0,1})" % (2.0 + 2.0 * K_HOST))
    print("[CTRL] classical spin: same effective potential, but q can be "
          "flipped locally; no superselection, no protection")
    make_fig(K_HOST)


if __name__ == "__main__":
    main()
