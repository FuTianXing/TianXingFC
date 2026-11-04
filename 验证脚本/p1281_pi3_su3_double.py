# -*- coding: utf-8 -*-
"""第 1281 号：pi3 载体的 SU(3) 推广与双瞬子加性。

判据：
  P1 SU(3) 嵌入单瞬子：SU(2) 构型嵌入 SU(3) 左上块后，Q 仍收敛到 1。
  P2 双瞬子加性：两个分离的 BPST 中心叠加，Q 收敛到 2。
  P3 恒真检验（SU(3)）：去掉对数化后读数破坏、且趋于零。

读数统一用李代数内积形式：Q = (1/8pi^2) sum eps * (-2 Tr(w_munu w_rhosigma))，
对 SU(2) 与 SU(3) 嵌入同时成立（Tr(T^aT^b)=1/2 delta^ab 归一化）。
"""
import json

import numpy as np

SIG = np.array([
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=complex)

PAIRS = [((0, 1), (2, 3), 1.0), ((0, 2), (1, 3), -1.0), ((0, 3), (1, 2), 1.0)]


def thooft(a, mu, nu):
    if mu == 0 and nu == 0:
        return 0.0
    i, j = mu - 1, nu - 1
    if mu > 0 and nu > 0:
        eps = np.zeros((3, 3, 3))
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
        return eps[a, i, j]
    if mu == 0 and nu > 0:
        return float(a == j)
    if mu > 0 and nu == 0:
        return -float(a == i)
    return 0.0


def gauge_potential(x, centers, rho):
    """多中心 BPST 势叠加，返回 (..., 4, 3)。"""
    A = np.zeros(x.shape[:-1] + (4, 3), dtype=float)
    for z in centers:
        dx = x - np.array(z)
        xsq = (dx ** 2).sum(-1) + rho ** 2
        for mu in range(4):
            for nu in range(4):
                for a in range(3):
                    c = thooft(a, mu, nu)
                    if c != 0.0:
                        A[..., mu, a] += 2.0 * c * dx[..., nu] / xsq
    return A


def su2_exp(A, dt):
    mag = np.sqrt((A ** 2).sum(-1))
    phi = 0.5 * dt * mag
    safe = np.where(mag > 1e-14, mag, 1.0)
    n = A / safe[..., None]
    c, s = np.cos(phi), np.sin(phi)
    U = np.zeros(A.shape[:-1] + (2, 2), dtype=complex)
    for a in range(3):
        U += 1j * s[..., None, None] * n[..., a, None, None] * SIG[a]
    U += c[..., None, None] * np.eye(2)
    return U


def make_links(N, L, rho, centers, ns=24):
    a = L / N
    grid = np.stack(np.meshgrid(*[np.arange(N)] * 4, indexing='ij'), axis=-1).astype(float)
    x0 = grid * a - 0.5 * L
    U = np.zeros((4, N, N, N, N, 2, 2), dtype=complex)
    for mu in range(4):
        acc = np.broadcast_to(np.eye(2, dtype=complex), (N, N, N, N, 2, 2)).copy()
        for k in range(ns):
            t = (k + 0.5) / ns
            xk = x0.copy()
            xk[..., mu] += t * a
            Ak = gauge_potential(xk, centers, rho)[..., mu, :]
            step = su2_exp(Ak, a / ns)
            acc = step @ acc
        U[mu] = acc
    return U


def embed_su3(U2):
    """把 SU(2) 链接嵌入 SU(3) 左上块。"""
    shape = U2.shape[:-2] + (3, 3)
    U3 = np.zeros(shape, dtype=complex)
    U3[..., 0, 0] = U2[..., 0, 0]
    U3[..., 0, 1] = U2[..., 0, 1]
    U3[..., 1, 0] = U2[..., 1, 0]
    U3[..., 1, 1] = U2[..., 1, 1]
    U3[..., 2, 2] = 1.0
    return U3


def plaquettes(U, N):
    Np = N - 1

    def sub(arr, starts):
        return arr[tuple(slice(s, s + Np) for s in starts)]

    out = {}
    for mu in range(4):
        for nu in range(mu + 1, 4):
            Um = sub(U[mu], [0, 0, 0, 0])
            Un_mu = sub(U[nu], [1 if k == mu else 0 for k in range(4)])
            Um_nu = sub(U[mu], [1 if k == nu else 0 for k in range(4)])
            Un = sub(U[nu], [0, 0, 0, 0])
            out[(mu, nu)] = (Um @ Un_mu
                             @ Um_nu.conj().transpose(0, 1, 2, 3, 5, 4)
                             @ Un.conj().transpose(0, 1, 2, 3, 5, 4))
    return out


def logm_taylor(X, terms=24):
    """log(I+X) 的 Taylor 展开，适用于 ||X||<1 的反厄米 X。"""
    I = np.eye(X.shape[-1], dtype=complex)
    Xs = X.copy()
    out = np.zeros_like(X)
    for k in range(1, terms + 1):
        out += ((-1.0) ** (k + 1) / k) * Xs
        Xs = Xs @ X
    return out


def log_algebra(P, use_log=True):
    """返回李代数元 (...,n,n)。use_log=False 时用 P-I 作对照（未对数化）。"""
    X = P - np.eye(P.shape[-1], dtype=complex)
    if not use_log:
        return X
    return logm_taylor(X)


def charge(Pl, use_log=True):
    S = 0.0
    w = {}
    for k, P in Pl.items():
        w[k] = log_algebra(P, use_log)
    for k1, k2, sgn in PAIRS:
        S += sgn * (-0.5 * np.einsum('...ij,...ji->...', w[k1], w[k2]).real).sum()
    return S / (8.0 * np.pi ** 2)


def run_case(N, L, rho, centers, su3, use_log=True):
    U2 = make_links(N, L, rho, centers)
    U = embed_su3(U2) if su3 else U2
    Pl = plaquettes(U, N)
    Q = charge(Pl, use_log)
    return Q


def main():
    out = {}
    print('--- P1: SU(3) 嵌入单瞬子（L=1, rho=0.2）---')
    for N in (8, 12, 16):
        q = run_case(N, 1.0, 0.2, [(0.0, 0.0, 0.0, 0.0)], True, True)
        print('N=%2d  SU3 single Q=%+.5f' % (N, q))
        out['P1_N%d' % N] = q

    print('--- P2: 双瞬子加性（L=2, 中心 +/-0.5, rho=0.2）---')
    for N in (16, 20, 24):
        c = [(-0.5, 0.0, 0.0, 0.0), (0.5, 0.0, 0.0, 0.0)]
        q = run_case(N, 2.0, 0.2, c, False, True)
        print('N=%2d  double Q=%+.5f' % (N, q))
        out['P2_N%d' % N] = q

    print('--- P3: 对数化必要性（粗档 L=1, rho=0.2 => rho/a=1.6~2.4）---')
    for N in (5, 6, 8):
        ql = run_case(N, 1.0, 0.2, [(0.0, 0.0, 0.0, 0.0)], False, True)
        qn = run_case(N, 1.0, 0.2, [(0.0, 0.0, 0.0, 0.0)], False, False)
        print('N=%2d (rho/a=%.2f)  Q(log)=%+.5f  Q(nolog)=%+.5f  ratio=%.2f'
              % (N, 0.2 * N, ql, qn, abs(qn / ql) if ql else float('nan')))
        out['P3_N%d_log' % N] = ql
        out['P3_N%d_nolog' % N] = qn
    json.dump(out, open('_tools/_p1281_results.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    main()
