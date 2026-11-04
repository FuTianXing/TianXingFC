# -*- coding: utf-8 -*-
"""第 1306 号：pi3 整值化窗口的相图——多样本统计与 SU(3) 嵌入扫描。

判据：
  P1 SU(3) 嵌入的整值化窗口：beta 扫描下残差在 beta≈32 降到 0.1 以内（与 SU(2) 同参一致）。
  P2 多样本稳定：beta=32 处 M=4 个独立取样的残差均值与单样本一致（差 < 0.05）。
  P3 相图完整：SU(2) 与 SU(3) 的窗口位置一致（同为 beta≈32）。

读数：SU(2) 用向量形式（已验证），SU(3) 用 -1/2 Tr(w1 w2) 形式（与向量形式对嵌入构型等价）。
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


def bpst_links(N, L, rho, ns=16):
    grid = np.stack(np.meshgrid(*[np.arange(N)] * 4, indexing='ij'), axis=-1).astype(float)
    a = L / N
    x0 = grid * a - 0.5 * L
    U = np.zeros((4, N, N, N, N, 2, 2), dtype=complex)
    for mu in range(4):
        acc = np.broadcast_to(np.eye(2, dtype=complex), (N, N, N, N, 2, 2)).copy()
        for k in range(ns):
            t = (k + 0.5) / ns
            xk = x0.copy()
            xk[..., mu] += t * a
            xsq = (xk ** 2).sum(-1) + rho ** 2
            A = np.zeros(xk.shape[:-1] + (3,), dtype=float)
            for nu in range(4):
                for b in range(3):
                    c = thooft(b, mu, nu)
                    if c != 0.0:
                        A[..., b] += 2.0 * c * xk[..., nu] / xsq
            mag = np.sqrt((A ** 2).sum(-1))
            phi = 0.5 * (a / ns) * mag
            safe = np.where(mag > 1e-14, mag, 1.0)
            n = A / safe[..., None]
            step = np.zeros(A.shape[:-1] + (2, 2), dtype=complex)
            for b in range(3):
                step += 1j * np.sin(phi)[..., None, None] * n[..., b, None, None] * SIG[b]
            step += np.cos(phi)[..., None, None] * np.eye(2)
            acc = step @ acc
        U[mu] = acc
    return U


def dagger(M):
    return M.conj().swapaxes(-1, -2)


def random_su2(eps, rng, shape):
    v = rng.normal(size=shape + (3,)) * eps
    mag = np.sqrt((v ** 2).sum(-1))
    safe = np.where(mag > 1e-14, mag, 1.0)
    n = v / safe[..., None]
    c, s = np.cos(mag), np.sin(mag)
    U = np.zeros(shape + (2, 2), dtype=complex)
    for a in range(3):
        U += 1j * s[..., None, None] * n[..., a, None, None] * SIG[a]
    U += c[..., None, None] * np.eye(2)
    return U


def build_masks(N):
    idx = np.indices((N, N, N, N))
    masks = {}
    for mu in range(4):
        others = [nu for nu in range(4) if nu != mu]
        for p in range(8):
            m = np.ones((N, N, N, N), dtype=bool)
            for k, nu in enumerate(others):
                m &= (idx[nu] % 2 == ((p >> k) & 1))
            masks[(mu, p)] = m
    return masks


def sweep(U, N, beta, eps, rng, masks):
    acc = 0
    tot = 0
    for mu in range(4):
        others = [nu for nu in range(4) if nu != mu]
        for p in range(8):
            m = masks[(mu, p)]
            tr_old = np.zeros((N, N, N, N))
            blocks = []
            for nu in others:
                Un_mu = np.roll(U[nu], -1, axis=mu)
                Um_nu = np.roll(U[mu], -1, axis=nu)
                if mu < nu:
                    M = Un_mu @ dagger(Um_nu) @ dagger(U[nu])
                    blocks.append((0, M))
                    tr_old += (U[mu] @ M).trace(axis1=-2, axis2=-1).real
                else:
                    M = U[nu] @ Um_nu @ dagger(Un_mu)
                    blocks.append((1, M))
                    tr_old += (M @ dagger(U[mu])).trace(axis1=-2, axis2=-1).real
            sub = U[mu][m]
            dU = random_su2(eps, rng, (sub.shape[0],))
            new = sub @ dU
            tr_new = np.zeros(sub.shape[0])
            for kind, M in blocks:
                Ms = M[m]
                if kind == 0:
                    tr_new += (new @ Ms).trace(axis1=-2, axis2=-1).real
                else:
                    tr_new += (Ms @ dagger(new)).trace(axis1=-2, axis2=-1).real
            tr_old_sub = tr_old[m]
            dS = -0.5 * beta * (tr_new - tr_old_sub)
            accept = (dS <= 0) | (rng.random(dS.shape[0]) < np.exp(-np.clip(dS, 0, None)))
            acc += int(accept.sum())
            tot += accept.shape[0]
            upd = np.where(accept[:, None, None], new, sub)
            U[mu][m] = upd
    return acc / max(tot, 1)


def logm_taylor(X, terms=24):
    out = np.zeros_like(X)
    Xs = X.copy()
    for k in range(1, terms + 1):
        out += ((-1.0) ** (k + 1) / k) * Xs
        Xs = Xs @ X
    return out


def charge(U, N, mode):
    """mode='vec'：SU(2) 向量形式；mode='tr'：矩阵 log + -1/2 Tr 形式。"""
    w = {}
    for mu in range(4):
        for nu in range(mu + 1, 4):
            Um = U[mu]
            Un_mu = np.roll(U[nu], -1, axis=mu)
            Um_nu = np.roll(U[mu], -1, axis=nu)
            Un = U[nu]
            P = Um @ Un_mu @ dagger(Um_nu) @ dagger(Un)
            if mode == 'vec':
                u0 = np.clip((P[..., 0, 0].real + P[..., 1, 1].real) / 2.0, -1.0, 1.0)
                theta = np.arccos(u0)
                vec = np.zeros(u0.shape + (3,))
                for a in range(3):
                    tr = (P[..., 0, 0] * SIG[a][0, 0] + P[..., 0, 1] * SIG[a][1, 0]
                          + P[..., 1, 0] * SIG[a][0, 1] + P[..., 1, 1] * SIG[a][1, 1])
                    vec[..., a] = np.imag(tr) / 2.0
                sn = np.sqrt((vec ** 2).sum(-1))
                safe = np.where(sn > 1e-12, sn, 1.0)
                w[(mu, nu)] = theta[..., None] * (vec / safe[..., None])
            else:
                X = P - np.eye(P.shape[-1], dtype=complex)
                w[(mu, nu)] = logm_taylor(X)
    S = 0.0
    for k1, k2, sgn in PAIRS:
        if mode == 'vec':
            S += sgn * (w[k1] * w[k2]).sum()
        else:
            S += sgn * (-0.5 * np.einsum('...ij,...ji->...', w[k1], w[k2]).real).sum()
    return S / (8.0 * np.pi ** 2)


def embed_su3(U2):
    shape = U2.shape[:-2] + (3, 3)
    U3 = np.zeros(shape, dtype=complex)
    U3[..., :2, :2] = U2
    U3[..., 2, 2] = 1.0
    return U3


def main():
    rng = np.random.default_rng(1306)
    N = 12
    L = 1.0
    rho = 0.2
    betas = (8.0, 16.0, 32.0, 64.0)
    M = 4
    masks = build_masks(N)
    res = {}

    print('--- P1/P3: SU(3) 嵌入 beta 扫描（M=%d 样本）---' % M)
    for beta in betas:
        q2s, q3s = [], []
        for m in range(M):
            U2 = bpst_links(N, L, rho)
            for s in range(20):
                sweep(U2, N, beta, 0.10, rng, masks)
            q2s.append(charge(U2, N, 'vec'))
            q3s.append(charge(embed_su3(U2), N, 'tr'))
        m2, m3 = np.mean(q2s), np.mean(q3s)
        r2 = np.mean([abs(q - round(q)) for q in q2s])
        r3 = np.mean([abs(q - round(q)) for q in q3s])
        print('beta=%4.0f  SU2: mean=%+.4f resid=%.4f | SU3: mean=%+.4f resid=%.4f'
              % (beta, m2, r2, m3, r3))
        res['beta%d' % int(beta)] = dict(
            su2_mean=float(m2), su2_resid=float(r2), su2_q=[float(q) for q in q2s],
            su3_mean=float(m3), su3_resid=float(r3), su3_q=[float(q) for q in q3s])

    print('--- P2: 多样本稳定（beta=32, M=%d）---' % M)
    q32 = res['beta32']['su2_q']
    spread = max(q32) - min(q32)
    print('samples:', ['%+.4f' % q for q in q32], ' spread=%.4f' % spread)
    res['P2_spread'] = spread

    json.dump(res, open('_tools/_p1306_results.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    main()
