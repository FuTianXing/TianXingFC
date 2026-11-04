# -*- coding: utf-8 -*-
"""第 1300 号：checkerboard 向量化 Metropolis 下 pi3 拓扑荷的分布。

着色：固定方向 mu，按三个正交方向 x_nu 的奇偶性分 8 色；同色同方向的链接互不共享格面，
可整批更新。每 sweep 共 4x8 = 32 个子步。

判据：
  P1 冒烟：接受率落在合理区间（0.3-0.9），作用量随 sweep 单调下降后平稳。
  P2 存活：N=12（rho/a=2.4 与 3.6）下，中等 beta 时 Q 稳定在 1 附近。
  P3 beta 与 rho/a 扫描：Q 的分布宽度随 beta 增大而收窄，随 rho/a 增大而更稳（熔化被抑制）。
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
    """masks[(mu, p)] = 布尔数组，标记方向 mu 且三个正交方向奇偶为 p 的链接。"""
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


def full_action(U, N, beta):
    s = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            Um = U[mu]
            Un_mu = np.roll(U[nu], -1, axis=mu)
            Um_nu = np.roll(U[mu], -1, axis=nu)
            Un = U[nu]
            P = Um @ Un_mu @ dagger(Um_nu) @ dagger(Un)
            s += beta * (1.0 - 0.5 * np.trace(P).real).sum()
    return s


def sweep(U, N, beta, eps, rng, masks):
    acc = 0
    tot = 0
    for mu in range(4):
        others = [nu for nu in range(4) if nu != mu]
        for p in range(8):
            m = masks[(mu, p)]
            # 预计算每个 nu 的 M1、M2（全格点，只取子集位置的值）
            tr_old = np.zeros((N, N, N, N))
            blocks = []
            for nu in others:
                Un_mu = np.roll(U[nu], -1, axis=mu)
                Um_nu = np.roll(U[mu], -1, axis=nu)
                # 每个 plaquette 在 S 中只算一次：mu<nu 取 P_{mu,nu}，mu>nu 取 P_{nu,mu}
                if mu < nu:
                    M = Un_mu @ dagger(Um_nu) @ dagger(U[nu])
                    blocks.append((0, M))
                    tr_old += (U[mu] @ M).trace(axis1=-2, axis2=-1).real
                else:
                    M = U[nu] @ Um_nu @ dagger(Un_mu)
                    blocks.append((1, M))
                    tr_old += (M @ dagger(U[mu])).trace(axis1=-2, axis2=-1).real
            sub = U[mu][m]  # (K,2,2)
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


def charge(U, N):
    w = {}
    for mu in range(4):
        for nu in range(mu + 1, 4):
            Um = U[mu]
            Un_mu = np.roll(U[nu], -1, axis=mu)
            Um_nu = np.roll(U[mu], -1, axis=nu)
            Un = U[nu]
            P = Um @ Un_mu @ dagger(Um_nu) @ dagger(Un)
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
    S = 0.0
    for k1, k2, sgn in PAIRS:
        S += sgn * (w[k1] * w[k2]).sum()
    return S / (8.0 * np.pi ** 2)


def vacuum_links(N):
    return np.broadcast_to(np.eye(2, dtype=complex),
                           (4, N, N, N, N, 2, 2)).copy()


def run(N, rho, beta, n_sweeps, eps, rng, measure_every=4, vacuum_init=True):
    masks = build_masks(N)
    U = vacuum_links(N) if vacuum_init else bpst_links(N, 1.0, rho)
    q0 = charge(U, N)
    qs, accs, acts = [], [], []
    for s in range(n_sweeps):
        accs.append(sweep(U, N, beta, eps, rng, masks))
        if s % measure_every == 0:
            qs.append(charge(U, N))
            acts.append(full_action(U, N, beta))
    return q0, np.array(qs), np.array(accs), np.array(acts)


def main():
    rng = np.random.default_rng(1300)
    res = {}
    N = 12
    print('--- 真空初值, N=%d, beta 扫描（拓扑荷的自然涨落）---' % N)
    for beta in (1.0, 2.0, 4.0, 8.0):
        q0, qs, accs, acts = run(N, 0.2, beta, 36, 0.12, rng, measure_every=3, vacuum_init=True)
        tag = 'beta%.1f' % beta
        print('%s  初值Q=%+.2e  Q: mean=%+.5f sd=%.5f [%+.4f, %+.4f]  接受率=%.2f'
              % (tag, q0, qs.mean(), qs.std(), qs.min(), qs.max(), accs.mean()))
        res[tag] = dict(q0=float(q0), mean=float(qs.mean()), sd=float(qs.std()),
                        qmin=float(qs.min()), qmax=float(qs.max()),
                        acc=float(accs.mean()), q=qs.tolist())
    json.dump(res, open('_tools/_p1300_results.json', 'w'), indent=1)
    return res

if __name__ == '__main__':
    main()
