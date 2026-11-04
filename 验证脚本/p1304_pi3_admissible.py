# -*- coding: utf-8 -*-
"""第 1304 号：pi3 整值化门槛——admissible 条件与 beta 联合扫描。

admissible 判据（Lüscher 型）：每个格面转角 theta_p < pi/10（约 0.314）时，
几何型拓扑荷 Q 保证整值。本脚本在真 Metropolis 取样下测量：

  thmax(beta)   格面最大转角随 beta 的变化
  sd(Q)         拓扑荷分布宽度
  |Q - round|   最近整数残差

判据：
  P1 theta_max 随 beta 单调减小。
  P2 存在 beta 门槛使 theta_max 降入 admissible 区（< 0.314）。
  P3 sd(Q) 与 theta_max 的偏离量相关：theta_max 越小，Q 越接近整数。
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


def readout(U, N):
    """返回 (theta_max, Q, 最近整数残差)。"""
    w = {}
    thmax = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            Um = U[mu]
            Un_mu = np.roll(U[nu], -1, axis=mu)
            Um_nu = np.roll(U[mu], -1, axis=nu)
            Un = U[nu]
            P = Um @ Un_mu @ dagger(Um_nu) @ dagger(Un)
            u0 = np.clip((P[..., 0, 0].real + P[..., 1, 1].real) / 2.0, -1.0, 1.0)
            theta = np.arccos(u0)
            thmax = max(thmax, float(theta.max()))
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
    Q = S / (8.0 * np.pi ** 2)
    return thmax, Q, abs(Q - round(Q))


def main():
    rng = np.random.default_rng(1304)
    res = {}
    L = 1.0
    print('--- theta_max 与 sd(Q) 随 beta 的联合扫描（N=12，真空初值）---')
    for N in (12, 16):
        a = L / N
        masks = build_masks(N)
        U = np.broadcast_to(np.eye(2, dtype=complex),
                            (4, N, N, N, N, 2, 2)).copy()
        for beta in (4.0, 8.0, 16.0, 32.0, 64.0):
            n_sw = 20 if N == 12 else 12
            for s in range(n_sw):
                sweep(U, N, beta, 0.10, rng, masks)
            thmax, Q, resid = readout(U, N)
            admissible = thmax < np.pi / 10.0
            print('N=%2d beta=%4.0f  theta_max=%.4f (%s)  Q=%+.4f  |Q-round|=%.4f'
                  % (N, beta, thmax, 'ADM' if admissible else 'over', Q, resid))
            res['N%d_beta%d' % (N, int(beta))] = dict(
                theta_max=thmax, Q=Q, resid=resid,
                admissible=bool(admissible))
            # 为下一档 β 从当前构型继续（温度阶梯冷却）
    json.dump(res, open('_tools/_p1304_results.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    main()
