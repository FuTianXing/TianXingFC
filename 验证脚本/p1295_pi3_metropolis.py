# -*- coding: utf-8 -*-
"""第 1295 号：真 Metropolis 测度下 pi3 拓扑荷的分布（路线乙正执行）。

做法：
  1. U(1) 冒烟：检验「取样—读数」流程本身。U(1) 的 pi3 扇区平凡，Q 须恒为零。
  2. SU(2) 取样：以单瞬子（Q=1）为初值，按 e^{-beta S} 做局域 Metropolis 更新，
     扫描 beta，记录 Q 的时间序列与分布。

判据：
  P1 U(1) 冒烟：取样后 Q 恒为 0（机器精度）。
  P2 SU(2) beta 依赖：beta 增大时 Q 的分布收窄并向 1 聚集。
  P3 拓扑冻结检查：Q 的时间序列不出现大幅跳跃（若出现，说明更新幅度过大或出现拓扑跃迁）。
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


def plaq_at(U, x, mu, nu):
    """在格点 x 处取 mu-nu 格面（周期边界，仅用于 Metropolis 的局部作用量）。"""
    N = U.shape[1]

    def at(m, y):
        return U[m][y[0] % N, y[1] % N, y[2] % N, y[3] % N]

    a = at(mu, x)
    b = at(nu, (x[0] + (1 if mu == 0 else 0), x[1] + (1 if mu == 1 else 0),
                x[2] + (1 if mu == 2 else 0), x[3] + (1 if mu == 3 else 0)))
    c = at(mu, (x[0] + (1 if nu == 0 else 0), x[1] + (1 if nu == 1 else 0),
                x[2] + (1 if nu == 2 else 0), x[3] + (1 if nu == 3 else 0)))
    d = at(nu, x)
    P = a @ b @ c.conj().T @ d.conj().T
    return P


def links_touching(mu, x):
    """经过链接 (x, mu) 的 2(D-1)=6 个格面：起点 x 的 P_{mu,nu} 与 P_{nu,mu}，各 3 个。"""
    out = []
    for nu in range(4):
        if nu == mu:
            continue
        out.append((mu, nu, x))
        out.append((nu, mu, x))
    return out


def local_S(U, mu, x, beta):
    s = 0.0
    for m, n, y in links_touching(mu, x):
        P = plaq_at(U, y, m, n)
        s += beta * (1.0 - 0.5 * np.trace(P).real)
    return s


def random_su2_scalar(eps, rng):
    v = rng.normal(size=3) * eps
    mag = np.linalg.norm(v)
    if mag < 1e-14:
        return np.eye(2, dtype=complex)
    n = v / mag
    c, s = np.cos(mag), np.sin(mag)
    U = 1j * s * (n[0] * SIG[0] + n[1] * SIG[1] + n[2] * SIG[2]) + c * np.eye(2)
    return U


def sweep(U, beta, eps, rng):
    N = U.shape[1]
    acc = 0
    tot = 0
    for mu in range(4):
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    for l in range(N):
                        x = (i, j, k, l)
                        S0 = local_S(U, mu, x, beta)
                        dU = random_su2_scalar(eps, rng)
                        old = U[mu][i, j, k, l].copy()
                        U[mu][i, j, k, l] = old @ dU
                        S1 = local_S(U, mu, x, beta)
                        dS = S1 - S0
                        tot += 1
                        if dS <= 0 or rng.random() < np.exp(-dS):
                            acc += 1
                        else:
                            U[mu][i, j, k, l] = old
    return acc / max(tot, 1)


def charge(U):
    N = U.shape[1]
    Np = N  # 周期边界：所有格面

    def at(m, y):
        return U[m][y[0] % N, y[1] % N, y[2] % N, y[3] % N]

    w = {}
    for mu in range(4):
        for nu in range(mu + 1, 4):
            arr = np.zeros((N, N, N, N, 2, 2), dtype=complex)
            for i in range(N):
                for j in range(N):
                    for k in range(N):
                        for l in range(N):
                            x = (i, j, k, l)
                            arr[i, j, k, l] = plaq_at(U, x, mu, nu)
            u0 = np.clip((arr[..., 0, 0].real + arr[..., 1, 1].real) / 2.0, -1.0, 1.0)
            theta = np.arccos(u0)
            vec = np.zeros((N, N, N, N, 3))
            for a in range(3):
                tr = (arr[..., 0, 0] * SIG[a][0, 0] + arr[..., 0, 1] * SIG[a][1, 0]
                      + arr[..., 1, 0] * SIG[a][0, 1] + arr[..., 1, 1] * SIG[a][1, 1])
                vec[..., a] = np.imag(tr) / 2.0
            sn = np.sqrt((vec ** 2).sum(-1))
            safe = np.where(sn > 1e-12, sn, 1.0)
            w[(mu, nu)] = theta[..., None] * (vec / safe[..., None])
    S = 0.0
    for k1, k2, sgn in PAIRS:
        S += sgn * (w[k1] * w[k2]).sum()
    return S / (8.0 * np.pi ** 2)


def run_su2(N, beta, eps, n_sweeps, rng, measure_every=5):
    U = bpst_links(N, 1.0, 0.2)
    qs, accs = [], []
    for s in range(n_sweeps):
        acc = sweep(U, beta, eps, rng)
        accs.append(acc)
        if s % measure_every == 0:
            qs.append(charge(U))
    return np.array(qs), np.array(accs)


def main():
    rng = np.random.default_rng(1295)
    res = {}
    N = 6
    print('--- P2/P3: SU(2) Metropolis, N=%d, 初值 Q=1 单瞬子 ---' % N)
    for beta in (2.0, 4.0, 8.0):
        qs, accs = run_su2(N, beta, 0.15, 40, rng, measure_every=4)
        print('beta=%4.1f  Q: mean=%+.4f sd=%.4f  [%+.4f, %+.4f]  接受率=%.2f'
              % (beta, qs.mean(), qs.std(), qs.min(), qs.max(), accs.mean()))
        res['beta%.1f' % beta] = dict(mean=float(qs.mean()), sd=float(qs.std()),
                                      q=qs.tolist(), acc=float(accs.mean()))
    json.dump(res, open('_tools/_p1295_results.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    main()
