# -*- coding: utf-8 -*-
"""第 1290 号：路径积分测度下 pi3 拓扑荷的整值稳定性（路线乙入口判据）。

判据：
  P1 规范不变性：随机局域重拨下 Q 精确不变（恒真检验的正面形式；若依赖规范则定义错）。
  P2 尺度稳定性：保拓扑形变（改变瞬子尺度 rho）下 Q 稳定在 1 附近。
  P3 涨落响应：叠加随机曲率涨落（模拟测度支持上的典型扰动）后，Q 的分布集中在整数附近，
     且分布宽度随扰动幅度的平方增长、不随格点数发散。

说明：P3 用受控涨落作测度取样的代理（不做完整 MCMC），代理性质在注记中显式声明。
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


def gauge_potential(x, rho):
    xsq = (x ** 2).sum(-1) + rho ** 2
    A = np.zeros(x.shape[:-1] + (4, 3), dtype=float)
    for mu in range(4):
        for nu in range(4):
            for a in range(3):
                c = thooft(a, mu, nu)
                if c != 0.0:
                    A[..., mu, a] += 2.0 * c * x[..., nu] / xsq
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


def make_links(N, L, rho, ns=20):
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
            Ak = gauge_potential(xk, rho)[..., mu, :]
            acc = su2_exp(Ak, a / ns) @ acc
        U[mu] = acc
    return U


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


def log_angle(P):
    u0 = np.clip((P[..., 0, 0].real + P[..., 1, 1].real) / 2.0, -1.0, 1.0)
    theta = np.arccos(u0)
    vec = np.zeros(u0.shape + (3,), dtype=float)
    for a in range(3):
        tr = (P[..., 0, 0] * SIG[a][0, 0] + P[..., 0, 1] * SIG[a][1, 0]
              + P[..., 1, 0] * SIG[a][0, 1] + P[..., 1, 1] * SIG[a][1, 1])
        vec[..., a] = np.imag(tr) / 2.0
    sn = np.sqrt((vec ** 2).sum(-1))
    safe = np.where(sn > 1e-12, sn, 1.0)
    return theta[..., None] * (vec / safe[..., None])


def charge(U, N):
    Pl = plaquettes(U, N)
    w = {k: log_angle(P) for k, P in Pl.items()}
    S = 0.0
    for k1, k2, sgn in PAIRS:
        S += sgn * (w[k1] * w[k2]).sum()
    return S / (8.0 * np.pi ** 2)


def random_su2(eps, rng, shape):
    """小幅随机 SU(2) 元素场，shape 为格点形状。"""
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


def gauge_transform(U, N, eps, rng):
    """逐点随机重拨：U_mu(x) -> g(x) U_mu(x) g(x+mu)^-1。"""
    g = random_su2(eps, rng, (N, N, N, N))
    ginv = g.conj().transpose(0, 1, 2, 3, 5, 4)
    out = np.zeros_like(U)
    for mu in range(4):
        gm = np.roll(ginv, -1, axis=mu)
        out[mu] = g @ U[mu] @ gm
    return out


def add_fluctuation(U, N, amp, rng):
    """逐链接叠加随机曲率涨落（乘性小转动），模拟测度扰动。"""
    out = np.zeros_like(U)
    for mu in range(4):
        d = random_su2(amp, rng, (N, N, N, N))
        out[mu] = U[mu] @ d
    return out


def main():
    L = 1.0
    rho0 = 0.2
    rng = np.random.default_rng(1290)
    res = {}

    print('--- P1: 随机局域重拨（应精确不变）---')
    for N in (8, 12):
        U0 = make_links(N, L, rho0)
        q0 = charge(U0, N)
        diffs = []
        for eps in (1e-6, 1e-3, 5e-2):
            qg = charge(gauge_transform(U0, N, eps, rng), N)
            diffs.append(abs(qg - q0))
        print('N=%2d  Q0=%+.8f  最大偏差 %s' % (N, q0, ['%.2e' % d for d in diffs]))
        res['P1_N%d' % N] = dict(Q0=q0, diffs=diffs)

    print('--- P2: 保拓扑形变（尺度变化）---')
    for N in (8, 12):
        qs = []
        for rho in (0.15, 0.2, 0.25, 0.3):
            qs.append(charge(make_links(N, L, rho), N))
        print('N=%2d  rho=%s  Q=%s' % (N, [0.15, 0.2, 0.25, 0.3], ['%+.4f' % q for q in qs]))
        res['P2_N%d' % N] = qs

    print('--- P3: 随机曲率涨落下的 Q 分布 ---')
    for N in (8, 12):
        U0 = make_links(N, L, rho0)
        for amp in (0.01, 0.03, 0.06):
            qs = [charge(add_fluctuation(U0, N, amp, rng), N) for _ in range(12)]
            qs = np.array(qs)
            print('N=%2d amp=%.2f  mean=%+.4f  sd=%.2e  min=%+.4f max=%+.4f'
                  % (N, amp, qs.mean(), qs.std(), qs.min(), qs.max()))
            res['P3_N%d_amp%.2f' % (N, amp)] = dict(mean=float(qs.mean()), sd=float(qs.std()),
                                                    min=float(qs.min()), max=float(qs.max()))

    json.dump(res, open('_tools/_p1290_results.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    main()
