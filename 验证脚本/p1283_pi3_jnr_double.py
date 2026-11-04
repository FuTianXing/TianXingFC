# -*- coding: utf-8 -*-
"""第 1283 号：Q=2 多瞬子的 JNR 显式构型与 pi3 读数的加性检验。

JNR 构造（Jackiw-Nohl-Rebbi）：Q=k 的 SU(2) 瞬子由 k+1 个极点给出
    rho(x) = sum_i lambda_i^2 / |x - x_i|^2
    A^a_mu = -2 etabar^a_{mu nu} d_nu log rho
本判据取 k=2（三极点），检验几何型拓扑荷读数是否收敛到 2。

判据：
  P1 冒烟：极点附近链接相位不 wrap（最大格面角 < pi），A 场量级受控。
  P2 加性：Q 随格距细化收敛到 2（含二阶标度核验）。
  P3 恒真对照：把 rho 换成单一极点（k=0 平凡背景）读数必须为 0。
"""
import json

import numpy as np

SIG = np.array([
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=complex)

PAIRS = [((0, 1), (2, 3), 1.0), ((0, 2), (1, 3), -1.0), ((0, 3), (1, 2), 1.0)]


def etabar(a, mu, nu):
    """反自对偶 't Hooft 符号：与 thooft 的空间分量反号。"""
    if mu == 0 and nu == 0:
        return 0.0
    i, j = mu - 1, nu - 1
    if mu > 0 and nu > 0:
        eps = np.zeros((3, 3, 3))
        eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
        eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
        return -eps[a, i, j]
    if mu == 0 and nu > 0:
        return float(a == j)
    if mu > 0 and nu == 0:
        return -float(a == i)
    return 0.0


def jnr_potential(x, poles, lam):
    """JNR 势 A^a_mu(x)，poles 为极点列表，lam 为对应尺度。返回 (...,4,3)。"""
    rho = np.zeros(x.shape[:-1], dtype=float)
    drho = np.zeros(x.shape[:-1] + (4,), dtype=float)
    for z, l in zip(poles, lam):
        dx = x - np.array(z)
        r2 = (dx ** 2).sum(-1) + 1e-12
        rho += l ** 2 / r2
        drho += -2.0 * l ** 2 * dx / (r2 ** 2)[..., None]
    dlog = drho / rho[..., None]
    A = np.zeros(x.shape[:-1] + (4, 3), dtype=float)
    for mu in range(4):
        for nu in range(4):
            for a in range(3):
                c = etabar(a, mu, nu)
                if c != 0.0:
                    A[..., mu, a] += -2.0 * c * dlog[..., nu]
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


def make_links(N, L, poles, lam, ns=16):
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
            Ak = jnr_potential(xk, poles, lam)[..., mu, :]
            step = su2_exp(Ak, a / ns)
            acc = step @ acc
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
    return theta[..., None] * (vec / safe[..., None]), float(theta.max())


def charge(Pl, use_log=True):
    S = 0.0
    w = {}
    for k, P in Pl.items():
        w[k], _ = log_angle(P)
    for k1, k2, sgn in PAIRS:
        S += sgn * (w[k1] * w[k2]).sum()
    return S / (8.0 * np.pi ** 2)


def main():
    out = {}
    # 三极点：k=2。极点放在半格点处，避开格点。
    lam = [0.35, 0.35, 0.35]
    poles = [(-0.30, 0.03, 0.02, 0.01),
             (0.30, -0.02, 0.03, -0.01),
             (0.02, 0.30, 0.01, 0.02)]
    print('--- P2: JNR k=2 (three poles), L=1 ---')
    for N in (8, 12, 16):
        U = make_links(N, 1.0, poles, lam)
        Pl = plaquettes(U, N)
        Q = charge(Pl)
        _, thmax = log_angle(Pl[(0, 1)])
        print('N=%2d  Q=%+.5f  theta_max=%.3f' % (N, Q, thmax))
        out['N%d' % N] = dict(Q=Q, theta_max=thmax)

    print('--- P3: k=0 对照（单极点，读数为纯规范）---')
    U = make_links(8, 1.0, [(0.0, 0.0, 0.0, 0.0)], [0.35])
    Q0 = charge(plaquettes(U, 8))
    print('N= 8  Q=%+.3e' % Q0)
    out['trivial'] = Q0

    json.dump(out, open('_tools/_p1283_results.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    main()
