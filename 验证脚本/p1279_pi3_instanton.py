# -*- coding: utf-8 -*-
"""第 1279 号：pi3 载体判据 P1 至 P3。

对象：四维格点上 BPST 单瞬子的几何型拓扑荷。
构造：链接取沿直线的路径有序指数（中点法分步），底场为标准 BPST 解。
读数：格面转角的对数化角参数 omega = theta * n_hat，再作 eps 收缩
      Q = (1/8 pi^2) * sum_x (w01.w23 - w02.w13 + w03.w12)
      归一化由单瞬子的连续期望 Q=1 定标（见注记）。
判据：
  P1 对象存在：格面角全在主值区内，Q 与最近整数偏差在阈值内。
  P2 恒真检验：去掉对数化（改用 Re Tr(U_p U_q) 型读数），整值性必须破坏。
  P3 多档扫描：Q 随 N 增大收敛到 1；真空构型给 0。
"""
import json
import sys

import numpy as np

SIG = np.array([
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=complex)

# 三对平面对的 eps 收缩系数：sum_{munurhosigma} eps * w_munu w_rhosigma = 4*S
PAIRS = [((0, 1), (2, 3), 1.0), ((0, 2), (1, 3), -1.0), ((0, 3), (1, 2), 1.0)]


def thooft(a, mu, nu):
    """'t Hooft 符号（instanton 型）。索引 0 为时间（4），1..3 为空间。"""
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
    """BPST 规范势 A^a_mu(x)，返回 shape (..., 4, 3)。"""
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
    """exp(i * dt * A^a sigma^a / 2)，A shape (..., 3)。"""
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


def make_links(N, a, rho, ns=24):
    """按路径有序指数构造四方向链接。"""
    grid = np.stack(np.meshgrid(*[np.arange(N)] * 4, indexing='ij'), axis=-1).astype(float)
    x0 = grid * a - 0.5 * N * a
    U = np.zeros((4, N, N, N, N, 2, 2), dtype=complex)
    for mu in range(4):
        acc = np.broadcast_to(np.eye(2, dtype=complex), (N, N, N, N, 2, 2)).copy()
        for k in range(ns):
            t = (k + 0.5) / ns
            xk = x0.copy()
            xk[..., mu] += t * a
            Ak = gauge_potential(xk, rho)[..., mu, :]
            step = su2_exp(Ak, a / ns)
            acc = step @ acc
        U[mu] = acc
    return U


def plaquettes(U, N):
    """六个平面的格面矩阵，只取内部点（开放边界，防周期回绕撕出假曲率）。
    返回 shape ((N-1)^4, 2, 2) 的字典，键 (mu,nu) 且 mu<nu。"""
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


def log_angle(P, use_sin=False):
    """SU(2) 矩阵的对数化：返回 omega 向量 (...,3)，theta 取主值 [0,pi]。"""
    u0 = (P[..., 0, 0].real + P[..., 1, 1].real) / 2.0
    u0 = np.clip(u0, -1.0, 1.0)
    theta = np.arccos(u0)
    vec = np.zeros(u0.shape + (3,), dtype=float)
    for a in range(3):
        tr = P[..., 0, 0] * SIG[a][0, 0] + P[..., 0, 1] * SIG[a][1, 0] \
            + P[..., 1, 0] * SIG[a][0, 1] + P[..., 1, 1] * SIG[a][1, 1]
        vec[..., a] = np.imag(tr) / 2.0
    sn = np.sqrt((vec ** 2).sum(-1))
    safe = np.where(sn > 1e-12, sn, 1.0)
    if use_sin:
        omega = vec  # 未对数化对照：直接取 Im 部分（sin(theta) n_hat）
    else:
        omega = theta[..., None] * (vec / safe[..., None])
    return omega, theta.max()


def topological_charge(Pl, use_log=True):
    vols = np.prod(next(iter(Pl.values())).shape[:4])
    if use_log:
        S = 0.0
        angles = {}
        for k, P in Pl.items():
            w, _ = log_angle(P)
            angles[k] = w
        for k1, k2, sgn in PAIRS:
            S += sgn * (angles[k1] * angles[k2]).sum()
        return S / (8.0 * np.pi ** 2)
    S = 0.0
    for k1, k2, sgn in PAIRS:
        S += sgn * (Pl[k1] * Pl[k2]).real.sum()
    return S / (8.0 * np.pi ** 2)


def plaquette_readout(Pl):
    """未对数化的对照读数：用 Re Tr(U_p U_q) 作替身（同一 eps 收缩结构）。"""
    S = 0.0
    for k1, k2, sgn in PAIRS:
        tr = (Pl[k1] @ Pl[k2]).real.sum()
        S += sgn * tr
    return S / (8.0 * np.pi ** 2)


def vacuum_links(N):
    return np.broadcast_to(np.eye(2, dtype=complex), (4, N, N, N, N, 2, 2)).copy()


def main():
    res = {}
    rho_over_a = 4.0
    print('--- P1 / P3: BPST instanton, rho/a = %.1f ---' % rho_over_a)
    for N in (12, 16, 20, 24):
        a = 1.0 / N
        rho = 0.2  # 固定物理半径，只细化格距
        U = make_links(N, a, rho)
        Pl = plaquettes(U, N)
        Q, thmax = log_angle_max_and_Q(Pl)
        Qn = plaquette_readout(Pl)
        Qsin, _ = log_angle_max_and_Q(Pl, use_sin=True)
        res[N] = dict(Q=float(Q), Q_nolog=float(Qsin), Q_naive=float(Qn), theta_max=float(thmax))
        print('N=%2d  a=%.4f  Q(log)=%+.6f  round=%+d  dev=%.2e  Q(nolog)=%+.6f  theta_max=%.3f'
              % (N, a, Q, round(Q), abs(Q - round(Q)), Qsin, thmax))
    Qv, thv = log_angle_max_and_Q(plaquettes(vacuum_links(4), 4))
    print('vacuum: Q(log)=%+.3e  theta_max=%.3e' % (Qv, thv))
    res['vacuum'] = dict(Q=float(Qv), theta_max=float(thv))
    json.dump(res, open('_tools/_p1279_results.json', 'w'), indent=1)
    return res


def log_angle_max_and_Q(Pl, use_sin=False):
    angles = {}
    thmax = 0.0
    for k, P in Pl.items():
        w, t = log_angle(P, use_sin)
        angles[k] = w
        thmax = max(thmax, float(t))
    S = 0.0
    for k1, k2, sgn in PAIRS:
        S += sgn * (angles[k1] * angles[k2]).sum()
    return S / (8.0 * np.pi ** 2), thmax


if __name__ == '__main__':
    main()
