#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1383 号：收缩剖面 boost 的残余色散 q 的 a 扫描
判据 A1、A2、A3 加恒真对照 T。

第 1382 号改用 gamma 收缩剖面（I2）后，q=d/P^4 塌缩两个量级到
1.09e-5，三窗口逐位相同，能量守恒 3e-9，实测速度精确等于 v0。
本号判明这点残余是 O(a^2) 的真实格点效应，还是构造。

两档格距 a=0.05 (N=4000) 与 a=0.025 (N=8000)，L=200 固定。
每档拟合 d = alpha*P^2 + beta*P^4，比较 alpha、beta 的粗/细比：
  O(a^2) -> 比值 4；与 a 无关 -> 比值 1；O(a) -> 比值 2。
恒真对照：同一判据用在已知伪影协议 I1（静剖面）上，粗/细比应为 1。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1383_results.json')
LAM = 1.0
L = 200.0
DT = 0.01
T_END = 80.0
V0S = (0.2, 0.4, 0.6, 0.8)
W_DIST = 20.0
AS = (0.05, 0.025)


def force(phi, A):
    F = np.zeros_like(phi)
    F[1:-1] = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / A ** 2 - LAM * np.sin(phi[1:-1])
    return F


def relax(phi, A, dt=0.01, gamma=0.2, itmax=300000, tol=1e-10):
    p = phi.copy()
    p[0] = 0.0
    p[-1] = 2.0 * np.pi
    v = np.zeros_like(p)
    F = force(p, A)
    F[0] = F[-1] = 0.0
    for it in range(itmax):
        v = (v + 0.5 * dt * F) * (1.0 - gamma)
        p = p + dt * v
        p[0] = 0.0
        p[-1] = 2.0 * np.pi
        F = force(p, A)
        F[0] = F[-1] = 0.0
        v = v + 0.5 * dt * F
        if it % 500 == 0 and np.max(np.abs(F[1:-1])) < tol:
            break
    spring = 0.5 / A * np.sum((p[1:] - p[:-1]) ** 2)
    pot = A * LAM * np.sum(1.0 - np.cos(p))
    return p, spring + pot


def center_site(phi):
    idx = np.where((phi[:-1] < np.pi) & (phi[1:] >= np.pi))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    f0, f1 = phi[i] - np.pi, phi[i + 1] - np.pi
    frac = -f0 / (f1 - f0) if f1 != f0 else 0.0
    return i + frac


def make_initial(protocol, v0, phi_rest, A, Np):
    x = np.arange(Np) * A - L / 2.0
    gamma = 1.0 / np.sqrt(1.0 - v0 * v0)
    if protocol == 'I2':
        phi0 = 4.0 * np.arctan(np.exp(gamma * x))
        phid0 = -2.0 * gamma * v0 / np.cosh(gamma * x)
    else:  # I1: 静剖面 + 静剖面梯度速度场
        phi0 = phi_rest.copy()
        phid0 = np.zeros(Np)
        phid0[1:-1] = -v0 * (phi_rest[2:] - phi_rest[:-2]) / (2.0 * A)
    phi0[0] = 0.0
    phi0[-1] = 2.0 * np.pi
    phid0[0] = 0.0
    phid0[-1] = 0.0
    return phi0, phid0


def run_boost(phi0, phid0, A, Np):
    phi = phi0.copy()
    phid = phid0.copy()
    F = force(phi, A)
    ws = int(W_DIST / A)
    hist = {'t': [], 'X': [], 'Ew': [], 'Pw': [], 'Efull': []}
    steps = int(T_END / DT)
    for step in range(steps):
        phid = phid + 0.5 * DT * F
        phi = phi + DT * phid
        F = force(phi, A)
        phid = phid + 0.5 * DT * F
        if step % 100 == 0:
            t = step * DT
            xs = center_site(phi)
            if xs is None:
                continue
            n = np.arange(Np)
            mask = np.abs(n - xs) < ws
            kin = 0.5 * A * np.sum(phid[mask] ** 2)
            pot = A * LAM * np.sum(1.0 - np.cos(phi[mask]))
            idx = np.where(mask)[0]
            i0, i1 = idx.min(), idx.max()
            spr = 0.5 / A * np.sum((phi[i0 + 1:i1 + 1] - phi[i0:i1]) ** 2)
            dp = (phi[2:] - phi[:-2]) / (2.0 * A)
            inner = mask[1:-1]
            Pw = A * np.sum(phid[1:-1][inner] * dp[inner])
            Ef = A * np.sum(0.5 * phid ** 2) + 0.5 / A * np.sum((phi[1:] - phi[:-1]) ** 2) \
                + A * LAM * np.sum(1.0 - np.cos(phi))
            hist['t'].append(t)
            hist['X'].append(xs * A)
            hist['Ew'].append(kin + pot + spr)
            hist['Pw'].append(Pw)
            hist['Efull'].append(Ef)
    return hist


def measure(protocol, A):
    Np = int(round(L / A))
    n = np.arange(Np)
    phi_rest, M = relax(4.0 * np.arctan(np.exp(n * A - L / 2.0)), A)
    rows = []
    drift_max = 0.0
    r2_min = 1.0
    for v0 in V0S:
        phi0, phid0 = make_initial(protocol, v0, phi_rest, A, Np)
        hist = run_boost(phi0, phid0, A, Np)
        t = np.array(hist['t'])
        Es = np.array(hist['Efull'])
        drift_max = max(drift_max, abs(Es[-1] - Es[0]) / abs(Es[0]))
        sel = (t >= 60.0) & (t <= 78.0)
        X = np.array(hist['X'])[sel]
        cf = np.polyfit(t[sel], X, 1)
        pred = np.polyval(cf, t[sel])
        r2 = 1.0 - np.sum((X - pred) ** 2) / np.sum((X - np.mean(X)) ** 2)
        r2_min = min(r2_min, r2)
        E = float(np.mean(np.array(hist['Ew'])[sel]))
        P = float(np.mean(np.array(hist['Pw'])[sel]))
        rows.append({'v0': v0, 'vk': cf[0], 'E': E, 'P': P,
                     'd': E * E - P * P - M * M})
    # 两项拟合 d = alpha P^2 + beta P^4
    P2 = np.array([r['P'] ** 2 for r in rows])
    d = np.array([r['d'] for r in rows])
    beta, alpha = np.polyfit(P2, d, 1)  # d = beta*(P^2)^2 + alpha*P^2
    resid = float(np.max(np.abs(d - (alpha * P2 + beta * P2 ** 2))))
    return {'M': M, 'rows': rows, 'alpha': float(alpha), 'beta': float(beta),
            'resid': resid, 'drift_max': drift_max, 'r2_min': r2_min}


def main():
    res = {(p, a): None for p in ('I2', 'I1') for a in AS}

    for protocol in ('I2', 'I1'):
        for a in AS:
            print('=== %s  a=%.4f ===' % (protocol, a))
            r = measure(protocol, a)
            res[(protocol, a)] = r
            print('  M=%.6f alpha=%+.6e beta=%+.6e resid=%.2e drift=%.1e r2min=%.7f'
                  % (r['M'], r['alpha'], r['beta'], r['resid'], r['drift_max'], r['r2_min']))
            for row in r['rows']:
                print('    v0=%.2f vk=%.5f d=%+.4e' % (row['v0'], row['vk'], row['d']))

    print('=== A1 实现检查（I2 两档）===')
    ok1 = all(res[('I2', a)]['drift_max'] < 1e-7 and res[('I2', a)]['r2_min'] > 0.99999
              for a in AS)
    print('  守恒与匀速 -> %s' % ('PASS' if ok1 else 'FAIL'))

    print('=== A2 粗/细比（I2 收缩剖面）===')
    c, f = res[('I2', AS[0])], res[('I2', AS[1])]
    ratio_alpha = c['alpha'] / f['alpha'] if abs(f['alpha']) > 1e-15 else float('nan')
    ratio_beta = c['beta'] / f['beta'] if abs(f['beta']) > 1e-15 else float('nan')
    print('  alpha: %+.4e / %+.4e = %.3f' % (c['alpha'], f['alpha'], ratio_alpha))
    print('  beta : %+.4e / %+.4e = %.3f' % (c['beta'], f['beta'], ratio_beta))
    # O(a^2) 判据：比值 4±0.6；与 a 无关判据：比值 1±0.2
    a2_alpha = abs(ratio_alpha - 4.0) < 0.6
    const_alpha = abs(ratio_alpha - 1.0) < 0.2
    print('  alpha 判读: %s' % ('O(a^2)' if a2_alpha else
                              ('与 a 无关' if const_alpha else '其他')))

    print('=== A3 a->0 外推（线性 a^2 模型）===')
    alpha0 = f['alpha'] - (c['alpha'] - f['alpha']) / 3.0
    beta0 = f['beta'] - (c['beta'] - f['beta']) / 3.0
    print('  alpha0=%+.4e  beta0=%+.4e' % (alpha0, beta0))

    print('=== T 恒真对照：I1 静剖面协议 ===')
    c1, f1 = res[('I1', AS[0])], res[('I1', AS[1])]
    ratio_alpha_i1 = c1['alpha'] / f1['alpha'] if abs(f1['alpha']) > 1e-15 else float('nan')
    ratio_beta_i1 = c1['beta'] / f1['beta'] if abs(f1['beta']) > 1e-15 else float('nan')
    print('  alpha 比=%.3f  beta 比=%.3f（应与 I2 的 %.3f 明显不同，'
          '且 I1 的 alpha 为辐射污染量级）'
          % (ratio_alpha_i1, ratio_beta_i1, ratio_alpha))
    okT = abs(ratio_alpha - ratio_alpha_i1) > 0.5 or abs(c['alpha']) < abs(c1['alpha']) / 10
    print('  区分力 -> %s' % ('PASS' if okT else 'FAIL'))

    n_pass = sum([ok1, a2_alpha or const_alpha, okT])
    print('=== 汇总 %d/3 ===' % n_pass)

    out = {'I2': {str(a): res[('I2', a)] for a in AS},
           'I1': {str(a): res[('I1', a)] for a in AS},
           'ratio_alpha': ratio_alpha, 'ratio_beta': ratio_beta,
           'alpha0': alpha0, 'beta0': beta0,
           'a2_alpha': a2_alpha, 'const_alpha': const_alpha,
           'summary': {'pass': n_pass, 'total': 3}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
