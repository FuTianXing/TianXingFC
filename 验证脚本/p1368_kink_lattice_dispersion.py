#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1368 号：格点 kink 色散的洛伦兹破坏系数（离散动力学的物理值）
判据 Q1 至 Q4 加恒真对照 T。

与第 1349/1354/1360 号的区别：那些号用「连续剖面采样 + 差分能量」，
第 1364 号证明其 eta 是差分截断伪影（谱微分归零）。本号直接用
格点哈密顿（弹簧项是格点上精确的相互作用，无差分截断）、阻尼弛豫
的离散精确 kink、Verlet 演化加窗口协议（窗口跟随 kink，辐射在窗外），
测色散分解。读数是格点动力学的物理洛伦兹破坏系数。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1368_results.json')
A = 0.05
LAM = 1.0
N = 4000
L = N * A
DT = 0.01
T_END = 80.0
V0S = (0.2, 0.4, 0.6, 0.8)
W_SITES = 400  # 窗口半径（格点），= 20 距离单位


def force(phi):
    F = np.zeros_like(phi)
    F[1:-1] = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / A ** 2 - LAM * np.sin(phi[1:-1])
    return F


def relax(phi, dt=0.01, gamma=0.2, itmax=300000, tol=1e-10):
    p = phi.copy()
    p[0] = 0.0
    p[-1] = 2.0 * np.pi
    v = np.zeros_like(p)
    F = force(p)
    F[0] = F[-1] = 0.0
    for it in range(itmax):
        v = (v + 0.5 * dt * F) * (1.0 - gamma)
        p = p + dt * v
        p[0] = 0.0
        p[-1] = 2.0 * np.pi
        F = force(p)
        F[0] = F[-1] = 0.0
        v = v + 0.5 * dt * F
        if it % 200 == 0 and np.max(np.abs(F[1:-1])) < tol:
            break
    spring = 0.5 / A * np.sum((p[1:] - p[:-1]) ** 2)
    pot = A * LAM * np.sum(1.0 - np.cos(p))
    M = spring + pot
    mx = np.max(np.abs(F[1:-1]))
    return p, M, mx, it


def hamiltonian(phi, phid):
    spring = 0.5 / A * np.sum((phi[1:] - phi[:-1]) ** 2)
    pot = A * LAM * np.sum(1.0 - np.cos(phi))
    return A * np.sum(0.5 * phid ** 2) + spring + pot


def center_site(phi):
    idx = np.where((phi[:-1] < np.pi) & (phi[1:] >= np.pi))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    f0, f1 = phi[i] - np.pi, phi[i + 1] - np.pi
    frac = -f0 / (f1 - f0) if f1 != f0 else 0.0
    return i + frac


def window_EP(phi, phid, x_site):
    n = np.arange(len(phi))
    mask = np.abs(n - x_site) < W_SITES
    kin = 0.5 * A * np.sum(phid[mask] ** 2)
    pot = A * LAM * np.sum(1.0 - np.cos(phi[mask]))
    idx = np.where(mask)[0]
    i0, i1 = idx.min(), idx.max()
    spr = 0.5 / A * np.sum((phi[i0 + 1:i1 + 1] - phi[i0:i1]) ** 2)
    dp = (phi[2:] - phi[:-2]) / (2.0 * A)
    inner = mask[1:-1]
    Pw = A * np.sum(phid[1:-1][inner] * dp[inner])
    return kin + pot + spr, Pw


def run_boost(phi_rest, v0, steps=int(T_END / DT)):
    dph = (phi_rest[2:] - phi_rest[:-2]) / (2.0 * A)
    phi = phi_rest.copy()
    phid = np.zeros(N)
    phid[1:-1] = -v0 * dph
    F = force(phi)
    hist = {'t': [], 'X': [], 'Ew': [], 'Pw': [], 'Efull': []}
    for step in range(steps):
        phid = phid + 0.5 * DT * F
        phi = phi + DT * phid
        F = force(phi)
        phid = phid + 0.5 * DT * F
        if step % 100 == 0:
            t = step * DT
            xs = center_site(phi)
            if xs is None:
                continue
            Ew, Pw = window_EP(phi, phid, xs)
            hist['t'].append(t)
            hist['X'].append(xs * A)
            hist['Ew'].append(Ew)
            hist['Pw'].append(Pw)
            hist['Efull'].append(hamiltonian(phi, phid))
    return hist


def Q1(M, mx, it):
    return {'pass': (M < 8.0) and (mx < 1e-9), 'M': M, 'mx': mx, 'it': it}


def Q2(hist):
    Es = np.array(hist['Efull'])
    drift = abs(Es[-1] - Es[0]) / abs(Es[0])
    return {'pass': drift < 1e-6, 'drift': drift}


def Q3(hist):
    t = np.array(hist['t'])
    X = np.array(hist['X'])
    sel = (t >= 60.0) & (t <= 78.0)
    cf = np.polyfit(t[sel], X[sel], 1)
    pred = np.polyval(cf, t[sel])
    r2 = 1.0 - np.sum((X[sel] - pred) ** 2) / np.sum((X[sel] - np.mean(X[sel])) ** 2)
    return {'pass': r2 > 0.99999, 'r2': r2, 'vk': cf[0]}


def Q4(phi_rest, M):
    rows = []
    for v0 in V0S:
        hist = run_boost(phi_rest, v0)
        q2 = Q2(hist)
        q3 = Q3(hist)
        t = np.array(hist['t'])
        sel = (t >= 60.0) & (t <= 78.0)
        E = float(np.mean(np.array(hist['Ew'])[sel]))
        P = float(np.mean(np.array(hist['Pw'])[sel]))
        rows.append({'v0': v0, 'vk': q3['vk'], 'E': E, 'P': P,
                     'd': E * E - P * P - M * M,
                     'conserved': q2['pass'], 'r2': q3['r2']})
        print('  v0=%.2f vk=%.6f Ew=%.8f Pw=%.8f d=%+.4e drift_ok=%s r2=%.6f'
              % (v0, q3['vk'], E, P, rows[-1]['d'], q2['pass'], q3['r2']))
    arr = np.array([(r['vk'], r['E'], r['P'], r['d']) for r in rows])
    X = arr[:, 2] ** 2
    Y = -arr[:, 3] / X
    c4, c2 = np.polyfit(X, Y, 1)
    eta = c4 / (A * A / 12.0)
    resid = np.max(np.abs(Y - (c2 + c4 * X)))
    # 拟合可信性门槛：残差超过 1e-4 即读数不可用（辐射或窗口污染）
    ok = resid < 1e-4 and abs(c4) > 0.0
    return {'pass': ok, 'rows': rows, 'c2': c2, 'c4': c4, 'eta': eta,
            'resid': resid}


def T_control(phi_rest):
    phi = phi_rest.copy()
    dph = (phi_rest[2:] - phi_rest[:-2]) / (2.0 * A)
    phid = np.zeros(N)
    phid[1:-1] = -0.4 * dph
    F = force(phi)
    dt_big = DT * 100.0
    steps = int(20.0 / dt_big)
    E_prev = hamiltonian(phi, phid)
    drift = 0.0
    for step in range(steps):
        phid = phid + 0.5 * dt_big * F
        phi = phi + dt_big * phid
        F = force(phi)
        phid = phid + 0.5 * dt_big * F
        E = hamiltonian(phi, phid)
        drift = max(drift, abs(E - E_prev) / abs(E_prev))
    return {'pass': drift > 1e-4, 'drift': drift}


def main():
    n = np.arange(N)
    x0 = 4.0 * np.arctan(np.exp(n * A - L / 2.0))
    phi_rest, M, mx, it = relax(x0)
    q1 = Q1(M, mx, it)
    print('=== Q1 弛豫静 kink ===')
    print('  M=%.8f (连续 8) maxg=%.2e it=%d -> %s'
          % (M, mx, it, 'PASS' if q1['pass'] else 'FAIL'))

    hist = run_boost(phi_rest, 0.4)
    q2 = Q2(hist)
    print('=== Q2 全链能量守恒（v0=0.4）===')
    print('  drift=%.2e -> %s' % (q2['drift'], 'PASS' if q2['pass'] else 'FAIL'))

    q3 = Q3(hist)
    print('=== Q3 匀速性 ===')
    print('  R2=%.8f vk=%.6f -> %s' % (q3['r2'], q3['vk'], 'PASS' if q3['pass'] else 'FAIL'))

    print('=== Q4 窗口色散分解 ===')
    q4 = Q4(phi_rest, M)
    print('  c2=%.4e c4=%.4e eta=%.6f resid=%.2e' % (q4['c2'], q4['c4'], q4['eta'], q4['resid']))
    print('  对照: 3/16=%.6f, 二阶差分伪影 0.184097, 连续极限 0' % (3.0 / 16.0))

    tc = T_control(phi_rest)
    print('=== T 恒真对照：dt 放大 100 倍 ===')
    print('  drift=%.2e -> %s' % (tc['drift'], 'PASS' if tc['pass'] else 'FAIL'))

    n_pass = sum(1 for x in (q1, q2, q3, q4, tc) if x['pass'])
    print('=== 汇总 %d/5 ===' % n_pass)

    out = {'Q1': q1, 'Q2': q2, 'Q3': q3, 'Q4': q4, 'T': tc,
           'summary': {'pass': n_pass, 'total': 5}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
