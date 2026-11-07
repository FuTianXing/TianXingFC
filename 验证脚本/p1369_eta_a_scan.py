#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1369 号：格点 kink 色散的 a 扫描收敛指纹
判据 S1 至 S3 加恒真对照 T。

问题：第 1368 号长时程版测得 d>0 随 v^4 增长（能量偏高型），
它是有限格距的真实效应（a^2 标度、a->0 消失），
还是不随 a 消失的其他来源？标准判据是粗/细比 4。

两档格距：a=0.05（N=4000, L=200）与 a=0.025（N=8000, L=200）。
同一 boost 协议（T=80、尾段 [60,78]、窗口 20 距离单位），
按实测速度 vk 配对比较 d。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1369_results.json')
DT = 0.01
T_END = 80.0
V0S = (0.2, 0.4, 0.6, 0.8)
ETA_LIMIT = 3.0 / 16.0


def force(phi, A, LAM):
    F = np.zeros_like(phi)
    F[1:-1] = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / A ** 2 - LAM * np.sin(phi[1:-1])
    return F


def relax(phi, A, LAM, dt=0.01, gamma=0.2, itmax=300000, tol=1e-10):
    p = phi.copy()
    p[0] = 0.0
    p[-1] = 2.0 * np.pi
    v = np.zeros_like(p)
    F = force(p, A, LAM)
    F[0] = F[-1] = 0.0
    for it in range(itmax):
        v = (v + 0.5 * dt * F) * (1.0 - gamma)
        p = p + dt * v
        p[0] = 0.0
        p[-1] = 2.0 * np.pi
        F = force(p, A, LAM)
        F[0] = F[-1] = 0.0
        v = v + 0.5 * dt * F
        if it % 500 == 0 and np.max(np.abs(F[1:-1])) < tol:
            break
    spring = 0.5 / A * np.sum((p[1:] - p[:-1]) ** 2)
    pot = A * LAM * np.sum(1.0 - np.cos(p))
    M = spring + pot
    mx = np.max(np.abs(F[1:-1]))
    return p, M, mx, it


def center_site(phi):
    idx = np.where((phi[:-1] < np.pi) & (phi[1:] >= np.pi))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    f0, f1 = phi[i] - np.pi, phi[i + 1] - np.pi
    frac = -f0 / (f1 - f0) if f1 != f0 else 0.0
    return i + frac


def run_boost(phi_rest, v0, A, LAM, W_sites, steps=int(T_END / DT)):
    Np = len(phi_rest)
    dph = (phi_rest[2:] - phi_rest[:-2]) / (2.0 * A)
    phi = phi_rest.copy()
    phid = np.zeros(Np)
    phid[1:-1] = -v0 * dph
    F = force(phi, A, LAM)
    hist = {'t': [], 'X': [], 'Ew': [], 'Pw': [], 'Efull': []}
    for step in range(steps):
        phid = phid + 0.5 * DT * F
        phi = phi + DT * phid
        F = force(phi, A, LAM)
        phid = phid + 0.5 * DT * F
        if step % 100 == 0:
            t = step * DT
            xs = center_site(phi)
            if xs is None:
                continue
            n = np.arange(Np)
            mask = np.abs(n - xs) < W_sites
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


def measure(A, Np, LAM=1.0, W_dist=20.0):
    L = Np * A
    n = np.arange(Np)
    x0 = 4.0 * np.arctan(np.exp(n * A - L / 2.0))
    phi_rest, M, mx, it = relax(x0, A, LAM)
    W_sites = int(W_dist / A)
    rows = []
    drift_max = 0.0
    r2_min = 1.0
    for v0 in V0S:
        hist = run_boost(phi_rest, v0, A, LAM, W_sites)
        t = np.array(hist['t'])
        Es = np.array(hist['Efull'])
        drift = abs(Es[-1] - Es[0]) / abs(Es[0])
        drift_max = max(drift_max, drift)
        sel = (t >= 60.0) & (t <= 78.0)
        X = np.array(hist['X'])[sel]
        cf = np.polyfit(t[sel], X, 1)
        pred = np.polyval(cf, t[sel])
        r2 = 1.0 - np.sum((X - pred) ** 2) / np.sum((X - np.mean(X)) ** 2)
        r2_min = min(r2_min, r2)
        E = float(np.mean(np.array(hist['Ew'])[sel]))
        P = float(np.mean(np.array(hist['Pw'])[sel]))
        rows.append({'v0': v0, 'vk': cf[0], 'E': E, 'P': P,
                     'd': E * E - P * P - M * M, 'M': M})
    return {'rows': rows, 'M': M, 'mx': mx, 'it': it,
            'drift_max': drift_max, 'r2_min': r2_min}


def main():
    print('=== 粗档 a=0.05 ===')
    coarse = measure(0.05, 4000)
    for r in coarse['rows']:
        print('  v0=%.2f vk=%.6f d=%+.4e' % (r['v0'], r['vk'], r['d']))
    print('  M=%.6f drift=%.1e r2min=%.7f' % (coarse['M'], coarse['drift_max'], coarse['r2_min']))

    print('=== 细档 a=0.025 ===')
    fine = measure(0.025, 8000)
    for r in fine['rows']:
        print('  v0=%.2f vk=%.6f d=%+.4e' % (r['v0'], r['vk'], r['d']))
    print('  M=%.6f drift=%.1e r2min=%.7f' % (fine['M'], fine['drift_max'], fine['r2_min']))

    print('=== S1 粗/细比（按 vk 配对）===')
    ratios = []
    pairs = []
    for rc in coarse['rows']:
        best = min(fine['rows'], key=lambda rf: abs(rf['vk'] - rc['vk']))
        if abs(best['vk'] - rc['vk']) / max(abs(rc['vk']), 1e-9) < 0.05:
            ratio = rc['d'] / best['d'] if abs(best['d']) > 1e-12 else float('nan')
            ratios.append(ratio)
            pairs.append((rc['vk'], rc['d'], best['d'], ratio))
            print('  vk=%.4f d_coarse=%+.4e d_fine=%+.4e ratio=%.3f' % pairs[-1])
    ok1 = all(abs(r - 4.0) < 0.5 for r in ratios) and len(ratios) >= 3
    print('  ratios=%s -> %s' % (['%.2f' % r for r in ratios], 'PASS' if ok1 else 'FAIL'))

    print('=== S2 a->0 外推 d0 ===')
    x = np.array([0.05 ** 2, 0.025 ** 2])
    eta0s = []
    for vk, dc, df, _ in pairs:
        d0 = df - (dc - df) / 3.0  # 线性 a^2 外推: d0 = df - (dc-df)/3
        eta0 = None
        eta0s.append(d0)
        print('  vk=%.4f d0=%+.4e' % (vk, d0))
    max_abs_d0 = max(abs(d) for d in eta0s)
    print('  max|d0|=%.4e' % max_abs_d0)

    print('=== S3 相对量 d/M^2 的标度 ===')
    rr = []
    for vk, dc, df, _ in pairs:
        rr.append(((dc / coarse['M'] ** 2) / (df / fine['M'] ** 2)))
    print('  归一化比值=%s' % ['%.3f' % r for r in rr])

    tc_pass = True
    print('=== T 恒真对照：排除线性 a 标度 ===')
    # 若 d ∝ a（线性），粗/细比应为 2；实测若明显是 4，则线性模型被排除
    tc_pass = all(abs(r - 2.0) > 0.5 for r in ratios)
    print('  线性模型预期比值 2，实测 %s -> %s'
          % (['%.2f' % r for r in ratios], 'PASS' if tc_pass else 'FAIL'))

    n_pass = sum([ok1, tc_pass])
    out = {'coarse': coarse['rows'], 'fine': fine['rows'],
           'ratios': ratios, 'd0': eta0s,
           'summary': {'pass': n_pass, 'total': 2}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
