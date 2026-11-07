#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1382 号：格点 kink 色散读数的协议稳定性审计
判据 S1、S2 加恒真对照 T。

第 1369 号查明 d=E^2-P^2-M^2>0 与格距无关（粗/细比 1.01~1.03），
与连续极限严格洛伦兹矛盾，嫌疑指向 boost 初值协议。本号不问「精确模态
怎么求」，先问「d 换协议稳不稳」——这是第 1364 号抓出 3/16 伪影的同型审计。

两个扫描维度：
  V 维：4 种 boost 初值协议（静剖面平移 / 连续 boost 剖面 / 收缩剖面+弱速度场 /
        静剖面+boost 速度场），分离「剖面收缩」与「速度场幅度」两个因素。
  W 维：3 档窗口宽度（10、20、40 距离单位），检查窗口边界污染。

比较量取 q = d / P^4，按实测 vk 插值到 vk*=0.5 后对照，避免单点配对偏差。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1382_results.json')
A = 0.05
LAM = 1.0
N = 4000
L = N * A
DT = 0.01
T_END = 80.0
V0S = (0.2, 0.4, 0.6, 0.8)
W_DISTS = (10.0, 20.0, 40.0)
VK_STAR = 0.5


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


def make_initial(protocol, v0, phi_rest, n):
    """返回 (phi0, phid0)。四种协议分离剖面与速度场两个因素。"""
    x = n * A - L / 2.0
    gamma = 1.0 / np.sqrt(1.0 - v0 * v0)
    dph_rest = (phi_rest[2:] - phi_rest[:-2]) / (2.0 * A)
    phi_boost = 4.0 * np.arctan(np.exp(gamma * x))
    dph_boost = 2.0 * gamma / np.cosh(gamma * x)

    phi0 = np.zeros(N)
    phid0 = np.zeros(N)
    if protocol == 'I1':  # 静剖面 + 静剖面梯度速度场（第 1368/1369 号原协议）
        phi0 = phi_rest.copy()
        phid0[1:-1] = -v0 * dph_rest
    elif protocol == 'I2':  # 连续 boost 的 t=0 切片：剖面按 gamma 收缩，速度场带 gamma
        phi0 = phi_boost
        phid0 = -2.0 * gamma * v0 / np.cosh(gamma * x)
    elif protocol == 'I3':  # 收缩剖面 + 不带 gamma 的速度场
        phi0 = phi_boost
        phid0[1:-1] = -v0 * dph_boost[1:-1]
    elif protocol == 'I4':  # 静剖面 + boost 速度场（不收缩）
        phi0 = phi_rest.copy()
        phid0 = -2.0 * gamma * v0 / np.cosh(x)
    phi0[0] = 0.0
    phi0[-1] = 2.0 * np.pi
    phid0[0] = 0.0
    phid0[-1] = 0.0
    return phi0, phid0


def run_boost(phi0, phid0, steps=int(T_END / DT)):
    phi = phi0.copy()
    phid = phid0.copy()
    F = force(phi)
    hist = {'t': [], 'X': [], 'Ew': [[] for _ in W_DISTS],
            'Pw': [[] for _ in W_DISTS], 'Efull': []}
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
            n = np.arange(N)
            dp = (phi[2:] - phi[:-2]) / (2.0 * A)
            for k, wd in enumerate(W_DISTS):
                ws = int(wd / A)
                mask = np.abs(n - xs) < ws
                kin = 0.5 * A * np.sum(phid[mask] ** 2)
                pot = A * LAM * np.sum(1.0 - np.cos(phi[mask]))
                idx = np.where(mask)[0]
                i0, i1 = idx.min(), idx.max()
                spr = 0.5 / A * np.sum((phi[i0 + 1:i1 + 1] - phi[i0:i1]) ** 2)
                inner = mask[1:-1]
                Pw = A * np.sum(phid[1:-1][inner] * dp[inner])
                hist['Ew'][k].append(kin + pot + spr)
                hist['Pw'][k].append(Pw)
            Ef = A * np.sum(0.5 * phid ** 2) + 0.5 / A * np.sum((phi[1:] - phi[:-1]) ** 2) \
                + A * LAM * np.sum(1.0 - np.cos(phi))
            hist['t'].append(t)
            hist['X'].append(xs * A)
            hist['Efull'].append(Ef)
    return hist


def measure(protocol, M, phi_rest):
    """返回四档速度的 (vk, q_w[k], q_full)，q=d/P^4。"""
    n = np.arange(N)
    rows = []
    drift_max = 0.0
    r2_min = 1.0
    for v0 in V0S:
        phi0, phid0 = make_initial(protocol, v0, phi_rest, n)
        hist = run_boost(phi0, phid0)
        t = np.array(hist['t'])
        Es = np.array(hist['Efull'])
        drift_max = max(drift_max, abs(Es[-1] - Es[0]) / abs(Es[0]))
        sel = (t >= 60.0) & (t <= 78.0)
        X = np.array(hist['X'])[sel]
        cf = np.polyfit(t[sel], X, 1)
        pred = np.polyval(cf, t[sel])
        r2 = 1.0 - np.sum((X - pred) ** 2) / np.sum((X - np.mean(X)) ** 2)
        r2_min = min(r2_min, r2)
        vk = cf[0]
        qw = []
        for k in range(len(W_DISTS)):
            E = float(np.mean(np.array(hist['Ew'][k])[sel]))
            P = float(np.mean(np.array(hist['Pw'][k])[sel]))
            d = E * E - P * P - M * M
            qw.append(d / P ** 4 if abs(P) > 1e-9 else float('nan'))
        Efull = float(np.mean(Es[sel]))
        Pfull = float(np.mean(np.array(hist['Pw'][1])[sel]))
        qfull = (Efull * Efull - Pfull * Pfull - M * M) / Pfull ** 4
        rows.append({'v0': v0, 'vk': vk, 'qw': qw, 'qfull': qfull})
    return {'rows': rows, 'drift_max': drift_max, 'r2_min': r2_min}


def interp_q(rows, k):
    """把 q(vk) 插值到 vk*=0.5；窗口协议 k=None 表示全链能量。"""
    key = 'qfull' if k is None else 'qw'
    vks = np.array([r['vk'] for r in rows])
    qs = np.array([r[key] if k is None else r[key][k] for r in rows])
    o = np.argsort(vks)
    return float(np.interp(VK_STAR, vks[o], qs[o]))


def main():
    n = np.arange(N)
    phi_rest, M = relax(4.0 * np.arctan(np.exp(n * A - L / 2.0)))
    print('静 kink: M=%.6f' % M)

    protocols = ('I1', 'I2', 'I3', 'I4')
    results = {}
    print('=== V 维：四种 boost 初值协议 ===')
    for p in protocols:
        results[p] = measure(p, M, phi_rest)
        q = interp_q(results[p]['rows'], 1)  # W=20
        print('  %s  q(vk=0.5, W=20)=%+.6e  drift=%.1e  r2min=%.7f'
              % (p, q, results[p]['drift_max'], results[p]['r2_min']))
        for r in results[p]['rows']:
            print('      v0=%.2f vk=%.5f qw=%s' %
                  (r['v0'], r['vk'], ['%+.3e' % x for x in r['qw']]))

    print('=== S1 初值协议稳定性（q 在 W=20）===')
    qs_v = {p: interp_q(results[p]['rows'], 1) for p in protocols}
    vals = np.array([abs(q) for q in qs_v.values()])
    spread_v = (vals.max() - vals.min()) / np.mean(vals)
    print('  q=%s  散布=%.3f' % ({k: '%+.4e' % v for k, v in qs_v.items()}, spread_v))
    ok1 = spread_v < 0.10
    print('  稳健性判据（散布<10%%）-> %s' % ('PASS（d 是物理量）' if ok1 else 'FAIL（d 是构造伪影）'))

    print('=== S2 窗口宽度稳定性（I1 协议）===')
    qs_w = [interp_q(results['I1']['rows'], k) for k in range(len(W_DISTS))]
    vals_w = np.array([abs(q) for q in qs_w])
    spread_w = (vals_w.max() - vals_w.min()) / np.mean(vals_w)
    print('  W=%s  q=%s  散布=%.3f'
          % (W_DISTS, ['%+.4e' % q for q in qs_w], spread_w))
    ok2 = spread_w < 0.10
    print('  稳健性判据（散布<10%%）-> %s' % ('PASS' if ok2 else 'FAIL'))

    print('=== T 恒真对照：全链能量定义 ===')
    q_full = interp_q(results['I1']['rows'], None)
    q_win = qs_w[1]
    rel = abs(q_full - q_win) / max(abs(q_win), 1e-12)
    print('  q_full=%+.4e  q_win=%+.4e  相对差=%.3f -> %s'
          % (q_full, q_win, rel, 'PASS' if rel > 0.20 else 'FAIL'))

    print('=== 归因：剖面收缩 与 速度场幅度 的分离 ===')
    print('  I1(静剖面+静速度场) %+.4e' % qs_v['I1'])
    print('  I2(收缩剖面+γ速度场) %+.4e' % qs_v['I2'])
    print('  I3(收缩剖面+静速度场) %+.4e' % qs_v['I3'])
    print('  I4(静剖面+γ速度场) %+.4e' % qs_v['I4'])

    n_pass = sum([ok1, ok2, rel > 0.20])
    print('=== 汇总 %d/3 ===' % n_pass)

    out = {'M': M, 'protocols': {p: results[p]['rows'] for p in protocols},
           'q_v': qs_v, 'q_w': qs_w, 'spread_v': spread_v, 'spread_w': spread_w,
           'q_full': q_full, 'rel_full': rel,
           'summary': {'pass': n_pass, 'total': 3}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
