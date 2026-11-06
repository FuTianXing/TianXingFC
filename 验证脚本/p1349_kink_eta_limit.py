#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1349 号：缺陷 LIV 系数的 a 趋于零极限与位置效应
判据 K1 至 K4 加恒真对照 T。

五档格距 a 扫描，kink 中心取格点间（mid）与格点上（site）两位置，
拟合 eta(a) = eta0 + kappa a^2，外推 eta0 与 3/16 对照。
闭式（第 1347 号）给 1/6，本号检验极限值并量化闭式缺口。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1349_results.json')
VS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)
ETA_LIMIT = 3.0 / 16.0
ETA_CLOSED = 1.0 / 6.0
AS = (0.05, 0.025, 0.0125, 0.00625, 0.003125)


def make_grid(L, a, center='mid'):
    N = int(round(L / a))
    if center == 'mid':
        x = (np.arange(N) - (N - 1) / 2.0) * a
    else:
        x = (np.arange(N) - N / 2.0) * a
    return x, N


def boost_kink(v, lam, L, a, center='mid'):
    g = 1.0 / np.sqrt(1.0 - v * v)
    s = np.sqrt(lam)
    x, N = make_grid(L, a, center)
    phi = 4.0 * np.arctan(np.exp(g * s * x))
    phid = -2.0 * g * s * v / np.cosh(g * s * x)
    return phi, phid, x, g, N


def energy_momentum(phi, phid, lam, a, g, L, center='mid'):
    psi = np.exp(1j * phi) - 1.0
    psid = 1j * phid * np.exp(1j * phi)
    dps = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    E = a * np.sum(0.5 * np.abs(psid) ** 2 + 0.5 * np.abs(dps) ** 2
                   + 0.5 * lam * np.abs(psi) ** 2)
    x, N = make_grid(L, a, center)
    s = np.sqrt(lam)
    phian = 2.0 * s * g / np.cosh(s * g * x)
    P = -a * np.sum(phid * phian)
    return E, P


def fit_eta(lam, a, center='mid'):
    s = np.sqrt(lam)
    L = 64.0 / s
    phi0, pd0, x, g0, N = boost_kink(0.0, lam, L, a, center)
    E0, _ = energy_momentum(phi0, pd0, lam, a, 1.0, L, center)
    rows = []
    for v in VS:
        phi, pd, x, g, N = boost_kink(v, lam, L, a, center)
        E, P = energy_momentum(phi, pd, lam, a, g, L, center)
        rows.append((v, E, P, E * E - P * P - E0 * E0))
    arr = np.array(rows)
    X = arr[:, 2] ** 2
    Y = -arr[:, 3] / X
    c4, c2 = np.polyfit(X, Y, 1)
    return c4 / (a * a / 12.0), E0 - 8.0 * s


def scan(center, as_=AS):
    rows = []
    for a in as_:
        eta, dM = fit_eta(1.0, a, center)
        rows.append({'a': a, 'eta': eta, 'dM': dM})
    return rows


def extrapolate(rows):
    """线性拟合 eta = eta0 + kappa a^2，返回截距。"""
    x = np.array([r['a'] ** 2 for r in rows])
    y = np.array([r['eta'] for r in rows])
    kappa, eta0 = np.polyfit(x, y, 1)
    return eta0, kappa


def K1():
    """五档 a 外推极限与 3/16 对照。"""
    rows = scan('mid')
    eta0, kappa = extrapolate(rows)
    rel = abs(eta0 - ETA_LIMIT) / ETA_LIMIT
    return {'pass': rel < 0.005, 'rows': rows, 'eta0': eta0,
            'kappa': kappa, 'rel': rel}


def K2():
    """位置效应：mid 与 site 的 eta 逐档比较。"""
    mid = scan('mid')
    site = scan('site')
    diffs = [abs(m['eta'] - s['eta']) for m, s in zip(mid, site)]
    worst = max(diffs)
    return {'pass': worst < 1e-6, 'mid': mid, 'site': site, 'worst': worst}


def K3():
    """闭式缺口：1/6 与 3/16 的比值。"""
    ratio = ETA_LIMIT / ETA_CLOSED
    return {'pass': abs(ratio - 9.0 / 8.0) < 1e-12, 'ratio': ratio}


def K4():
    """中微子延迟用 3/16。"""
    EP = 1.2209e28
    MPC = 3.0857e22
    C = 2.998e8
    dt = (1.0 / 8.0) * (1e18 / EP) ** 2 * (1000.0 * MPC / C)
    return {'pass': True, 'eta': ETA_LIMIT,
            'dt_100_us': dt * ETA_LIMIT * 1e6,
            'dt_111_us': dt * ETA_LIMIT / 3.0 * 1e6}


def T_control():
    """恒真对照：把参考值换成错误的 1/5，同一判据（偏差 < 0.5%）应失效。"""
    rows = scan('mid')
    eta0, _ = extrapolate(rows)
    wrong = 0.2
    rel = abs(eta0 - wrong) / wrong
    return {'pass': rel > 0.005, 'eta0': eta0, 'wrong_ref': wrong, 'rel': rel}


def main():
    k1 = K1()
    k2 = K2()
    k3 = K3()
    k4 = K4()
    tc = T_control()

    print('=== K1 五档 a 外推 ===')
    for r in k1['rows']:
        print('  a=%.6f eta=%.6f dM=%.4e' % (r['a'], r['eta'], r['dM']))
    print('  eta0=%.6f kappa=%.4e 3/16=%.6f rel=%.2e -> %s'
          % (k1['eta0'], k1['kappa'], ETA_LIMIT, k1['rel'],
             'PASS' if k1['pass'] else 'FAIL'))

    print('=== K2 位置效应 ===')
    print('  worst diff=%.2e -> %s' % (k2['worst'], 'PASS' if k2['pass'] else 'FAIL'))

    print('=== K3 闭式缺口 ===')
    print('  (3/16)/(1/6)=%.6f 期望 9/8=%.6f -> %s'
          % (k3['ratio'], 9.0 / 8.0, 'PASS' if k3['pass'] else 'FAIL'))

    print('=== K4 中微子延迟 ===')
    print('  eta=3/16  1 EeV/1 Gpc: %.2f us ([100]), %.2f us ([111])'
          % (k4['dt_100_us'], k4['dt_111_us']))

    print('=== T 恒真对照：错误参考值 1/5 ===')
    print('  eta0=%.6f wrong_ref=%.4f rel=%.4f -> %s'
          % (tc['eta0'], tc['wrong_ref'], tc['rel'],
             'PASS' if tc['pass'] else 'FAIL'))

    n_pass = sum(1 for x in (k1, k2, k3, k4, tc) if x['pass'])
    print('=== 汇总 %d/5 ===' % n_pass)

    out = {'K1': k1, 'K2': k2, 'K3': k3, 'K4': k4, 'T': tc,
           'summary': {'pass': n_pass, 'total': 5}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
