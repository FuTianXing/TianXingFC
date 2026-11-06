#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1341 号：缺陷包络色散的稀释因子 eta
判据 K1 至 K4 加恒真对照 T。

模型：sine-Gordon 链 phi_tt = phi_xx - lam*sin(phi)，格距 a。
boost kink: phi = 4 arctan exp(gamma sqrt(lam) x)，
            phi_dot = -2 gamma sqrt(lam) v / cosh(gamma sqrt(lam) x)。
能量走 psi = exp(i phi) - 1 基底（第 923 号口径）。

色散偏差分解：E^2 - P^2 - M^2 = -(c2 P^2 + c4 P^4)，
eta = c4 / (a^2/12)，即缺陷的 P^4 系数相对相位模式（1/12）的比值。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1341_results.json')
VS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def boost_kink(v, lam, L, a):
    g = 1.0 / np.sqrt(1.0 - v * v)
    s = np.sqrt(lam)
    x, N = make_grid(L, a)
    phi = 4.0 * np.arctan(np.exp(g * s * x))
    phid = -2.0 * g * s * v / np.cosh(g * s * x)
    return phi, phid, x, g, N


def energy_momentum(phi, phid, lam, a, g, L):
    psi = np.exp(1j * phi) - 1.0
    psid = 1j * phid * np.exp(1j * phi)
    dps = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    E = a * np.sum(0.5 * np.abs(psid) ** 2 + 0.5 * np.abs(dps) ** 2
                   + 0.5 * lam * np.abs(psi) ** 2)
    x, N = make_grid(L, a)
    s = np.sqrt(lam)
    phian = 2.0 * s * g / np.cosh(s * g * x)
    P = -a * np.sum(phid * phian)
    return E, P


def fit_eta(lam, a, L=None):
    """扫速度，拟合 E^2-P^2-M^2 = -(c2 P^2 + c4 P^4)，返回 c2, c4, eta, M。"""
    s = np.sqrt(lam)
    if L is None:
        L = 64.0 / s
    phi0, pd0, x, g0, N = boost_kink(0.0, lam, L, a)
    E0, P0 = energy_momentum(phi0, pd0, lam, a, 1.0, L)
    rows = []
    for v in VS:
        phi, pd, x, g, N = boost_kink(v, lam, L, a)
        E, P = energy_momentum(phi, pd, lam, a, g, L)
        rows.append((v, E, P, E * E - P * P - E0 * E0))
    arr = np.array(rows)
    X = arr[:, 2] ** 2
    Y = -arr[:, 3] / X
    c4, c2 = np.polyfit(X, Y, 1)
    eta = c4 / (a * a / 12.0)
    resid = np.max(np.abs(Y - (c2 + c4 * X)))
    return {'lam': lam, 'a': a, 'M': E0, 'c2': c2, 'c4': c4,
            'eta': eta, 'resid': resid, 'rows': rows}


def K1():
    """eta 与 kink 质量无关：三档 lam，固定 a/xi。"""
    rows = []
    for lam in (1.0, 0.25, 0.0625):
        a = 0.05 / np.sqrt(lam)
        rows.append(fit_eta(lam, a))
    etas = [r['eta'] for r in rows]
    spread = (max(etas) - min(etas)) / np.mean(etas)
    return {'pass': spread < 0.01, 'rows': rows, 'spread': spread}


def K2():
    """eta 与格距分辨率弱相关：固定 lam=1，三档 a。"""
    rows = []
    for a in (0.05, 0.025, 0.0125):
        rows.append(fit_eta(1.0, a))
    etas = [r['eta'] for r in rows]
    spread = (max(etas) - min(etas)) / np.mean(etas)
    return {'pass': spread < 0.05, 'rows': rows, 'spread': spread}


def K3():
    """c4 的 a^2 标度：粗/细比值 4.0。"""
    coarse = fit_eta(1.0, 0.05)
    fine = fit_eta(1.0, 0.025)
    ratio = coarse['c4'] / fine['c4']
    return {'pass': abs(ratio - 4.0) < 0.3, 'coarse': coarse, 'fine': fine,
            'ratio': ratio}


def K4(eta):
    """外推中微子档：延迟表乘 eta。"""
    EP = 1.2209e28
    MPC = 3.0857e22
    C = 2.998e8
    dt = (1.0 / 8.0) * (1e18 / EP) ** 2 * (1000.0 * MPC / C)
    return {'pass': 0.05 < eta < 0.5, 'eta': eta,
            'dt_100_us': dt * eta * 1e6, 'dt_111_us': dt * eta / 3.0 * 1e6}


def T_control():
    """恒真对照：静能用解析 8 而非格点静能，eta 应偏离 >5%。"""
    lam, a, L = 1.0, 0.05, 64.0
    s = np.sqrt(lam)
    rows = []
    for v in VS:
        phi, pd, x, g, N = boost_kink(v, lam, L, a)
        E, P = energy_momentum(phi, pd, lam, a, g, L)
        rows.append((v, E, P, E * E - P * P - 64.0))
    arr = np.array(rows)
    X = arr[:, 2] ** 2
    Y = -arr[:, 3] / X
    c4 = np.polyfit(X, Y, 1)[0]
    eta_wrong = c4 / (a * a / 12.0)
    eta_right = fit_eta(lam, a)['eta']
    rel = abs(eta_wrong - eta_right) / eta_right
    return {'pass': rel > 0.05, 'eta_wrong': eta_wrong,
            'eta_right': eta_right, 'rel': rel}


def main():
    k1 = K1()
    k2 = K2()
    k3 = K3()
    eta_ref = float(np.mean([r['eta'] for r in k2['rows']]))
    k4 = K4(eta_ref)
    tc = T_control()

    print('=== K1 eta 与质量无关（固定 a/xi）===')
    for r in k1['rows']:
        print('  lam=%.4f M=%.6f a=%.5f c2=%.4e c4=%.4e eta=%.6f resid=%.1e'
              % (r['lam'], r['M'], r['a'], r['c2'], r['c4'], r['eta'], r['resid']))
    print('  极差 %.2e -> %s' % (k1['spread'], 'PASS' if k1['pass'] else 'FAIL'))

    print('=== K2 eta 与格距分辨率 ===')
    for r in k2['rows']:
        print('  a=%.5f M=%.6f c2=%.4e c4=%.4e eta=%.6f'
              % (r['a'], r['M'], r['c2'], r['c4'], r['eta']))
    print('  极差 %.2e -> %s' % (k2['spread'], 'PASS' if k2['pass'] else 'FAIL'))

    print('=== K3 c4 的 a^2 标度 ===')
    print('  c4(粗)/c4(细) = %.4f -> %s' % (k3['ratio'], 'PASS' if k3['pass'] else 'FAIL'))

    print('=== K4 外推中微子档 ===')
    print('  eta=%.4f  1 EeV/1 Gpc: %.2f us ([100]), %.2f us ([111]) -> %s'
          % (k4['eta'], k4['dt_100_us'], k4['dt_111_us'], 'PASS' if k4['pass'] else 'FAIL'))

    print('=== T 恒真对照 ===')
    print('  eta_wrong=%.4f eta_right=%.4f rel=%.3f -> %s'
          % (tc['eta_wrong'], tc['eta_right'], tc['rel'],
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
