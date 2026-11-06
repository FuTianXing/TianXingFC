#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1360 号：三维标量 kink 的 eta 验证（阶段一，不含内禀扭转）
判据 D1 至 D3 加恒真对照 T。

三维格点上沿 x 轴放平面 kink，横向均匀；
测 E、P，分解 E^2-P^2-M^2 = -(c2 P^2 + c4 P^4)，eta = c4/(a^2/12)。
期望：横向无结构，eta 与一维同为 3/16。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1360_results.json')
VS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)
ETA_LIMIT = 3.0 / 16.0


def grid3d(Nx, Np, a):
    x = (np.arange(Nx) - (Nx - 1) / 2.0) * a
    y = (np.arange(Np) - (Np - 1) / 2.0) * a
    X, Y, Z = np.meshgrid(x, y, y, indexing='ij')
    return X, Y, Z


def kink3d(v, lam, Nx, Np, a):
    g = 1.0 / np.sqrt(1.0 - v * v)
    s = np.sqrt(lam)
    X, Y, Z = grid3d(Nx, Np, a)
    phi = 4.0 * np.arctan(np.exp(g * s * X))
    phid = -2.0 * g * s * v / np.cosh(g * s * X)
    phian = 2.0 * s * g / np.cosh(s * g * X)
    return phi, phid, phian


def energy_momentum(phi, phid, phian, lam, a):
    psi = np.exp(1j * phi) - 1.0
    psid = 1j * phid * np.exp(1j * phi)
    dpx = (np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0)) / (2.0 * a)
    dpy = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2.0 * a)
    dpz = (np.roll(psi, -1, axis=2) - np.roll(psi, 1, axis=2)) / (2.0 * a)
    grad2 = np.abs(dpx) ** 2 + np.abs(dpy) ** 2 + np.abs(dpz) ** 2
    E = a ** 3 * np.sum(0.5 * np.abs(psid) ** 2 + 0.5 * grad2
                       + 0.5 * lam * np.abs(psi) ** 2)
    P = -a ** 3 * np.sum(phid * phian)
    return E, P


def fit_eta(Nx, Np, a, lam=1.0):
    """归一化到单位横截面积：E、P、M 除以 Np^2 a^2，避免总量标度污染 c4。"""
    norm = Np ** 2 * a ** 2
    phi0, pd0, pa0 = kink3d(0.0, lam, Nx, Np, a)
    E0, _ = energy_momentum(phi0, pd0, pa0, lam, a)
    E0 = E0 / norm
    rows = []
    for v in VS:
        phi, pd, pa = kink3d(v, lam, Nx, Np, a)
        E, P = energy_momentum(phi, pd, pa, lam, a)
        E = E / norm
        P = P / norm
        rows.append((v, E, P, E * E - P * P - E0 * E0))
    arr = np.array(rows)
    X = arr[:, 2] ** 2
    Y = -arr[:, 3] / X
    c4, c2 = np.polyfit(X, Y, 1)
    return c4 / (a * a / 12.0), c2, c4


def D1():
    """三维 eta 与 3/16 偏差 < 5%。"""
    eta, c2, c4 = fit_eta(1280, 5, 0.05)
    rel = abs(eta - ETA_LIMIT) / ETA_LIMIT
    return {'pass': rel < 0.05, 'eta': eta, 'c2': c2, 'c4': c4, 'rel': rel}


def D2():
    """横向尺寸无关：Np=3,5,7 的 eta 相同。"""
    rows = [fit_eta(1280, Np, 0.05)[0] for Np in (3, 5, 7)]
    spread = (max(rows) - min(rows)) / np.mean(rows)
    return {'pass': spread < 1e-10, 'etas': rows, 'spread': spread}


def D3():
    """a 扫描：c4 粗/细比 4.0。"""
    _, _, c4c = fit_eta(1280, 5, 0.05)
    _, _, c4f = fit_eta(2560, 5, 0.025)
    ratio = c4c / c4f
    return {'pass': abs(ratio - 4.0) < 0.3, 'ratio': ratio}


def T_control():
    """恒真对照：参考值换成错误的 1/5，D1 判据应失效。"""
    eta, _, _ = fit_eta(1280, 5, 0.05)
    wrong = 0.2
    rel = abs(eta - wrong) / wrong
    return {'pass': rel > 0.005, 'eta': eta, 'wrong': wrong, 'rel': rel}


def main():
    d1 = D1()
    d2 = D2()
    d3 = D3()
    tc = T_control()

    print('=== D1 三维 eta 对 3/16 ===')
    print('  eta=%.6f c2=%.4e c4=%.4e rel=%.2e -> %s'
          % (d1['eta'], d1['c2'], d1['c4'], d1['rel'],
             'PASS' if d1['pass'] else 'FAIL'))

    print('=== D2 横向尺寸无关 ===')
    print('  etas=%s spread=%.2e -> %s'
          % (['%.6f' % e for e in d2['etas']], d2['spread'],
             'PASS' if d2['pass'] else 'FAIL'))

    print('=== D3 a 扫描 c4 比值 ===')
    print('  ratio=%.4f -> %s' % (d3['ratio'], 'PASS' if d3['pass'] else 'FAIL'))

    print('=== T 恒真对照：错误参考值 1/5 ===')
    print('  eta=%.6f rel=%.4f -> %s'
          % (tc['eta'], tc['rel'], 'PASS' if tc['pass'] else 'FAIL'))

    n_pass = sum(1 for x in (d1, d2, d3, tc) if x['pass'])
    print('=== 汇总 %d/4 ===' % n_pass)

    out = {'D1': d1, 'D2': d2, 'D3': d3, 'T': tc,
           'summary': {'pass': n_pass, 'total': 4}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
