#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1364 号：差分格式对 eta 的依赖量化
判据 F1 至 F3 加恒真对照 T。

三种弹簧项离散化：
  '2'  二阶中心差分 (psi_{n+1}-psi_{n-1})/(2a)
  '4'  四阶中心差分 (-psi_{n+2}+8psi_{n+1}-8psi_{n-1}+psi_{n-2})/(12a)
  'spec' 谱微分 ifft(i k fft(psi))
动量统一用解析梯度，与格式无关。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1364_results.json')
VS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)
ETA_LIMIT = 3.0 / 16.0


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


def dpsi(psi, a, fmt):
    if fmt == '2':
        return (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    if fmt == '4':
        return (-np.roll(psi, -2) + 8.0 * np.roll(psi, -1)
                - 8.0 * np.roll(psi, 1) + np.roll(psi, 2)) / (12.0 * a)
    if fmt == 'spec':
        N = len(psi)
        k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
        return np.fft.ifft(1j * k * np.fft.fft(psi))
    raise ValueError(fmt)


def energy_momentum(phi, phid, lam, a, g, L, fmt):
    psi = np.exp(1j * phi) - 1.0
    psid = 1j * phid * np.exp(1j * phi)
    dps = dpsi(psi, a, fmt)
    E = a * np.sum(0.5 * np.abs(psid) ** 2 + 0.5 * np.abs(dps) ** 2
                   + 0.5 * lam * np.abs(psi) ** 2)
    x, N = make_grid(L, a)
    s = np.sqrt(lam)
    phian = 2.0 * s * g / np.cosh(s * g * x)
    P = -a * np.sum(phid * phian)
    return E, P


def fit_eta(fmt, a=0.05, lam=1.0):
    s = np.sqrt(lam)
    L = 64.0 / s
    phi0, pd0, x, g, N = boost_kink(0.0, lam, L, a)
    E0, _ = energy_momentum(phi0, pd0, lam, a, 1.0, L, fmt)
    rows = []
    for v in VS:
        phi, pd, x, g, N = boost_kink(v, lam, L, a)
        E, P = energy_momentum(phi, pd, lam, a, g, L, fmt)
        rows.append((v, E, P, E * E - P * P - E0 * E0))
    arr = np.array(rows)
    X = arr[:, 2] ** 2
    Y = -arr[:, 3] / X
    c4, c2 = np.polyfit(X, Y, 1)
    return c4 / (a * a / 12.0)


def F1():
    """三格式 eta 读数。"""
    rows = {fmt: fit_eta(fmt) for fmt in ('2', '4', 'spec')}
    spread = (max(rows.values()) - min(rows.values())) / np.mean(list(rows.values()))
    return {'pass': True, 'etas': rows, 'spread': spread}


def F2():
    """收敛方向：四阶应比二阶更接近谱微分。"""
    e2 = fit_eta('2')
    e4 = fit_eta('4')
    es = fit_eta('spec')
    d4 = abs(e4 - es)
    d2 = abs(e2 - es)
    return {'pass': d4 < d2, 'e2': e2, 'e4': e4, 'es': es, 'd2': d2, 'd4': d4}


def F3():
    """二阶的 a 外推与谱微分的差 < 1%。"""
    rows = [fit_eta('2', a) for a in (0.05, 0.025, 0.0125)]
    x = np.array([a * a for a in (0.05, 0.025, 0.0125)])
    y = np.array(rows)
    kappa, eta0 = np.polyfit(x, y, 1)
    es = fit_eta('spec')
    rel = abs(eta0 - es) / es
    return {'pass': rel < 0.01, 'eta0_2': eta0, 'eta_spec': es, 'rel': rel,
            'kappa': kappa}


def T_control():
    """恒真对照：参考值换成错误的 1/5，谱微分判据应失效。"""
    es = fit_eta('spec')
    wrong = 0.2
    rel = abs(es - wrong) / wrong
    return {'pass': rel > 0.005, 'eta_spec': es, 'wrong': wrong, 'rel': rel}


def main():
    f1 = F1()
    f2 = F2()
    f3 = F3()
    tc = T_control()

    print('=== F1 三格式 eta ===')
    for k, v in f1['etas'].items():
        print('  fmt=%s eta=%.8f' % (k, v))
    print('  spread=%.2e 3/16=%.6f' % (f1['spread'], ETA_LIMIT))

    print('=== F2 收敛方向 ===')
    print('  |eta4-eta_spec|=%.2e |eta2-eta_spec|=%.2e -> %s'
          % (f2['d4'], f2['d2'], 'PASS' if f2['pass'] else 'FAIL'))

    print('=== F3 二阶 a 外推对谱微分 ===')
    print('  eta0(2)=%.8f eta_spec=%.8f rel=%.2e -> %s'
          % (f3['eta0_2'], f3['eta_spec'], f3['rel'],
             'PASS' if f3['pass'] else 'FAIL'))

    print('=== T 恒真对照 ===')
    print('  eta_spec=%.6f wrong=%.4f rel=%.4f -> %s'
          % (tc['eta_spec'], tc['wrong'], tc['rel'],
             'PASS' if tc['pass'] else 'FAIL'))

    n_pass = sum(1 for x in (f2, f3, tc) if x['pass'])
    print('=== 汇总 %d/3（F1 为读数表）===' % n_pass)

    out = {'F1': f1, 'F2': f2, 'F3': f3, 'T': tc,
           'summary': {'pass': n_pass, 'total': 3}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
