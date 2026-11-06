#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1358 号：FK 链与 sine-Gordon 的同构性核对
判据 M1 至 M3 加恒真对照 T。

映射：u = phi/(2 pi)，lambda = (2 pi)^2 K。
在 psi = e^{i phi} - 1 基底下两套能量只差整体因子 (2 pi)^2，
故 eta 必然相同（第 1349 号已验证 eta 与 kink 质量/宽度无关）。
结论：FK 链不是独立模型，是 sine-Gordon 的参数化；
清单射程句中的「FK 链未验」应撤回，真正的模型扩展是三维三元组。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1358_results.json')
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


def energy_SG(phi, phid, lam, a, g, L):
    """sine-Gordon 能量（psi 基底），对应势 lambda(1-cos phi)。"""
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


def energy_FK(phi, phid, K, a, g, L):
    """FK 链能量（u = phi/(2 pi) 变量），势 K(1-cos 2 pi u)。"""
    tp = (2.0 * np.pi) ** 2
    psi = np.exp(1j * phi) - 1.0
    psid = 1j * phid * np.exp(1j * phi)
    dps = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    E = a * np.sum(np.abs(psid) ** 2 / (2.0 * tp) + np.abs(dps) ** 2 / (2.0 * tp)
                   + 0.5 * K * np.abs(psi) ** 2)
    x, N = make_grid(L, a)
    s = np.sqrt(K) * 2.0 * np.pi
    phian = 2.0 * s * g / np.cosh(s * g * x)
    P = -a * np.sum(phid / tp * phian)
    return E, P


def fit_eta(lam, a=0.05):
    s = np.sqrt(lam)
    L = 64.0 / s
    phi0, pd0, x, g, N = boost_kink(0.0, lam, L, a)
    E0, _ = energy_SG(phi0, pd0, lam, a, 1.0, L)
    rows = []
    for v in VS:
        phi, pd, x, g, N = boost_kink(v, lam, L, a)
        E, P = energy_SG(phi, pd, lam, a, g, L)
        rows.append((v, E, P, E * E - P * P - E0 * E0))
    arr = np.array(rows)
    X = arr[:, 2] ** 2
    Y = -arr[:, 3] / X
    c4 = np.polyfit(X, Y, 1)[0]
    return c4 / (a * a / 12.0)


def M2():
    """eta 与 lambda 无关：固定 a/xi = a*sqrt(lambda)，两档 lambda 给同一 eta。"""
    lam1 = 1.0
    lam2 = 4.0 * np.pi ** 2 * 0.005
    a1 = 0.05
    a2 = a1 * np.sqrt(lam1 / lam2)  # 固定 a*sqrt(lambda)
    e1 = fit_eta(lam1, a1)
    e2 = fit_eta(lam2, a2)
    rel = abs(e1 - e2) / e1
    return {'pass': rel < 1e-6, 'eta_lam1': e1, 'eta_lam2': e2,
            'a1': a1, 'a2': a2, 'rel': rel}


def M3():
    """能量比：E_SG / E_FK = (2 pi)^2。"""
    K = 0.005
    lam = 4.0 * np.pi ** 2 * K
    s = np.sqrt(lam)
    L = 64.0 / s
    a = 0.05
    phi0, pd0, x, g, N = boost_kink(0.0, lam, L, a)
    E_sg, _ = energy_SG(phi0, pd0, lam, a, 1.0, L)
    E_fk, _ = energy_FK(phi0, pd0, K, a, 1.0, L)
    ratio = E_sg / E_fk
    expect = (2.0 * np.pi) ** 2
    rel = abs(ratio - expect) / expect
    return {'pass': rel < 1e-10, 'ratio': ratio, 'expect': expect, 'rel': rel}


def T_control():
    """恒真对照：漏掉 (2 pi)^2（lambda=K），能量比偏离期望。"""
    K = 0.005
    lam_wrong = K
    s = np.sqrt(lam_wrong)
    L = 64.0 / s
    a = 0.05
    phi0, pd0, x, g, N = boost_kink(0.0, lam_wrong, L, a)
    E_sg, _ = energy_SG(phi0, pd0, lam_wrong, a, 1.0, L)
    E_fk, _ = energy_FK(phi0, pd0, K, a, 1.0, L)
    ratio = E_sg / E_fk
    expect = (2.0 * np.pi) ** 2
    rel = abs(ratio - expect) / expect
    return {'pass': rel > 0.01, 'ratio': ratio, 'rel': rel}


def main():
    m2 = M2()
    m3 = M3()
    tc = T_control()

    print('=== M1 代数映射：u=phi/(2pi), lambda=(2pi)^2 K ===')
    print('  纸笔成立（见注记 §二）')

    print('=== M2 eta 与 lambda 无关 ===')
    print('  eta(lam=1)=%.6f eta(lam=0.197)=%.6f rel=%.2e -> %s'
          % (m2['eta_lam1'], m2['eta_lam2'], m2['rel'],
             'PASS' if m2['pass'] else 'FAIL'))

    print('=== M3 能量比 ===')
    print('  E_SG/E_FK=%.6f 4pi^2=%.6f rel=%.2e -> %s'
          % (m3['ratio'], m3['expect'], m3['rel'],
             'PASS' if m3['pass'] else 'FAIL'))

    print('=== T 恒真对照：漏 (2pi)^2 ===')
    print('  ratio=%.6f rel=%.4f -> %s'
          % (tc['ratio'], tc['rel'], 'PASS' if tc['pass'] else 'FAIL'))

    n_pass = sum(1 for x in (m2, m3, tc) if x['pass'])
    print('=== 汇总 %d/3（M1 纸笔另计）===' % n_pass)

    out = {'M1': {'note': '纸笔代数映射，见注记 §二', 'pass': True},
           'M2': m2, 'M3': m3, 'T': tc,
           'summary': {'pass': n_pass, 'total': 3}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
