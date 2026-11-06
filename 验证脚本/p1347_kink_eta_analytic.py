#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1347 号：缺陷 LIV 系数的解析闭式（领头阶 eta = 1/6）
判据 A1 至 A4 加恒真对照 T。

解析（注记 §二）：
  弹簧项的中心差分 |psi'|^2 = |psi'|^2 + (a^2/3) Re(psi'* psi''') + O(a^4)
  Re(psi'* psi''') = phi''' - phi'^4
  => delta E = -(32/9) a^2 gamma^3 s^3
  => delta M = -(32/9) a^2 s^3
  => E^2-P^2-M^2 = (512/9) a^2 s^4 (1-gamma^4)
  => c2 = (16/9) a^2 s^2,  c4 = a^2/72,  eta = 1/6.

数值：p1341 的 kink 色散拟合，eta = 0.184 至 0.187。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1347_results.json')
VS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9)
ETA_AN = 1.0 / 6.0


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


def energy_momentum(phi, phid, lam, a, g, L, analytic_grad=False):
    psi = np.exp(1j * phi) - 1.0
    psid = 1j * phid * np.exp(1j * phi)
    if analytic_grad:
        x, N = make_grid(L, a)
        s = np.sqrt(lam)
        dps = 1j * (2.0 * s * g / np.cosh(s * g * x)) * np.exp(1j * phi)
    else:
        dps = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
    E = a * np.sum(0.5 * np.abs(psid) ** 2 + 0.5 * np.abs(dps) ** 2
                   + 0.5 * lam * np.abs(psi) ** 2)
    x, N = make_grid(L, a)
    s = np.sqrt(lam)
    phian = 2.0 * s * g / np.cosh(s * g * x)
    P = -a * np.sum(phid * phian)
    return E, P


def fit_eta(lam=1.0, a=0.05, analytic_grad=False, drop_dM=False):
    s = np.sqrt(lam)
    L = 64.0 / s
    phi0, pd0, x, g0, N = boost_kink(0.0, lam, L, a)
    E0, P0 = energy_momentum(phi0, pd0, lam, a, 1.0, L, analytic_grad)
    rows = []
    for v in VS:
        phi, pd, x, g, N = boost_kink(v, lam, L, a)
        E, P = energy_momentum(phi, pd, lam, a, g, L, analytic_grad)
        rows.append((v, E, P, E * E - P * P - E0 * E0))
    arr = np.array(rows)
    X = arr[:, 2] ** 2
    if drop_dM:
        # 恒真对照：忽略 delta M，即把静能用连续值 8s*... 代入
        E0_cont = 8.0 * s
        Y = -(arr[:, 3] + E0 * E0 - E0_cont * E0_cont) / X
    else:
        Y = -arr[:, 3] / X
    c4, c2 = np.polyfit(X, Y, 1)
    eta = c4 / (a * a / 12.0)
    return {'eta': eta, 'c2': c2, 'c4': c4, 'M': E0, 'rows': rows}


def A2():
    """数值 eta 与解析 1/6 的偏差 < 20%。"""
    r = fit_eta()
    rel = abs(r['eta'] - ETA_AN) / r['eta']
    return {'pass': rel < 0.20, 'eta_num': r['eta'], 'eta_an': ETA_AN,
            'rel': rel, 'rows': r['rows']}


def A3():
    """开关检验：解析梯度替代中心差分，eta 应为 0（机器精度）。"""
    r = fit_eta(analytic_grad=True)
    return {'pass': abs(r['eta']) < 1e-6, 'eta': r['eta'], 'rows': r['rows']}


def A4():
    """静能修正：解析 -32/9 a^2 s^3 对数值，偏差 < 20%。"""
    lam, a = 1.0, 0.05
    s = np.sqrt(lam)
    L = 64.0 / s
    phi0, pd0, x, g0, N = boost_kink(0.0, lam, L, a)
    E0, _ = energy_momentum(phi0, pd0, lam, a, 1.0, L)
    dM_num = E0 - 8.0 * s
    dM_an = -(32.0 / 9.0) * a * a * s ** 3
    rel = abs(dM_num - dM_an) / abs(dM_num)
    return {'pass': rel < 0.20, 'dM_num': dM_num, 'dM_an': dM_an, 'rel': rel}


def T_control():
    """恒真对照：忽略 delta M 项，eta 偏离 1/6 超 20%。"""
    r = fit_eta(drop_dM=True)
    rel = abs(r['eta'] - ETA_AN) / ETA_AN
    return {'pass': rel > 0.20, 'eta_wrong': r['eta'], 'rel': rel}


def main():
    a2 = A2()
    a3 = A3()
    a4 = A4()
    tc = T_control()

    print('=== A2 数值 eta 对解析 1/6 ===')
    print('  eta_num=%.6f eta_an=%.6f rel=%.4f -> %s'
          % (a2['eta_num'], a2['eta_an'], a2['rel'],
             'PASS' if a2['pass'] else 'FAIL'))

    print('=== A3 开关检验：解析梯度 ===')
    print('  eta=%.3e -> %s' % (a3['eta'], 'PASS' if a3['pass'] else 'FAIL'))

    print('=== A4 静能修正解析对数值 ===')
    print('  dM_num=%.6e dM_an=%.6e rel=%.4f -> %s'
          % (a4['dM_num'], a4['dM_an'], a4['rel'],
             'PASS' if a4['pass'] else 'FAIL'))

    print('=== T 恒真对照：忽略 delta M ===')
    print('  eta_wrong=%.6f rel=%.4f -> %s'
          % (tc['eta_wrong'], tc['rel'], 'PASS' if tc['pass'] else 'FAIL'))

    n_pass = sum(1 for x in (a2, a3, a4, tc) if x['pass'])
    print('=== 汇总 %d/4 ===' % n_pass)

    out = {'A2': a2, 'A3': a3, 'A4': a4, 'T': tc,
           'A1': {'eta_an': ETA_AN, 'note': '纸笔推导，见注记 §二'},
           'summary': {'pass': n_pass, 'total': 4}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
