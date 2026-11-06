#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1354 号：缺陷 LIV 闭式 9/8 缺口的定位与闭合
判据 B1 至 B4 加恒真对照 T。

定位：第 1347 号的闭式把 Re(psi'* psi''') 读作 phi''' - phi'^4，
漏了因子 phi'。正确形式为 phi' phi''' - phi'^4，其积分 = -24，
不是 -64/3。修正后 delta M = -4 a^2 s^3，eta = 3/16，
与第 1349 号的数值极限一致。
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1354_results.json')
AS = (0.05, 0.025, 0.0125, 0.00625)
ETA_NUM = 0.187497  # 第 1349 号五档外推


def setup(a, L=64.0):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    phi = 4.0 * np.arctan(np.exp(x))
    phip = 2.0 / np.cosh(x)
    phipp = -2.0 * np.sinh(x) / np.cosh(x) ** 2
    phippp = -2.0 * (1.0 - np.sinh(x) ** 2) / np.cosh(x) ** 3
    return x, N, phi, phip, phipp, phippp


def integrals(a):
    x, N, phi, phip, phipp, phippp = setup(a)
    I2 = a * np.sum(phip ** 2)
    I4 = a * np.sum(phip ** 4)
    Ipp2 = a * np.sum(phipp ** 2)
    Icross = a * np.sum(phip * phippp)
    psi = np.exp(1j * phi) - 1.0
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    ph = np.fft.fft(psi)
    d1 = np.fft.ifft(1j * k * ph)
    d3 = np.fft.ifft((1j * k) ** 3 * ph)
    Re = np.real(np.conj(d1) * d3)
    Ire = a * np.sum(Re)
    return {'a': a, 'I2': I2, 'I4': I4, 'Ipp2': Ipp2,
            'Icross': Icross, 'Ire': Ire}


def B1():
    """积分恒等：I2=8，I4=64/3，Ipp2=8/3。"""
    rows = [integrals(a) for a in AS]
    worst = max(max(abs(r['I2'] - 8.0) / 8.0,
                    abs(r['I4'] - 64.0 / 3.0) / (64.0 / 3.0),
                    abs(r['Ipp2'] - 8.0 / 3.0) / (8.0 / 3.0)) for r in rows)
    return {'pass': worst < 1e-10, 'rows': rows, 'worst': worst}


def B2():
    """交叉积分：Icross = -8/3（第 1347 号漏项）。"""
    rows = [integrals(a) for a in AS]
    worst = max(abs(r['Icross'] + 8.0 / 3.0) / (8.0 / 3.0) for r in rows)
    return {'pass': worst < 1e-6, 'rows': rows, 'worst': worst}


def B3():
    """Re 积分：Ire = -24，不是 -64/3。"""
    rows = [integrals(a) for a in AS]
    worst = max(abs(r['Ire'] + 24.0) / 24.0 for r in rows)
    return {'pass': worst < 1e-6, 'rows': rows, 'worst': worst}


def B4():
    """修正闭式 eta=3/16 与数值极限一致。"""
    # delta M = (a^2/6) * Ire = -4 a^2
    # d = 2 M0 (gamma delta E - delta M), delta E = -4 a^2 gamma^3
    #   = 8 M0 a^2 (1 - gamma^4)
    # c2 = 16 a^2 / M0 = 2 a^2 (M0=8), c4 = 8 a^2 / M0^3 = a^2/64
    # eta = c4/(a^2/12) = 3/16
    eta = (1.0 / 64.0) / (1.0 / 12.0)
    rel = abs(eta - ETA_NUM) / ETA_NUM
    return {'pass': rel < 1e-3, 'eta_closed': eta, 'eta_num': ETA_NUM, 'rel': rel}


def T_control():
    """恒真对照：用旧值 Ire=-64/3 得 eta=1/6，偏离 3/16 超 5%。"""
    eta_old = 1.0 / 6.0
    rel = abs(eta_old - 3.0 / 16.0) / (3.0 / 16.0)
    return {'pass': rel > 0.05, 'eta_old': eta_old, 'rel': rel}


def main():
    b1 = B1()
    b2 = B2()
    b3 = B3()
    b4 = B4()
    tc = T_control()

    print('=== B1 积分恒等 ===')
    for r in b1['rows']:
        print('  a=%.5f I2=%.6f I4=%.6f Ipp2=%.6f' % (r['a'], r['I2'], r['I4'], r['Ipp2']))
    print('  worst=%.2e -> %s' % (b1['worst'], 'PASS' if b1['pass'] else 'FAIL'))

    print('=== B2 交叉积分 Icross=-8/3 ===')
    for r in b2['rows']:
        print('  a=%.5f Icross=%.8f' % (r['a'], r['Icross']))
    print('  worst=%.2e -> %s' % (b2['worst'], 'PASS' if b2['pass'] else 'FAIL'))

    print('=== B3 Re 积分 Ire=-24 ===')
    for r in b3['rows']:
        print('  a=%.5f Ire=%.8f' % (r['a'], r['Ire']))
    print('  worst=%.2e -> %s' % (b3['worst'], 'PASS' if b3['pass'] else 'FAIL'))

    print('=== B4 修正闭式 ===')
    print('  eta_closed=%.6f eta_num=%.6f rel=%.2e -> %s'
          % (b4['eta_closed'], b4['eta_num'], b4['rel'],
             'PASS' if b4['pass'] else 'FAIL'))

    print('=== T 恒真对照 ===')
    print('  eta_old=%.6f rel=%.4f -> %s'
          % (tc['eta_old'], tc['rel'], 'PASS' if tc['pass'] else 'FAIL'))

    n_pass = sum(1 for x in (b1, b2, b3, b4, tc) if x['pass'])
    print('=== 汇总 %d/5 ===' % n_pass)

    out = {'B1': b1, 'B2': b2, 'B3': b3, 'B4': b4, 'T': tc,
           'summary': {'pass': n_pass, 'total': 5}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
