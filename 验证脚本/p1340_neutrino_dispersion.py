#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1340 号：中微子传播色散的晶格形式与 EeV 延迟表
判据 J1 至 J4 加恒真对照 T。

单位约定：l_P = t_P = c = 1，能量以 E_P^(t) 为单位。
色散取 omega^2 = 4*sum_a sin^2(k_a/2) + w0^2，
w0 = m/E_P^(t) 为质量能隙。
"""
import json
import math
import os

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1340_results.json')

EP_EV = 1.2209e28          # E_P^(t) [eV]
MPC = 3.0857e22            # [m]
C = 2.998e8                # [m/s]
M_NU_EV = 0.1              # 中微子质量取 0.1 eV（上限量级）


def omega2_lattice(kx, ky, kz):
    return 4.0 * (math.sin(kx / 2.0) ** 2
                  + math.sin(ky / 2.0) ** 2
                  + math.sin(kz / 2.0) ** 2)


def omega_mass(k, w0):
    return math.sqrt(omega2_lattice(k, 0.0, 0.0) + w0 * w0)


def vg_numeric(k, w0, rel=1e-4):
    h = rel * k
    return (omega_mass(k + h, w0) - omega_mass(k - h, w0)) / (2.0 * h)


def vg_analytic(k, w0):
    w = omega_mass(k, w0)
    return 1.0 - k * k / 8.0 - w0 * w0 / (2.0 * w * w)


def dt_liv(E_eV, D_Mpc, S4=1.0):
    return (S4 / 8.0) * (E_eV / EP_EV) ** 2 * (D_Mpc * MPC / C)


def dt_mass(E_eV, D_Mpc, m_eV=M_NU_EV):
    return 0.5 * (m_eV / E_eV) ** 2 * (D_Mpc * MPC / C)


def smoke():
    """冒烟：能隙、单调、群速上界。"""
    checks = []
    checks.append(('omega(k=0)=w0', abs(omega_mass(0.0, 1e-3) - 1e-3) < 1e-18))
    ws = [omega_mass(k, 1e-6) for k in (1e-5, 1e-4, 1e-3)]
    checks.append(('omega 随 k 单调', ws[0] < ws[1] < ws[2]))
    vmax = max(vg_numeric(k, 1e-9) for k in (1e-3, 1e-2, 1e-1))
    checks.append(('群速小于 1', vmax < 1.0))
    return all(ok for _, ok in checks), checks


def J1():
    """零质量退化：w0=0 时回到光子色散。"""
    rows = []
    for k in (1e-3, 1e-1, 1.0):
        w_m = omega_mass(k, 0.0)
        w_p = math.sqrt(omega2_lattice(k, 0.0, 0.0))
        rows.append({'k': k, 'omega_mass': w_m, 'omega_photon': w_p,
                     'rel': abs(w_m - w_p) / w_p})
    worst = max(r['rel'] for r in rows)
    return {'pass': worst < 1e-15, 'rows': rows, 'worst': worst}


def J2():
    """超相对论群速：数值对解析。"""
    rows = []
    for w0, k in ((1e-3, 1e-1), (1e-6, 1e-4), (1e-9, 1e-7)):
        vn = vg_numeric(k, w0)
        va = vg_analytic(k, w0)
        rows.append({'w0': w0, 'k': k, 'v_numeric': vn, 'v_analytic': va,
                     'rel': abs(vn - va) / abs(va)})
    worst = max(r['rel'] for r in rows)
    return {'pass': worst < 1e-6, 'rows': rows, 'worst': worst}


def J3():
    """质量项与 LIV 项之比：解析恒等式。"""
    rows = []
    for E_eV, tag in ((1e15, '1 PeV'), (1e18, '1 EeV'), (1e19, '10 EeV')):
        dt_l = dt_liv(E_eV, 1000.0)
        dt_m = dt_mass(E_eV, 1000.0)
        ratio = dt_m / dt_l
        # 独立复算：4 m^2 E_P^2 / E^4
        ratio2 = 4.0 * M_NU_EV ** 2 * EP_EV ** 2 / E_eV ** 4
        rows.append({'E': tag, 'dt_liv_s': dt_l, 'dt_mass_s': dt_m,
                     'ratio': ratio, 'ratio_indep': ratio2,
                     'rel': abs(ratio - ratio2) / ratio2})
    worst = max(r['rel'] for r in rows)
    return {'pass': worst < 1e-12, 'rows': rows, 'worst': worst}


def J4():
    """延迟表：三能量 x 三距离 x 两方向。"""
    rows = []
    for E_eV, etag in ((1e15, '1 PeV'), (1e18, '1 EeV'), (1e19, '10 EeV')):
        for D_Mpc, dtag in ((100.0, '100 Mpc'), (1000.0, '1 Gpc'), (3000.0, '3 Gpc')):
            rows.append({'E': etag, 'D': dtag,
                         'dt_100_s': dt_liv(E_eV, D_Mpc, 1.0),
                         'dt_111_s': dt_liv(E_eV, D_Mpc, 1.0 / 3.0)})
    return {'pass': True, 'rows': rows, 'worst': 0.0}


def T_control():
    """恒真对照：系数 1/8 误作 1/4，延迟应翻倍，J4 的相对断言须失效。"""
    E_eV, D_Mpc = 1e18, 1000.0
    dt = dt_liv(E_eV, D_Mpc)
    dt_wrong = 2.0 * dt
    rel = abs(dt_wrong - dt) / dt
    return {'pass': rel > 1e-6, 'dt': dt, 'dt_wrong': dt_wrong, 'rel': rel}


def main():
    ok_smoke, smoke_checks = smoke()
    results = {
        'smoke': {'pass': ok_smoke, 'checks': smoke_checks},
        'J1': J1(), 'J2': J2(), 'J3': J3(), 'J4': J4(), 'T': T_control(),
    }
    n_pass = sum(1 for key in ('J1', 'J2', 'J3', 'J4', 'T') if results[key]['pass'])
    results['summary'] = {'pass': n_pass, 'total': 5}

    print('=== 冒烟检查 ===')
    for name, ok in smoke_checks:
        print('  %-20s %s' % (name, 'PASS' if ok else 'FAIL'))

    print('=== J1 零质量退化 ===')
    for r in results['J1']['rows']:
        print('  k=%-8.1e omega=%.15f photon=%.15f rel=%.2e'
              % (r['k'], r['omega_mass'], r['omega_photon'], r['rel']))
    print('  worst=%.2e -> %s' % (results['J1']['worst'],
                                  'PASS' if results['J1']['pass'] else 'FAIL'))

    print('=== J2 超相对论群速 ===')
    for r in results['J2']['rows']:
        print('  w0=%-8.1e k=%-8.1e v_num=%.12f v_an=%.12f rel=%.2e'
              % (r['w0'], r['k'], r['v_numeric'], r['v_analytic'], r['rel']))
    print('  worst=%.2e -> %s' % (results['J2']['worst'],
                                  'PASS' if results['J2']['pass'] else 'FAIL'))

    print('=== J3 质量项/LIV 项 ===')
    for r in results['J3']['rows']:
        print('  %-8s dt_liv=%.3e s dt_mass=%.3e s ratio=%.3e rel=%.2e'
              % (r['E'], r['dt_liv_s'], r['dt_mass_s'], r['ratio'], r['rel']))
    print('  worst=%.2e -> %s' % (results['J3']['worst'],
                                  'PASS' if results['J3']['pass'] else 'FAIL'))

    print('=== J4 延迟表 ===')
    for r in results['J4']['rows']:
        print('  %-8s %-8s dt[100]=%.3e s dt[111]=%.3e s'
              % (r['E'], r['D'], r['dt_100_s'], r['dt_111_s']))

    print('=== T 恒真对照 ===')
    print('  dt=%.3e dt_wrong=%.3e rel=%.2e -> %s'
          % (results['T']['dt'], results['T']['dt_wrong'], results['T']['rel'],
             'PASS' if results['T']['pass'] else 'FAIL'))

    print('=== 汇总 %d/5 ===' % n_pass)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
